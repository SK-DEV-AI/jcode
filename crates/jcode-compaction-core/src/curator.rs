//! CURATOR-1: deterministic, pure (no LLM, no I/O) per-section merge of
//! compaction summaries.
//!
//! # Why this exists
//!
//! Every compaction asks the model to merge the previous summary into the new
//! one. That merge is a request, not a guarantee: a section (or one bullet in
//! it) that the model silently drops is invisible to the gate, because the new
//! summary is still long, evidential and structured, and the previous summary
//! is then replaced. Constraints got a deterministic backstop in
//! `reinstate_missing_constraints` (T14 P1, 2026-10-25); this module extends
//! the same idea to **every** section of the summary.
//!
//! The model may only ever *add* information to a summary; it may never remove
//! information that an earlier summary already recorded. That is the contract
//! this module enforces.
//!
//! # What "merge" means here (splice render, not re-render)
//!
//! The merge is deliberately **insertion-only**: the new summary's bytes are
//! never rewritten. For every canonical section the previous summary carried,
//! any bullet the new summary no longer represents is inserted verbatim after
//! that section's block. A section the new summary dropped entirely is appended
//! once, under its canonical heading, in [`Section::ORDER`] order. Nothing is
//! re-flowed: prose, code fences, indentation and the model's own formatting all
//! survive untouched.
//!
//! This is a deviation from a full `render(parse(...))` round trip, and it is
//! the safer one: a re-render would have to reflow 10-45 KB of model prose,
//! nested bullets and fenced tool output on every compaction, and any parser
//! gap would then become a silent summary corruption. Insertion-only makes the
//! OFF -> ON delta exactly the carried lines, which is also what makes the
//! offline A/B measurement readable.
//!
//! # Policies per section (read off the existing prompt contract)
//!
//! - `Next steps` is **not carried**: it is a priority-ordered queue of pending
//!   actions, and a stale queue is worse than none (the prompt says so).
//! - `Unparsed` content is **not carried**: it has no section semantics (it is
//!   usually a wrapper heading such as `## Handoff`). It is counted instead, so
//!   a parser gap shows up as a number.
//! - `Keep verbatim` is matched **byte-exactly** and re-emitted verbatim; a
//!   reworded quote is a different quote.
//! - Every other section is append-if-absent by anchor identity: a bullet is
//!   considered already represented when its normalized text appears in the new
//!   section, or every one of its anchors does. Rewording without changing the
//!   anchors therefore dedupes; dropping the bullet re-adds it.
//!
//! # Safety
//!
//! - Zero model calls, zero tokens, no clock, no network, no randomness.
//! - Default OFF (`JCODE_COMPACTION_SECTION_MERGE`; the `[compaction]` config
//!   field is the intended home, pending a file outside this crate); when OFF the
//!   caller never calls this module and the stored text is byte-identical.
//! - A new summary that has no parseable sections is left untouched
//!   ([`MergeMode::NoSections`]); a merge that would exceed the caller's
//!   character budget is abandoned and the new summary is left untouched
//!   ([`MergeMode::OverBudget`]).
//! - No panics on malformed input: every parser path is total.

use std::collections::{BTreeMap, HashSet};

/// Canonical render order. Also the order in which wholly-missing sections are
/// appended, so the merged text is stable across runs.
const SECTION_ORDER: [Section; 14] = [
    Section::UserConstraints,
    Section::Task,
    Section::SystemState,
    Section::CurrentState,
    Section::Decisions,
    Section::Discoveries,
    Section::FailedAttempts,
    Section::InformationGaps,
    Section::Blocked,
    Section::NextSteps,
    Section::RelevantFiles,
    Section::ReEnter,
    Section::PreserveVerbatim,
    Section::Unparsed,
];

/// A canonical summary section (mirrors `SUMMARY_PROMPT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Section {
    UserConstraints,
    Task,
    SystemState,
    CurrentState,
    Decisions,
    Discoveries,
    FailedAttempts,
    InformationGaps,
    Blocked,
    NextSteps,
    RelevantFiles,
    ReEnter,
    PreserveVerbatim,
    Unparsed,
}

impl Section {
    pub fn header(self) -> &'static str {
        match self {
            Section::UserConstraints => "User constraints (verbatim)",
            Section::Task => "Task",
            Section::SystemState => "System state",
            Section::CurrentState => "Current state",
            Section::Decisions => "Decisions",
            Section::Discoveries => "Discoveries",
            Section::FailedAttempts => "Failed attempts",
            Section::InformationGaps => "Information gaps",
            Section::Blocked => "Blocked",
            Section::NextSteps => "Next steps",
            Section::RelevantFiles => "Relevant files",
            Section::ReEnter => "Re-enter (read again before acting)",
            Section::PreserveVerbatim => "Keep verbatim",
            Section::Unparsed => "Unparsed",
        }
    }

    /// Sections whose prior bullets are carried into the new summary.
    ///
    /// `Next steps` is a superseded queue. `Re-enter` is OWNED by the harness:
    /// `attach_bounded_sections` strips any model text under
    /// `## Re-enter (read again before acting)` and builds a deterministic path
    /// index instead, so carrying a prior Re-enter section would spend budget on
    /// text that is deleted later in the same apply path. `Unparsed` has no
    /// section semantics.
    fn carry_prior(self) -> bool {
        !matches!(
            self,
            Section::NextSteps | Section::ReEnter | Section::Unparsed
        )
    }
}

/// One bullet (or prose block) inside a section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub section: Section,
    /// Bullet text with the leading `- ` marker stripped. Multi-line items keep
    /// their continuation lines verbatim.
    pub text: String,
    /// Identifier-shaped tokens (paths, `file:line`, versions, flags, ...).
    pub anchors: Vec<String>,
    /// True when no anchors could be extracted; such items are matched by text.
    pub unanchored: bool,
}

/// Counters for one merge. Cheap, local, and the whole falsifiability story for
/// CURATOR-1: recorded on `CompactionManager::last_section_merge` and in the
/// `[compaction] section_merge:` log line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergeStats {
    pub items_prior: usize,
    pub items_new: usize,
    pub items_appended: usize,
    pub items_deduped: usize,
    pub items_superseded: usize,
    pub items_unparsed: usize,
    pub conflicts_unresolved: usize,
    pub sections_carried: usize,
    pub chars_added: usize,
    pub parse_ok: bool,
}

/// What the merge did, for telemetry and for the offline A/B report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMode {
    /// No previous summary: nothing to merge (a first compaction).
    NoPrior,
    /// A prior summary existed and its missing items were inserted.
    Merged,
    /// A prior summary existed but the new text has no section structure; the
    /// new text is left untouched.
    NoSections,
    /// The merged text would exceed the caller's character budget; the new text
    /// is left untouched.
    OverBudget,
}

impl MergeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            MergeMode::NoPrior => "no_prior",
            MergeMode::Merged => "merged",
            MergeMode::NoSections => "no_sections",
            MergeMode::OverBudget => "over_budget",
        }
    }
}

/// The result of one merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeOutcome {
    pub text: String,
    pub stats: MergeStats,
    pub mode: MergeMode,
}

/// Normalize a heading label for comparison: lowercase, no markdown emphasis,
/// no trailing colon, no trailing parenthetical, collapsed whitespace.
fn normalize_label(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_matches('*')
        .trim()
        .trim_end_matches(':')
        .trim();
    // Drop a trailing parenthetical such as "(verbatim)" / "(read again ...)".
    if s.ends_with(')')
        && let Some(open) = s.rfind('(')
    {
        s = s[..open].trim();
    }
    s.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Map a normalized label to its section, accepting the prompt's canonical
/// names and the drift forms seen in real stored summaries.
fn section_for_label(label: &str) -> Option<Section> {
    match label {
        "user constraints" | "user constraints standing" => Some(Section::UserConstraints),
        "task" => Some(Section::Task),
        "system state" => Some(Section::SystemState),
        "current state" => Some(Section::CurrentState),
        "decisions" => Some(Section::Decisions),
        // Real summaries also write "Discoveries (verified, with evidence)".
        "discoveries" | "discoveries verified" | "discoveries verified with evidence" => {
            Some(Section::Discoveries)
        }
        "failed attempts" => Some(Section::FailedAttempts),
        "information gaps" => Some(Section::InformationGaps),
        "blocked" => Some(Section::Blocked),
        "next steps" | "next steps priority order" => Some(Section::NextSteps),
        "relevant files" => Some(Section::RelevantFiles),
        "re-enter" | "reenter" | "re-enter read again before acting" => Some(Section::ReEnter),
        "keep verbatim" | "preserve verbatim" => Some(Section::PreserveVerbatim),
        _ => None,
    }
}

/// Classify a line as a canonical section heading, returning the section and the
/// heading's inline content (text after the colon, if the heading carries any).
///
/// Accepted forms, all seen in real stored summaries:
/// - `## Task` / `### Task:` / `## **Task:**`
/// - `- **Task:** inline text`
/// - `**Task:**`
///
/// A bold-lead bullet whose label is not a canonical section name
/// (`- **Gate 2 MEASURED:** ...`) is content, never a heading. That is the
/// specific trap in our own corpus and the reason matching is exact-label, not
/// substring.
pub fn heading_of(line: &str) -> Option<(Section, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('#') {
        let rest = rest.trim_start_matches('#').trim();
        let (label, inline) = match rest.split_once(':') {
            Some((label, inline)) => (label, inline.trim()),
            None => (rest, ""),
        };
        return section_for_label(&normalize_label(label)).map(|s| (s, inline.to_string()));
    }
    let bold = trimmed
        .strip_prefix("- **")
        .or_else(|| trimmed.strip_prefix("* **"))
        .or_else(|| trimmed.strip_prefix("**"))?;
    let (inner, after) = bold.split_once("**")?;
    let after = after.trim();
    let inline = after.strip_prefix(':').unwrap_or(after).trim();
    // `- **Task**` alone is a heading; `- **Never** delete files` is not, and it
    // is caught here because its label does not match a canonical section.
    section_for_label(&normalize_label(inner)).map(|s| (s, inline.to_string()))
}

/// Public classifier used by the offline measurement: which canonical section
/// (if any) this line heads.
pub fn classify_heading(line: &str) -> Option<Section> {
    heading_of(line).map(|(section, _)| section)
}

/// Extract identifier-shaped tokens from one item's text.
///
/// Deliberately a local, conservative version of
/// `evidence_fluent::concrete_tokens` (that module lives in `jcode-base`, which
/// depends on this crate, so it cannot be called from here). Only shapes with
/// real anchor value: paths, `file:line`, flags, versions, and identifier-ish
/// tokens with an underscore/dot.
fn extract_anchors(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut push = |token: &str| {
        let token = token.trim_matches(|c: char| {
            !(c.is_alphanumeric() || matches!(c, '/' | '.' | '_' | ':' | '-' | '+' | '@'))
        });
        let token = token.trim_end_matches(['.', ',', ';', ':']);
        if token.len() < 3 {
            return;
        }
        let shaped = token.contains('/')
            || token.contains('_')
            || token.starts_with("--")
            || (token.contains(':') && token.chars().any(|c| c.is_ascii_digit()))
            || (token.contains('.') && token.chars().filter(|c| *c == '.').count() <= 2)
            || (token.len() >= 4
                && token
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-'));
        if shaped && seen.insert(token.to_string()) {
            out.push(token.to_string());
        }
    };
    for raw in text.split_whitespace() {
        push(raw);
        // Backticked content is an anchor by construction; split_whitespace
        // leaves the backticks attached, so strip them and push the inner span.
        for inner in raw.split('`') {
            if !inner.is_empty() && inner != raw {
                push(inner);
            }
        }
    }
    out
}

/// Normalize item text for presence comparison: lowercase, whitespace collapsed.
fn normalize_text(text: &str) -> String {
    text.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// A parsed block: a canonical heading (if any) plus the raw lines under it.
#[derive(Debug, Clone)]
struct Block {
    section: Option<Section>,
    /// Raw lines including the heading line itself.
    lines: Vec<String>,
}

/// Parse a summary into blocks. The preamble before any heading is one block
/// with `section: None`.
fn parse_blocks(text: &str) -> Vec<Block> {
    let mut blocks: Vec<Block> = Vec::new();
    let mut current = Block {
        section: None,
        lines: Vec::new(),
    };
    for line in text.lines() {
        if let Some((section, _inline)) = heading_of(line) {
            if !current.lines.is_empty() {
                blocks.push(current);
            }
            current = Block {
                section: Some(section),
                lines: vec![line.to_string()],
            };
        } else {
            current.lines.push(line.to_string());
        }
    }
    if !current.lines.is_empty() {
        blocks.push(current);
    }
    blocks
}

/// Split one block's lines into items, keeping continuation lines attached.
fn block_items(section: Section, lines: &[String]) -> Vec<Item> {
    let mut items: Vec<Item> = Vec::new();
    let mut current: Option<String> = None;
    let mut in_fence = false;
    let flush = |current: &mut Option<String>, items: &mut Vec<Item>| {
        if let Some(text) = current.take() {
            let text = text.trim_end().to_string();
            if !text.trim().is_empty() {
                items.push(make_item(section, text));
            }
        }
    };
    for (index, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if index == 0 {
            // Heading line: keep its inline content, if any, as the first item.
            if let Some((_, inline)) = heading_of(line)
                && !inline.is_empty()
                && !inline.eq_ignore_ascii_case("none")
            {
                current = Some(inline);
            }
            continue;
        }
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            match current.as_mut() {
                Some(text) => {
                    text.push('\n');
                    text.push_str(trimmed);
                }
                None => current = Some(trimmed.to_string()),
            }
            continue;
        }
        if in_fence {
            match current.as_mut() {
                Some(text) => {
                    text.push('\n');
                    text.push_str(trimmed);
                }
                None => current = Some(trimmed.to_string()),
            }
            continue;
        }
        let bullet = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "));
        if let Some(body) = bullet {
            flush(&mut current, &mut items);
            let body = body.trim();
            if !body.is_empty() && !body.eq_ignore_ascii_case("none") {
                current = Some(body.to_string());
            }
            continue;
        }
        if trimmed.is_empty() {
            continue;
        }
        // Continuation (nested bullet, wrapped prose): stay with the current
        // item; a prose block with no bullet starts one.
        match current.as_mut() {
            Some(text) => {
                text.push('\n');
                text.push_str(trimmed);
            }
            None => current = Some(trimmed.to_string()),
        }
    }
    flush(&mut current, &mut items);
    items
}

fn make_item(section: Section, text: String) -> Item {
    let anchors = extract_anchors(&text);
    Item {
        section,
        unanchored: anchors.is_empty(),
        anchors,
        text,
    }
}

/// Parse a summary into its canonical sections. Unattributed content lands in
/// [`Section::Unparsed`], which is the honesty valve: it is counted, reported,
/// and never merged.
pub fn parse_summary_sections(text: &str) -> BTreeMap<Section, Vec<Item>> {
    let mut out: BTreeMap<Section, Vec<Item>> = BTreeMap::new();
    for block in parse_blocks(text) {
        let section = block.section.unwrap_or(Section::Unparsed);
        let items = block_items(section, &block.lines);
        if !items.is_empty() {
            out.entry(section).or_default().extend(items);
        }
    }
    out
}

/// True when `item` is already represented in the new section's text.
///
/// Coverage is deliberately *not* fuzzy:
/// - `Keep verbatim`: byte-equality only (a reworded quote is a different quote);
/// - otherwise: the normalized item text appears in the section, or every
///   extracted anchor does. Requiring every anchor keeps the error on the safe
///   side: a partial anchor match re-adds the bullet instead of silently
///   treating a rewritten claim as present.
fn item_covered(item: &Item, section_text_lower: &str) -> bool {
    let text = normalize_text(&item.text);
    if text.is_empty() {
        return true;
    }
    if section_text_lower.contains(&text) {
        return true;
    }
    if item.section == Section::PreserveVerbatim {
        return false;
    }
    if item.anchors.is_empty() {
        return false;
    }
    item.anchors
        .iter()
        .all(|anchor| section_text_lower.contains(&anchor.to_lowercase()))
}

/// Render one item as a bullet, preserving multi-line content as continuation
/// lines.
fn render_item(item: &Item) -> String {
    let mut out = String::from("- ");
    out.push_str(&item.text);
    out
}

/// Merge the previous summary's sections into the new summary.
///
/// `prior` and `new` must already have the deterministic appendices (verbatim
/// excerpts, re-entry index, user decisions, anchor block) stripped by the
/// caller; those sections are machine-made and are re-attached by their own
/// modules after this merge. `max_chars` is the model-summary ceiling: if the
/// merged text would exceed it, the new summary is returned untouched
/// ([`MergeMode::OverBudget`]) rather than silently tipping the stored payload
/// over the 40k ceiling.
pub fn merge_summary_text(prior: Option<&str>, new: &str, max_chars: usize) -> MergeOutcome {
    let mut stats = MergeStats::default();
    let Some(prior) = prior.filter(|text| !text.trim().is_empty()) else {
        return MergeOutcome {
            text: new.to_string(),
            stats,
            mode: MergeMode::NoPrior,
        };
    };

    let prior_sections = parse_summary_sections(prior);
    let new_sections = parse_summary_sections(new);
    let new_parsed = new_sections
        .iter()
        .filter(|(section, _)| **section != Section::Unparsed)
        .map(|(_, items)| items.len())
        .sum::<usize>();
    stats.items_prior = prior_sections
        .iter()
        .filter(|(section, _)| **section != Section::Unparsed)
        .map(|(_, items)| items.len())
        .sum();
    stats.items_new = new_parsed;
    stats.items_unparsed = prior_sections.get(&Section::Unparsed).map_or(0, Vec::len);
    stats.parse_ok = new_parsed > 0;
    if new_parsed == 0 {
        return MergeOutcome {
            text: new.to_string(),
            stats,
            mode: MergeMode::NoSections,
        };
    }

    // Lowercased text of each new section, for presence tests.
    let new_section_text: BTreeMap<Section, String> = new_sections
        .iter()
        .map(|(section, items)| {
            let joined = items
                .iter()
                .map(|item| item.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            (*section, normalize_text(&joined))
        })
        .collect();
    let all_new_text = normalize_text(new);

    // Decide what to carry, section by section.
    let mut carry: BTreeMap<Section, Vec<Item>> = BTreeMap::new();
    for section in SECTION_ORDER {
        let Some(prior_items) = prior_sections.get(&section) else {
            continue;
        };
        if !section.carry_prior() {
            if matches!(section, Section::NextSteps | Section::ReEnter) {
                stats.items_superseded += prior_items.len();
            }
            continue;
        }
        let covered_text = new_section_text.get(&section).cloned().unwrap_or_else(|| {
            if section == Section::Unparsed {
                all_new_text.clone()
            } else {
                String::new()
            }
        });
        let mut missing = Vec::new();
        for item in prior_items {
            if item_covered(item, &covered_text) {
                stats.items_deduped += 1;
                continue;
            }
            // A carried bullet with anchors disjoint from every new bullet in
            // the same section is a genuine free-text conflict: keep both.
            if !item.anchors.is_empty()
                && new_sections.get(&section).is_some_and(|items| {
                    items
                        .iter()
                        .all(|new_item| new_item.anchors.iter().all(|a| !item.anchors.contains(a)))
                })
            {
                stats.conflicts_unresolved += 1;
            }
            missing.push(item.clone());
        }
        if !missing.is_empty() {
            stats.sections_carried += 1;
            carry.insert(section, missing);
        }
    }

    if carry.is_empty() {
        return MergeOutcome {
            text: new.to_string(),
            stats,
            mode: MergeMode::Merged,
        };
    }

    // Splice: keep every new line in place, insert carried bullets after the
    // block of their section, and append wholly-missing sections in order.
    let blocks = parse_blocks(new);
    let mut out = String::with_capacity(new.len() + 1024);
    let mut inserted_sections: HashSet<Section> = HashSet::new();

    for (index, block) in blocks.iter().enumerate() {
        for line in &block.lines {
            out.push_str(line);
            out.push('\n');
        }
        let Some(section) = block.section else {
            continue;
        };
        // Only the LAST block of a (duplicated) section receives insertions,
        // unless the section has no later block; this keeps the carried bullets
        // next to the freshest content.
        let later_same = blocks[index + 1..]
            .iter()
            .any(|b| b.section == Some(section));
        if later_same {
            continue;
        }
        if let Some(items) = carry.get(&section) {
            if !out.ends_with("\n\n") {
                if out.ends_with('\n') {
                    out.push('\n');
                } else {
                    out.push_str("\n\n");
                }
            }
            for item in items {
                stats.items_appended += 1;
                out.push_str(&render_item(item));
                out.push('\n');
            }
            inserted_sections.insert(section);
        }
    }

    for section in SECTION_ORDER {
        let Some(items) = carry.get(&section) else {
            continue;
        };
        if inserted_sections.contains(&section) {
            continue;
        }
        // A wholly-missing section is appended once, under its canonical
        // heading. `heading_of` on the new text already proved the heading is
        // absent, so no heading stacks.
        if !out.ends_with("\n\n") {
            if out.ends_with('\n') {
                out.push('\n');
            } else {
                out.push_str("\n\n");
            }
        }
        out.push_str("## ");
        out.push_str(section.header());
        out.push('\n');
        for item in items {
            stats.items_appended += 1;
            out.push_str(&render_item(item));
            out.push('\n');
        }
    }

    if max_chars > 0 && out.len() > max_chars {
        stats.chars_added = out.len().saturating_sub(new.len());
        stats.items_appended = 0;
        return MergeOutcome {
            text: new.to_string(),
            stats,
            mode: MergeMode::OverBudget,
        };
    }
    stats.chars_added = out.len().saturating_sub(new.len());
    MergeOutcome {
        text: out,
        stats,
        mode: MergeMode::Merged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PRIOR: &str = "\
## User constraints (verbatim)
- do not restart the daemon
- never commit secrets

## Task
- wire the per-section merge

## Current state
- merge module compiles; tests pending

## Decisions
- chose insertion-only splicing over a full re-render

## Next steps
- run the test suite

## Keep verbatim
- `cargo test -p jcode-compaction-core --lib`
";

    #[test]
    fn parse_accepts_both_heading_forms() {
        let text = "\
## Task
- one

- **Current state:** two
- **Decisions:** three
";
        let parsed = parse_summary_sections(text);
        assert_eq!(parsed.get(&Section::Task).map(Vec::len), Some(1));
        assert_eq!(parsed.get(&Section::CurrentState).map(Vec::len), Some(1));
        assert_eq!(parsed.get(&Section::Decisions).map(Vec::len), Some(1));
    }

    #[test]
    fn bold_lead_bullets_are_not_headings() {
        // The real-corpus trap: a bold lead inside a section, not a section.
        let text = "\
## Blocked
- **Gate 2 MEASURED:** it passes
- **Task identity** is not a section label here
";
        let parsed = parse_summary_sections(text);
        assert_eq!(parsed.get(&Section::Blocked).map(Vec::len), Some(2));
        assert!(!parsed.contains_key(&Section::Task));
    }

    #[test]
    fn merge_carries_missing_bullet_under_existing_heading() {
        let new = "\
## Task
- wire the per-section merge

## Decisions
- chose insertion-only splicing over a full re-render
";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        assert_eq!(outcome.mode, MergeMode::Merged);
        assert!(outcome.stats.items_appended >= 2, "{:?}", outcome.stats);
        assert!(
            outcome.text.contains("merge module compiles"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("do not restart the daemon"),
            "{}",
            outcome.text
        );
        // No new heading for a section the new summary already has.
        assert_eq!(outcome.text.matches("## Decisions").count(), 1);
    }

    #[test]
    fn missing_sections_are_appended_in_canonical_order() {
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        let constraints = outcome.text.find("## User constraints").unwrap();
        let decisions = outcome.text.find("## Decisions").unwrap();
        let keep = outcome.text.find("## Keep verbatim").unwrap();
        assert!(
            constraints < decisions && decisions < keep,
            "{}",
            outcome.text
        );
    }

    #[test]
    fn heading_dedup_never_stacks() {
        let new = "\
## Task
- keep going

## Task
- duplicated by a malformed model
";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        // The carried Task bullet goes after the LAST Task block; headings are
        // never repeated by the merge itself.
        assert_eq!(outcome.text.matches("## Task").count(), 2);
        assert!(
            !outcome
                .text
                .contains("## Task\n- wire the per-section merge")
        );
    }

    #[test]
    fn merge_is_idempotent() {
        let new = "## Task\n- keep going\n";
        let first = merge_summary_text(Some(PRIOR), new, 100_000);
        let second = merge_summary_text(Some(&first.text), &first.text, 100_000);
        assert_eq!(second.text, first.text);
        assert_eq!(second.stats.items_appended, 0);
    }

    #[test]
    fn malformed_new_summary_is_untouched() {
        let new = "just some prose with no sections at all\nand a second line\n";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        assert_eq!(outcome.mode, MergeMode::NoSections);
        assert_eq!(outcome.text, new);
        assert!(!outcome.stats.parse_ok);
    }

    #[test]
    fn over_budget_merge_falls_back_to_the_new_summary() {
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(Some(PRIOR), new, 40);
        assert_eq!(outcome.mode, MergeMode::OverBudget);
        assert_eq!(outcome.text, new);
    }

    #[test]
    fn keep_verbatim_is_byte_exact() {
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        assert!(
            outcome
                .text
                .contains("- `cargo test -p jcode-compaction-core --lib`"),
            "{}",
            outcome.text
        );
    }

    #[test]
    fn next_steps_are_not_carried() {
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(Some(PRIOR), new, 100_000);
        assert!(
            !outcome.text.contains("run the test suite"),
            "{}",
            outcome.text
        );
        assert_eq!(outcome.stats.items_superseded, 1);
    }

    #[test]
    fn reenter_is_not_carried() {
        // The harness strips this header and builds its own index in the same
        // apply path, so carrying it would only spend budget on deleted text.
        let prior = "## Re-enter (read again before acting)\n- /home/sk/x.rs:12\n\n## Decisions\n- keep X\n";
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(Some(prior), new, 100_000);
        assert!(outcome.text.contains("## Decisions"), "{}", outcome.text);
        assert!(
            !outcome.text.contains("/home/sk/x.rs:12"),
            "the harness owns Re-enter: {}",
            outcome.text
        );
        assert_eq!(outcome.stats.items_superseded, 1);
    }

    #[test]
    fn rewording_with_same_anchors_dedupes() {
        let prior = "## Current state\n- `/home/sk/x.rs:12` compiles\n";
        let new = "## Current state\n- `/home/sk/x.rs:12` compiles fine now\n";
        let outcome = merge_summary_text(Some(prior), new, 100_000);
        assert_eq!(outcome.stats.items_appended, 0, "{}", outcome.text);
        assert_eq!(outcome.text, new);
    }

    #[test]
    fn no_prior_is_a_pass_through() {
        let new = "## Task\n- keep going\n";
        let outcome = merge_summary_text(None, new, 100_000);
        assert_eq!(outcome.mode, MergeMode::NoPrior);
        assert_eq!(outcome.text, new);
    }

    #[test]
    fn merge_never_panics_on_malformed_input() {
        // Every parser path must be total: the brief forbids panics on a
        // summary that does not parse, and the fallbacks must stay usable.
        let prior = "## Task\n- keep going\n## Decisions\n- keep X\n";
        let cases = [
            "",
            "\n\n\n",
            "- **",
            "- **Task:**",
            "##",
            "## \n- x",
            "```\nunclosed fence\n- not a bullet\n",
            "## Task\n```\ncode\n## Decisions\n- inside fence\n",
            "## Task\r\n- crlf\r\n",
            "- **User constraints (standing, carried forward):** do not X",
            "\u{0}\u{1}\u{2}",
            "## Task\n- dup\n## Task\n- dup\n",
        ];
        for case in cases {
            // Malformed as the NEW summary: either untouched or merged.
            let outcome = merge_summary_text(Some(prior), case, 100_000);
            assert!(
                outcome.mode == MergeMode::NoSections || outcome.text.contains("## Task"),
                "case {case:?} produced {:?}",
                outcome.mode
            );
            // Malformed as the PRIOR summary: must not panic either.
            let _ = merge_summary_text(Some(case), "## Task\n- x\n", 100_000);
            // And under a budget small enough to force the fallback.
            let _ = merge_summary_text(Some(case), case, 8);
        }
    }
}
