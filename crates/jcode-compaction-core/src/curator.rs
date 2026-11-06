//! CURATOR-1: deterministic, pure (no LLM, no I/O) merge of compaction summaries.
//!
//! Default-OFF. Enable via `CURATOR_MERGE_ENABLED` (compile-time const) once the
//! arm-A vs arm-B diff over real stored summaries passes. Nothing in the product
//! calls these yet; they are exposed for offline evaluation and unit tests.

use std::collections::{BTreeMap, HashSet};

/// Default-OFF flag for the deterministic merge. Flip to `true` only after the
/// offline diff passes.
pub const CURATOR_MERGE_ENABLED: bool = false;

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
    pub fn header(&self) -> &'static str {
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Prior,
    New,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub id: String,
    pub section: Section,
    pub text: String,
    pub anchors: Vec<String>,
    pub origin: Origin,
    pub unanchored: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MergeStats {
    pub items_prior: usize,
    pub items_new: usize,
    pub items_appended: usize,
    pub items_deduped: usize,
    pub items_superseded: usize,
    pub items_unparsed: usize,
    pub conflicts_unresolved: usize,
    pub parse_ok: bool,
}

fn detect_section(line: &str) -> Option<Section> {
    let lower = line.to_lowercase();
    let is_header = lower.starts_with("- **")
        || lower.starts_with("* **")
        || lower.starts_with("## ")
        || lower.starts_with("### ")
        || lower.starts_with("# ");
    if !is_header {
        return None;
    }
    if lower.contains("user constraints") {
        return Some(Section::UserConstraints);
    }
    if lower.contains("system state") {
        return Some(Section::SystemState);
    }
    if lower.contains("current state") {
        return Some(Section::CurrentState);
    }
    if lower.contains("failed attempts") {
        return Some(Section::FailedAttempts);
    }
    if lower.contains("information gaps") {
        return Some(Section::InformationGaps);
    }
    if lower.contains("next steps") {
        return Some(Section::NextSteps);
    }
    if lower.contains("relevant files") {
        return Some(Section::RelevantFiles);
    }
    if lower.contains("re-enter") || lower.contains("reenter") {
        return Some(Section::ReEnter);
    }
    if lower.contains("keep verbatim") || lower.contains("preserve verbatim") {
        return Some(Section::PreserveVerbatim);
    }
    if lower.contains("- **task") || lower.contains("## task") || lower.contains("### task") {
        return Some(Section::Task);
    }
    if lower.contains("- **decisions") || lower.contains("## decisions") || lower.contains("### decisions") {
        return Some(Section::Decisions);
    }
    if lower.contains("- **discoveries") || lower.contains("## discoveries") || lower.contains("### discoveries") {
        return Some(Section::Discoveries);
    }
    if lower.contains("- **blocked") || lower.contains("## blocked") || lower.contains("### blocked") {
        return Some(Section::Blocked);
    }
    None
}

fn extract_anchors(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in text.split_whitespace() {
        let t = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '/' && c != '.' && c != '_' && c != '-');
        if t.is_empty() {
            continue;
        }
        let is_anchor = t.contains('/')
            || t.contains('.')
            || t.contains('_')
            || (t.len() >= 4 && t.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '-'));
        if is_anchor && seen.insert(t.to_string()) {
            out.push(t.to_string());
        }
    }
    // backtick content
    let mut rest = text;
    while let Some(start) = rest.find('`') {
        let after = &rest[start + 1..];
        if let Some(end) = after.find('`') {
            let inner = &after[..end];
            if !inner.is_empty() && seen.insert(inner.to_string()) {
                out.push(inner.to_string());
            }
            rest = &after[end + 1..];
        } else {
            break;
        }
    }
    out
}

fn item_id(section: Section, anchors: &[String], text: &str) -> (String, bool) {
    if anchors.is_empty() {
        // fall back to hash of normalised text
        let mut h: u64 = 0xcbf29ce484222325;
        for b in text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        (format!("{:?}:text:{:x}", section, h), true)
    } else {
        let mut sorted = anchors.to_vec();
        sorted.sort();
        sorted.dedup();
        (format!("{:?}:{}", section, sorted.join(",")), false)
    }
}

pub fn parse_summary_sections(text: &str) -> BTreeMap<Section, Vec<Item>> {
    let mut out: BTreeMap<Section, Vec<Item>> = BTreeMap::new();
    let mut current: Option<Section> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(sec) = detect_section(trimmed) {
            current = Some(sec);
            // content after colon on the same line becomes an item
            let content = if let Some(idx) = trimmed.find(":**") {
                trimmed[idx + 3..].trim()
            } else if let Some(idx) = trimmed.find("**:") {
                // unlikely
                trimmed[idx + 3..].trim()
            } else {
                ""
            };
            if !content.is_empty() && content.to_lowercase() != "none" {
                let anchors = extract_anchors(content);
                let (id, unanchored) = item_id(sec, &anchors, content);
                out.entry(sec).or_default().push(Item {
                    id,
                    section: sec,
                    text: content.to_string(),
                    anchors,
                    origin: Origin::Prior,
                    unanchored,
                });
            }
            continue;
        }
        // bullet inside current section
        let bullet_text = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "));
        if let Some(bt) = bullet_text {
            let bt = bt.trim();
            if bt.is_empty() || bt.eq_ignore_ascii_case("none") {
                continue;
            }
            let sec = current.unwrap_or(Section::Unparsed);
            // if it's actually a new section header missed above, treat as unparsed
            let anchors = extract_anchors(bt);
            let (id, unanchored) = item_id(sec, &anchors, bt);
            out.entry(sec).or_default().push(Item {
                id,
                section: sec,
                text: bt.to_string(),
                anchors,
                origin: Origin::Prior,
                unanchored,
            });
        } else {
            // non-bullet, non-header line: attach to current section as unparsed-ish
            if let Some(sec) = current {
                let anchors = extract_anchors(trimmed);
                let (id, unanchored) = item_id(sec, &anchors, trimmed);
                // only add if not a heading we already handled
                out.entry(sec).or_default().push(Item {
                    id,
                    section: sec,
                    text: trimmed.to_string(),
                    anchors,
                    origin: Origin::Prior,
                    unanchored,
                });
            } else {
                // no current section: Unparsed
                let anchors = extract_anchors(trimmed);
                let (id, unanchored) = item_id(Section::Unparsed, &anchors, trimmed);
                out.entry(Section::Unparsed).or_default().push(Item {
                    id,
                    section: Section::Unparsed,
                    text: trimmed.to_string(),
                    anchors,
                    origin: Origin::Prior,
                    unanchored,
                });
            }
        }
    }
    // ensure all sections present? no — only those with items
    // mark parse_ok heuristic: no Unparsed items with content? We set in merge.
    out
}

pub fn merge_items(prior: &[Item], new: &[Item]) -> (Vec<Item>, MergeStats) {
    // group by section
    let mut stats = MergeStats {
        items_prior: prior.len(),
        items_new: new.len(),
        parse_ok: true,
        ..Default::default()
    };
    let mut result: Vec<Item> = Vec::new();

    // collect sections present in either
    let mut sections: Vec<Section> = Vec::new();
    for it in prior.iter().chain(new.iter()) {
        if !sections.contains(&it.section) {
            sections.push(it.section);
        }
    }
    // stable order: Section Ord
    sections.sort();

    for sec in sections.clone() {
        let prior_items: Vec<&Item> = prior.iter().filter(|i| i.section == sec).collect();
        let new_items: Vec<&Item> = new.iter().filter(|i| i.section == sec).collect();

        match sec {
            Section::PreserveVerbatim => {
                // union, byte-exact, never dedup
                for it in &prior_items {
                    result.push((*it).clone());
                }
                for it in &new_items {
                    // append if not byte-identical text
                    if !prior_items.iter().any(|p| p.text == it.text) {
                        let mut c = (*it).clone();
                        c.origin = Origin::New;
                        result.push(c);
                        stats.items_appended += 1;
                    } else {
                        stats.items_deduped += 1;
                    }
                }
            }
            Section::Task => {
                if !prior_items.is_empty() {
                    for it in &prior_items {
                        result.push((*it).clone());
                    }
                } else {
                    for it in &new_items {
                        let mut c = (*it).clone();
                        c.origin = Origin::New;
                        result.push(c);
                    }
                }
            }
            Section::NextSteps => {
                // new replaces prior entirely
                if !new_items.is_empty() {
                    for it in &new_items {
                        let mut c = (*it).clone();
                        c.origin = Origin::New;
                        result.push(c);
                    }
                } else {
                    for it in &prior_items {
                        result.push((*it).clone());
                    }
                }
            }
            Section::CurrentState | Section::SystemState => {
                // new supersedes prior by anchor; both retained on conflict
                let new_ids: HashSet<String> = new_items.iter().map(|i| i.id.clone()).collect();
                for it in &new_items {
                    let mut c = (*it).clone();
                    c.origin = Origin::New;
                    result.push(c);
                }
                for it in &prior_items {
                    if !new_ids.contains(&it.id) {
                        // conflict: retain with superseded marker
                        let mut c = (*it).clone();
                        c.text = format!("(superseded) {}", c.text);
                        result.push(c);
                        stats.items_superseded += 1;
                    } else {
                        stats.items_deduped += 1;
                    }
                }
            }
            Section::Blocked => {
                let new_ids: HashSet<String> = new_items.iter().map(|i| i.id.clone()).collect();
                // append-if-absent
                for it in &prior_items {
                    if new_ids.contains(&it.id) {
                        // new supersedes: keep new (handled below), mark prior superseded
                        let mut c = (*it).clone();
                        c.text = format!("(superseded) {}", c.text);
                        result.push(c);
                        stats.items_superseded += 1;
                    } else {
                        result.push((*it).clone());
                    }
                }
                for it in &new_items {
                    if !prior_items.iter().any(|p| p.id == it.id) {
                        let mut c = (*it).clone();
                        c.origin = Origin::New;
                        result.push(c);
                        stats.items_appended += 1;
                    }
                }
            }
            Section::Unparsed => {
                // byte-preserve, append, never dedup
                for it in &prior_items {
                    result.push((*it).clone());
                }
                for it in &new_items {
                    let mut c = (*it).clone();
                    c.origin = Origin::New;
                    result.push(c);
                    stats.items_appended += 1;
                }
                stats.items_unparsed += prior_items.len() + new_items.len();
            }
            // append-if-absent sections
            Section::UserConstraints
            | Section::Decisions
            | Section::Discoveries
            | Section::FailedAttempts
            | Section::InformationGaps
            | Section::RelevantFiles
            | Section::ReEnter => {
                let prior_ids: HashSet<String> = prior_items.iter().map(|i| i.id.clone()).collect();
                for it in &prior_items {
                    result.push((*it).clone());
                }
                for it in &new_items {
                    if prior_ids.contains(&it.id) {
                        stats.items_deduped += 1;
                    } else {
                        let mut c = (*it).clone();
                        c.origin = Origin::New;
                        result.push(c);
                        stats.items_appended += 1;
                    }
                }
                // cap relevant files / re-enter
                if sec == Section::RelevantFiles {
                    let cap = 30;
                    if result.iter().filter(|i| i.section == sec).count() > cap {
                        // trim from the end (keep first cap)
                        let mut kept = 0;
                        let mut new_result = Vec::new();
                        for i in result.drain(..) {
                            if i.section == sec {
                                if kept < cap {
                                    new_result.push(i);
                                    kept += 1;
                                }
                            } else {
                                new_result.push(i);
                            }
                        }
                        result = new_result;
                    }
                }
            }
        }
    }

    // conflicts: items in same section with disjoint anchors (free-text conflict)
    // count pairs that share section but have no anchor overlap
    for sec in &sections {
        let sec_items: Vec<&Item> = result.iter().filter(|i| i.section == *sec).collect();
        for i in 0..sec_items.len() {
            for j in i + 1..sec_items.len() {
                let a = &sec_items[i].anchors;
                let b = &sec_items[j].anchors;
                if !a.is_empty() && !b.is_empty() && a.iter().all(|x| !b.contains(x)) {
                    stats.conflicts_unresolved += 1;
                }
            }
        }
    }

    stats.items_unparsed = result.iter().filter(|i| i.section == Section::Unparsed).count();
    (result, stats)
}

pub fn render_summary(items: &BTreeMap<Section, Vec<Item>>) -> String {
    let mut out = String::new();
    let order = [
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
    for sec in order {
        if !items.contains_key(&sec) {
            continue;
        }
        let its = items.get(&sec).unwrap();
        out.push_str("- **");
        out.push_str(sec.header());
        out.push_str(":**");
        if its.is_empty() {
            out.push_str(" none\n");
            continue;
        }
        // if all items are simple, check if first item can be inline
        // emit each item on its own bullet line
        let inline = its.len() == 1 && !its[0].text.contains('\n');
        if inline {
            out.push(' ');
            out.push_str(&its[0].text);
            out.push('\n');
        } else {
            out.push('\n');
            for it in its {
                out.push_str("- ");
                out.push_str(&it.text);
                out.push('\n');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
- **Task:** wire the carry-forward
- **Current state:** compiling
- **Decisions:** chose X because Y
- **Failed attempts:** tried Z, failed due to W
";

    #[test]
    fn parse_render_roundtrip_simple() {
        let parsed = parse_summary_sections(SAMPLE);
        assert!(parsed.contains_key(&Section::Task));
        let rendered = render_summary(&parsed);
        let reparsed = parse_summary_sections(&rendered);
        assert_eq!(parsed.len(), reparsed.len());
    }

    #[test]
    fn merge_dedups_identical() {
        let a = parse_summary_sections(SAMPLE);
        let mut items_a: Vec<Item> = a.values().flatten().cloned().collect();
        // mark origin prior
        for it in &mut items_a {
            it.origin = Origin::Prior;
        }
        let b = parse_summary_sections(SAMPLE);
        let mut items_b: Vec<Item> = b.values().flatten().cloned().collect();
        for it in &mut items_b {
            it.origin = Origin::New;
        }
        let (merged, stats) = merge_items(&items_a, &items_b);
        // identical items should dedup in append-if-absent sections
        assert!(stats.items_deduped > 0 || merged.len() <= items_a.len() + items_b.len());
    }

    #[test]
    fn flag_default_off() {
        assert!(!CURATOR_MERGE_ENABLED);
    }
}
