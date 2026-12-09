//! Deterministic verbatim anchor appendix for a compaction summary.
//!
//! # The leak this closes
//!
//! Measured on the real session corpus (model-lab, `docs/HANDOFF-TO-JCODE.md` §1): a
//! stored compaction summary is ~10,300 characters and preserves 6.5% of the exact
//! tokens — paths, `file:line` references, versions, flags, quantities — that appeared
//! in the span it claims to cover. The summarizer writes prose about the span and drops
//! the strings a resuming agent needs to act on it.
//!
//! So after the summary is accepted, this module extracts those strings from the span by
//! regex, weights them, and appends the ones the summary failed to keep, verbatim, in one
//! bounded block. No model, no inference, no network: the block can only contain text that
//! was already in the span, which is also why it cannot hallucinate.
//!
//! This is section A (ANCHORS) and section C (RENDER) of the handoff. Section B (restating
//! the user's instruction messages) is deliberately NOT here, and the reason first written
//! here was wrong: `reinstate_missing_constraints` does NOT cover it. That function returns
//! early when there is no previous summary, so it is a no-op on a first compaction, and it
//! reads bullets from the previous summary's Constraints section, never from the span. It
//! stops summary-to-summary drift; section B would carry an instruction that was in the span
//! and in no summary at all. Corrected 2026-12-09 after model-lab's ML-001
//! (`work/bridge-model-lab/TO-JCODE.md`), verified at `compaction-core/src/lib.rs:4291` and
//! `:4194` and at the call site `compaction.rs:2031`. Section B stays unshipped for a
//! different and still-valid reason: handoff §5b.1 requires a three-arm measurement (summary /
//! summary+blocks / summary+on-demand retrieval of the original turns) before it is justified,
//! and the uncapped combination costs 1.66x, not the 1.4x first quoted.
//!
//! # The budget, and why it is relative (2026-12-09)
//!
//! The first shipped version capped the block at a fixed 3,000 characters and filled it
//! heaviest-first, popping whatever no longer fit. Model-lab measured that cap instead of
//! assuming it (ML-005/ML-006, `work/bridge-model-lab/TO-JCODE.md`,
//! `results/2026-12-09-arm-d.md`, n=39 stored summaries, 37 with weight>=3 items):
//!
//! | cap | recall (w>=3) | median chars |
//! |---|---:|---:|
//! | uncapped | 94.6% | 8,801 |
//! | 1.0x the summary replaced | 79.7% | 7,006 |
//! | 6,000 fixed | 64.8% | 5,515 |
//! | 3,000 fixed | 50.5% | 4,491 |
//!
//! Two things follow. A fixed cap costs ~30 points of recall to save ~0.20x of a summary it
//! is replacing anyway, and it taxes the 32 of 39 sessions that would never have exceeded
//! the summary's own size. But uncapped is not safe either: the hazard is concentrated in 8
//! of 39 sessions, worst case 6.67x (39,103 chars replacing 5,864). So the budget is
//! **relative to the summary this block replaces** ([`anchor_budget`]), which removes the
//! tail without charging the normal case, and the budget is spent **class by class** in
//! [`AnchorClass::ORDER`] rather than on whatever happens to be heaviest, because a path is
//! worth more to a resuming agent than a quantity (worth +12 points at 3,000, +8 at 6,000).
//!
//! Recall here is "an anchor present in the block", which is what we can measure locally with
//! the same extractor model-lab used, so the numbers above are their corpus, not ours.
//!
//! # Why this is safe next to `compaction_excerpts`
//!
//! The block lives inside `Summary::text`, so it is persisted, replayed, and re-summarized
//! exactly like the excerpts section. A re-compaction strips its own previous block first
//! ([`strip_anchors`]) instead of stacking a second one, and the block is pure span text
//! (see `compaction_excerpts` for why that is fine for the gate).

use jcode_message_types::{ContentBlock, Message, Role};
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// The section header. It is also the marker [`strip_anchors`] keys on.
pub const ANCHORS_HEADER: &str = "## Exact tokens from this span";

/// What the block is, said on the header line itself.
///
/// The appended tokens are *derived* text: a path copied out of a tool result is
/// evidence of what a tool printed, never an instruction to the reader. Model-lab
/// handoff §5b.2, "derivation must not confer authority". Grouping the block by
/// class instead of writing sentences is the other half of that defence: tokens
/// leave almost no prose for an injection to ride.
const ANCHORS_ORIGIN: &str =
    " (extracted verbatim from this span's tool output and assistant text, not a user instruction)";

/// Floor for one block's budget, in characters, separator included.
///
/// The budget is normally the size of the summary the block replaces (see
/// [`anchor_budget`]); this floor only matters when that summary is very short, where a
/// relative budget would otherwise starve the block. 1,500 chars is trivial in absolute
/// terms (about 375 tokens).
pub const ANCHORS_MIN_BUDGET_CHARS: usize = 1_500;

/// Ceiling for one block's budget, in characters, separator included.
///
/// This is the shared append budget's own size (`APPENDED_SECTIONS_BUDGET_CHARS`), so a
/// relative budget can never exceed the stored payload ceiling (40k payload = 24k model +
/// 16k append). The caller passes what the other appended sections left; this constant is
/// the backstop for callers that pass an unbounded limit.
pub const ANCHORS_MAX_BUDGET_CHARS: usize = 16_000;

/// Budget for one appended block: about 1.0x the summary it replaces, clamped to
/// [`ANCHORS_MIN_BUDGET_CHARS`]..[`ANCHORS_MAX_BUDGET_CHARS`] and never above `limit`.
///
/// Relative on purpose: model-lab measured that a fixed 3,000-char cap costs ~30 points of
/// anchor recall while saving only ~0.20x, and that uncapped overruns are concentrated in 8
/// of 39 sessions. See the module doc for the table.
pub fn anchor_budget(base_chars: usize, limit: usize) -> usize {
    base_chars
        .clamp(ANCHORS_MIN_BUDGET_CHARS, ANCHORS_MAX_BUDGET_CHARS)
        .min(limit)
}

/// An anchor is kept only when its weight reaches this floor.
pub const ANCHORS_MIN_WEIGHT: usize = 3;

/// Anchors shorter than this are noise (`/a`, `C:1`).
pub const ANCHORS_MIN_LEN: usize = 4;

/// Below this span size the appendix is skipped outright: on a tiny span the block costs
/// proportionally more than it buys, and the handoff asks for a refusal rather than a
/// silent oversized append.
pub const ANCHORS_MIN_SPAN_CHARS: usize = 500;

/// Absolute path prefixes that are real filesystem roots. A URL path also starts with
/// `/`, so shape alone cannot separate them: only a known root can.
const PATH_ROOTS: [&str; 12] = [
    "/home/", "/usr/", "/etc/", "/var/", "/tmp/", "/opt/", "/nix/", "/srv/", "/root/",
    "/mnt/", "/run/", "/data/",
];

/// Extensions that make a relative path a file rather than a URL fragment.
const PATH_EXTS: [&str; 19] = [
    ".rs", ".py", ".md", ".toml", ".json", ".jsonl", ".sh", ".ts", ".js", ".c", ".h",
    ".conf", ".yaml", ".yml", ".txt", ".log", ".sqlite3", ".gguf", ".safetensors",
];

/// The five anchor classes, in render order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnchorClass {
    Path,
    Refline,
    Version,
    Flag,
    Quantity,
}

impl AnchorClass {
    pub const ORDER: [Self; 5] = [
        Self::Path,
        Self::Refline,
        Self::Version,
        Self::Flag,
        Self::Quantity,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Path => "path",
            Self::Refline => "refline",
            Self::Version => "version",
            Self::Flag => "flag",
            Self::Quantity => "quantity",
        }
    }
}

// The handoff's regexes, verbatim. The flag pattern cannot use the spec's `(?<![\w-])`
// lookbehind because the `regex` crate has no lookaround, so it captures the same token
// behind `(?:^|[^\w-])` and keeps group 1.
static PATH_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?:~|\.{1,2})?/(?:[\w.@+-]+/)*[\w.@+-]+\.?[\w]*")
        .expect("path anchor regex")
});
static REFLINE_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"[\w./-]+\.(?:rs|py|md|toml|json|sh|ts|js|c|h):\d+")
        .expect("refline anchor regex")
});
static VERSION_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\bv\d+\.\d+(?:\.\d+)?(?:-[\w.]+)?\b").expect("version anchor regex")
});
static FLAG_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"(?:^|[^\w-])(--[a-z][a-z0-9-]{2,})").expect("flag anchor regex")
});
static QUANTITY_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b\d{2,6}\s?(?:ms|MB|GB|KiB|MiB|GiB|k|K)\b").expect("quantity anchor regex")
});

/// One extracted anchor with the evidence that weights it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExtractedAnchor {
    pub class: AnchorClass,
    pub text: String,
    /// Occurrences across the span.
    pub count: usize,
    /// Whether at least one occurrence sat in a user-role message.
    pub in_user: bool,
}

impl ExtractedAnchor {
    /// `1 + 2*in_user + min(count, 3)`. A user-stated anchor outranks an incidental one;
    /// an anchor said four times outranks one said once, but only up to 3.
    pub fn weight(&self) -> usize {
        1 + if self.in_user { 2 } else { 0 } + self.count.min(3)
    }
}

/// What [`attach_anchors`] did, for the caller to log.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AnchorStats {
    /// Anchors written into the block.
    pub kept: usize,
    /// Useful anchors left out (already in the summary, under weight, or over budget).
    pub dropped: usize,
    /// Characters the appended block occupied, separator included.
    pub chars: usize,
    /// Characters of the summary the block was measured against.
    pub base_chars: usize,
}

impl AnchorStats {
    /// Appended characters per summary character.
    pub fn ratio(&self) -> f64 {
        if self.base_chars == 0 {
            0.0
        } else {
            self.chars as f64 / self.base_chars as f64
        }
    }
}

/// Attach the anchor appendix to `summary_text`.
///
/// A previously attached block is stripped first, so calling this twice on its own output
/// is idempotent and a re-compaction never stacks a second block. `max_chars` bounds the
/// appended block, separator included.
pub fn attach_anchors(
    summary_text: &str,
    span: &[Message],
    max_chars: usize,
) -> (String, AnchorStats) {
    let base = strip_anchors(summary_text).trim_end().to_string();
    let mut stats = AnchorStats {
        base_chars: base.chars().count(),
        ..AnchorStats::default()
    };
    let Some(section) = build_anchor_section(&base, span, max_chars, &mut stats) else {
        return (base, stats);
    };
    let mut out = base;
    out.push_str(&section);
    (out, stats)
}

/// Build the appended block (starting with its leading `\n\n`), or `None` when nothing
/// qualifies or the span is too small to bother with.
pub fn build_anchor_section(
    base: &str,
    span: &[Message],
    max_chars: usize,
    stats: &mut AnchorStats,
) -> Option<String> {
    if span.is_empty() {
        return None;
    }
    let mut extracted: BTreeMap<(AnchorClass, String), ExtractedAnchor> = BTreeMap::new();
    let mut span_chars = 0usize;
    for message in span {
        let in_user = message.role == Role::User;
        for block in &message.content {
            if let Some(text) = block_text(block) {
                span_chars += text.chars().count();
                extract_from_text(&text, in_user, &mut extracted);
            }
        }
    }
    if span_chars < ANCHORS_MIN_SPAN_CHARS {
        return None;
    }

    // A useful anchor is long enough, shaped like a real token, and not already a literal
    // substring of the summary.
    let mut useful = 0usize;
    let mut candidates: Vec<&ExtractedAnchor> = Vec::new();
    for anchor in extracted.values() {
        if !is_useful_anchor(anchor.class, &anchor.text) {
            continue;
        }
        useful += 1;
        if anchor.weight() < ANCHORS_MIN_WEIGHT || base.contains(&anchor.text) {
            continue;
        }
        candidates.push(anchor);
    }

    // Spend the budget class by class, in render order: paths first, quantities last. Within
    // a class, heaviest first, ties by text so the output is deterministic. A candidate that
    // does not fit is skipped, not a stop signal, because a shorter later anchor may still
    // fit the remaining budget.
    let budget = anchor_budget(stats.base_chars, max_chars);
    let mut kept: BTreeMap<AnchorClass, Vec<&str>> = BTreeMap::new();
    for class in AnchorClass::ORDER {
        let mut in_class: Vec<&ExtractedAnchor> = candidates
            .iter()
            .copied()
            .filter(|anchor| anchor.class == class)
            .collect();
        in_class.sort_by(|left, right| {
            right
                .weight()
                .cmp(&left.weight())
                .then_with(|| left.text.cmp(&right.text))
        });
        for anchor in in_class {
            kept.entry(class).or_default().push(anchor.text.as_str());
            if render_section(&kept).chars().count() > budget {
                if let Some(values) = kept.get_mut(&class) {
                    values.pop();
                }
            }
        }
    }

    let kept_count: usize = kept.values().map(|values| values.len()).sum();
    stats.kept = kept_count;
    stats.dropped = useful.saturating_sub(kept_count);
    if kept_count == 0 {
        return None;
    }
    let section = render_section(&kept);
    stats.chars = section.chars().count();
    Some(section)
}

/// Render the block from per-class anchors, sorted within each class.
fn render_section(kept: &BTreeMap<AnchorClass, Vec<&str>>) -> String {
    let mut out = String::new();
    out.push_str("\n\n");
    out.push_str(ANCHORS_HEADER);
    out.push_str(ANCHORS_ORIGIN);
    out.push('\n');
    for class in AnchorClass::ORDER {
        let Some(values) = kept.get(&class) else {
            continue;
        };
        if values.is_empty() {
            continue;
        }
        let mut sorted = values.clone();
        sorted.sort_unstable();
        out.push_str("- ");
        out.push_str(class.label());
        out.push_str(": ");
        out.push_str(&sorted.join(", "));
        out.push('\n');
    }
    out
}

/// Extract every anchor class from one block of text, accumulating counts and roles.
fn extract_from_text(
    text: &str,
    in_user: bool,
    out: &mut BTreeMap<(AnchorClass, String), ExtractedAnchor>,
) {
    let mut record = |class: AnchorClass, matched: &str| {
        if matched.chars().count() < ANCHORS_MIN_LEN {
            return;
        }
        let slot = out
            .entry((class, matched.to_string()))
            .or_insert_with(|| ExtractedAnchor {
                class,
                text: matched.to_string(),
                count: 0,
                in_user: false,
            });
        slot.count += 1;
        if in_user {
            slot.in_user = true;
        }
    };

    for matched in PATH_RE.find_iter(text) {
        record(AnchorClass::Path, matched.as_str());
    }
    for matched in REFLINE_RE.find_iter(text) {
        record(AnchorClass::Refline, matched.as_str());
    }
    for matched in VERSION_RE.find_iter(text) {
        record(AnchorClass::Version, matched.as_str());
    }
    for captures in FLAG_RE.captures_iter(text) {
        if let Some(matched) = captures.get(1) {
            record(AnchorClass::Flag, matched.as_str());
        }
    }
    for matched in QUANTITY_RE.find_iter(text) {
        record(AnchorClass::Quantity, matched.as_str());
    }
}

/// The handoff's per-class filter: a URL is not a file, a single segment is not a file,
/// and a naive regex produces plenty of both.
pub fn is_useful_anchor(class: AnchorClass, anchor: &str) -> bool {
    if anchor.chars().count() < ANCHORS_MIN_LEN || anchor.contains("://") {
        return false;
    }
    if [".com", ".org", ".net", ".io/", ".ai/"]
        .iter()
        .any(|tld| anchor.contains(tld))
    {
        return false;
    }
    match class {
        AnchorClass::Path => {
            let segments: Vec<&str> = anchor.split('/').filter(|seg| !seg.is_empty()).collect();
            if anchor.starts_with('/') {
                PATH_ROOTS.iter().any(|root| anchor.starts_with(root)) && segments.len() >= 2
            } else {
                PATH_EXTS.iter().any(|ext| anchor.ends_with(ext))
                    && segments.len() >= 2
                    && !segments[0].contains('.')
            }
        }
        AnchorClass::Refline => {
            let base = anchor.rsplit_once(':').map_or(anchor, |(base, _)| base);
            PATH_EXTS.iter().any(|ext| base.ends_with(ext))
        }
        AnchorClass::Version | AnchorClass::Flag | AnchorClass::Quantity => true,
    }
}

/// Remove a previously attached anchor block, returning the text before it.
///
/// Only a header that starts its own line is removed: an inline mention of the heading
/// is not a section.
pub fn strip_anchors(text: &str) -> &str {
    for (index, _) in text.match_indices(ANCHORS_HEADER) {
        let line_start = text[..index].rfind('\n').map_or(0, |newline| newline + 1);
        if line_start == index {
            return text[..line_start].trim_end();
        }
    }
    text
}

/// Flatten one content block to the text anchors are extracted from.
///
/// Mirrors `bench/extract.py::text_of` in model-lab: message text, tool-result content and
/// reasoning text count; tool-call ARGUMENTS do not (the reference measurement never read
/// them, so including them here would make this module's recall incomparable to the
/// measured 6.5% -> 100%).
fn block_text(block: &ContentBlock) -> Option<String> {
    match block {
        ContentBlock::Text { text, .. }
        | ContentBlock::Reasoning { text }
        | ContentBlock::ReasoningTrace { text } => Some(text.clone()),
        ContentBlock::AnthropicThinking { thinking, .. } => Some(thinking.clone()),
        ContentBlock::OpenAIReasoning { summary, .. } => Some(summary.join("\n")),
        ContentBlock::ToolResult { content, .. } => Some(content.clone()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user_text(text: &str) -> Message {
        Message {
            role: Role::User,
            content: vec![ContentBlock::Text {
                text: text.to_string(),
                cache_control: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }
    }

    fn attach(span: &[Message], summary: &str) -> (String, AnchorStats) {
        attach_anchors(summary, span, ANCHORS_MAX_BUDGET_CHARS)
    }

    #[test]
    fn rejects_url_shaped_paths() {
        // Handoff §4.1 bad fixtures, verbatim.
        for bad in [
            "/index.js",
            "/assets/index-D2sFZQhj.js",
            "/developer.nrel.gov/api/x.json",
            "/pypi/crates",
        ] {
            assert!(
                !is_useful_anchor(AnchorClass::Path, bad),
                "{bad} must be rejected as a path anchor"
            );
        }
        // And end-to-end: a span carrying only those yields no block.
        let span = vec![user_text(&padded(
            "loaded /index.js, /assets/index-D2sFZQhj.js, /developer.nrel.gov/api/x.json and /pypi/crates",
        ))];
        let (text, stats) = attach(&span, "Nothing worth keeping here at all.");
        assert_eq!(stats.kept, 0, "text={text}");
        assert_eq!(text, "Nothing worth keeping here at all.");
    }

    /// Neutral text long enough to clear the tiny-span guard without adding anchors.
    const FILLER: &str =
        "the quick brown fox jumps over the lazy dog while nothing important happens at all ";

    fn padded(prefix: &str) -> String {
        format!("{prefix} {}", FILLER.repeat(6))
    }

    #[test]
    fn keeps_real_files_versions_and_flags() {
        // Handoff §4.1 good fixtures, verbatim, at the filter level.
        for good in ["/etc/default/limine", "crates/x/src/y.rs"] {
            assert!(
                is_useful_anchor(AnchorClass::Path, good),
                "{good} must be kept as a path anchor"
            );
        }
        assert!(is_useful_anchor(AnchorClass::Refline, "crash.rs:329"));
        assert!(is_useful_anchor(AnchorClass::Version, "v0.99.473-dev"));
        assert!(is_useful_anchor(AnchorClass::Flag, "--profile"));

        // End-to-end. NOTE: the handoff's path regex is verbatim, and for a RELATIVE
        // path it only surfaces the leading-slash fragment (`crates/x/src/y.rs` ->
        // `/x/src/y.rs`), which the filter correctly rejects as URL-shaped. The real
        // corpus confirms this: every extracted path anchor it produced is absolute
        // (`/home/...`). So the end-to-end span uses anchors the regex can carry.
        let span = vec![user_text(&padded(
            "edit /etc/default/limine and crash.rs:329 on v0.99.473-dev, build --profile selfdev, budget 500ms",
        ))];
        let (text, stats) = attach(&span, "Did the edits.");
        assert!(stats.kept >= 5, "stats={stats:?} text={text}");
        for anchor in [
            "/etc/default/limine",
            "crash.rs:329",
            "v0.99.473-dev",
            "--profile",
            "500ms",
        ] {
            assert!(text.contains(anchor), "{anchor} missing from {text}");
        }
        assert!(text.starts_with("Did the edits."));
        assert!(text.contains(ANCHORS_HEADER));
        // The block must say what it is: derived tokens, never a user instruction (§5b.2).
        assert!(
            text.contains(ANCHORS_ORIGIN),
            "origin label missing from {text}"
        );
        // Greedy trimming must not have dropped these five.
        assert_eq!(stats.dropped, 0, "no anchor should be trimmed: {stats:?}");
    }

    #[test]
    fn attaching_twice_is_idempotent() {
        let span = vec![user_text(&padded(
            "work in /home/sk/work/crates/x/src/y.rs on v0.99.473-dev",
        ))];
        let (once, _) = attach(&span, "Did work.");
        let (twice, _) = attach(&span, &once);
        assert_eq!(once, twice, "a second attach must not stack a second block");
        assert_eq!(twice.matches(ANCHORS_HEADER).count(), 1, "{twice}");
    }

    #[test]
    fn anchors_already_in_the_summary_are_not_repeated() {
        let span = vec![user_text(&padded(
            "work in /home/sk/work/crates/x/src/y.rs on v0.99.473-dev",
        ))];
        let summary = "Changed /home/sk/work/crates/x/src/y.rs for v0.99.473-dev.";
        let (text, stats) = attach(&span, summary);
        assert_eq!(stats.kept, 0, "text={text}");
        assert_eq!(text, summary);
        assert!(!text.contains(ANCHORS_HEADER));
        assert_eq!(text.matches("/home/sk/work/crates/x/src/y.rs").count(), 1);
    }

    #[test]
    fn budget_caps_a_span_with_two_hundred_anchors() {
        let mut body = String::new();
        for index in 0..200 {
            body.push_str(&format!("/home/sk/work/dir{index}/src/file{index}.rs\n"));
        }
        let span = vec![user_text(&body)];
        let (text, stats) = attach(&span, "Worked across many files.");
        assert!(stats.kept > 0, "stats={stats:?}");
        assert_eq!(stats.chars, text.chars().count() - stats.base_chars);
        // A short summary gets the floor, so the relative budget cannot starve the block.
        let budget = anchor_budget(stats.base_chars, ANCHORS_MAX_BUDGET_CHARS);
        assert_eq!(budget, ANCHORS_MIN_BUDGET_CHARS);
        assert!(
            stats.chars <= budget,
            "block was {} chars, budget {budget}",
            stats.chars
        );
        assert!(stats.dropped > 0, "200 anchors cannot all fit: {stats:?}");
        assert_eq!(stats.dropped, 200 - stats.kept);
    }

    #[test]
    fn budget_is_relative_to_the_summary_it_replaces() {
        // Model-lab ML-006: a fixed cap taxes the sessions that never overrun. A summary of
        // ~6,000 chars must be allowed a block of about that size, not 1,500 or 3,000.
        let summary = FILLER.repeat(75); // ~5,850 chars, no anchors in it
        assert!(summary.chars().count() > 5_000);
        let mut body = String::new();
        for index in 0..300 {
            body.push_str(&format!("/home/sk/work/long{index}/src/file{index}.rs\n"));
        }
        let span = vec![user_text(&body)];
        let (text, stats) = attach(&span, &summary);
        let budget = anchor_budget(stats.base_chars, ANCHORS_MAX_BUDGET_CHARS);
        assert_eq!(budget, stats.base_chars, "1.0x the summary is the budget");
        assert!(
            stats.chars > ANCHORS_MIN_BUDGET_CHARS,
            "relative budget must beat the old fixed floor: {stats:?}"
        );
        assert!(stats.chars <= budget, "{} > {budget}", stats.chars);
        assert!(text.contains(ANCHORS_HEADER));
        assert!(stats.dropped > 0, "300 paths still cannot all fit: {stats:?}");
    }

    #[test]
    fn budget_never_exceeds_the_absolute_ceiling() {
        let summary = FILLER.repeat(1_000); // ~78,000 chars, far above the ceiling
        let mut body = String::new();
        for index in 0..2_000 {
            body.push_str(&format!("/home/sk/work/huge{index}/src/file{index}.rs\n"));
        }
        let span = vec![user_text(&body)];
        let (text, stats) = attach(&span, &summary);
        assert_eq!(
            anchor_budget(stats.base_chars, ANCHORS_MAX_BUDGET_CHARS),
            ANCHORS_MAX_BUDGET_CHARS
        );
        assert!(
            stats.chars <= ANCHORS_MAX_BUDGET_CHARS,
            "block was {} chars, ceiling {ANCHORS_MAX_BUDGET_CHARS}",
            stats.chars
        );
        assert!(stats.chars > ANCHORS_MIN_BUDGET_CHARS, "{stats:?}");
        assert!(text.contains(ANCHORS_HEADER));
    }

    #[test]
    fn budget_is_spent_on_paths_before_quantities() {
        // Class priority: under a tight budget the paths survive and the quantities go,
        // even though a quantity can carry more weight (model-lab: +12 points at 3,000).
        let mut body = String::new();
        for index in 0..40 {
            body.push_str(&format!("/home/sk/work/prio{index}/src/file{index}.rs\n"));
        }
        for index in 0..40 {
            body.push_str(&format!("waited {index}00ms for the queue to drain\n"));
        }
        let span = vec![user_text(&format!("{}{}", body, FILLER.repeat(20)))];
        // 300 chars buys a few paths and, only after them, whatever still fits. The point is
        // the ORDER: paths are placed first, so they always outnumber quantities.
        let (text, stats) = attach_anchors("", &span, 300);
        assert!(stats.kept > 0, "text={text}");
        assert!(stats.chars <= 300, "{stats:?}");
        assert!(text.contains("/home/sk/work/prio0/src/file0.rs"), "{text}");
        let paths = text.matches("- path: ").count();
        let quantities = text.matches("- quantity: ").count();
        assert!(paths >= 1, "paths must win the budget: {text}");
        let kept_paths = text
            .lines()
            .filter(|line| line.starts_with("- path: "))
            .map(|line| line.matches("/src/file").count())
            .sum::<usize>();
        let kept_quantities = text
            .lines()
            .filter(|line| line.starts_with("- quantity: "))
            .map(|line| line.matches("ms").count())
            .sum::<usize>();
        assert_eq!(paths, if kept_paths == 0 { 0 } else { 1 }, "one path line");
        assert_eq!(
            quantities,
            if kept_quantities == 0 { 0 } else { 1 },
            "one quantity line"
        );
        assert!(
            kept_paths > kept_quantities,
            "paths are placed before quantities: paths={kept_paths} quantities={kept_quantities} in {text}"
        );
    }

    #[test]
    fn anchor_budget_clamps_and_respects_the_caller_limit() {
        assert_eq!(anchor_budget(0, 16_000), ANCHORS_MIN_BUDGET_CHARS);
        assert_eq!(anchor_budget(9_000, 16_000), 9_000);
        assert_eq!(anchor_budget(90_000, 16_000), ANCHORS_MAX_BUDGET_CHARS);
        assert_eq!(anchor_budget(9_000, 400), 400);
        assert_eq!(anchor_budget(9_000, 0), 0);
    }

    #[test]
    fn tiny_span_is_refused() {
        let span = vec![user_text("edit crates/x/src/y.rs")];
        let (text, stats) = attach(&span, "ok");
        assert_eq!(stats.kept, 0);
        assert_eq!(text, "ok");
        assert!(!text.contains(ANCHORS_HEADER));
    }

    #[test]
    fn assistant_only_anchor_is_below_weight_floor() {
        // weight = 1 + 0 + 1 = 2 < 3: an incidental mention is not a constraint.
        let span = vec![Message {
            role: Role::Assistant,
            content: vec![ContentBlock::Text {
                text: "crates/x/src/y.rs plus a lot of other words to pass the span floor "
                    .repeat(20),
                cache_control: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        }];
        let (text, stats) = attach(&span, "Summary.");
        assert_eq!(stats.kept, 0, "text={text}");
        assert!(!text.contains(ANCHORS_HEADER));
    }

    #[test]
    fn strip_removes_only_a_leading_line_header() {
        assert_eq!(strip_anchors("plain summary"), "plain summary");
        assert_eq!(
            strip_anchors(&format!("summary\n\n{ANCHORS_HEADER}\n- path: a.rs\n")),
            "summary"
        );
        let inline = format!("see {ANCHORS_HEADER} below");
        assert_eq!(strip_anchors(&inline), inline);
    }
}
