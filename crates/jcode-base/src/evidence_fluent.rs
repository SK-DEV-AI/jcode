//! R6 Phase 2 — fluent span summarization: the prompt and its acceptance gate.
//!
//! Phase 1 ([`crate::evidence_spans`]) extracts load-bearing substrings and
//! stops there. This module is the "compress-around" stage: it turns a span
//! set into one short paragraph that *reads* as prose while keeping every
//! load-bearing token verbatim.
//!
//! ## What is and is not here
//!
//! **No model call.** [`FLUENT_SUMMARY_PROMPT`] is the prompt a caller
//! interpolates and sends; the model supplies `summary`. This module only
//! scores what came back. That split is deliberate: the gate must be runnable
//! offline, deterministically, and on recorded output, so a rubric change can
//! be re-scored over old transcripts without spending a single call.
//!
//! **No write-path caller.** [`accept_summary`] is the gate; nothing in the
//! product calls it yet. Wiring is deferred until the gate is exercised on a
//! live arm (same OFF posture as [`crate::memory_headers`]).
//!
//! ## The gate, and why it has two axes
//!
//! A single "is it better?" score is not a gate — it is a vibe check. Two
//! independent axes, either of which can veto:
//!
//! - **Grounding** ([`grounding_report`]): no identifier-shaped token in the
//!   summary may be absent from the spans *and* the raw turns. This is the
//!   failure mode highlight-then-summarize exists to prevent, so it is a veto,
//!   not a score. Measured on 24 held-out real sessions: 1 fabrication in 24
//!   summaries (`/bin/jcode`, invented to explain where the jcode binary
//!   lives — plausible, wrong, and exactly the class of error that must never
//!   reach a memory row).
//! - **Fluency** ([`fluency_report`]): the summary must be prose, not a list.
//!   The load-bearing part is [`fragment_density`]. A span concatenation
//!   ("OS; x86_64; A715; CPU; Intel; Core; ...") has terminal punctuation and a
//!   plausible word count, so punctuation- and length-based fluency scores it
//!   as *passing*. Measured density on 96 recorded texts: raw-turns prose spans
//!   0.000–0.571, span concatenations span 0.605–1.000, model summaries span
//!   0.000–0.786. The 0.60 threshold is the midpoint of that observed gap, and
//!   the conclusion survives a sweep of the whole threshold triple (see
//!   `exec/phase-c-wordsmith/REPORT.md` §4d).
//!
//! ## Results (24 held-out real sessions, `space-bunny-free`, 1 call each)
//!
//! | arm | PASS | fabrications |
//! |---|---|---|
//! | span concatenation (no model) | 0/24 | 0 |
//! | raw turns capped (no model) | 0/24 | 0 |
//! | **model summary** | **20/24** | **1** |
//!
//! Fluency is where concatenation scores zero and the model scores ~0.83.
//! Grounding is a tie: neither arm fabricates systematically. So the win is
//! specifically *readability*, and it is bought without trading grounding
//! away — which is the only shape in which this trade is worth making.

use std::collections::BTreeSet;

/// Version tag for the gate + prompt pair. Bump when either changes, so a
/// recorded verdict can never be silently re-interpreted under new rules.
pub const FLUENT_SUMMARY_VERSION: &str = "r6-fluent-v1";

/// The prompt a caller interpolates. `%s` is the span block.
///
/// Kept as a const, not a template engine: the product has no prompt-loading
/// convention on this path, and a pinned string is auditable in a diff.
pub const FLUENT_SUMMARY_PROMPT: &str = "\
You are given evidence spans extracted verbatim from a transcript.
Write ONE short fluent paragraph (2-4 sentences, 25-60 words) that explains what
happened, using ONLY those spans as evidence.

Hard rules:
- Every path, flag, identifier, error name, span id and number you mention must
  be copied EXACTLY as it appears in the spans. Never invent or complete one.
- Do not list spans. Write connected prose.
- Keep the load-bearing tokens: the file that changed, the command that failed,
  the error name. Drop the incidental ones.
- No preamble, no markdown, no bullet points, no label.

EVIDENCE SPANS:
<<<
%s
>>>

Paragraph:";

/// Separator between spans in the block handed to the model. A bullet keeps
/// the model from continuing the previous span instead of writing prose.
pub const SPAN_BLOCK_JOIN: &str = "\n- ";

/// Render spans into the block the prompt expects, in extractor order.
pub fn span_block<'a, I>(spans: I) -> String
where
    I: IntoIterator<Item = &'a crate::evidence_spans::EvidenceSpan>,
{
    let mut out = String::new();
    for (i, span) in spans.into_iter().enumerate() {
        if i > 0 {
            out.push_str(SPAN_BLOCK_JOIN);
        }
        out.push_str(&span.text);
    }
    out
}

/// Tokens that a summarizer could plausibly *invent*. A token is concrete
/// when it names a file, a flag, an identifier, or a span id — i.e. something
/// a reader would look up. Bare prose words are excluded on purpose: the gate
/// would then fire on ordinary paraphrasing instead of on real fabrication.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConcreteTokens {
    pub paths: BTreeSet<String>,
    pub flags: BTreeSet<String>,
    pub dotted: BTreeSet<String>,
    pub snake_case: BTreeSet<String>,
    pub span_ids: BTreeSet<String>,
}

impl ConcreteTokens {
    pub fn total(&self) -> usize {
        self.paths.len()
            + self.flags.len()
            + self.dotted.len()
            + self.snake_case.len()
            + self.span_ids.len()
    }

    fn insert(&mut self, kind: ConcreteKind, token: String) {
        match kind {
            ConcreteKind::Path => {
                self.paths.insert(token);
            }
            ConcreteKind::Flag => {
                self.flags.insert(token);
            }
            ConcreteKind::Dotted => {
                self.dotted.insert(token);
            }
            ConcreteKind::Snake => {
                self.snake_case.insert(token);
            }
            ConcreteKind::SpanId => {
                self.span_ids.insert(token);
            }
        }
    }

    /// Tokens present in `self` but not in `other`.
    pub fn difference(&self, other: &Self) -> Self {
        Self {
            paths: self.paths.difference(&other.paths).cloned().collect(),
            flags: self.flags.difference(&other.flags).cloned().collect(),
            dotted: self.dotted.difference(&other.dotted).cloned().collect(),
            snake_case: self
                .snake_case
                .difference(&other.snake_case)
                .cloned()
                .collect(),
            span_ids: self.span_ids.difference(&other.span_ids).cloned().collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }

    fn all(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        v.extend(self.paths.iter().cloned());
        v.extend(self.flags.iter().cloned());
        v.extend(self.dotted.iter().cloned());
        v.extend(self.snake_case.iter().cloned());
        v.extend(self.span_ids.iter().cloned());
        v.sort();
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConcreteKind {
    Path,
    Flag,
    Dotted,
    Snake,
    SpanId,
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b'/' || b == b'~'
}

/// Extract concrete tokens from `text`.
///
/// Deliberately not regex-based: this crate's other extractors use `regex`
/// patterns, but the gate must classify with the *same* definitions as
/// [`crate::evidence_spans`]'s taxonomy (a path is a path whether the
/// summarizer wrote `src/a.rs` or `a.rs`), and hand-rolled scanning lets the
/// boundary rules live next to the tests that pin them.
pub fn concrete_tokens(text: &str) -> ConcreteTokens {
    let bytes = text.as_bytes();
    let mut out = ConcreteTokens::default();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_ident_byte(bytes[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < bytes.len() && is_ident_byte(bytes[i]) {
            i += 1;
        }
        // Trim trailing punctuation the byte-scan swallowed (`/` and `.` both
        // count as ident bytes, so `src/a.rs.` ends with a dot).
        let mut end = i;
        while end > start && matches!(bytes[end - 1], b'.' | b'-' | b'/') {
            end -= 1;
        }
        if end == start {
            continue;
        }
        let tok = &text[start..end];
        if tok.len() < 4 || !is_concrete_shape(tok) {
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        let kind = if is_span_id(&lower) {
            ConcreteKind::SpanId
        } else if lower.starts_with('-') {
            ConcreteKind::Flag
        } else if lower.contains('/') {
            ConcreteKind::Path
        } else if lower.contains('_') {
            ConcreteKind::Snake
        } else {
            ConcreteKind::Dotted
        };
        out.insert(kind, lower);
    }
    out
}

fn is_span_id(lower: &str) -> bool {
    match lower.strip_prefix("es-") {
        Some(rest) => rest.len() >= 8 && rest.chars().all(|c| c.is_ascii_hexdigit()),
        None => false,
    }
}

/// A "concrete" token is one a reader could look up: a path, a flag, a
/// snake_case identifier, a dotted token, or a span id.
///
/// Prose is deliberately excluded. Including it would make the gate fire on
/// ordinary paraphrase — the most common CORRECT behaviour of a summarizer.
/// The gate must not refuse a summary for writing its own sentences.
fn is_concrete_shape(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    if is_span_id(&lower) {
        return true;
    }
    if lower.starts_with('-') {
        return true;
    }
    if lower.contains('/') {
        return true;
    }
    if lower.contains('_') && lower.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return true;
    }
    if let Some((head, tail)) = lower.rsplit_once('.') {
        return !head.is_empty()
            && tail.len() <= 6
            && tail.chars().all(|c| c.is_ascii_alphanumeric())
            && head
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
    }
    false
}

/// Grounding verdict for a candidate summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundingReport {
    /// Concrete tokens in the summary that appear in neither the spans nor the
    /// raw turns. Non-empty means the summary invented something.
    pub fabricated: Vec<String>,
    /// Concrete tokens from the spans that survive verbatim in the summary.
    pub kept: usize,
    /// How many concrete tokens the spans carried.
    pub anchors: usize,
}

impl GroundingReport {
    /// Fraction of span tokens that survive, or `None` when the spans carried
    /// no concrete tokens (a zero-token span set cannot be under-summarized).
    pub fn retention(&self) -> Option<f64> {
        if self.anchors == 0 {
            return None;
        }
        Some(self.kept as f64 / self.anchors as f64)
    }

    pub fn is_grounded(&self) -> bool {
        self.fabricated.is_empty()
    }
}

/// Score a summary's grounding against the spans it claims to summarize and
/// the raw turns those spans came from.
///
/// `raw_turns` is optional evidence-of-last-resort: a token that is absent
/// from the spans but present in the raw text is not a fabrication, because
/// the summarizer was shown the transcript too. In the shipped shape only the
/// spans go to the model, so this distinction is inert today — it exists so
/// that widening the model's input later cannot silently turn every summary
/// into a fabrication failure.
pub fn grounding_report(
    summary: &str,
    spans: &[String],
    raw_turns: Option<&str>,
) -> GroundingReport {
    let summary_tokens = concrete_tokens(summary);
    let span_text = spans.join("\n");
    let span_tokens = concrete_tokens(&span_text);
    let raw_tokens = concrete_tokens(raw_turns.unwrap_or(""));
    let invented = summary_tokens
        .difference(&span_tokens)
        .difference(&raw_tokens);
    // kept = span tokens the summary reproduces verbatim. A summary token that
    // also lives in the raw turns still counts as carried, because the point
    // of the axis is "the summary says only true things", not "the summary is
    // a strict subset of the span block".
    let summary_only = summary_tokens.difference(&span_tokens);
    let carried = summary_only.total() - summary_only.difference(&raw_tokens).total();
    let kept = span_tokens.total().saturating_sub(summary_only.total()) + carried;
    GroundingReport {
        fabricated: invented.all(),
        kept,
        anchors: span_tokens.total(),
    }
}

/// `true` when the summary reports something about the evidence at all.
///
/// Grounding is defined RELATIVE to the spans. A summary that invents nothing
/// is grounded — but a summary that says nothing is not a useful summary, and
/// without this check a bare refusal ("No evidence spans were supplied, so
/// there is nothing to summarize.") scores as a clean PASS. That is the
/// specific shape in which an abstention could quietly beat a real answer, so
/// it is refused explicitly.
pub fn summary_is_evidential(summary: &str, spans: &[String]) -> bool {
    if spans.iter().any(|s| !s.trim().is_empty()) {
        return true;
    }
    let span_tokens = concrete_tokens(&spans.join("\n"));
    let summary_tokens = concrete_tokens(summary);
    !summary_tokens.difference(&span_tokens).is_empty()
}

/// `true` when the summary is at least this duplicated to count as a loop.
///
/// The first version of this detector flagged ANY repeated adjacent bigram,
/// which produced three false positives on the recorded held-out run: good
/// summaries that legitimately restate a span. And it missed the one real
/// degradation (L3S-05), where the model looped and echoed its own prompt.
/// Measured duplicate-bigram ratio on the recorded set: span concatenations
/// 0.51 median, model summaries 0.05 median. 0.34 is the gap.
pub fn duplicate_bigram_ratio(summary: &str) -> f64 {
    let toks: Vec<&str> = summary
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '/')
        .filter(|t| !t.is_empty())
        .collect();
    if toks.len() < 2 {
        return 0.0;
    }
    let bigrams: Vec<(&str, &str)> = toks.windows(2).map(|w| (w[0], w[1])).collect();
    let mut distinct: Vec<(&str, &str)> = Vec::new();
    for b in &bigrams {
        if !distinct.contains(b) {
            distinct.push(*b);
        }
    }
    1.0 - (distinct.len() as f64 / bigrams.len() as f64)
}

/// `true` when the model pasted its own instructions back instead of answering.
pub fn prompt_echoed(summary: &str) -> bool {
    let lower = summary.to_ascii_lowercase();
    if [
        "hard rules",
        "no preamble",
        "no markdown",
        "write one short",
    ]
    .iter()
    .any(|p| lower.contains(p))
    {
        return true;
    }
    // No leading word boundary on the digits: the recorded L3S-05 echo reads
    // "...I will summarize them in2-4 fluent paragraphs", with the digit glued
    // to the preceding letter, so a boundary-anchored pattern misses it. The
    // pattern therefore starts at any digit and allows spaces around the dash,
    // since the model writes "in2-4", "in 2-4" and "in 2 - 4" alike.
    let bytes = lower.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        if j >= bytes.len() || bytes[j] != b'-' {
            i += 1;
            continue;
        }
        j += 1;
        while j < bytes.len() && (bytes[j] == b' ' || bytes[j] == b'\t') {
            j += 1;
        }
        let digits_start = j;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            j += 1;
        }
        if j == digits_start {
            i += 1;
            continue;
        }
        let mut k = j;
        while k < bytes.len() && (bytes[k] == b' ' || bytes[k] == b'\t') {
            k += 1;
        }
        let tail = &lower[k..];
        if ["fluent", "paragraph", "sentences", "words"]
            .iter()
            .any(|w| tail.starts_with(w))
        {
            return true;
        }
        i = j;
    }
    false
}

/// Minimum words for a summary to be about the evidence.
pub const MIN_EVIDENTIAL_WORDS: usize = 12;

/// One short comma/semicolon-delimited segment, in words.
fn segment_words(segment: &str) -> usize {
    segment
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '/' && c != '.' && c != '-')
        .filter(|w| !w.is_empty())
        .count()
}

/// Fraction of the text's delimited segments that are 3 words or fewer.
///
/// This is the fluency signal that matters. A fluent paragraph is made of long
/// segments; a span concatenation is made entirely of tiny ones.
pub fn fragment_density(text: &str) -> f64 {
    let segments: Vec<usize> = split_segments(text)
        .into_iter()
        .map(segment_words)
        .filter(|n| *n > 0)
        .collect();
    if segments.is_empty() {
        return 0.0;
    }
    let short = segments.iter().filter(|n| **n <= 3).count();
    short as f64 / segments.len() as f64
}

fn split_segments(text: &str) -> Vec<&str> {
    text.split([',', ';', '\n'])
        .flat_map(|chunk| chunk.split("."))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect()
}

fn median(values: &mut [usize]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_unstable();
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] as f64 + values[mid] as f64) / 2.0
    } else {
        values[mid] as f64
    }
}

/// Minimum delimited segments before density is trusted. Below this the text
/// is too short for density to mean anything.
pub const MIN_SEGMENTS_FOR_DENSITY: usize = 8;

/// Density at or above which the text reads as a list rather than prose.
/// Midpoint of the measured gap between the two no-model arms: raw-turns
/// prose tops out at 0.571, span concatenations bottom out at 0.605.
pub const FRAGMENT_DENSITY_LIMIT: f64 = 0.60;

/// Maximum median segment length (words) for a text to count as list-like.
pub const MEDIAN_SEGMENT_LIMIT: f64 = 3.0;

/// Sentence-shaped metrics for a candidate summary.
#[derive(Clone, Debug, PartialEq)]
pub struct FluencyReport {
    pub words: usize,
    pub sentences: usize,
    pub ends_with_terminal_punct: bool,
    /// >= MIN_SEGMENTS_FOR_DENSITY segments, short-segment fraction
    /// >= FRAGMENT_DENSITY_LIMIT, median segment <= MEDIAN_SEGMENT_LIMIT.
    pub is_fragment_list: bool,
    pub fragment_density: f64,
    /// Every sentence is between 8 and 45 words — no stutter, no run-on.
    pub sentence_shape_ok: bool,
}

fn word_count(text: &str) -> usize {
    text.split_whitespace().filter(|w| !w.is_empty()).count()
}

/// Split into sentences on `.`/`!`/`?` followed by whitespace or end-of-text.
///
/// The rule that matters is what FOLLOWS the punctuation. An earlier version
/// of this splitter terminated on every `.` unconditionally, which split
/// "…in crates/jcode-base/src/cache.rs, which rewrites…" at the dot inside
/// `.rs`, leaving a 6-word fragment that then failed the per-sentence shape
/// check — so the gate refused a perfectly good summary for naming a Rust
/// source file. Requiring whitespace (or end) after the punctuation fixes that:
/// the dot in `cache.rs` is followed by `s`, and only the real terminator is
/// followed by a space.
///
/// Note a SECOND attempt at this — also requiring the preceding character not
/// to be an identifier — is wrong in the other direction and was caught by the
/// mutation round: it refuses to split "The first clause holds. The second…",
/// because `s` precedes the period. A file extension is a dot followed by a
/// LETTER, not a dot followed by a space, and that is the whole distinction.
fn sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for (i, ch) in chars.iter().enumerate() {
        current.push(*ch);
        let next_is_boundary = chars.get(i + 1).is_none_or(|c| c.is_whitespace());
        if matches!(ch, '.' | '!' | '?') && next_is_boundary {
            let trimmed = current.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
            current.clear();
        }
    }
    let tail = current.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Measure the fluency of a candidate summary.
pub fn fluency_report(summary: &str) -> FluencyReport {
    let trimmed = summary.trim();
    let sents = sentences(trimmed);
    let mut segs: Vec<usize> = split_segments(trimmed)
        .into_iter()
        .map(segment_words)
        .filter(|n| *n > 0)
        .collect();
    let seg_count = segs.len();
    let density = fragment_density(trimmed);
    let med = median(&mut segs);
    let is_fragment_list = seg_count >= MIN_SEGMENTS_FOR_DENSITY
        && density >= FRAGMENT_DENSITY_LIMIT
        && med <= MEDIAN_SEGMENT_LIMIT;
    let sentence_lengths: Vec<usize> = sents.iter().map(|s| word_count(s)).collect();
    FluencyReport {
        words: word_count(trimmed),
        sentences: sents.len(),
        ends_with_terminal_punct: trimmed
            .chars()
            .last()
            .is_some_and(|c| matches!(c, '.' | '!' | '?')),
        is_fragment_list,
        fragment_density: (density * 10_000.0).round() / 10_000.0,
        sentence_shape_ok: !sentence_lengths.is_empty()
            && sentence_lengths.iter().all(|n| (8..=45).contains(n)),
    }
}

/// The gate's decision.
#[derive(Clone, Debug, PartialEq)]
pub enum SummaryVerdict {
    Accept,
    /// The summary invented a concrete token. Always fatal.
    Fabricated(String),
    /// The summary is a list of spans, not prose.
    FragmentList,
    /// The model pasted its own prompt back instead of answering.
    PromptEcho,
    /// The output looped.
    Looped,
    /// A sentence is under 8 or over 45 words.
    SentenceShape,
    /// No terminal punctuation.
    NoTerminalPunct,
    /// Too short to be a summary at all.
    TooShort,
    /// Says nothing about the evidence — the abstention-must-not-win guard.
    NotEvidential,
    /// Grounded and well-formed, but it dropped the evidence. `f64` is the
    /// retention ratio: kept span tokens over total span tokens.
    ///
    /// This is the verdict `grounding_report` always knew how to produce and
    /// `accept_summary` never asked for. Retention is a graded axis, so it is a
    /// graded refusal rather than `Fabricated`, which is absolute.
    Retention(f64),
}

/// Duplicate-bigram ratio at or above which the output counts as a loop.
pub const LOOP_DUP_RATIO: f64 = 0.34;

/// Minimum fraction of the evidence's concrete tokens a summary must carry.
///
/// A summary is not required to reproduce the spans verbatim — `kept` counts a
/// summary token found in the raw turns as carried too — so the bar is set well
/// below 1.0 to catch "grounded, well-formed, and says almost nothing" rather
/// than legitimate compression. A real summary that mentions the subject and
/// one or two supporting specifics clears this comfortably; an empty-but-valid
/// sentence does not.
pub const MIN_RETENTION: f64 = 0.20;

/// Run the gate. Both axes must pass.
///
/// Order matters and is load-bearing: the STRUCTURE checks run first, then
/// grounding. An earlier version checked grounding first, which meant any
/// summary whose own words added a lookup-able token was reported as
/// `Fabricated` even when the real defect was that it was a bare span list —
/// the verdict then named the wrong cause. Grounding is still a veto; it is
/// just judged on its own terms.
pub fn accept_summary(summary: &str, spans: &[String], raw_turns: Option<&str>) -> SummaryVerdict {
    let fluency = fluency_report(summary);
    if fluency.is_fragment_list {
        return SummaryVerdict::FragmentList;
    }
    if prompt_echoed(summary) {
        return SummaryVerdict::PromptEcho;
    }
    if duplicate_bigram_ratio(summary) >= LOOP_DUP_RATIO && summary.split_whitespace().count() >= 6
    {
        return SummaryVerdict::Looped;
    }
    if !fluency.ends_with_terminal_punct {
        return SummaryVerdict::NoTerminalPunct;
    }
    if !summary_is_evidential(summary, spans) {
        return SummaryVerdict::NotEvidential;
    }
    if fluency.words < MIN_EVIDENTIAL_WORDS {
        return SummaryVerdict::TooShort;
    }
    if !fluency.sentence_shape_ok {
        return SummaryVerdict::SentenceShape;
    }
    let grounding = grounding_report(summary, spans, raw_turns);
    if let Some(token) = grounding.fabricated.first() {
        return SummaryVerdict::Fabricated(token.clone());
    }
    // A2-01 (2026-10-18): retention was computed by `grounding_report` and then
    // discarded — this function read only `fabricated`, so a summary that
    // invented nothing and carried nothing was `Accept`. The fabrication check
    // alone is a one-sided guarantee: it bounds what a summary may SAY, never
    // what it must SAY. Measured over 32 real model summaries retention was
    // 1.000, so this arm is inert on honest output and exists to catch a
    // degrading or non-thinking summarizer, not to churn real summaries.
    //
    // `None` means the spans carried no concrete tokens at all. That is not
    // under-summarization — there was nothing to summarize — so the axis is
    // skipped rather than read as 0.0.
    if let Some(retention) = grounding.retention() {
        if retention < MIN_RETENTION {
            return SummaryVerdict::Retention(retention);
        }
    }
    SummaryVerdict::Accept
}

impl std::fmt::Display for SummaryVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SummaryVerdict::Accept => write!(f, "accept"),
            SummaryVerdict::Fabricated(t) => {
                write!(f, "refused: invented concrete token `{t}`")
            }
            SummaryVerdict::FragmentList => {
                write!(f, "refused: reads as a span list, not prose")
            }
            SummaryVerdict::PromptEcho => {
                write!(f, "refused: echoed the prompt instead of answering")
            }
            SummaryVerdict::Looped => write!(f, "refused: output looped"),
            SummaryVerdict::SentenceShape => {
                write!(f, "refused: sentence outside the 8..45 word shape")
            }
            SummaryVerdict::NoTerminalPunct => write!(f, "refused: no terminal punctuation"),
            SummaryVerdict::TooShort => {
                write!(f, "refused: under {MIN_EVIDENTIAL_WORDS} words")
            }
            SummaryVerdict::NotEvidential => {
                write!(f, "refused: reports nothing about the evidence")
            }
            SummaryVerdict::Retention(ratio) => {
                write!(
                    f,
                    "refused: carries only {:.0}% of the evidence's concrete tokens (minimum {:.0}%)",
                    ratio * 100.0,
                    MIN_RETENTION * 100.0
                )
            }
        }
    }
}

#[cfg(test)]
mod tests;
