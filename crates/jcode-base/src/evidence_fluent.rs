//! The compaction-summary gate: the check that stands between the
//! summarizer's output and the session's memory.
//!
//! ## Why this module exists
//!
//! A compaction summary is the resuming model's ONLY record of the compacted
//! span. `crates/jcode-base/src/compaction.rs` used to store the summarizer's
//! output verbatim — no length check, no echo check, no loop check — so a
//! truncated, empty, or degenerate summary silently became the entire memory
//! of the session and nothing anywhere said so.
//!
//! This module used to be a *fluent prose* gate (`accept_summary`) with zero
//! production callers. It is now the gate the compaction path actually calls.
//!
//! ## The surface, and why the shape rules are NOT here
//!
//! This gate is deliberately **not** a prose gate. The old predicate required
//! the summary to be prose — 8..45 words per sentence, terminal punctuation,
//! not a list of short fragments. That predicate was measured against the
//! eight real bulleted compaction summaries stored in `~/.jcode/sessions` and
//! it **rejected every one of them**:
//!
//! | verdict | real summaries refused |
//! |---|---|
//! | `FragmentList` | 3 / 8 |
//! | `NoTerminalPunct` | 2 / 8 |
//! | `SentenceShape` | 3 / 8 |
//! | `Accept` | **0 / 8** |
//!
//! That is not a tuning problem, it is an inverted axis: `SUMMARY_PROMPT`
//! asks for *"Terse bullets, not prose"*, so a compaction summary is a
//! bulleted, short-segment document **by specification**. A gate that demands
//! prose rejects the specified output shape by construction. The shape axes
//! are therefore gone rather than wired, and nothing else references them.
//!
//! What survives is the set of failures that are real on this surface:
//!
//! - **Too short** — a summary that is shorter than the span it claims to
//!   summarize. This is the near-empty/truncated case, and it is the one that
//!   silently destroys a session's context.
//! - **Prompt echo** — the model pasted the compaction prompt back instead of
//!   answering it.
//! - **Loop** — degenerate repeated output.
//! - **Not evidential** — the summary carries none of the evidence's anchors,
//!   which is the shape an abstention takes ("there is nothing to
//!   summarize") and the shape a pure invention takes.
//!
//! ## Grounding is a METRIC here, not a verdict
//!
//! [`grounding_report`] still detects invented concrete tokens, and the
//! compaction path still computes it and logs it. It is deliberately **not** a
//! veto, and the measurement says why: over the same eight real summaries,
//! 129 concrete tokens were flagged as absent from the span. Of those, 45 were
//! substrings of a token that IS present, 27 were path *suffixes* of a
//! present token (the summarizer legitimately abbreviates
//! `a/b/c/d.md` to `c/d.md`), and the rest were spans that the summarizer
//! never saw in full because the prompt truncates tool results to 500 chars.
//! A veto on that number would refuse real summaries for the wrong reason —
//! so it is logged, and a human decides.
//!
//! ## The refusal is never a data loss
//!
//! A refusal at the apply site means: the summary is NOT stored, and
//! `compacted_count` is NOT advanced, so the messages it would have covered
//! stay visible to the model. The context does not shrink, but nothing is
//! lost — and the emergency path (which already exists and is already loud)
//! still handles a genuine overflow.
//!
//! ## What the evidence is
//!
//! The gate is handed [`EvidenceAnchors`] rather than the span's raw text,
//! because the span can be megabytes and the anchors are all the gate needs.
//! The anchors are the *concrete* tokens of the span the summarizer was
//! shown: paths, flags, identifiers and span ids. Prose is deliberately not
//! an anchor — including it would make the gate fire on ordinary paraphrase,
//! which is the most common CORRECT behaviour of a summarizer.

use std::collections::BTreeSet;

/// Version tag for the gate. Bump when the rules change, so a recorded
/// verdict can never be silently re-interpreted under new rules.
///
/// v4 (2026-12-01): empty/whitespace output and provider refusals are now
/// verdicts of their own (`Empty`, `Refused`) rather than passing other axes
/// by accident (upstream #2089, ported). A refusal that cleared the length
/// floor on a short, anchor-free span used to be ACCEPTED — the summarizer
/// said "I can't help with that" and that sentence became the session's
/// memory.
///
/// v3 (2026-11-08): the ceiling became a CONFIGURED flat number that is a
/// TARGET, not a cliff. It is `compaction.summary_max_chars` (default 24,000)
/// instead of v2's span-relative `max(9,000, 30% of span)`, and a summary that
/// is still over it after the one corrective retry is STORED with an
/// `over_by` warn line rather than refused. Rationale, all measured on this
/// machine (`~/.jcode/logs/jcode-*.log`, `summary_chars=`): 206 real summaries,
/// p25 36,174, median 45,230, max 68,080 chars — so v2's span-relative ceiling
/// ratified 45-62k-char summaries (~12-15k tokens re-sent on every turn after a
/// compaction), and a flat 9,000 wall (v1, and this gate's first v3 draft) is
/// not a number real summaries ever come near: v1 refused them until four live
/// compactions in one session fell onto `critical_rescue` and a raw message
/// DROP (`jcode-2026-11-06.log`). A ceiling that cannot be met either refuses
/// real summaries or silently does nothing; 24,000 halves the per-turn tax
/// while staying inside the range a real summary actually needs.
pub const COMPACTION_SUMMARY_GATE_VERSION: &str = "compaction-summary-gate-v4";

/// Minimum characters a summary must carry, whatever the span size.
///
/// Small on purpose: it exists to catch the degenerate cases (a bare `""`, a
/// stray `"ok"`, a truncated fragment), not to police a real summary. The
/// span-relative floor in [`COMPACTION_SUMMARY_SPAN_DIVISOR`] does the real
/// work.
pub const MIN_COMPACTION_SUMMARY_CHARS: usize = 12;
/// Default ceiling for a model-written compaction summary (characters).
///
/// The size contract the prompt names and the gate measures. NOT span-relative:
/// a state document's size is governed by how much state there is, not by how
/// much input there was, and v2's `max(9,000, 30% of span)` grew the summary
/// with the span until 45-62k chars (~12-15k tokens) were re-sent on every turn
/// after a compaction.
///
/// It is a TARGET, not a cliff. A draft over the ceiling gets one corrective
/// retry in `compaction.rs`; if the retry is still over, the summary is STORED
/// with an `over_by` warn line and counted in `summary_over_ceiling`, because
/// refusing ends in the v1 failure: compaction never lands, the context keeps
/// growing, and the critical threshold hard-compacts and drops messages.
/// Configurable at `compaction.summary_max_chars` so a genuinely huge session
/// can raise it without a rebuild.
pub const MAX_COMPACTION_SUMMARY_CHARS: usize = 24_000;

/// The default length ceiling for a summary (24,000 characters).
///
/// Callers that can read config should prefer
/// [`compaction_summary_ceiling_with`] with
/// `config.compaction.summary_max_chars`, which is what the engine does.
pub fn compaction_summary_ceiling() -> usize {
    MAX_COMPACTION_SUMMARY_CHARS
}

/// The length ceiling for a summary with an explicit configured maximum.
///
/// `0` means "unset, use the default", so a config file that omits the key (or
/// a caller that passes 0) can never produce a zero ceiling that refuses every
/// summary.
pub fn compaction_summary_ceiling_with(max_chars: usize) -> usize {
    if max_chars == 0 {
        MAX_COMPACTION_SUMMARY_CHARS
    } else {
        max_chars
    }
}

/// Character ceiling for the WHOLE stored payload: the model-written summary plus
/// the harness-appended sections (constraints, verbatim excerpts, re-entry index,
/// handoff).
///
/// `compaction_summary_ceiling_with` governs model text only; the append budget is
/// spent on top of it. Comparing a payload against the model ceiling therefore
/// flags a healthy summary as over the line (the 2026-11-29 log shows
/// `payload_chars=26422, ceiling=24000` for summaries whose model text was 16.7k
/// and 21.1k, both inside the model gate). This is the ceiling the stored-payload
/// telemetry must use.
pub fn stored_payload_ceiling_with(max_chars: usize) -> usize {
    compaction_summary_ceiling_with(max_chars)
        + jcode_compaction_core::APPENDED_SECTIONS_BUDGET_CHARS
}

/// The span must be at least this many times larger than the summary floor.
///
/// Calibrated against the eight real summaries in `~/.jcode/sessions`: against
/// the span each one actually summarized they ran **1.74% .. 18.26%** of the
/// span's character count. A floor at 1/500 = 0.20% therefore sits ~8.7x below
/// the worst observed real summary, while still refusing a 12-character
/// summary of a 100k-character span.
pub const COMPACTION_SUMMARY_SPAN_DIVISOR: usize = 500;

/// Duplicate-bigram ratio at or above which the output counts as a loop.
///
/// Measured on the eight real summaries: 0.060 .. 0.122. The threshold sits
/// ~2.8x above the worst of them. The FIRST version of this detector flagged
/// ANY repeated adjacent bigram, which produced three false positives on the
/// recorded held-out run: good summaries that legitimately restate a span.
pub const LOOP_DUP_RATIO: f64 = 0.34;

/// The concrete tokens of an evidence span.
///
/// "Concrete" means a token a reader could look up: a path, a flag, a
/// snake_case identifier, a dotted token, or a span id. Bare prose words are
/// excluded on purpose.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvidenceAnchors {
    pub paths: BTreeSet<String>,
    pub flags: BTreeSet<String>,
    pub dotted: BTreeSet<String>,
    pub snake_case: BTreeSet<String>,
    pub span_ids: BTreeSet<String>,
}

impl EvidenceAnchors {
    /// Extract the concrete tokens of `text`.
    pub fn from_text(text: &str) -> Self {
        let mut out = Self::default();
        for (kind, token) in scan_concrete_tokens(text) {
            out.insert(kind, token);
        }
        out
    }

    /// How many concrete tokens this set carries.
    pub fn total(&self) -> usize {
        self.paths.len()
            + self.flags.len()
            + self.dotted.len()
            + self.snake_case.len()
            + self.span_ids.len()
    }

    /// `true` when the span carried no concrete token at all.
    ///
    /// That is NOT under-summarization — there was nothing lookup-able to
    /// summarize — so the evidential axis is skipped rather than read as a
    /// failure.
    pub fn is_empty(&self) -> bool {
        self.total() == 0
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

    /// Every token, flattened.
    pub fn all(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        v.extend(self.paths.iter().cloned());
        v.extend(self.flags.iter().cloned());
        v.extend(self.dotted.iter().cloned());
        v.extend(self.snake_case.iter().cloned());
        v.extend(self.span_ids.iter().cloned());
        v.sort();
        v
    }

    /// `true` when `token` is present in this set, allowing for the
    /// summarizer's legitimate path abbreviation.
    ///
    /// The summarizer sees `crates/jcode-base/src/compaction.rs` and writes
    /// `compaction.rs`; or sees `a/b/c/d.md` and writes `c/d.md`. Treating
    /// that as a fabrication — which the first version of this module did —
    /// is a false positive on the single most common correct behaviour.
    ///
    /// So the match is substring-tolerant in BOTH directions: a token is
    /// present when either it contains one of this set's tokens, or one of
    /// this set's tokens contains it.
    pub fn contains_lenient(&self, token: &str) -> bool {
        self.paths
            .iter()
            .chain(self.flags.iter())
            .chain(self.dotted.iter())
            .chain(self.snake_case.iter())
            .chain(self.span_ids.iter())
            .any(|candidate| candidate.contains(token) || token.contains(candidate.as_str()))
    }

    /// `true` when this set and `other` share at least one anchor.
    pub fn shares_anchor_with(&self, other: &Self) -> bool {
        self.all()
            .iter()
            .any(|token| other.contains_lenient(token))
    }
}

/// Grounding report for a candidate summary.
///
/// This is a REPORT, not a verdict: the compaction path logs it and a human
/// decides. See the module docs for the measurement that made it a metric
/// rather than a veto.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundingReport {
    /// Concrete tokens in the summary that appear nowhere in the evidence.
    pub fabricated: Vec<String>,
    /// How many of the summary's concrete tokens the evidence carries.
    pub carried: usize,
    /// How many concrete tokens the evidence carried.
    pub anchors: usize,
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

/// Scan `text` for concrete tokens, in order.
fn scan_concrete_tokens(text: &str) -> Vec<(ConcreteKind, String)> {
    let bytes = text.as_bytes();
    let mut out: Vec<(ConcreteKind, String)> = Vec::new();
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
        out.push((kind, lower));
    }
    out
}

/// Extract the concrete tokens of `text`.
pub fn concrete_tokens(text: &str) -> EvidenceAnchors {
    EvidenceAnchors::from_text(text)
}

/// Score a summary's grounding against the evidence it claims to summarize.
///
/// `evidence` is the concrete-token set of the span the summarizer was shown.
/// A token absent from it is one the summarizer introduced — but see the
/// module docs: the summarizer is also shown a prompt that truncates tool
/// results, so a token can be legitimately absent from the evidence and
/// still be real. Hence: reported, not refused.
pub fn grounding_report(summary: &str, evidence: &EvidenceAnchors) -> GroundingReport {
    let summary_tokens = EvidenceAnchors::from_text(summary);
    let all = summary_tokens.all();
    let fabricated: Vec<String> = all
        .iter()
        .filter(|token| !evidence.contains_lenient(token))
        .cloned()
        .collect();
    let carried = all.len().saturating_sub(fabricated.len());
    GroundingReport {
        fabricated,
        carried,
        anchors: evidence.total(),
    }
}

/// Minimum number of anchors the evidence must carry for the anchor axis to
/// apply at all.
///
/// With one or two anchors in the whole span, a summary that omits them is
/// normal summarization, not a defect — so the axis is skipped. With a
/// span-ful of concrete content and a summary that carries NONE of it, the
/// summary dropped every specific, and that IS the defect.
pub const MIN_EVIDENCE_ANCHORS_FOR_EVIDENTIAL: usize = 5;

/// `true` when the summary reports something about the evidence at all.
///
/// Grounding is defined RELATIVE to the evidence. A summary that invents
/// nothing is grounded — but a summary that says nothing is not a useful
/// summary, and without this check a bare refusal ("No evidence was
/// supplied, so there is nothing to summarize.") scores as a clean PASS. That
/// is the specific shape in which an abstention could quietly beat a real
/// answer, so it is refused explicitly.
///
/// The test is: the summary must carry at least one of the evidence's
/// anchors. Measured over the eight real bulleted summaries, the worst
/// carried 66.4% of its concrete tokens, so the bar is ~66x below the worst
/// observed real summary.
pub fn summary_is_evidential(summary: &str, evidence: &EvidenceAnchors) -> bool {
    if evidence.total() < MIN_EVIDENCE_ANCHORS_FOR_EVIDENTIAL {
        // The span carried too little lookup-able content for the omission to
        // mean anything. There is no anchor to carry, so there is no anchor
        // to miss. The length floor still guards the degenerate cases.
        return true;
    }
    let summary_tokens = EvidenceAnchors::from_text(summary);
    if summary_tokens.is_empty() {
        // The summary names nothing concrete while the span carried plenty.
        // Either it abstained, or it described the work in pure prose and
        // dropped every specific — both are the defect this axis exists for.
        return false;
    }
    summary_tokens.shares_anchor_with(evidence)
}

/// `true` when the summary is at least this duplicated to count as a loop.
///
/// The token stream drops FILLER RUNS — a token of three or more identical
/// characters (`yyy`, `====`). Without that filter, a transcript that
/// legitimately contains such runs (a build log, a padded test fixture, a
/// stack of repeated separators) produces a summary that quotes them, and
/// the quoted run makes almost every adjacent bigram identical — so the
/// summary looks like a loop when the SUMMARIZER never looped at all.
///
/// That is not a hypothetical: this detector's own threshold sits 2.8x above
/// the worst of the eight real summaries (0.060..0.122), but a summary of a
/// transcript padded with 1000 identical characters per message measured
/// 0.33 — right at the threshold — and would have been refused, blocking
/// compaction of a perfectly ordinary transcript.
///
/// A repeated PHRASE is still a loop; a repeated CHARACTER RUN is not.
pub fn duplicate_bigram_ratio(summary: &str) -> f64 {
    let toks: Vec<&str> = summary
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '/')
        .filter(|t| !t.is_empty())
        .filter(|t| !is_filler_run(t))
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

/// `true` when the token is a run of three or more identical characters.
fn is_filler_run(token: &str) -> bool {
    if token.len() < 3 {
        return false;
    }
    let mut chars = token.chars();
    let first = chars.next().expect("token is non-empty");
    chars.all(|c| c == first)
}

/// Phrases by which a summarizer declines to summarize.
///
/// Measured over the eight real bulleted summaries in `~/.jcode/sessions`:
/// **0 of 8** contain any of these. They are specific enough that they
/// cannot fire on a real summary — "nothing" alone would, because a real
/// summary says "nothing material" and "there is nothing wrong".
const ABSTENTION_MARKERS: &[&str] = &[
    "nothing to summarize",
    "nothing worth carrying forward",
    "not enough context",
    "cannot summarize",
    "unable to summarize",
    "no evidence was supplied",
    "no evidence spans were supplied",
    "no spans were supplied",
];

/// `true` when the summary declines to summarize.
pub fn is_abstention(summary: &str) -> bool {
    let lower = summary.to_ascii_lowercase();
    ABSTENTION_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Phrases by which a model declines the REQUEST outright — a provider
/// refusal, not a summary that happens to be short (upstream #2089).
///
/// These are assistant-voice refusals. They are deliberately distinct from
/// [`ABSTENTION_MARKERS`], which describe a summarizer declining to summarize
/// its input: both poison the session's memory, but they read differently in
/// the logs and a refusal is the shape a guardrail produces.
const REFUSAL_MARKERS: &[&str] = &[
    "i'm sorry, but i can",
    "i am sorry, but i can",
    "i'm sorry, i can",
    "i am sorry, i can",
    "sorry, but i can't",
    "sorry, i can't",
    "i cannot assist with",
    "i can't assist with",
    "i cannot help with",
    "i can't help with",
    "i cannot provide",
    "i can't provide",
    "i'm unable to help",
    "i am unable to help",
    "i'm not able to help",
    "i am not able to help",
    "i must decline",
];

/// `true` when the output reads like a model refusal rather than a summary.
///
/// Only the OPENING of a long output is inspected, so a real summary that
/// quotes an earlier refusal later on is still accepted; a SHORT reply is a
/// refusal if it carries a pattern anywhere, because a refusal is often one
/// sentence.
pub fn looks_like_refusal(summary: &str) -> bool {
    let text = summary.trim();
    let lower = text.to_lowercase().replace('\u{2019}', "'");
    let head: String = lower.chars().take(160).collect();
    if lower.chars().count() < 300 {
        REFUSAL_MARKERS.iter().any(|pattern| head.contains(pattern))
    } else {
        REFUSAL_MARKERS
            .iter()
            .any(|pattern| head.trim_start().starts_with(pattern))
    }
}

/// Instructions that appear in the COMPACTION prompt (`SUMMARY_PROMPT`) and
/// never in the content of a summary.
///
/// The schema headers (`**Task:**`, `**Current state:**`, …) are deliberately
/// NOT here: a real summary is SUPPOSED to carry them, so they cannot
/// distinguish an echo from a good answer. These are the prompt's own
/// instructions, which no summary should ever repeat.
const COMPACTION_PROMPT_ECHO_MARKERS: &[&str] = &[
    "summarize our conversation so you can continue this work later",
    "terse bullets, not prose",
    "keep every section below",
    "err on the side of including anything that",
    "write state (what is true now)",
    "if exact error messages or code snippets are needed later",
    "fluent paragraphs",
];

/// `true` when the model pasted the compaction prompt back instead of
/// answering it.
pub fn prompt_echoed(summary: &str) -> bool {
    let lower = summary.to_ascii_lowercase();
    COMPACTION_PROMPT_ECHO_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// The gate's decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactionSummaryVerdict {
    /// The summary is good enough to store.
    Accept,
    /// The provider returned no text at all (empty or whitespace only).
    ///
    /// Storing it would replace the session's memory with nothing while the
    /// messages it covered are dropped.
    Empty,
    /// The provider returned a refusal instead of a summary (upstream #2089).
    Refused,
    /// The summary is shorter than the span it claims to summarize.
    ///
    /// `chars` is the summary's length, `floor` the length it had to reach.
    TooShort { chars: usize, floor: usize },
    /// The summary exceeded the ceiling. The engine answers this with one
    /// corrective retry, and STORES the retry's output even if it is still over
    /// (see `MAX_COMPACTION_SUMMARY_CHARS`): the ceiling is a target, and a
    /// refusal that cannot be met would defer compaction until the critical
    /// threshold and drop messages.
    ///
    /// `max` is the ceiling that applied: [`MAX_COMPACTION_SUMMARY_CHARS`]
    /// (24,000 chars by default, configurable, not span-relative) from
    /// [`compaction_summary_ceiling`].
    TooLong { chars: usize, max: usize },
    /// The model pasted the compaction prompt back instead of answering.
    PromptEcho,
    /// The output looped.
    Looped,
    /// The summarizer declined to summarize.
    Abstained,
    /// Carries none of the evidence's anchors — a summary that dropped every
    /// specific.
    NotEvidential,
    /// Long enough, evidence-bearing, not echoed and not looped — and yet
    /// carries no recognisable section and no list structure (audit F9).
    ///
    /// The compaction prompt asks for named sections (task, current state,
    /// decisions, discoveries, failed attempts, next step) written as bullets,
    /// because the resuming model reads the summary without the transcript.
    /// A wall of prose with no sections and fewer than three bullets drops the
    /// axis the prompt exists to create, and it does so while passing every
    /// other check: it is not short, not an echo, not a loop, and it can name
    /// plenty of concrete tokens. Only spans long enough for structure to be
    /// meaningful are judged this way.
    Sectionless { bullets: usize },
}

/// The result of running the gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactionSummaryCheck {
    pub verdict: CompactionSummaryVerdict,
    /// Invented-token report. **Logged, never a verdict** — see the module
    /// docs for the measurement behind that choice.
    pub grounding: GroundingReport,
    /// The length floor that was applied.
    pub floor: usize,
    /// The evidence's character count the floor was derived from.
    pub span_chars: usize,
}

impl CompactionSummaryCheck {
    pub fn is_accepted(&self) -> bool {
        self.verdict == CompactionSummaryVerdict::Accept
    }
}

/// The length floor a summary of a `span_chars`-character span must reach.
pub fn summary_length_floor(span_chars: usize) -> usize {
    MIN_COMPACTION_SUMMARY_CHARS.max(span_chars / COMPACTION_SUMMARY_SPAN_DIVISOR)
}

/// Spans shorter than this are not judged on section structure (F9): a
/// three-line span can be summarized honestly in one line, and demanding
/// headings there would refuse good summaries.
const SECTION_AXIS_MIN_SPAN_CHARS: usize = 1500;
/// ... and a summary needs at least this many bullets before structure counts.
const SECTION_AXIS_MIN_BULLETS: usize = 3;

/// Canonical section words the compaction prompt asks for, lowercased
/// substrings. Deliberately forgiving: the model paraphrases headings
/// ("Task", "What I was doing"), so this counts CONCEPTS, not exact titles.
const SUMMARY_SECTION_WORDS: [&str; 6] = [
    "task",
    "state",
    "decision",
    "discover",
    "failed",
    "next",
];

/// How many canonical section concepts the summary names (0..=6).
fn summary_section_count(summary: &str) -> usize {
    let lower = summary.to_lowercase();
    SUMMARY_SECTION_WORDS
        .iter()
        .filter(|word| lower.contains(**word))
        .count()
}

/// Markdown list rows: `-`, `*`, `+`, or an ordered `1.` marker at line start.
fn summary_bullet_count(summary: &str) -> usize {
    summary
        .lines()
        .filter(|line| {
            let t = line.trim_start();
            t.starts_with("- ")
                || t.starts_with("* ")
                || t.starts_with("+ ")
                || t.split_once('.').is_some_and(|(n, rest)| {
                    !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) && rest.starts_with(' ')
                })
        })
        .count()
}

/// Run the gate over a summarizer's output.
///
/// `evidence` is the concrete-token set of the span the summarizer was shown;
/// it is the reference for the grounding REPORT and for the evidential check.
/// `span_chars` is the number of characters of that span, which sets the
/// length floor.
///
/// The returned verdict is the only thing the caller may act on. The
/// grounding report is advisory and must never cause a refusal — see the
/// module docs.
///
/// A carried `## Verbatim Excerpts` or `## Re-enter` section is STRIPPED before
/// judgement (see `crate::compaction_excerpts`). Those sections are machine-made:
/// the excerpts are copied span text — code, logs, tables — so they repeat by
/// nature and would read as a looping model on the `duplicate_bigram_ratio` axis;
/// the re-entry index is a list of paths, which repeats by construction too. The
/// gate judges what the MODEL wrote; neither section is the model's claim.
pub fn accept_compaction_summary(
    summary: &str,
    evidence: &EvidenceAnchors,
    span_chars: usize,
) -> CompactionSummaryCheck {
    accept_compaction_summary_with(summary, evidence, span_chars, MAX_COMPACTION_SUMMARY_CHARS)
}

/// Like [`accept_compaction_summary`] but with an explicit configured ceiling.
pub fn accept_compaction_summary_with(
    summary: &str,
    evidence: &EvidenceAnchors,
    span_chars: usize,
    max_chars: usize,
) -> CompactionSummaryCheck {
    let summary = crate::compaction_excerpts::strip_generated_sections(summary);
    let floor = summary_length_floor(span_chars);
    let ceiling = compaction_summary_ceiling_with(max_chars);
    let trimmed = summary.trim();
    let chars = trimmed.chars().count();

    let verdict = if chars == 0 {
        CompactionSummaryVerdict::Empty
    } else if looks_like_refusal(trimmed) {
        // Checked BEFORE the length axes: a refusal is a refusal at any
        // length, and the short, anchor-free span is exactly the case where
        // the length and evidential axes both skip and would have ACCEPTED it.
        CompactionSummaryVerdict::Refused
    } else if chars < floor {
        CompactionSummaryVerdict::TooShort { chars, floor }
    } else if chars > ceiling {
        CompactionSummaryVerdict::TooLong { chars, max: ceiling }
    } else if prompt_echoed(trimmed) {
        CompactionSummaryVerdict::PromptEcho
    } else if duplicate_bigram_ratio(trimmed) >= LOOP_DUP_RATIO
        && trimmed.split_whitespace().count() >= 6
    {
        CompactionSummaryVerdict::Looped
    } else if is_abstention(trimmed) {
        CompactionSummaryVerdict::Abstained
    } else if !summary_is_evidential(trimmed, evidence) {
        CompactionSummaryVerdict::NotEvidential
    } else if span_chars >= SECTION_AXIS_MIN_SPAN_CHARS {
        // F9: the axis check runs LAST on purpose — every verdict above is a
        // harder defect, and one of them should be the reason a summary is
        // refused when several apply.
        let bullets = summary_bullet_count(trimmed);
        if summary_section_count(trimmed) == 0 && bullets < SECTION_AXIS_MIN_BULLETS {
            CompactionSummaryVerdict::Sectionless { bullets }
        } else {
            CompactionSummaryVerdict::Accept
        }
    } else {
        CompactionSummaryVerdict::Accept
    };

    CompactionSummaryCheck {
        verdict,
        grounding: grounding_report(trimmed, evidence),
        floor,
        span_chars,
    }
}

impl std::fmt::Display for CompactionSummaryVerdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompactionSummaryVerdict::Accept => write!(f, "accept"),
            CompactionSummaryVerdict::Empty => {
                write!(f, "refused: provider returned empty text")
            }
            CompactionSummaryVerdict::Refused => {
                write!(f, "refused: provider returned a refusal instead of a summary")
            }
            CompactionSummaryVerdict::TooShort { chars, floor } => write!(
                f,
                "refused: {chars} chars, below the {floor}-char floor for this span"
            ),
            CompactionSummaryVerdict::TooLong { chars, max } => write!(
                f,
                "refused: {chars} chars, above the {max}-char ceiling for a summary"
            ),
            CompactionSummaryVerdict::PromptEcho => {
                write!(f, "refused: echoed the compaction prompt instead of answering")
            }
            CompactionSummaryVerdict::Looped => write!(f, "refused: output looped"),
            CompactionSummaryVerdict::Abstained => {
                write!(f, "refused: the summarizer declined to summarize")
            }
            CompactionSummaryVerdict::Sectionless { bullets } => write!(
                f,
                "refused: {bullets} bullet(s) and no recognisable section for a span this long"
            ),
            CompactionSummaryVerdict::NotEvidential => {
                write!(f, "refused: carries none of the evidence's anchors")
            }
        }
    }
}

#[cfg(test)]
mod tests;
