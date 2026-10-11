//! Write-time LLM header enrichment, spans-first (L3, fused with R6 per D7).
//!
//! Z5 lead (chunk-enrichment, NOT consolidation): at write time, an LLM pass
//! adds a structured header to the memory row AND the row is re-embedded
//! with the header-enriched text. R6 spans come FIRST — a row without spans
//! does not get headers (headers-without-spans risks the identifier-loss
//! failure mode highlight-then-summarize exists to prevent).
//!
//! Posture: OFF by default. [`enrich_row`] returns `Ok(None)` unless the
//! caller passes `enabled = true` AND the row grounds in >= 1 extracted
//! span. No write-path caller is modified in this build; the gate for the
//! flag is the L3 harness verdict (`exec/build-l3`), recorded there.
//!
//! Zero model calls in this module: `header_text` is supplied by the caller
//! (future LLM output; frozen strings in tests/gates). This module only
//! grounds (via the R6 extractor — composition, not a rebuild), validates,
//! and assembles the deterministic re-embed input.

use serde::{Deserialize, Serialize};

use crate::evidence_spans::{EvidenceSpan, SpanKind, extract_transcript};

/// Header format version, pinned for fixture/gate stability.
pub const HEADER_VERSION: &str = "l3-headers-v1";
/// Cap on anchors per row (earliest spans win, same convention as R6's
/// per-message cap: determinism over coverage).
pub const MAX_ANCHORS_PER_ROW: usize = 8;
/// Cap on caller-supplied header text length (chars, not bytes, so the
/// truncation boundary never splits a codepoint).
pub const MAX_HEADER_TEXT_CHARS: usize = 500;

/// One grounding anchor: a verbatim span quote plus the R6 span id that
/// proves where it came from. Ids are machine-extracted (never
/// hand-authored) — a cited id that resolves to no extracted span is the
/// `dangling` failure the L3 gate scores.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeaderAnchor {
    pub span_id: String,
    pub quote: String,
}

/// The structured header attached to a memory row at write time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryHeader {
    pub version: String,
    pub anchors: Vec<HeaderAnchor>,
    pub header_text: String,
}

/// A row approved for header-enriched re-embedding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnrichedRow {
    pub content: String,
    pub header: MemoryHeader,
    /// Deterministic re-embed input: header text, one `[span:<id>] quote`
    /// line per anchor, then the row content. Byte-stable for the same
    /// (content, header) pair so template changes are detectable by diff.
    pub enriched_text: String,
}

/// Why a row was refused a header. `Disabled`/`Spanless` are correct
/// abstentions (OFF posture / spans-first gate); the rest are writer bugs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnrichError {
    /// `enabled` was false: OFF posture, no evaluation performed.
    Disabled,
    /// Row content carries zero verbatim span texts: headers forbidden.
    Spanless,
    /// An anchor cites a span id the extractor never produced.
    DanglingAnchor(String),
    /// An anchor quote is not verbatim in the raw turns.
    QuoteNotVerbatim(String),
    /// More anchors than [`MAX_ANCHORS_PER_ROW`].
    TooManyAnchors,
    /// Header text carries an identifier-shaped token no anchor covers.
    IdentifierLeak(String),
}

impl std::fmt::Display for EnrichError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnrichError::Disabled => write!(f, "header enrichment disabled (OFF posture)"),
            EnrichError::Spanless => write!(f, "row is spanless: headers forbidden (spans-first)"),
            EnrichError::DanglingAnchor(id) => write!(f, "anchor cites unknown span id: {id}"),
            EnrichError::QuoteNotVerbatim(q) => write!(f, "anchor quote not verbatim in raw: {q}"),
            EnrichError::TooManyAnchors => write!(f, "anchors exceed {MAX_ANCHORS_PER_ROW}"),
            EnrichError::IdentifierLeak(tok) => {
                write!(f, "header text leaks uncovered identifier: {tok}")
            }
        }
    }
}

/// Extract spans over the raw turns a row was written from (R6 composition:
/// one pass per turn, transcript order). Pure wrapper so callers in this
/// lane never reimplement extraction.
pub fn extract_row_spans(raw_turns: &[&str]) -> Vec<EvidenceSpan> {
    extract_transcript(raw_turns)
}

/// True when no extracted span text appears verbatim in the row content.
/// Verbatim = exact substring (case-sensitive: identifiers and paths are
/// case-significant; a paraphrase is not grounding).
pub fn row_is_spanless(content: &str, spans: &[EvidenceSpan]) -> bool {
    !spans.iter().any(|span| content.contains(&span.text))
}

/// Deterministic anchor set: every extracted span whose text is verbatim in
/// the content, in extractor order (offset asc), capped at
/// [`MAX_ANCHORS_PER_ROW`] (earliest win). Empty when the row is spanless.
pub fn auto_anchors(content: &str, spans: &[EvidenceSpan]) -> Vec<HeaderAnchor> {
    spans
        .iter()
        .filter(|span| content.contains(&span.text))
        .take(MAX_ANCHORS_PER_ROW)
        .map(|span| HeaderAnchor {
            span_id: span.span_id.clone(),
            quote: span.text.clone(),
        })
        .collect()
}

/// Span kinds that count as identifier-loss surface in header text. Decision
/// spans are EXCLUDED by design: headers are allowed to situate decisions
/// in their own words (that is the situating context Z5 pays for); the
/// grounding requirement covers identifiers, paths, and diagnostics — the
/// tokens that no longer resolve when paraphrased.
fn leak_relevant_kind(kind: SpanKind) -> bool {
    matches!(
        kind,
        SpanKind::FilePath | SpanKind::ErrorString | SpanKind::Identifier
    )
}

/// Identifier-shaped tokens in `header_text` (extracted with the SAME R6
/// extractor, so no parallel taxonomy can drift) that no anchor quote
/// covers. Returns the first leak found. The extractor judges the header
/// exactly as it judges raw turns — precision-biased both sides.
pub fn header_text_leaks(header_text: &str, anchors: &[HeaderAnchor]) -> Option<String> {
    let header_spans = crate::evidence_spans::extract_spans(header_text, 0);
    header_spans
        .iter()
        .filter(|span| leak_relevant_kind(span.kind))
        .filter(|span| {
            !anchors
                .iter()
                .any(|anchor| anchor.quote.contains(&span.text))
        })
        .map(|span| span.text.clone())
        .next()
}

/// Deterministic re-embed input for an approved (content, header) pair.
pub fn enriched_text_for_embed(content: &str, header: &MemoryHeader) -> String {
    let mut out = String::new();
    out.push_str(&header.header_text);
    for anchor in &header.anchors {
        out.push('\n');
        out.push_str("[span:");
        out.push_str(&anchor.span_id);
        out.push_str("] ");
        out.push_str(&anchor.quote);
    }
    out.push('\n');
    out.push_str(content);
    out
}

/// Validate caller-supplied anchors against the extracted spans and raw
/// turns. Every anchor id must resolve to a real extracted span id AND its
/// quote must be verbatim in the raw turns. (The auto-anchor path in
/// [`enrich_row`] satisfies this by construction; this entry point exists
/// for the future LLM-cited path and for the gate's dangling fixtures.)
pub fn validate_anchors(
    anchors: &[HeaderAnchor],
    spans: &[EvidenceSpan],
    raw_joined: &str,
) -> Result<(), EnrichError> {
    if anchors.len() > MAX_ANCHORS_PER_ROW {
        return Err(EnrichError::TooManyAnchors);
    }
    for anchor in anchors {
        if !spans.iter().any(|span| span.span_id == anchor.span_id) {
            return Err(EnrichError::DanglingAnchor(anchor.span_id.clone()));
        }
        if !raw_joined.contains(&anchor.quote) {
            return Err(EnrichError::QuoteNotVerbatim(anchor.quote.clone()));
        }
    }
    Ok(())
}

/// Write-time enrichment decision (spans-first):
///
/// 1. `enabled == false` → `Ok(None)` (OFF posture; nothing evaluated).
/// 2. Extract spans over `raw_turns`; row without a verbatim span →
///    `Err(Spanless)` (headers forbidden, abstention is correct).
/// 3. Auto-anchor grounded spans; validate caller `header_text` length +
///    identifier-leak rule; assemble the deterministic re-embed input.
///
/// `header_text` over the length cap is truncated at a char boundary with
/// an in-band `... [truncated]` marker (honest-doc convention: the stored
/// text says it was cut), then leak-checked AFTER truncation so the check
/// covers exactly what is stored.
///
/// This is the AUTO-ANCHOR path (no caller-supplied anchors): the module
/// grounds the row itself. When the caller is an LLM pass that CITES span
/// ids (the L3 write-time shape — the header arrives with anchors), use
/// [`enrich_row_with_anchors`] instead: cited anchors are VALIDATED, never
/// silently repaired — a forged id is refused, not replaced.
pub fn enrich_row(
    content: &str,
    raw_turns: &[&str],
    header_text: &str,
    enabled: bool,
) -> Result<Option<EnrichedRow>, EnrichError> {
    if !enabled {
        return Ok(None);
    }
    let spans = extract_row_spans(raw_turns);
    if row_is_spanless(content, &spans) {
        return Err(EnrichError::Spanless);
    }
    let anchors = auto_anchors(content, &spans);
    enrich_with_anchors(content, header_text, spans, anchors, raw_turns)
}

/// Write-time enrichment with caller-CITED anchors (the L3 LLM-pass
/// shape): the header arrives WITH anchors the model claims ground it.
/// Cited anchors are validated ([`validate_anchors`]) and NEVER silently
/// repaired — a forged span id (`DanglingAnchor`) or a non-verbatim quote
/// (`QuoteNotVerbatim`) refuses the whole row. Fail-closed toward
/// unheadered: a row whose citations do not resolve is stored WITHOUT a
/// header (or not at all), never with invented grounding.
pub fn enrich_row_with_anchors(
    content: &str,
    raw_turns: &[&str],
    header_text: &str,
    cited: &[HeaderAnchor],
    enabled: bool,
) -> Result<Option<EnrichedRow>, EnrichError> {
    if !enabled {
        return Ok(None);
    }
    let spans = extract_row_spans(raw_turns);
    if row_is_spanless(content, &spans) {
        return Err(EnrichError::Spanless);
    }
    enrich_with_anchors(content, header_text, spans, cited.to_vec(), raw_turns)
}

fn enrich_with_anchors(
    content: &str,
    header_text: &str,
    spans: Vec<EvidenceSpan>,
    anchors: Vec<HeaderAnchor>,
    raw_turns: &[&str],
) -> Result<Option<EnrichedRow>, EnrichError> {
    let raw_joined = raw_turns.join("\n");
    validate_anchors(&anchors, &spans, &raw_joined)?;
    let header_text = truncate_header_text(header_text);
    if let Some(leak) = header_text_leaks(&header_text, &anchors) {
        return Err(EnrichError::IdentifierLeak(leak));
    }
    let header = MemoryHeader {
        version: HEADER_VERSION.to_string(),
        anchors,
        header_text,
    };
    let enriched_text = enriched_text_for_embed(content, &header);
    Ok(Some(EnrichedRow {
        content: content.to_string(),
        header,
        enriched_text,
    }))
}

fn truncate_header_text(header_text: &str) -> String {
    const MARKER: &str = "... [truncated]";
    let char_count = header_text.chars().count();
    if char_count <= MAX_HEADER_TEXT_CHARS {
        return header_text.to_string();
    }
    let keep = MAX_HEADER_TEXT_CHARS.saturating_sub(MARKER.len());
    let kept: String = header_text.chars().take(keep).collect();
    format!("{kept}{MARKER}")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Raw turns with a path + identifier the extractor grounds.
    fn raw_with_spans() -> Vec<String> {
        vec![
            "The fix is in crates/jcode-base/src/memory.rs, function remember_in_graph."
                .to_string(),
            "Noted, will patch it there.".to_string(),
        ]
    }

    fn raw_refs(raw: &[String]) -> Vec<&str> {
        raw.iter().map(String::as_str).collect()
    }

    #[test]
    fn disabled_returns_none_without_evaluating() {
        let raw = raw_with_spans();
        let out = enrich_row(
            "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.",
            &raw_refs(&raw),
            "situating context",
            false,
        );
        assert_eq!(out.map(|opt| opt.is_none()), Ok(true));
    }

    #[test]
    fn spanless_row_is_refused_even_when_enabled() {
        let raw = vec!["We talked about lunch plans and the weekend weather.".to_string()];
        assert!(
            extract_row_spans(&raw_refs(&raw)).is_empty(),
            "fixture prose must stay spanless"
        );
        let err = enrich_row(
            "Lunch plans and weekend weather were discussed.",
            &raw_refs(&raw),
            "situating context",
            true,
        );
        assert_eq!(err.map(|_| ()), Err(EnrichError::Spanless));
    }

    #[test]
    fn grounded_row_gets_header_with_resolving_anchors() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let out = enrich_row(content, &refs, "write-time situating context", true)
            .expect("enrichment must succeed")
            .expect("enabled + grounded must yield a header");
        assert!(!out.header.anchors.is_empty());
        let spans = extract_row_spans(&refs);
        let raw_joined = refs.join("\n");
        assert!(validate_anchors(&out.header.anchors, &spans, &raw_joined).is_ok());
        assert!(out.enriched_text.contains(content));
        assert!(out.enriched_text.contains("write-time situating context"));
    }

    #[test]
    fn enriched_text_is_deterministic() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let first = enrich_row(content, &refs, "ctx", true).unwrap().unwrap();
        let second = enrich_row(content, &refs, "ctx", true).unwrap().unwrap();
        assert_eq!(first.enriched_text, second.enriched_text);
    }

    #[test]
    fn dangling_anchor_id_is_rejected() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let spans = extract_row_spans(&refs);
        let raw_joined = refs.join("\n");
        let anchors = vec![HeaderAnchor {
            span_id: "deadbeefcafef00d".to_string(),
            quote: "crates/jcode-base/src/memory.rs".to_string(),
        }];
        assert_eq!(
            validate_anchors(&anchors, &spans, &raw_joined),
            Err(EnrichError::DanglingAnchor("deadbeefcafef00d".to_string()))
        );
    }

    #[test]
    fn nonverbatim_quote_is_rejected() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let spans = extract_row_spans(&refs);
        assert!(!spans.is_empty());
        let real_id = spans[0].span_id.clone();
        let raw_joined = refs.join("\n");
        let anchors = vec![HeaderAnchor {
            span_id: real_id,
            quote: "a paraphrase that never appears verbatim".to_string(),
        }];
        assert!(matches!(
            validate_anchors(&anchors, &spans, &raw_joined),
            Err(EnrichError::QuoteNotVerbatim(_))
        ));
    }

    #[test]
    fn header_text_identifier_leak_is_rejected() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        // `write_cache_entry(` is call-shaped but never span-quoted: leak.
        let err = enrich_row(
            content,
            &refs,
            "also touches write_cache_entry( on retry",
            true,
        );
        assert!(matches!(err, Err(EnrichError::IdentifierLeak(_))));
    }

    #[test]
    fn header_text_decision_words_are_not_leaks() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        // Decision prose is allowed to situate in its own words.
        let out = enrich_row(content, &refs, "we decided to patch it there", true);
        assert!(out.is_ok(), "decision words must not trip the leak rule");
    }

    #[test]
    fn header_text_over_cap_is_truncated_with_marker() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let long = "w".repeat(MAX_HEADER_TEXT_CHARS + 50);
        let out = enrich_row(content, &refs, &long, true).unwrap().unwrap();
        assert!(out.header.header_text.ends_with("... [truncated]"));
        assert_eq!(
            out.header.header_text.chars().count(),
            MAX_HEADER_TEXT_CHARS
        );
    }

    #[test]
    fn too_many_anchors_rejected() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let spans = extract_row_spans(&refs);
        assert!(!spans.is_empty());
        let raw_joined = refs.join("\n");
        let anchors: Vec<HeaderAnchor> = (0..MAX_ANCHORS_PER_ROW + 1)
            .map(|i| HeaderAnchor {
                span_id: spans[0].span_id.clone(),
                quote: format!("{} #{i}", spans[0].text),
            })
            .collect();
        // Quotes need not be verbatim here: the count check fires first.
        let _ = raw_joined;
        assert_eq!(
            validate_anchors(&anchors, &spans, &raw_joined),
            Err(EnrichError::TooManyAnchors)
        );
    }

    #[test]
    fn header_version_pinned() {
        assert_eq!(HEADER_VERSION, "l3-headers-v1");
    }

    #[test]
    fn cited_valid_anchors_accepted() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let spans = extract_row_spans(&refs);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let cited: Vec<HeaderAnchor> = spans
            .iter()
            .filter(|span| content.contains(&span.text))
            .map(|span| HeaderAnchor {
                span_id: span.span_id.clone(),
                quote: span.text.clone(),
            })
            .collect();
        assert!(!cited.is_empty());
        let out = enrich_row_with_anchors(content, &refs, "ctx", &cited, true)
            .expect("valid citations must enrich")
            .expect("enabled + grounded must yield a header");
        assert_eq!(out.header.anchors, cited);
    }

    #[test]
    fn cited_forged_id_refused_not_repaired() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let cited = vec![HeaderAnchor {
            span_id: "es-forged00000000".to_string(),
            quote: "crates/jcode-base/src/memory.rs".to_string(),
        }];
        // Fail-closed: the row is grounded, the citation is forged — the
        // row must be REFUSED, not auto-repaired into a header.
        assert_eq!(
            enrich_row_with_anchors(content, &refs, "ctx", &cited, true).map(|_| ()),
            Err(EnrichError::DanglingAnchor("es-forged00000000".to_string()))
        );
    }

    #[test]
    fn cited_nonverbatim_quote_refused() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let spans = extract_row_spans(&refs);
        assert!(!spans.is_empty());
        let cited = vec![HeaderAnchor {
            span_id: spans[0].span_id.clone(),
            quote: "a paraphrase that never appears verbatim".to_string(),
        }];
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        assert!(matches!(
            enrich_row_with_anchors(content, &refs, "ctx", &cited, true),
            Err(EnrichError::QuoteNotVerbatim(_))
        ));
    }

    #[test]
    fn cited_path_disabled_returns_none() {
        let raw = raw_with_spans();
        let refs = raw_refs(&raw);
        let content = "Fixed remember_in_graph in crates/jcode-base/src/memory.rs.";
        let out = enrich_row_with_anchors(content, &refs, "ctx", &[], false);
        assert_eq!(out.map(|opt| opt.is_none()), Ok(true));
    }
}
