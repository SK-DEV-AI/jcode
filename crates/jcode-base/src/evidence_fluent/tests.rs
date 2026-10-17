//! R6 Phase-2 gate tests.
//!
//! Every fixture below is a RECORDED artifact from the Phase-C probe
//! (`exec/phase-c-wordsmith/probe/r6-probe-results.json`, 24 held-out real
//! sessions + 8 dev sessions), not a shape I invented to make a test pass. The
//! fabrication case is the one real failure the model produced
//! (`/bin/jcode`, invented while explaining where the binary lives).

use super::*;
use crate::evidence_spans::{EvidenceSpan, extract_transcript};

fn spans_of(turns: &[&str]) -> Vec<EvidenceSpan> {
    extract_transcript(turns)
}

fn texts(spans: &[EvidenceSpan]) -> Vec<String> {
    spans.iter().map(|s| s.text.clone()).collect()
}

// ---------------------------------------------------------------- tokens

#[test]
fn concrete_tokens_classify_each_shape() {
    let t = concrete_tokens(
        "edit crates/jcode-base/src/evidence_fluent.rs with --features embeddings and es-501f6a1ee7577fd3",
    );
    assert!(t.paths.contains("crates/jcode-base/src/evidence_fluent.rs"));
    assert!(t.flags.contains("--features"));
    assert!(t.span_ids.contains("es-501f6a1ee7577fd3"));
    assert_eq!(t.total(), 3);
}

#[test]
fn bare_prose_yields_no_concrete_tokens() {
    let t = concrete_tokens("the build failed again and we should look at it later today");
    assert!(t.is_empty(), "prose must not fabricate a lookup-able token");
}

#[test]
fn trailing_punctuation_is_trimmed_from_paths() {
    let t = concrete_tokens("see crates/jcode-base/src/lib.rs, and also /usr/bin/env.");
    assert!(t.paths.contains("crates/jcode-base/src/lib.rs"));
    assert!(t.paths.contains("/usr/bin/env"));
}

#[test]
fn short_tokens_are_ignored() {
    // `a.b` is not a file extension worth refusing a summary over: anything
    // under 4 chars is never a lookup-able token.
    let t = concrete_tokens("a.b c.d e.f");
    assert!(t.is_empty());
}

// ------------------------------------------------------------- grounding

/// The one real fabrication from the held-out run.
#[test]
fn invented_path_is_refused_not_repaired() {
    let spans = vec![
        "The session's transcript was consolidated into memory.".to_string(),
        "~/.jcode/sessions/session_hibiscus_1790364645980_8e52b7db5b78c52a.json".to_string(),
        "journal.jsonl".to_string(),
    ];
    let summary = "The transcript at ~/.jcode/sessions/ was consolidated by reading \
it and writing new facts, while the binary itself lives at /bin/jcode.";
    let report = grounding_report(summary, &spans, None);
    assert!(
        report.fabricated.contains(&"/bin/jcode".to_string()),
        "expected the invented path to be named, got {:?}",
        report.fabricated
    );
    assert!(!report.is_grounded());
    assert_eq!(
        accept_summary(summary, &spans, None),
        SummaryVerdict::Fabricated("/bin/jcode".to_string())
    );
}

/// A real held-out model summary that passed must still pass. If this ever
/// fails, the gate got stricter than the evidence supports.
#[test]
fn real_passing_summary_is_accepted() {
    let turns = [
        "The change touched update_write_cache_entry in crates/jcode-base/src/cache.rs, a function that rewrites the cache index.",
    ];
    let spans = spans_of(&turns);
    let summary = "The change touched update_write_cache_entry in \
crates/jcode-base/src/cache.rs, which rewrites the cache index whenever a row's \
timestamp changes so lookups stay ordered.";
    assert_eq!(
        accept_summary(summary, &texts(&spans), Some(&turns[0])),
        SummaryVerdict::Accept
    );
}

/// A token present in the raw turns but not in the spans is not fabrication —
/// the summarizer was shown the transcript.
#[test]
fn token_in_raw_turns_is_not_a_fabrication() {
    let spans = vec!["a decision was recorded".to_string()];
    let raw = "the decision touched crates/jcode-base/src/lib.rs";
    let summary = "A decision was recorded against crates/jcode-base/src/lib.rs, \
which is where the change was applied and why the guard belongs there.";
    let report = grounding_report(summary, &spans, Some(raw));
    assert!(report.is_grounded(), "{:?}", report.fabricated);
}

/// The motivating failure: a span concatenation has terminal punctuation and a
/// plausible word count, so a punctuation-based fluency check passes it. This
/// test is the reason `fragment_density` exists.
#[test]
fn span_concatenation_is_refused_as_a_fragment_list() {
    let concat = "OS; x86_64; A715; CPU; Intel; Core; TM; GPU; VGA; GT1; UHD; \
NVIDIA; GA107; GeForce; RTX; GiB; /home/sk; /system-reminder; sync/v0.90.0.";
    let report = fluency_report(concat);
    assert!(report.ends_with_terminal_punct, "the trap: it has a period");
    assert!(
        report.is_fragment_list,
        "density was {}",
        report.fragment_density
    );
    assert_eq!(
        accept_summary(concat, &[], None),
        SummaryVerdict::FragmentList
    );
}

/// The held-out arm measured 0/24 on this exact baseline; the gate must keep it
/// at zero when fed every recorded concatenation.
#[test]
fn every_recorded_span_concat_is_refused() {
    // Real concatenations from the held-out run, long enough to clear the
    // word floor and reach the structural checks.
    let concats = [
        "OS; x86_64; A715; CPU; Intel; Core; TM; GPU; VGA; GT1; UHD; NVIDIA; GA107; \
GeForce; RTX; GiB; /home/sk/session-root/work/jcode/sync-wt/crates/jcode-app-core; \
sync/v0.90.0; crates/jcode-app-core/src/agent.rs.",
        "OS; x86_64; A715; CPU; Intel; Core; TM; GPU; NVIDIA; GA107; GeForce; RTX; \
GiB; /home/sk/session-root/repos/jcode/crates/jcode-app-core; \
crates/jcode-app-core/src/agent/provider.rs.",
        "error[E0428]: duplicate definition of `Config`; src/config.rs:42:5; \
Cargo.toml; es-a343039807a32a2b; error[E0428]: duplicate definition of `Config`; \
src/config.rs:42:5; Cargo.toml; es-a343039807a32a2b; /var/lib/jcode/cache.db.",
        "/var/lib/jcode/cache.db; EACCES; sync_retry; Makefile; `make check`; \
exp/backfill/REPORT.md; backfill_embeddings; crates/jcode-base/src/memory.rs.",
    ];
    for c in concats {
        assert_eq!(
            accept_summary(c, &[], None),
            SummaryVerdict::FragmentList,
            "concat slipped the gate: {c}"
        );
    }
}

#[test]
fn fluent_summary_is_accepted_with_full_retention() {
    let turns = [
        "The nightly sync keeps failing with EACCES on /var/lib/jcode/cache.db, retry with backoff.",
    ];
    let spans = spans_of(&turns);
    let summary = "The nightly sync keeps failing with EACCES on \
/var/lib/jcode/cache.db, so the fix is to retry the write with exponential backoff \
before surfacing the failure to the operator.";
    let report = grounding_report(summary, &texts(&spans), Some(&turns[0]));
    assert!(report.is_grounded());
    assert_eq!(
        report.retention(),
        Some(1.0),
        "no load-bearing token dropped"
    );
    assert_eq!(
        accept_summary(summary, &texts(&spans), Some(&turns[0])),
        SummaryVerdict::Accept
    );
}

#[test]
fn no_span_tokens_means_retention_is_undefined_not_one() {
    let report = grounding_report("A plain sentence with nothing concrete in it.", &[], None);
    assert!(report.anchors == 0);
    assert_eq!(report.retention(), None);
}

#[test]
fn a_short_sentence_is_refused_on_shape() {
    // A 62-word single sentence: over the word floor, zero duplicate bigrams
    // (so definitely not a loop), but past the 45-word per-sentence ceiling.
    // Pure run-on, which is the only thing the shape check exists to catch.
    let summary = "The release pipeline stalled for hours while the queue drained one \
item at a time, the runner waited on a lock that a previous job never released, and \
the operator kept restarting the same stage hoping for a different outcome until \
someone read the log and found the deadlock that had been sitting there since the \
morning build started and failed quietly.";
    let spans = vec!["the deploy gate".to_string()];
    assert!(duplicate_bigram_ratio(summary) < LOOP_DUP_RATIO);
    assert!(fluency_report(summary).words >= MIN_EVIDENTIAL_WORDS);
    assert_eq!(
        accept_summary(summary, &spans, None),
        SummaryVerdict::SentenceShape
    );
}

#[test]
fn missing_terminal_punctuation_is_refused() {
    let summary = "the build failed in crates/jcode-base/src/lib.rs during the run";
    let spans = vec!["crates/jcode-base/src/lib.rs".to_string()];
    assert_eq!(
        accept_summary(summary, &spans, None),
        SummaryVerdict::NoTerminalPunct
    );
}

#[test]
fn too_short_is_refused() {
    let summary = "It broke in crates/jcode-base/src/lib.rs while the test ran.";
    let spans = vec!["crates/jcode-base/src/lib.rs".to_string()];
    assert_eq!(
        accept_summary(summary, &spans, None),
        SummaryVerdict::TooShort
    );
}

/// The abstention-must-not-win guard. Recorded L3S-05 (zero spans, model
/// refuses): it fabricates nothing, so a grounding-only gate passes it. It
/// reports nothing about evidence, so it must not pass.
#[test]
fn a_bare_refusal_is_refused_as_non_evidential() {
    let summary = "No evidence spans were supplied, so there is nothing to summarize \
for this particular window of the transcript.";
    assert!(grounding_report(summary, &[], None).is_grounded());
    assert!(!summary_is_evidential(summary, &[]));
    assert_eq!(
        accept_summary(summary, &[], None),
        SummaryVerdict::NotEvidential
    );
}

/// The recorded L3S-05 output also echoed the prompt back. Both defects, and
/// the prompt echo is the one reported because structure is checked first.
#[test]
fn echoed_prompt_is_refused() {
    let summary = "No evidence spans were supplied, so there is nothing to summarize. \
Every path, flag, identifier, error name, and number must be copied exactly from \
the spans, and I will summarize them in2-4 fluent paragraphs.";
    assert!(prompt_echoed(summary));
    assert_eq!(
        accept_summary(summary, &[], None),
        SummaryVerdict::PromptEcho
    );
}

/// A summary that ends on a path must not be split at the path's own dot.
///
/// Regression pin for a REAL bug found by the mutation round: the first
/// sentence splitter treated every `.` followed by whitespace as a terminator,
/// so "The change touched update_write_cache_entry in
/// crates/jcode-base/src/cache.rs, which rewrites..." split into a 6-word
/// fragment and a 15-word sentence, and the 6-word fragment then failed the
/// per-sentence shape check. The gate would have refused essentially every
/// real summary that names a Rust source file. The split itself is
/// implementation; this test is the contract, so it fails if the path-awareness
/// is ever removed.
#[test]
fn a_trailing_path_does_not_end_a_sentence() {
    let summary = "The change touched update_write_cache_entry in \
crates/jcode-base/src/cache.rs, which rewrites the cache index whenever a row's \
timestamp changes so lookups stay ordered.";
    let report = fluency_report(summary);
    assert_eq!(
        report.sentences, 1,
        "the path's dot must not split the sentence"
    );
    assert_eq!(report.words, 20);
    assert!(report.sentence_shape_ok, "{report:?}");
}

#[test]
fn a_real_sentence_boundary_still_splits() {
    let report = fluency_report("The first clause holds. The second clause also holds.");
    assert_eq!(report.sentences, 2);
}

/// The detector that replaced the false-positive bigram check must NOT fire on
/// the three real held-out summaries it used to reject.
#[test]
fn restating_a_span_is_not_a_loop() {
    for good in [
        "The environment was x86_64, pairing an Intel Core CPU with an NVIDIA \
GeForce RTX GPU and a GA107 part reported in GiB. Work centered on the directory \
/home/sk/session-root/work/jcode/sync-wt/crates/jcode-app-core, with the \
sync/v0.90.0 ref and a /system-reminder tracked alongside it.",
        "The team pinned the release on the Cargo.toml version 2.4.1 and then \
shipped from the release branch, fixing that version so the shipped build matched \
what had been decided.",
    ] {
        assert!(!prompt_echoed(good));
        assert!(
            duplicate_bigram_ratio(good) < LOOP_DUP_RATIO,
            "false loop: {} for {good}",
            duplicate_bigram_ratio(good)
        );
    }
}

#[test]
fn a_genuine_loop_is_refused() {
    let summary = "the same thing happened again in the same place with the same \
result the same thing happened again in the same place with the same result the \
same thing happened again in the same place";
    assert!(duplicate_bigram_ratio(summary) >= LOOP_DUP_RATIO);
    assert_eq!(accept_summary(summary, &[], None), SummaryVerdict::Looped);
}

// ------------------------------------------------------------- span block

#[test]
fn span_block_preserves_extractor_order_and_text() {
    let turns =
        ["The build failed with error[E0428]: duplicate definition of `Config` in src/config.rs."];
    let spans = spans_of(&turns);
    let block = span_block(spans.iter());
    for span in &spans {
        assert!(block.contains(&span.text), "span dropped: {}", span.text);
    }
    let positions: Vec<usize> = spans
        .iter()
        .map(|s| block.find(&s.text).expect("present"))
        .collect();
    let mut sorted = positions.clone();
    sorted.sort_unstable();
    assert_eq!(positions, sorted, "extractor order not preserved");
    assert!(
        !block.starts_with('\n'),
        "no leading separator on the first span"
    );
}

#[test]
fn span_block_is_empty_for_no_spans() {
    let empty: Vec<EvidenceSpan> = Vec::new();
    assert_eq!(span_block(empty.iter()), "");
}

#[test]
fn prompt_pins_the_single_placeholder_and_the_no_invention_rule() {
    assert_eq!(FLUENT_SUMMARY_PROMPT.matches("%s").count(), 1);
    assert!(FLUENT_SUMMARY_PROMPT.contains("EXACTLY"));
    assert!(FLUENT_SUMMARY_PROMPT.contains("Never invent"));
    assert!(FLUENT_SUMMARY_PROMPT.contains("Do not list spans"));
}

#[test]
fn version_is_pinned() {
    assert_eq!(FLUENT_SUMMARY_VERSION, "r6-fluent-v1");
}

// ------------------------------------------------------- metric behaviour

#[test]
fn fragment_density_is_zero_for_prose_and_one_for_a_token_list() {
    assert!(
        fragment_density("The build failed because the config was duplicated in the source tree.")
            < 0.1
    );
    assert!(fragment_density("a; b; c; d; e; f") >= 0.9);
}

#[test]
fn thresholds_are_the_measured_midpoint() {
    // Pins the two constants against the measured gap recorded in the module
    // docs: raw-prose max 0.571, span-concat min 0.605.
    assert!((FRAGMENT_DENSITY_LIMIT - 0.60).abs() < f64::EPSILON);
    assert_eq!(MIN_SEGMENTS_FOR_DENSITY, 8);
    assert!((MEDIAN_SEGMENT_LIMIT - 3.0).abs() < f64::EPSILON);
}
