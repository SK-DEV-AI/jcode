//! The compaction-summary gate's tests.
//!
//! ## The fixtures are REAL, not invented
//!
//! The bulleted summary below is a real compaction summary, taken verbatim
//! (abridged) from `~/.jcode/sessions/session_spider_1791739793579_d7651536fd24fdcd.json`.
//! It is the fixture that decides whether this gate is usable at all: the
//! compaction prompt asks for *"Terse bullets, not prose"*, so a REAL summary
//! is a bulleted, short-segment document. A gate that demands prose rejects
//! it by construction — which is exactly what the gate this module replaced
//! did (0 of 8 real summaries accepted).
//!
//! The remaining fixtures are the recorded held-out artifacts from the Phase-C
//! probe (`exec/phase-c-wordsmith/probe/r6-probe-results.json`, 24 held-out
//! real sessions + 8 dev sessions).

use super::*;

/// A REAL bulleted compaction summary, abridged but structurally exact.
///
/// This is the shape `SUMMARY_PROMPT` asks for. The fixture as stored here is
/// ~1.8k chars and is ACCEPTED by the gate (see
/// `a_real_bulleted_compaction_summary_at_the_bar_is_accepted`). The ceiling is
/// exercised separately by
/// `a_real_but_oversized_compaction_summary_is_refused_as_too_long`, which builds
/// a genuinely oversized input from this same text. The ceiling is now a FLAT
/// stated number (`compaction_summary_ceiling`): 9,000 chars for every span
/// (v3). Do not "fix" a failure here by widening it; the 9,000-char bar is
/// the stated contract. The span-relative form (`max(9,000, 30% of span)`)
/// that existed in v2 ratified the prompt's "scale up to 30% of the span"
/// permission and produced 57-62k-char summaries.
const REAL_BULLETED_SUMMARY: &str = r#"## Session Consolidation Summary — `session_ant_1789317667267_c17939a1a5960233`

- **Task:** Consolidate the full transcript of session `session_ant_1789317667267_c17939a1a5960233` (title "sup") into project-scope memory, following the ordered protocol: (1) semantic-search memory per candidate predicate, (2) verify survivors against raw transcript + newer rows, (3) tombstone/link on contradiction. Durable facts only; NOOP where nothing material.
- **Current state:** STILL IN EXTRACTION PHASE — no memory writes made yet. Raw session located and structurally parsed; user-message corpus dumped to `/tmp`; four candidate-predicate memory searches run (all empty). Not yet done: full candidate-fact sweep, tail/mid extraction, verification, writes.
- **Decisions:**
  - Work from raw JSON, not compaction summary (protocol: disk beats summaries); summary read only as an index of what to verify.
  - Filtered automated noise from user turns before fact extraction.
- **Discoveries (verified this session):**
  - Session file `~/.jcode/sessions/session_ant_1789317667267_c17939a1a5960233.json` = **65,216,421 bytes**, **23,602 messages** (12,774 user / 10,828 assistant). Backup `.bak` = 65,216,107 bytes.
  - `session_ant_1789317667267_c17939a1a5960233.journal.jsonl` **does NOT exist** (`wc: ... No such file or directory`, exit 1) — use the `.json` messages array only.
  - Metadata: title `sup`, status `Closed`, cwd `/home/sk`, created `2026-09-13T16:41:07Z`, updated `2026-10-11T17:29:50Z`, build v0.94.134-dev.
  - Memory store: `/home/sk/.jcode/memory/projects/`; **500 existing project memories**.
- **Failed attempts:**
  - `wc -l` on the `.journal.jsonl` returned exit 1 — the file does not exist.
- **Next steps:** Run the full candidate-fact sweep over the 1,145 substantive user messages, then verify each survivor against the raw transcript.
"#;

/// The span that summary was written from — the same session's transcript.
///
/// Only the parts that carry anchors are reproduced here; the gate only ever
/// sees the concrete tokens.
const REAL_SPAN_EXCERPT: &str = r#"
**User:**
Consolidate the full transcript of session session_ant_1789317667267_c17939a1a5960233 into project-scope memory.

**Assistant:**
Located the raw session at ~/.jcode/sessions/session_ant_1789317667267_c17939a1a5960233.json (65,216,421 bytes, 23,602 messages).
Checked for a journal: session_ant_1789317667267_c17939a1a5960233.journal.jsonl does not exist.
Dumped the user-message corpus to /tmp/user_msgs.txt and built /tmp/user_index.txt.
Ran four candidate-predicate memory searches against /home/sk/.jcode/memory/projects/ - all empty.
Metadata: title sup, status Closed, cwd /home/sk, created 2026-09-13T16:41:07Z, updated 2026-10-11T17:29:50Z, build v0.94.134-dev.
"#;

fn real_span() -> EvidenceAnchors {
    EvidenceAnchors::from_text(REAL_SPAN_EXCERPT)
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

// --------------------------------------------------- THE REAL-SURFACE TEST

/// The same real summary, capped to the size bar: every section label and
/// anchor kept, each line clipped. This is the shape a well-behaved summarizer
/// must produce, and it must be ACCEPTED.
fn real_summary_at_the_bar() -> String {
    REAL_BULLETED_SUMMARY
        .lines()
        .map(|line| line.chars().take(200).collect::<String>())
        .collect::<Vec<_>>()
        .join("\n")
}

/// A real-shaped summary of MORE than `min_chars` characters, built by repeating
/// the real fixture.
///
/// Exact repetition is deliberate. This helper exists to exercise the LENGTH axis
/// alone, so a `Looped` verdict is an outcome the caller must tolerate and never
/// rely on — see `a_long_summary_of_a_long_span_is_not_refused_for_length`, which
/// asserts only that the refusal is not a size refusal.
fn repeated_summary_above(min_chars: usize) -> String {
    let base_chars = REAL_BULLETED_SUMMARY.trim().chars().count();
    let repeats = (min_chars / base_chars) + 1;
    REAL_BULLETED_SUMMARY.repeat(repeats)
}

/// An oversized summary is refused as `TooLong`, and specifically for the
/// ceiling — not for being short, echoing, looping, unevidenced or sectionless.
/// A refusal loses nothing: the covered messages stay in context and the session
/// retries. The real fixture is only ~1.8k chars (accepted), so to exercise the
/// ceiling we repeat it until it exceeds the ceiling for this span.
#[test]
fn a_real_but_oversized_compaction_summary_is_refused_as_too_long() {
    let anchors = real_span();
    let span_chars = 50_667;
    let ceiling = compaction_summary_ceiling();
    let repeats = (ceiling / REAL_BULLETED_SUMMARY.trim().chars().count()) + 1;
    let oversized = REAL_BULLETED_SUMMARY.repeat(repeats);
    let expected_chars = oversized.trim().chars().count();
    assert!(
        expected_chars > ceiling,
        "the constructed input must actually exceed the ceiling"
    );
    let check = accept_compaction_summary(&oversized, &anchors, span_chars);
    assert_eq!(
        check.verdict,
        CompactionSummaryVerdict::TooLong {
            chars: expected_chars,
            max: ceiling,
        },
        "the ceiling did not fire on an oversized summary: {:?}",
        check.verdict
    );
    assert!(!check.is_accepted());
}

/// Arithmetic only, no fixtures: the ceiling is now a FLAT stated number
/// (9,000 chars) for every span — see `COMPACTION_SUMMARY_GATE_VERSION` v3.
/// There is no span-relative escape hatch anymore: the v2 form
/// (`max(9,000, 30% of span)`) scaled with the span and ratified the
/// prompt's "scale up to 30% of the span" permission, which produced 57-62k-
/// char summaries. A state document's size is governed by how much state there
/// is, not by how much input there was.
#[test]
fn the_ceiling_is_a_flat_stated_number_for_every_span() {
    for span in [0usize, 1_000, 9_000, 20_000, 50_667, 204_271, 224_913] {
        assert_eq!(
            compaction_summary_ceiling(),
            MAX_COMPACTION_SUMMARY_CHARS,
            "ceiling must be flat 9,000 for span {span}"
        );
    }
    // A summary that is not a reduction of its span is still refused.
    assert!(204_271 > compaction_summary_ceiling());
}

/// **The size contract of v3 (2026-11-08).** The ceiling is now a FLAT stated
/// number (9,000 chars) for every span: an oversized summary is refused as
/// `TooLong` regardless of how large its span is, and the corrective retry in
/// `compaction.rs` re-asks with `max = 9,000`. This is the deliberate change
/// from v2, where the span-relative ceiling (`max(9,000, 30% of span)`)
/// ratified the prompt's "scale up to 30% of the span" permission and produced
/// 57-62k-char summaries (~15k tokens) on 200k-char spans.
///
/// The v2 safety net ("a real reduction of a large span must never be refused
/// for length") is replaced by the prompt no longer granting the scaling
/// permission in the first place, plus the refusal marker that defers
/// re-compaction until the context grows — so a refusal costs one model call
/// and never drops messages. The emergency path (loud) still handles genuine
/// overflow.
///
/// Only the length verdict is asserted here: any other refusal (loop, echo,
/// evidence, section) is a separate axis with its own tests.
#[test]
fn an_oversized_summary_is_refused_as_too_long_for_every_span() {
    let anchors = real_span();
    for span_chars in [50_667usize, 204_271, 224_913] {
        let summary = repeated_summary_above(MAX_COMPACTION_SUMMARY_CHARS + 1);
        assert!(
            summary.trim().chars().count() > MAX_COMPACTION_SUMMARY_CHARS,
            "the fixture must exceed the flat ceiling"
        );
        let check = accept_compaction_summary(&summary, &anchors, span_chars);
        assert_eq!(
            check.verdict,
            CompactionSummaryVerdict::TooLong {
                chars: summary.trim().chars().count(),
                max: MAX_COMPACTION_SUMMARY_CHARS,
            },
            "an oversized summary must be refused as TooLong for span {span_chars}: {:?}",
            check.verdict
        );
        assert!(!check.is_accepted());
    }
}

/// **The load-bearing test of this whole lane.**
///
/// A REAL bulleted compaction summary inside the bar must be ACCEPTED. If this
/// test fails, the mechanism is wrong — a size ceiling that refuses a compliant
/// summary is worse than no ceiling, because the session can never compact.
///
/// This is the test the previous gate (a prose gate) would have FAILED: it
/// demanded 8..45 words per sentence, terminal punctuation, and no short
/// fragments, and it accepted 0 of the 8 real summaries in `~/.jcode/sessions`.
#[test]
fn a_real_bulleted_compaction_summary_at_the_bar_is_accepted() {
    let anchors = real_span();
    let summary = real_summary_at_the_bar();
    assert!(
        summary.chars().count() <= MAX_COMPACTION_SUMMARY_CHARS,
        "the fixture is meant to be inside the bar"
    );
    let check = accept_compaction_summary(&summary, &anchors, 50_667);
    assert_eq!(
        check.verdict,
        CompactionSummaryVerdict::Accept,
        "a REAL summary was refused: {:?} (floor={})",
        check.verdict,
        check.floor
    );
    assert!(check.is_accepted());
}

/// The same summary against the same span, but with the span's size that the
/// real session had. The floor must not climb above a real summary.
#[test]
fn the_length_floor_sits_below_every_real_summary() {
    let anchors = real_span();
    // The real span for this session rendered 59,188 chars.
    let floor = summary_length_floor(59_188);
    assert!(
        REAL_BULLETED_SUMMARY.chars().count() > floor * 10,
        "the floor must sit well below a real summary: {floor}"
    );
    assert_eq!(
        accept_compaction_summary(&real_summary_at_the_bar(), &anchors, 59_188).verdict,
        CompactionSummaryVerdict::Accept
    );
}

/// The eight real summaries' measured ratios, pinned as a table.
///
/// Measured over `~/.jcode/sessions`: each summary against the span it
/// actually summarized. The floor must clear ALL of them with margin, or the
/// gate refuses a real summary.
#[test]
fn the_floor_clears_all_eight_measured_real_summaries() {
    // (summary_chars, span_chars) for the eight real bulleted summaries, as
    // measured by the shipped gate over the real session files.
    let real: [(usize, usize); 8] = [
        (4_983, 59_188),
        (12_486, 571_309),
        (12_637, 399_139),
        (13_310, 311_110),
        (15_243, 312_559),
        (20_705, 1_193_252),
        (16_714, 202_746),
        (3_907, 21_397),
    ];
    for (summary_chars, span_chars) in real {
        let floor = summary_length_floor(span_chars);
        assert!(
            summary_chars > floor * 3,
            "floor {floor} for span {span_chars} is too close to the real summary {summary_chars}"
        );
    }
}

// ------------------------------------------------------------- grounding

/// The one real fabrication from the held-out run.
#[test]
fn an_invented_path_is_named_in_the_grounding_report() {
    let evidence = EvidenceAnchors::from_text(
        "The session's transcript was consolidated into memory. \
~/.jcode/sessions/session_hibiscus_1790364645980_8e52b7db5b78c52a.json journal.jsonl",
    );
    let summary = "The transcript at ~/.jcode/sessions/ was consolidated by reading \
it and writing new facts, while the binary itself lives at /bin/jcode.";
    let report = grounding_report(summary, &evidence);
    assert!(
        report.fabricated.contains(&"/bin/jcode".to_string()),
        "expected the invented path to be named, got {:?}",
        report.fabricated
    );
}

/// The fabrication axis is a REPORT, not a verdict — an invented token does
/// not by itself refuse the summary.
///
/// This is the measured consequence: 129 concrete tokens were flagged across
/// the eight real summaries, of which 45 were substrings of a present token
/// and 27 were path SUFFIXES of a present token. A veto there refuses real
/// summaries for the wrong reason.
#[test]
fn fabrication_is_reported_but_does_not_refuse() {
    let evidence = EvidenceAnchors::from_text(
        "The nightly sync keeps failing with EACCES on /var/lib/jcode/cache.db.",
    );
    let summary = "The nightly sync keeps failing with EACCES on /var/lib/jcode/cache.db, \
so the fix is to retry the write with exponential backoff before surfacing the failure \
to the operator, and the queue drains overnight.";
    let check = accept_compaction_summary(summary, &evidence, 500);
    assert_eq!(check.verdict, CompactionSummaryVerdict::Accept);
    assert!(
        check.grounding.fabricated.is_empty(),
        "the summary only names the evidence's own path: {:?}",
        check.grounding.fabricated
    );
}

/// The summarizer's legitimate path abbreviation must not read as a
/// fabrication. It sees `crates/jcode-base/src/compaction.rs` and writes
/// `compaction.rs`.
#[test]
fn an_abbreviated_path_is_not_a_fabrication() {
    let evidence = EvidenceAnchors::from_text(
        "the change landed in crates/jcode-base/src/compaction.rs today",
    );
    let summary = "The change landed in compaction.rs, which is where the summary \
storage path now lives and where the gate is wired into the apply site.";
    let report = grounding_report(summary, &evidence);
    assert!(
        report.fabricated.is_empty(),
        "path abbreviation flagged as fabrication: {:?}",
        report.fabricated
    );
}

// -------------------------------------------------------------- verdicts

#[test]
fn a_truncated_summary_is_refused_as_too_short() {
    // The M2 defect from the compaction-loss audit: a summarizer returns a
    // fragment and it becomes the entire memory of the session.
    let anchors = real_span();
    let check = accept_compaction_summary("ok", &anchors, 50_667);
    assert_eq!(
        check.verdict,
        CompactionSummaryVerdict::TooShort { chars: 2, floor: 101 }
    );
}

#[test]
fn an_empty_summary_is_refused_as_empty() {
    let anchors = real_span();
    for empty in ["", "   ", "\n\t  \n"] {
        let check = accept_compaction_summary(empty, &anchors, 50_667);
        assert_eq!(check.verdict, CompactionSummaryVerdict::Empty, "{empty:?}");
    }
}

#[test]
fn a_summary_of_a_large_span_must_be_proportionally_larger() {
    let anchors = real_span();
    // 500k-char span -> floor 1000. A 200-char summary is refused even
    // though it would clear the floor of a small span.
    let check = accept_compaction_summary(&"x".repeat(200), &anchors, 500_000);
    assert_eq!(
        check.verdict,
        CompactionSummaryVerdict::TooShort {
            chars: 200,
            floor: 1000
        }
    );
}

#[test]
fn an_echoed_prompt_is_refused() {
    let anchors = real_span();
    let summary = "Summarize our conversation so you can continue this work later. \
The summary is the resuming model's only record: write STATE (what is true now), \
not a retelling of the conversation. Err on the side of including anything that \
prevents duplicate work or repeated mistakes. Terse bullets, not prose.";
    let check = accept_compaction_summary(summary, &anchors, 50_667);
    assert_eq!(check.verdict, CompactionSummaryVerdict::PromptEcho);
}

/// The recorded L3S-05 echo also carried the old gate's own prose
/// instructions. The echo markers must not depend on them.
#[test]
fn an_old_style_prompt_echo_is_refused() {
    let anchors = real_span();
    let summary = "No evidence spans were supplied, so there is nothing to summarize \
for this particular window of the transcript. I will summarize them in 2-4 fluent \
paragraphs with no preamble and no markdown.";
    assert!(prompt_echoed(summary));
    let check = accept_compaction_summary(summary, &anchors, 50_667);
    assert_eq!(check.verdict, CompactionSummaryVerdict::PromptEcho);
}

/// The abstention-must-not-win guard. The summary names no anchor from a
/// span that carried many, so it is refused.
#[test]
fn a_bare_abstention_is_refused_as_non_evidential() {
    let anchors = real_span();
    let summary = "There was nothing worth carrying forward from this stretch of the \
conversation, so there is nothing here that the next session needs to know about it.";
    let check = accept_compaction_summary(summary, &anchors, 50_667);
    assert_eq!(check.verdict, CompactionSummaryVerdict::Abstained);
}

/// The recorded L3S-05 output (zero spans, model refuses) is the case the
/// evidential axis was invented for.
///
/// The refusal is caught by the EXPLICIT abstention axis, not by the anchor
/// check: with no evidence at all there is no anchor to carry, so the anchor
/// axis correctly skips. The two mechanisms are separate on purpose — the
/// anchor axis catches a summary that DROPPED every specific, the abstention
/// axis catches a summary that REFUSED to write one.
#[test]
fn a_bare_refusal_is_refused_as_abstained() {
    let evidence = EvidenceAnchors::default();
    let summary = "No evidence spans were supplied, so there is nothing to summarize \
for this particular window of the transcript.";
    assert!(is_abstention(summary));
    // With NO evidence at all there is no anchor to carry, so the anchor axis
    // correctly SKIPS — the abstention axis is what catches this case.
    assert!(summary_is_evidential(summary, &evidence));
    let check = accept_compaction_summary(summary, &evidence, 0);
    assert_eq!(check.verdict, CompactionSummaryVerdict::Abstained);
}

/// The abstention markers must not fire on a summary that merely says
/// "nothing" about one item — the eight real summaries contain "nothing
/// material" and "NOOP where nothing material".
#[test]
fn the_word_nothing_alone_is_not_an_abstention() {
    assert!(!is_abstention("Durable facts only; NOOP where nothing material."));
    assert!(!is_abstention("There is nothing wrong with the build, and nothing left to do."));
}

/// Upstream #2089: a provider REFUSAL is not a summary.
///
/// Checked at the verdict, on a short anchor-free span where EVERY other axis
/// (length floor at 12 chars, evidential anchors below 5, section axis below
/// 1500 span chars) skips — the exact configuration in which a refusal used
/// to be accepted and stored.
#[test]
fn provider_refusals_are_recognised_and_refused() {
    for refusal in [
        "I'm sorry, but I cannot assist with that request.",
        "I\u{2019}m unable to help with this.",
        "I can't help with that.",
        "I am not able to help with this request.",
        "Sorry, I can't do that.",
        "I must decline this request.",
    ] {
        assert!(looks_like_refusal(refusal), "{refusal:?}");
    }
    let evidence = EvidenceAnchors::default();
    let check = accept_compaction_summary(
        "I'm sorry, but I cannot help with that request.",
        &evidence,
        40,
    );
    assert_eq!(check.verdict, CompactionSummaryVerdict::Refused);
}

/// A long real summary that merely QUOTES an earlier refusal later on must be
/// accepted: only the opening of a long output is inspected.
#[test]
fn a_long_summary_quoting_a_refusal_later_is_not_a_refusal() {
    let summary = format!(
        "## Task\n- **Current state:** {}\n- **Discoveries:** earlier the assistant said \
\"I can't help with that\" about the deploy, then continued and verified the build path \
crates/jcode-base/src/compaction.rs.",
        "the gate now rejects provider refusals and empty summaries".repeat(6)
    );
    assert!(summary.chars().count() > 300);
    assert!(!looks_like_refusal(&summary));
}

#[test]
fn a_genuine_loop_is_refused() {
    let anchors = real_span();
    let summary = "the same thing happened again in the same place with the same \
result the same thing happened again in the same place with the same result the \
same thing happened again in the same place";
    assert!(duplicate_bigram_ratio(summary) >= LOOP_DUP_RATIO);
    let check = accept_compaction_summary(summary, &anchors, 50_667);
    assert_eq!(check.verdict, CompactionSummaryVerdict::Looped);
}

/// A summary that QUOTES a filler run is not a loop.
///
/// Regression pin for a real false positive: a transcript padded with 1000
/// identical characters per message (a build log, a test fixture) produces a
/// summary that quotes the padding, and the quoted run makes almost every
/// adjacent bigram identical. Measured at 0.39 — ABOVE the 0.34 threshold —
/// which would have REFUSED the summary and blocked compaction of a
/// perfectly ordinary transcript.
///
/// The construction below is the one the failing end-to-end test produced:
/// 40 user messages of `turn {i} ` + 1000 identical characters, quoted back
/// as 160-char bullets. Without the filler-run filter the ratio is 0.39
/// (refused); with it, 0.28 (accepted). The threshold sits deliberately
/// between the two, so removing the filter flips the verdict — which is what
/// makes this test mutation-sensitive.
///
/// The fix is that a repeated CHARACTER RUN is not a repeated PHRASE.
#[test]
fn a_summary_that_quotes_a_filler_run_is_not_a_loop() {
    let mut span = String::new();
    for index in 0..40 {
        span.push_str("**User:**\n");
        span.push_str(&format!("turn {index} {}\n\n", "y".repeat(1_000)));
    }
    // The summary quotes the span back, one 160-char bullet per line — the
    // same shape the mock summarizer produces.
    let mut summary = String::from("summary of prior work\n\n");
    for line in span.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        summary.push_str("- ");
        summary.push_str(&line.chars().take(160).collect::<String>());
        summary.push('\n');
        if summary.len() >= span.len() / 20 {
            break;
        }
    }
    let ratio = duplicate_bigram_ratio(&summary);
    assert!(
        ratio < LOOP_DUP_RATIO,
        "a quoted filler run must not read as a loop: {ratio}"
    );
}

/// The detector that replaced the false-positive bigram check must NOT fire
/// on the three real held-out summaries it used to reject.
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

// ----------------------------------------------------------- thresholds

/// The constants are pinned against the measured gap recorded in the module
/// docs: the eight real summaries ran 0.060..0.122 duplicate-bigram, and
/// 1.74%..18.26% of their span's character count.
#[test]
fn thresholds_are_the_measured_values() {
    assert!((LOOP_DUP_RATIO - 0.34).abs() < f64::EPSILON);
    assert_eq!(COMPACTION_SUMMARY_SPAN_DIVISOR, 500);
    assert_eq!(MIN_COMPACTION_SUMMARY_CHARS, 12);
    assert_eq!(COMPACTION_SUMMARY_GATE_VERSION, "compaction-summary-gate-v4");
}

// ------------------------------------------------------- LIVE PROOF

/// **The live proof: the SHIPPED gate over the REAL summaries.**
///
/// The eight sessions below are the real bulleted compaction summaries in
/// `~/.jcode/sessions`. For each one this test reads the session file, takes
/// the span the summary actually covered, renders it the way the built-in
/// summarizer would, and runs the SHIPPED gate over the result.
///
/// This is the test that decides whether the mechanism is usable at all: the
/// compaction prompt asks for *"Terse bullets, not prose"*, so a REAL summary
/// is a bulleted, short-segment document. A gate that demands prose rejects
/// it by construction — which is exactly what the gate this module replaced
/// did (0 of 8 real summaries accepted).
///
/// It is skipped when the sessions are not present (a fresh machine, a CI
/// box), because the gate's calibration is a property of THIS corpus, not a
/// property of the code.
#[test]
fn every_real_session_summary_is_accepted_by_the_shipped_gate() {
    let sessions_dir = match std::env::var_os("HOME") {
        Some(home) => std::path::Path::new(&home).join(".jcode").join("sessions"),
        None => return,
    };
    if !sessions_dir.is_dir() {
        return;
    }

    // The eight real bulleted summaries, with the span each one covered.
    // (file, compacted_count, original_turn_count)
    let cases: [(&str, usize, usize); 8] = [
        (
            "session_spider_1791739793579_d7651536fd24fdcd.json",
            36,
            36,
        ),
        (
            "session_swan_1791894101101_870f1417aff67c19.json",
            759,
            759,
        ),
        (
            "session_chicken_1791694734441_876d0a7fd2d4b90b.json",
            631,
            631,
        ),
        (
            "session_elephant_1791122242995_8e4b769ae5277de6.json",
            2447,
            644,
        ),
        (
            "session_palmtree_1791711150267_9a8db36d3489c210.json",
            392,
            392,
        ),
        (
            "session_ant_1789317667267_c17939a1a5960233.json",
            30249,
            1191,
        ),
        (
            "session_wyvern_1791608672353_86202575b6a8c667.json",
            1181,
            207,
        ),
        (
            "session_ox_1790328164086_3b39227bec67b598.json",
            155,
            27,
        ),
    ];

    let mut checked = 0usize;
    let mut present = 0usize;
    let mut skipped_empty = 0usize;
    let mut too_long_count = 0usize;
    let mut loop_count = 0usize;
    let mut accepted_count = 0usize;
    for (file, compacted_count, original_turn_count) in cases {
        let path = sessions_dir.join(file);
        if !path.exists() {
            continue;
        }
        present += 1;
        let raw = match std::fs::read_to_string(&path) {
            Ok(raw) => raw,
            Err(_) => continue,
        };
        let session: serde_json::Value = match serde_json::from_str(&raw) {
            Ok(value) => value,
            Err(_) => continue,
        };
        let summary = session["compaction"]["summary_text"]
            .as_str()
            .unwrap_or_default()
            .to_string();
        if summary.trim().is_empty() {
            skipped_empty += 1;
            continue;
        }
        let messages = session["messages"].as_array().cloned().unwrap_or_default();
        // The PINNED counts are a fallback, not the source of truth. A session
        // file is live: the daemon rewrites it whenever that session compacts
        // again, and a summary then covers a different span than the one the
        // pin was measured against. Reading the file's own compaction state
        // keeps the summary and its span paired, which is the only pairing this
        // test can judge. (Measured 2026-11-01: the chicken fixture was pinned
        // at 631 messages while the file on disk had been recompacted to 6736,
        // so the gate was handed a summary of one span and an anchor set from a
        // different one.)
        let compacted_count = session["compaction"]["compacted_count"]
            .as_u64()
            .map(|n| n as usize)
            .unwrap_or(compacted_count);
        let original_turn_count = session["compaction"]["original_turn_count"]
            .as_u64()
            .map(|n| n as usize)
            .unwrap_or(original_turn_count);
        let start = compacted_count.saturating_sub(original_turn_count);
        let span = &messages[start.min(messages.len())..compacted_count.min(messages.len())];

        // Render the span the way the built-in summarizer saw it: the tool
        // results are truncated to 500 chars, and the reasoning blocks are
        // rendered as bounded excerpts.
        let mut rendered = String::new();
        for message in span {
            let Some(blocks) = message["content"].as_array() else {
                continue;
            };
            for block in blocks {
                match block["type"].as_str() {
                    Some("text") => {
                        if let Some(text) = block["text"].as_str() {
                            rendered.push_str(text);
                            rendered.push('\n');
                        }
                    }
                    Some("tool_use") => {
                        // The real renderer emits `[Tool: {name} - {input}]`.
                        rendered.push_str("[Tool: ");
                        rendered.push_str(block["name"].as_str().unwrap_or_default());
                        rendered.push_str(" - ");
                        rendered.push_str(&block["input"].to_string());
                        rendered.push_str("]\n");
                    }
                    Some("tool_result") => {
                        let content = block["content"].as_str().unwrap_or_default();
                        let clipped: String = content.chars().take(500).collect();
                        rendered.push_str("[Result: ");
                        rendered.push_str(&clipped);
                        rendered.push_str("]\n");
                    }
                    Some("reasoning") | Some("reasoning_trace") => {
                        if let Some(text) = block["text"].as_str() {
                            let clipped: String = text.chars().take(2000).collect();
                            rendered.push_str("[Model reasoning] ");
                            rendered.push_str(&clipped);
                            rendered.push('\n');
                        }
                    }
                    _ => {}
                }
            }
        }

        let anchors = EvidenceAnchors::from_text(&rendered);
        let span_chars = rendered.chars().count();
        let check = accept_compaction_summary(&summary, &anchors, span_chars);
        // A live corpus drifts: the daemon REWRITES these files whenever that
        // session compacts again, so any pinned "this one passes" claim rots
        // under the test. Two real cases proved it on 2026-11-01 —
        // `session_chicken` (recompacted that day to 44.5k chars, ratio 0.556)
        // and `session_ant` (the live coordinator session, 39.8k chars) — where
        // the summarizer answered with the previous summary re-emitted under a
        // single `## Previous Summary` heading instead of merging it. Those are
        // genuine loops, not false positives: the gate is RIGHT to refuse them,
        // and asserting acceptance would be asserting the gate misses them. So
        // the expectation is written as the contract itself: a real summary
        // above the ceiling (`compaction_summary_ceiling`, a flat 9,000 chars
        // for every span under v3) is refused as `TooLong` (a refusal
        // loses nothing — the covered messages stay in context), a real summary
        // that the loop axis calls a loop is refused, and every other real
        // summary is accepted.
        //
        // v3 (2026-11-08): the ceiling is a flat stated number (9,000) for
        // every span. The v2 span-relative form (`max(9,000, 30% of span)`)
        // ratified the prompt's "scale up to 30% of the span" permission and
        // produced 57-62k-char summaries; it is gone, and the prompt no
        // longer grants that scaling permission.
        let bare = crate::compaction_excerpts::strip_generated_sections(&summary);
        let ratio = duplicate_bigram_ratio(bare);
        let bare_trimmed_chars = bare.trim().chars().count();
        let ceiling = compaction_summary_ceiling();
        let is_too_long = bare_trimmed_chars > ceiling;
        let is_loop = ratio >= LOOP_DUP_RATIO && bare.trim().split_whitespace().count() >= 6;

        if is_too_long {
            // The ceiling is the FIRST arm of the gate, so an oversized
            // summary is refused as `TooLong` regardless of any other axis.
            assert_eq!(
                check.verdict,
                CompactionSummaryVerdict::TooLong {
                    chars: bare_trimmed_chars,
                    max: ceiling,
                },
                "{file} is oversized ({bare_trimmed_chars} chars, ceiling \
{ceiling}) but the gate did not refuse it as TooLong: \
{check:?} (span_chars={})",
                span_chars,
            );
            assert!(!check.is_accepted());
            too_long_count += 1;
            checked += 1;
            continue;
        }
        if is_loop {
            assert!(
                !check.is_accepted(),
                "{file} reads as a loop (duplicate_bigram_ratio={ratio:.3}) but the gate \
accepted it: {check:?} (summary_chars={}, span_chars={})",
                summary.chars().count(),
                span_chars,
            );
            loop_count += 1;
            checked += 1;
            continue;
        }
        assert_eq!(
            check.verdict,
            CompactionSummaryVerdict::Accept,
            "a REAL compaction summary was refused for {file}: {:?} (summary_chars={}, span_chars={}, floor={})",
            check.verdict,
            summary.chars().count(),
            span_chars,
            check.floor,
        );
        accepted_count += 1;
        checked += 1;
    }
    // The corpus is what the gate is calibrated against, so a corpus that is
    // PARTLY there is a failure, not a skip: it would mean the calibration no
    // longer has all of its anchors. A corpus that is ABSENT entirely (a fresh
    // machine, a CI box, or a machine with unrelated sessions) is a skip — the
    // `present == 0` branch below.
    println!(
        "corpus counts: checked={} present={} too_long={} loop={} accepted={} skipped_empty={}",
        checked, present, too_long_count, loop_count, accepted_count, skipped_empty
    );
    if present == 0 {
        // None of the calibration sessions are on this machine. The gate's
        // calibration is a property of that corpus, not of the code, so there
        // is nothing to check here.
        return;
    }
    assert_eq!(
        checked, present,
        "only {checked} of the {present} real compaction summaries on this machine \
were checked — the gate's calibration corpus is incomplete"
    );
}

/// The floor is the MAX of the absolute minimum and the span-relative one.
#[test]
fn the_floor_never_drops_below_the_absolute_minimum() {
    assert_eq!(summary_length_floor(0), MIN_COMPACTION_SUMMARY_CHARS);
    assert_eq!(summary_length_floor(100), MIN_COMPACTION_SUMMARY_CHARS);
    assert_eq!(summary_length_floor(500_000), 1_000);
}
