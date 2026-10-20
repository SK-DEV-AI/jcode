//! Tests for the crash-recovery COPY (`crates/jcode-base/src/session/crash.rs`).
//!
//! ## The defect these pin
//!
//! The recovery copy truncates tool payloads to 2 KB so a 40 MB tool result
//! does not bloat the copy. It used to do that with `String::truncate`, which
//! **PANICS** when the byte at the cut offset is not a UTF-8 character
//! boundary. A 3-byte CJK payload (or any multi-byte text) hits this exactly:
//!
//! ```text
//! "a".repeat(2047) + "世"   ->  byte 2048 is the MIDDLE of "世"
//! ```
//!
//! so **a session with a multi-byte tool result could panic the whole
//! crash-recovery path** — the one path that runs when things have already
//! gone wrong.
//!
//! The Ctrl+R (`/fix`) recovery copy in the TUI
//! (`crates/jcode-tui/src/tui/app/conversation_state.rs`, commit `ab13e595f`)
//! already used the char-boundary-safe `crate::util::truncate_str` and
//! deliberately did NOT fix the base, because `jcode-base` was off-limits to
//! that lane. These tests pin the base to the SAME helper, so both recovery
//! copies of the same session agree byte for byte.
//!
//! ## What is proven
//!
//! 1. A multi-byte tool result that crosses the 2 KB boundary does NOT panic,
//!    and the truncated result is valid UTF-8.
//! 2. The truncated result is at most the cap, and for ASCII it is
//!    BYTE-IDENTICAL to the old `String::truncate` behaviour (this is a pure
//!    panic fix, not a behaviour change).
//! 3. NO other `String::truncate` site is left in `crash.rs`.
//! 4. The recovery copy still keeps the same block kinds as before
//!    (Text / ToolUse / ToolResult / ToolReference / ReasoningTrace) and the
//!    same dropped-count logging.

use super::*;
use std::path::PathBuf;

/// The exact 2 KB cap the recovery copy uses
/// (`RECOVERY_BLOCK_MAX_CHARS` in `crates/jcode-base/src/session/crash.rs`).
const RECOVERY_BLOCK_MAX_CHARS: usize = 2 * 1024;

/// The marker the recovery copy appends to a truncated tool result.
const TRUNCATION_MARKER: &str = "... [truncated in the recovery copy]";

/// A stable name for each `ContentBlock` variant, so the kept/dropped sets can
/// be compared without depending on the block payloads.
fn block_kind(block: &ContentBlock) -> &'static str {
    match block {
        ContentBlock::Text { .. } => "text",
        ContentBlock::Reasoning { .. } => "reasoning",
        ContentBlock::ReasoningTrace { .. } => "reasoning_trace",
        ContentBlock::AnthropicThinking { .. } => "anthropic_thinking",
        ContentBlock::OpenAIReasoning { .. } => "openai_reasoning",
        ContentBlock::ToolUse { .. } => "tool_use",
        ContentBlock::ToolResult { .. } => "tool_result",
        ContentBlock::Image { .. } => "image",
        ContentBlock::OpenAICompaction { .. } => "openai_compaction",
        ContentBlock::ToolReference { .. } => "tool_reference",
        ContentBlock::ProviderNative { .. } => "provider_native",
    }
}

/// Every block of a session, flattened, in order.
fn blocks_of(session: &Session) -> Vec<ContentBlock> {
    session
        .messages
        .iter()
        .flat_map(|message| message.content.iter().cloned())
        .collect()
}

/// The set of block kinds a session holds.
fn block_kinds(session: &Session) -> std::collections::BTreeSet<&'static str> {
    blocks_of(session)
        .iter()
        .map(block_kind)
        .collect::<std::collections::BTreeSet<_>>()
}

/// A tool-result block with the given payload.
fn tool_result_block(id: &str, content: &str) -> ContentBlock {
    ContentBlock::ToolResult {
        tool_use_id: id.to_string(),
        content: content.to_string(),
        is_error: None,
    }
}

/// Build a payload whose multi-byte character STARTS at `char_start` (in
/// bytes) and therefore STRADDLES the 2 KB cut offset.
///
/// For a 3-byte character, `char_start` in `{2046, 2047}` puts byte 2048
/// inside the character — exactly the shape that made `String::truncate(2048)`
/// panic.
fn payload_with_char_at(char_start: usize, ch: char) -> String {
    let mut payload = "a".repeat(char_start);
    payload.push(ch);
    payload.push_str(&"z".repeat(64));
    payload
}

/// Run the crash-recovery copy over `session` and return the copied session.
///
/// The base copy is `recover_loaded_crashed_sessions`, the private function
/// behind `recover_crashed_sessions` / `recover_crashed_sessions_by_ids`.
fn run_recovery_copy(session: Session) -> Session {
    let ids =
        recover_loaded_crashed_sessions(vec![session]).expect("the recovery copy is produced");
    assert_eq!(ids.len(), 1, "exactly one recovery copy");
    Session::load(&ids[0]).expect("the recovery copy loads back")
}

/// A source session carrying the given blocks.
fn source_session(id: &str, blocks: Vec<ContentBlock>) -> Session {
    let mut session = Session::create_with_id(id.to_string(), None, Some("utf8 copy".to_string()));
    session.add_message(Role::User, blocks);
    session
}

// ---------------------------------------------------------------------------
// Requirement 1: a multi-byte tool result crossing the 2 KB boundary must NOT
// panic, and the truncated result must be valid UTF-8.
// ---------------------------------------------------------------------------

#[test]
fn recovery_copy_does_not_panic_on_a_multibyte_tool_result() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    // A 3-byte CJK character that STRADDLES the cut offset: byte 2048 is the
    // middle of it. `String::truncate(2048)` panics on exactly this shape.
    let payload = payload_with_char_at(2047, '世');
    assert!(
        !payload.is_char_boundary(RECOVERY_BLOCK_MAX_CHARS),
        "PRECONDITION: byte {} must not be a char boundary, otherwise the old \
`String::truncate` would not have panicked and this test proves nothing",
        RECOVERY_BLOCK_MAX_CHARS
    );

    let source = source_session(
        "session_utf8_recovery_multibyte",
        vec![tool_result_block("call_utf8_1", &payload)],
    );

    // RED against the old code: this PANICS (byte 2048 is mid-character).
    let copy = run_recovery_copy(source);

    let result = blocks_of(&copy)
        .into_iter()
        .find_map(|block| match block {
            ContentBlock::ToolResult { content, .. } => Some(content),
            _ => None,
        })
        .expect("the tool result survives the copy");

    assert!(
        std::str::from_utf8(result.as_bytes()).is_ok(),
        "the copied tool result must be valid UTF-8"
    );
    assert!(
        result.ends_with(TRUNCATION_MARKER),
        "the truncated tool result must carry the marker: {result:?}"
    );
    // The cut lands on the last valid boundary at or before 2048: the CJK
    // character starts at byte 2047, so it does not fit and is dropped whole.
    assert_eq!(
        result,
        format!("{}{}", "a".repeat(2047), TRUNCATION_MARKER),
        "the copy must cut at the last valid char boundary at or before the cap"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn recovery_copy_does_not_panic_for_any_multibyte_boundary_alignment() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    // Every alignment of a 3-byte CJK character and a 4-byte emoji that puts
    // the cut offset INSIDE the character. The old code panicked on all of
    // them; the new code must cut at the previous boundary.
    for (index, (ch, char_start)) in [
        ('世', 2046usize),
        ('世', 2047),
        ('🦀', 2045),
        ('🦀', 2046),
        ('🦀', 2047),
    ]
    .into_iter()
    .enumerate()
    {
        let payload = payload_with_char_at(char_start, ch);
        assert!(
            !payload.is_char_boundary(RECOVERY_BLOCK_MAX_CHARS),
            "PRECONDITION for {ch:?}@{char_start}: byte {RECOVERY_BLOCK_MAX_CHARS} \
must be inside the character"
        );

        let source = source_session(
            &format!("session_utf8_recovery_align_{index}"),
            vec![tool_result_block("call_utf8_align", &payload)],
        );

        // RED against the old code.
        let copy = run_recovery_copy(source);

        let result = blocks_of(&copy)
            .into_iter()
            .find_map(|block| match block {
                ContentBlock::ToolResult { content, .. } => Some(content),
                _ => None,
            })
            .expect("the tool result survives the copy");

        assert!(
            std::str::from_utf8(result.as_bytes()).is_ok(),
            "{ch:?}@{char_start}: the copied tool result must be valid UTF-8"
        );
        assert!(
            result.ends_with(TRUNCATION_MARKER),
            "{ch:?}@{char_start}: the truncated tool result must carry the marker"
        );
        // The kept prefix is the payload up to the character that straddles
        // the cut — i.e. `char_start` ASCII bytes.
        assert_eq!(
            result,
            format!("{}{}", "a".repeat(char_start), TRUNCATION_MARKER),
            "{ch:?}@{char_start}: the copy must cut at the last valid char boundary"
        );
    }

    crate::env::remove_var("JCODE_HOME");
}

// ---------------------------------------------------------------------------
// Requirement 2: the truncated result is AT MOST the cap, and for ASCII it is
// BYTE-IDENTICAL to the old `String::truncate` behaviour.
// ---------------------------------------------------------------------------

#[test]
fn recovery_copy_truncation_is_byte_identical_to_the_old_behaviour_for_ascii() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    let payload = "R".repeat(64 * 1024);
    let source = source_session(
        "session_utf8_recovery_ascii",
        vec![tool_result_block("call_utf8_ascii", &payload)],
    );

    let copy = run_recovery_copy(source);

    let result = blocks_of(&copy)
        .into_iter()
        .find_map(|block| match block {
            ContentBlock::ToolResult { content, .. } => Some(content),
            _ => None,
        })
        .expect("the tool result survives the copy");

    // The OLD behaviour, spelled out: `content.truncate(2048)` then the
    // marker. For ASCII every byte offset is a char boundary, so the new
    // char-boundary-safe cut MUST land on the same bytes.
    let mut old = payload.clone();
    old.truncate(RECOVERY_BLOCK_MAX_CHARS);
    old.push_str(TRUNCATION_MARKER);

    assert_eq!(
        result, old,
        "for an ASCII payload the recovery copy must be BYTE-IDENTICAL to the \
old `String::truncate` behaviour — this is a pure panic fix, not a behaviour change"
    );
    assert_eq!(
        result.len(),
        RECOVERY_BLOCK_MAX_CHARS + TRUNCATION_MARKER.len(),
        "the truncated payload must be exactly the cap plus the marker"
    );
    assert!(
        result.len() <= RECOVERY_BLOCK_MAX_CHARS + TRUNCATION_MARKER.len(),
        "the truncated payload must stay at most the cap plus the marker"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn recovery_copy_truncation_never_exceeds_the_cap() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    for (index, payload) in [
        "a".repeat(4096),
        "a".repeat(2049),
        "a".repeat(2048),
        "a".repeat(2047),
        payload_with_char_at(2047, '世'),
        payload_with_char_at(2046, '世'),
        payload_with_char_at(2047, '🦀'),
        "世".repeat(4096),
    ]
    .into_iter()
    .enumerate()
    {
        let source = source_session(
            &format!("session_utf8_recovery_cap_{index}"),
            vec![tool_result_block("call_utf8_cap", &payload)],
        );

        let copy = run_recovery_copy(source);

        let result = blocks_of(&copy)
            .into_iter()
            .find_map(|block| match block {
                ContentBlock::ToolResult { content, .. } => Some(content),
                _ => None,
            })
            .expect("the tool result survives the copy");

        if payload.len() > RECOVERY_BLOCK_MAX_CHARS {
            let kept = result
                .strip_suffix(TRUNCATION_MARKER)
                .expect("an over-cap payload is truncated and marked");
            assert!(
                kept.len() <= RECOVERY_BLOCK_MAX_CHARS,
                "the kept prefix must be at most the cap, got {} bytes",
                kept.len()
            );
            assert!(
                std::str::from_utf8(kept.as_bytes()).is_ok(),
                "the kept prefix must be valid UTF-8"
            );
        } else {
            // At or below the cap the payload is copied whole.
            assert_eq!(
                result, payload,
                "a payload at or below the cap must be copied whole"
            );
        }
    }

    crate::env::remove_var("JCODE_HOME");
}

// ---------------------------------------------------------------------------
// Requirement 3: NO other `String::truncate` site is left in `crash.rs`.
// ---------------------------------------------------------------------------

#[test]
fn crash_rs_has_no_unsafe_string_truncate_sites_left() {
    // The `.truncate(` sites that are still in `crash.rs`, each with the
    // reason it cannot panic. A NEW `.truncate(` call that is not on this
    // list fails this test, so the next `String::truncate` cannot land
    // unnoticed.
    const SAFE_SITES: &[&str] = &[
        // A `Vec<StoredMessage>` length cut — not a `String`.
        "stale.messages.truncate(1);",
    ];

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/session/crash.rs");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));

    let sites: Vec<String> = source
        .lines()
        .filter(|line| line.contains(".truncate("))
        .map(|line| line.trim().to_string())
        .collect();

    assert_eq!(
        sites, SAFE_SITES,
        "every `.truncate(` site in `crash.rs` must be on the allow-list of \
provably-safe sites (a `Vec` length cut). A `String::truncate` panics when \
the cut offset is not a UTF-8 char boundary."
    );

    // And explicitly: the old, panicking call must be gone.
    assert!(
        !source.contains("content.truncate(RECOVERY_BLOCK_MAX_CHARS)"),
        "the panicking `content.truncate(RECOVERY_BLOCK_MAX_CHARS)` must be gone"
    );
}

// ---------------------------------------------------------------------------
// Requirement 4: the recovery copy still keeps the same block kinds as before
// (Text / ToolUse / ToolResult / ToolReference / ReasoningTrace) and the same
// dropped-count logging.
// ---------------------------------------------------------------------------

#[test]
fn recovery_copy_keeps_the_same_block_kinds_and_drops_the_rest() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    let source = source_session(
        "session_utf8_recovery_kinds",
        vec![
            ContentBlock::Text {
                text: "hello".to_string(),
                cache_control: None,
            },
            ContentBlock::ToolUse {
                id: "call_kinds_1".to_string(),
                name: "read_file".to_string(),
                input: serde_json::json!({"path": "x"}),
                thought_signature: None,
            },
            tool_result_block("call_kinds_1", "result"),
            ContentBlock::ToolReference {
                tool_use_id: "call_kinds_1".to_string(),
                tool_name: "read_file".to_string(),
            },
            ContentBlock::ReasoningTrace {
                text: "thinking".to_string(),
            },
            // Provider-bound / bulk blocks: these are the DROPPED ones.
            ContentBlock::Image {
                media_type: "image/png".to_string(),
                data: "AAAA".to_string(),
            },
            ContentBlock::AnthropicThinking {
                thinking: "signed".to_string(),
                signature: "sig".to_string(),
            },
        ],
    );

    let copy = run_recovery_copy(source);

    let kinds = block_kinds(&copy);
    for kept in [
        "text",
        "tool_use",
        "tool_result",
        "tool_reference",
        "reasoning_trace",
    ] {
        assert!(
            kinds.contains(kept),
            "the recovery copy must keep the `{kept}` block; kept: {kinds:?}"
        );
    }
    for dropped in ["image", "anthropic_thinking"] {
        assert!(
            !kinds.contains(dropped),
            "the recovery copy must drop the `{dropped}` block; kept: {kinds:?}"
        );
    }

    crate::env::remove_var("JCODE_HOME");
}

// ---------------------------------------------------------------------------
// Requirement 5: the TUI path and the base path now AGREE EXACTLY.
//
// The Ctrl+R (`/fix`) recovery copy in the TUI
// (`crates/jcode-tui/src/tui/app/conversation_state.rs`) is a hand-rolled
// duplicate of this keep-list. These tests pin the two together so the two
// recovery copies of the same session can never disagree.
// ---------------------------------------------------------------------------

/// The Ctrl+R recovery copy's algorithm, transcribed line for line from
/// `crates/jcode-tui/src/tui/app/conversation_state.rs`.
///
/// It is a REFERENCE, not a second implementation: the point is to assert the
/// base produces byte-identical blocks.
fn tui_reference_copy(blocks: Vec<ContentBlock>) -> Vec<ContentBlock> {
    const RECOVERY_BLOCK_MAX_CHARS: usize = 2 * 1024;
    let mut kept: Vec<ContentBlock> = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { .. } => kept.push(block),
            ContentBlock::ToolUse {
                id,
                name,
                input,
                thought_signature,
            } => {
                let mut input = input;
                if input.to_string().len() > RECOVERY_BLOCK_MAX_CHARS {
                    input = serde_json::json!({
                        "truncated": true,
                        "reason": "tool input exceeded the recovery copy limit",
                        "original_bytes": input.to_string().len(),
                    });
                }
                kept.push(ContentBlock::ToolUse {
                    id,
                    name,
                    input,
                    thought_signature,
                });
            }
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                is_error,
            } => {
                let mut content = content;
                if content.len() > RECOVERY_BLOCK_MAX_CHARS {
                    content =
                        crate::util::truncate_str(&content, RECOVERY_BLOCK_MAX_CHARS).to_string();
                    content.push_str("... [truncated in the recovery copy]");
                }
                kept.push(ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    is_error,
                });
            }
            ContentBlock::ToolReference { .. } => kept.push(block),
            ContentBlock::ReasoningTrace { .. } => kept.push(block),
            _ => {}
        }
    }
    kept
}

#[test]
fn the_base_copy_and_the_tui_copy_produce_identical_blocks() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path().join("sessions")).expect("sessions dir");

    let blocks = vec![
        ContentBlock::Text {
            text: "hello".to_string(),
            cache_control: None,
        },
        ContentBlock::ToolUse {
            id: "call_parity_1".to_string(),
            name: "read_file".to_string(),
            input: serde_json::json!({"path": "x"}),
            thought_signature: None,
        },
        ContentBlock::ToolUse {
            id: "call_parity_2".to_string(),
            name: "write_file".to_string(),
            input: serde_json::json!({"blob": "I".repeat(64 * 1024)}),
            thought_signature: None,
        },
        tool_result_block("call_parity_1", &"R".repeat(64 * 1024)),
        // The multi-byte case the base used to PANIC on.
        tool_result_block("call_parity_3", &payload_with_char_at(2047, '世')),
        tool_result_block("call_parity_4", &"🦀".repeat(2048)),
        ContentBlock::ToolReference {
            tool_use_id: "call_parity_1".to_string(),
            tool_name: "read_file".to_string(),
        },
        ContentBlock::ReasoningTrace {
            text: "thinking".to_string(),
        },
        // Dropped by BOTH paths.
        ContentBlock::Image {
            media_type: "image/png".to_string(),
            data: "AAAA".to_string(),
        },
        ContentBlock::AnthropicThinking {
            thinking: "signed".to_string(),
            signature: "sig".to_string(),
        },
    ];

    let source = source_session("session_utf8_recovery_parity", blocks.clone());
    let copy = run_recovery_copy(source);

    // The base copy prepends a recovery header; the transcript follows.
    assert!(
        copy.messages.len() > 1,
        "the recovery copy is expected to carry a recovery header plus the transcript"
    );
    let base_blocks: Vec<ContentBlock> = copy.messages[1..]
        .iter()
        .flat_map(|message| message.content.iter().cloned())
        .collect();

    let tui_blocks = tui_reference_copy(blocks);

    assert_eq!(
        base_blocks.len(),
        tui_blocks.len(),
        "the base copy and the TUI copy kept a different NUMBER of blocks"
    );
    for (index, (base_block, tui_block)) in base_blocks.iter().zip(tui_blocks.iter()).enumerate() {
        assert_eq!(
            block_kind(base_block),
            block_kind(tui_block),
            "block {index} differs between the base copy and the TUI copy"
        );
        assert_eq!(
            serde_json::to_value(base_block).expect("serialize base block"),
            serde_json::to_value(tui_block).expect("serialize tui block"),
            "block {index} differs in CONTENT between the base copy and the TUI copy"
        );
    }
}

#[test]
fn the_base_and_the_tui_call_the_same_truncation_helper() {
    // The base calls `crate::util::truncate_str`; the TUI calls
    // `crate::util::truncate_str` too, but its `crate::util` resolves through
    // `jcode-app-core` -> `jcode-base::util` -> `jcode_core::util`. Prove the
    // two are literally the SAME function, so the two recovery copies cannot
    // drift apart in how they cut a payload.
    assert!(
        std::ptr::fn_addr_eq(
            crate::util::truncate_str as fn(&str, usize) -> &str,
            jcode_core::util::truncate_str as fn(&str, usize) -> &str,
        ),
        "`jcode_base::util::truncate_str` and `jcode_core::util::truncate_str` \
must be the SAME function, or the base copy and the TUI copy can drift"
    );
}

#[test]
fn recovery_copy_reports_the_dropped_block_count() {
    // The dropped-count log line, field for field:
    //   phase=recovery_copy_blocks_dropped, session_id, source_session_id,
    //   dropped_blocks, note
    let fields = recovery_copy_dropped_log_fields("session_recovery_new", "session_original", 2);
    let map: std::collections::BTreeMap<String, String> = fields.into_iter().collect();

    assert_eq!(
        map.get("phase").map(String::as_str),
        Some("recovery_copy_blocks_dropped"),
        "the phase marker must match the TUI recovery copy \
(`crates/jcode-tui/src/tui/app/conversation_state.rs`)"
    );
    assert_eq!(
        map.get("dropped_blocks").map(String::as_str),
        Some("2"),
        "the dropped count must be reported"
    );
    assert_eq!(
        map.get("session_id").map(String::as_str),
        Some("session_recovery_new")
    );
    assert_eq!(
        map.get("source_session_id").map(String::as_str),
        Some("session_original")
    );
    assert!(
        map.get("note")
            .is_some_and(|note| note.contains("original session still has them")),
        "the note must say the original session still holds the dropped blocks"
    );
    assert_eq!(
        map.get("note").map(String::as_str),
        Some(
            "provider-signed/encrypted blocks and inline images are not carried into a \
recovery copy; the original session still has them"
        ),
        "the note text must be unchanged"
    );
}
