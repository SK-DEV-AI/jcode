// Regression tests for the Ctrl+R (`/fix`) local recovery COPY.
//
// HIGH (2026-10-19, `exec/recovery-copy-loss/REPORT.md` §3 item #8): the
// recovery copy used to keep ONLY `ContentBlock::Text`, so every tool call,
// tool result and reasoning block was silently dropped from the recovered
// session. The base crash-recovery copy
// (`crates/jcode-base/src/session/crash.rs`) was fixed in commit `23690ea5d`;
// this TUI path — the SECOND site the audit named — was not, and stayed just
// as lossy.
//
// These tests pin the TUI path to the SAME rule the base path uses:
//   - kept:   Text, ToolUse, ToolResult, ReasoningTrace, ToolReference
//   - dropped: everything else (provider-signed/encrypted blocks, images)
//   - tool inputs and results are TRUNCATED to 2 KB
//   - the dropped count is reported (log line + user-visible notice)
//
// Every test FAILS against the text-only implementation.

use crate::message::{ContentBlock, Role};
use crate::tui::app::App;

/// The exact 2 KB cap the base recovery copy uses
/// (`crates/jcode-base/src/session/crash.rs`, `RECOVERY_BLOCK_MAX_CHARS`).
const RECOVERY_BLOCK_MAX_CHARS: usize = 2 * 1024;

/// The marker the base recovery copy appends to a truncated tool result.
const TRUNCATION_MARKER: &str = "... [truncated in the recovery copy]";

/// A stable name for each `ContentBlock` variant, so two recovery copies can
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
fn blocks_of(session: &crate::session::Session) -> Vec<ContentBlock> {
    session
        .messages
        .iter()
        .flat_map(|message| message.content.iter().cloned())
        .collect()
}

/// The set of block kinds a session holds.
fn block_kinds(session: &crate::session::Session) -> std::collections::BTreeSet<&'static str> {
    blocks_of(session)
        .iter()
        .map(block_kind)
        .collect::<std::collections::BTreeSet<_>>()
}

/// A tool-use block with a small payload.
fn tool_use_block(id: &str) -> ContentBlock {
    ContentBlock::ToolUse {
        id: id.to_string(),
        name: "read_file".to_string(),
        input: serde_json::json!({"path": "x"}),
        thought_signature: None,
    }
}

/// A tool-result block with the given payload.
fn tool_result_block(id: &str, content: &str) -> ContentBlock {
    ContentBlock::ToolResult {
        tool_use_id: id.to_string(),
        content: content.to_string(),
        is_error: None,
    }
}

/// A history-only reasoning trace.
fn reasoning_trace_block(text: &str) -> ContentBlock {
    ContentBlock::ReasoningTrace {
        text: text.to_string(),
    }
}

/// Seed the app's current session with `messages` and return the original
/// session id.
fn seed_session(app: &mut App, messages: Vec<(Role, Vec<ContentBlock>)>) -> String {
    let session_id = "session_ctrl_r_recovery_source".to_string();
    let mut session = crate::session::Session::create_with_id(
        session_id.clone(),
        None,
        Some("ctrl+r recovery source".to_string()),
    );
    for (role, content) in messages {
        session.add_message(role, content);
    }
    app.session = session;
    session_id
}

/// Run the Ctrl+R recovery and return the recovered session id.
fn run_ctrl_r_recovery(app: &mut App) -> String {
    app.recover_session_without_tools();
    app.session.id.clone()
}

// ---------------------------------------------------------------------------
// Requirement 1: a ToolUse block is KEPT.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_keeps_tool_use_block() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        seed_session(
            &mut app,
            vec![(
                Role::Assistant,
                vec![tool_use_block("call_ctrl_r_1"), reasoning_trace_block("thinking")],
            )],
        );

        run_ctrl_r_recovery(&mut app);

        let recovered = crate::session::Session::load(&app.session.id).expect("load the copy");
        let kinds = block_kinds(&recovered);
        assert!(
            kinds.contains("tool_use"),
            "REGRESSION: the Ctrl+R recovery copy dropped every ToolUse block (kept: {:?}). \
A tool-heavy session recovers as bare text turns and nothing says so.",
            kinds
        );
        let tool_use = recovered
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .find_map(|block| match block {
                ContentBlock::ToolUse { id, name, .. } => Some((id.clone(), name.clone())),
                _ => None,
            })
            .expect("the tool use survives");
        assert_eq!(tool_use.0, "call_ctrl_r_1", "the tool call id survives");
        assert_eq!(tool_use.1, "read_file", "the tool name survives");
    });
}

// ---------------------------------------------------------------------------
// Requirement 2: a ToolResult block is KEPT.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_keeps_tool_result_block() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        seed_session(
            &mut app,
            vec![(
                Role::User,
                vec![tool_result_block("call_ctrl_r_2", "the file contents")],
            )],
        );

        run_ctrl_r_recovery(&mut app);

        let recovered = crate::session::Session::load(&app.session.id).expect("load the copy");
        let kinds = block_kinds(&recovered);
        assert!(
            kinds.contains("tool_result"),
            "REGRESSION: the Ctrl+R recovery copy dropped every ToolResult block (kept: {:?}).",
            kinds
        );
        let content = recovered
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .find_map(|block| match block {
                ContentBlock::ToolResult { content, .. } => Some(content.clone()),
                _ => None,
            })
            .expect("the tool result survives");
        assert_eq!(
            content, "the file contents",
            "the tool output survives intact"
        );
    });
}

// ---------------------------------------------------------------------------
// Requirement 3: a ReasoningTrace block is KEPT.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_keeps_reasoning_trace_block() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        seed_session(
            &mut app,
            vec![(
                Role::Assistant,
                vec![reasoning_trace_block("the hidden thinking trace")],
            )],
        );

        run_ctrl_r_recovery(&mut app);

        let recovered = crate::session::Session::load(&app.session.id).expect("load the copy");
        let kinds = block_kinds(&recovered);
        assert!(
            kinds.contains("reasoning_trace"),
            "REGRESSION: the Ctrl+R recovery copy dropped every ReasoningTrace block \
(kept: {:?}).",
            kinds
        );
        let trace = recovered
            .messages
            .iter()
            .flat_map(|message| message.content.iter())
            .find_map(|block| match block {
                ContentBlock::ReasoningTrace { text } => Some(text.clone()),
                _ => None,
            })
            .expect("the reasoning trace survives");
        assert_eq!(trace, "the hidden thinking trace");
    });
}

// ---------------------------------------------------------------------------
// Requirement 4: a tool payload LONGER than 2 KB is truncated to 2 KB.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_truncates_oversized_tool_payload_to_2kb() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        let huge_result = "R".repeat(64 * 1024);
        let huge_input = "I".repeat(64 * 1024);
        seed_session(
            &mut app,
            vec![
                (
                    Role::Assistant,
                    vec![ContentBlock::ToolUse {
                        id: "call_ctrl_r_big".to_string(),
                        name: "write_file".to_string(),
                        input: serde_json::json!({ "blob": huge_input }),
                        thought_signature: None,
                    }],
                ),
                (
                    Role::User,
                    vec![tool_result_block("call_ctrl_r_big", &huge_result)],
                ),
            ],
        );

        run_ctrl_r_recovery(&mut app);

        let recovered = crate::session::Session::load(&app.session.id).expect("load the copy");
        let blocks = blocks_of(&recovered);

        let tool_result_content = blocks
            .iter()
            .find_map(|block| match block {
                ContentBlock::ToolResult { content, .. } => Some(content.clone()),
                _ => None,
            })
            .expect("the tool result survives");
        assert!(
            tool_result_content.len() < 4 * 1024,
            "REGRESSION: a 64 KB tool result was copied whole ({} bytes). The recovery \
copy must truncate tool payloads to {} bytes.",
            tool_result_content.len(),
            RECOVERY_BLOCK_MAX_CHARS
        );
        assert_eq!(
            tool_result_content,
            format!(
                "{}{}",
                "R".repeat(RECOVERY_BLOCK_MAX_CHARS),
                TRUNCATION_MARKER
            ),
            "the tool result is truncated to exactly {} bytes plus the marker",
            RECOVERY_BLOCK_MAX_CHARS
        );

        let tool_input = blocks
            .iter()
            .find_map(|block| match block {
                ContentBlock::ToolUse { input, .. } => Some(input.clone()),
                _ => None,
            })
            .expect("the tool use survives");
        assert!(
            tool_input.to_string().len() < 4 * 1024,
            "REGRESSION: a 64 KB tool input was copied whole ({} bytes). The recovery \
copy must truncate tool payloads to {} bytes.",
            tool_input.to_string().len(),
            RECOVERY_BLOCK_MAX_CHARS
        );
        assert_eq!(
            tool_input.get("truncated").and_then(|v| v.as_bool()),
            Some(true),
            "the truncated tool input is replaced by the truncation marker object, \
exactly like the base recovery copy does"
        );
        assert!(
            !tool_input.to_string().contains(&"I".repeat(1024)),
            "REGRESSION: the oversized tool payload survived inside the truncated input"
        );
    });
}

// ---------------------------------------------------------------------------
// Requirement 5: a message whose ONLY blocks are non-Text is NOT skipped.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_keeps_a_message_whose_only_blocks_are_non_text() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        seed_session(
            &mut app,
            vec![(
                Role::User,
                vec![tool_result_block("call_ctrl_r_only", "only a tool result here")],
            )],
        );

        run_ctrl_r_recovery(&mut app);

        let recovered = crate::session::Session::load(&app.session.id).expect("load the copy");
        assert!(
            !recovered.messages.is_empty(),
            "REGRESSION: a message whose only block was a ToolResult was skipped \
entirely (`kept_blocks.is_empty()`), so the tool result vanished from the copy."
        );
        let has_tool_result = recovered.messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
        });
        assert!(
            has_tool_result,
            "REGRESSION: the tool-result-only message did not survive the recovery copy."
        );
    });
}

// ---------------------------------------------------------------------------
// Requirement 6: the base copy and the TUI copy AGREE.
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_agrees_with_the_base_crash_recovery_copy() {
    with_temp_jcode_home(|| {
        // One session, used by BOTH recovery paths.
        let session_id = "session_ctrl_r_parity_source".to_string();
        let mut source = crate::session::Session::create_with_id(
            session_id.clone(),
            None,
            Some("ctrl+r parity source".to_string()),
        );
        source.add_message(
            Role::Assistant,
            vec![
                tool_use_block("call_parity_1"),
                reasoning_trace_block("parity reasoning"),
                ContentBlock::ToolReference {
                    tool_use_id: "call_parity_1".to_string(),
                    tool_name: "read_file".to_string(),
                },
            ],
        );
        source.add_message(
            Role::User,
            vec![tool_result_block(
                "call_parity_1",
                &"Z".repeat(8 * 1024),
            )],
        );
        // Provider-bound and bulk blocks: BOTH paths must drop these.
        source.add_message(
            Role::User,
            vec![
                ContentBlock::Image {
                    media_type: "image/png".to_string(),
                    data: "AAAA".to_string(),
                },
                ContentBlock::AnthropicThinking {
                    thinking: "signed thinking".to_string(),
                    signature: "sig".to_string(),
                },
            ],
        );
        source.status = crate::session::SessionStatus::Crashed {
            message: Some("test crash".to_string()),
        };
        source.save().expect("save the source session");

        // --- BASE path: `crates/jcode-base/src/session/crash.rs` ---
        let base_ids = crate::session::recover_crashed_sessions_by_ids(std::slice::from_ref(
            &session_id,
        ))
            .expect("base recovery produced a copy");
        assert_eq!(base_ids.len(), 1, "exactly one base recovery copy");
        let base_copy = crate::session::Session::load(&base_ids[0]).expect("load the base copy");

        // --- TUI path: `recover_session_without_tools` ---
        let mut app = create_test_app();
        app.session = source;
        run_ctrl_r_recovery(&mut app);
        let tui_copy = crate::session::Session::load(&app.session.id).expect("load the tui copy");

        // The base copy carries ONE extra message: the "Recovered from crashed
        // session" header it adds before the copied transcript. Drop it so the
        // two transcripts are comparable.
        assert!(
            base_copy.messages.len() > 1,
            "the base copy is expected to carry a recovery header plus the transcript"
        );
        let base_transcript = &base_copy.messages[1..];

        assert_eq!(
            base_transcript.len(),
            tui_copy.messages.len(),
            "the base copy and the TUI copy kept a different NUMBER of messages: \
base {:?} vs tui {:?}",
            base_transcript.len(),
            tui_copy.messages.len()
        );

        let base_blocks: Vec<ContentBlock> = base_transcript
            .iter()
            .flat_map(|message| message.content.iter().cloned())
            .collect();
        let tui_blocks: Vec<ContentBlock> = blocks_of(&tui_copy);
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

        // The dropped kinds must agree too: both drop the image and the
        // provider-signed thinking block.
        let base_kinds = block_kinds(&base_copy);
        let tui_kinds = block_kinds(&tui_copy);
        for dropped in ["image", "anthropic_thinking"] {
            assert!(
                !base_kinds.contains(dropped),
                "the base copy kept a `{dropped}` block, which is provider-bound/bulk"
            );
            assert!(
                !tui_kinds.contains(dropped),
                "the TUI copy kept a `{dropped}` block, which the base copy drops"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// The dropped count is REPORTED (same `phase=` marker as the base copy).
// ---------------------------------------------------------------------------
#[test]
fn ctrl_r_recovery_reports_the_dropped_block_count() {
    // The log line is the base copy's line, field for field:
    //   phase=recovery_copy_blocks_dropped, session_id, source_session_id,
    //   dropped_blocks, note
    let fields = super::conversation_state::recovery_copy_dropped_log_fields(
        "session_recovery_new",
        "session_original",
        2,
    );
    let map: std::collections::BTreeMap<String, String> = fields.into_iter().collect();
    assert_eq!(
        map.get("phase").map(String::as_str),
        Some("recovery_copy_blocks_dropped"),
        "the phase marker must match the base recovery copy \
(`crates/jcode-base/src/session/crash.rs`)"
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
        map.get("note").is_some_and(|note| note.contains("original session still has them")),
        "the note must say the original session still holds the dropped blocks"
    );
}

#[test]
fn ctrl_r_recovery_surfaces_the_dropped_count_to_the_user() {
    with_temp_jcode_home(|| {
        let mut app = create_test_app();
        seed_session(
            &mut app,
            vec![(
                Role::User,
                vec![
                    ContentBlock::Image {
                        media_type: "image/png".to_string(),
                        data: "AAAA".to_string(),
                    },
                    ContentBlock::AnthropicThinking {
                        thinking: "signed".to_string(),
                        signature: "sig".to_string(),
                    },
                ],
            )],
        );

        run_ctrl_r_recovery(&mut app);

        let notice = app
            .display_messages()
            .iter()
            .rev()
            .find(|message| message.role == "system")
            .expect("a recovery notice")
            .content
            .clone();
        assert!(
            notice.contains("2 provider-bound block(s) dropped"),
            "the recovery notice must report how many blocks were dropped: {notice:?}"
        );
        assert!(
            !notice.contains("Tool calls stripped"),
            "the recovery notice must no longer claim the tool calls were stripped: \
{notice:?}"
        );
    });
}
