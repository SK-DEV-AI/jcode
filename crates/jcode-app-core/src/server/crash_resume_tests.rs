//! AUTORESUME executor tests: the per-store idempotency rules from design §2.
//!
//! Each of these pins one hazard the design names, because getting any of them
//! wrong causes REAL data damage rather than a cosmetic bug:
//! - rule episodes double-counted,
//! - offload byte accounting silently counting the crashed attempt twice,
//! - partial output stitched into a turn boundary that never existed.

use super::*;

/// Design §2 messages rule: discard the crashed attempt's partial assistant
/// messages and replay from the top. Never stitch.
#[test]
fn resume_discards_partial_assistant_output_and_keeps_history() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let mut session = crate::session::Session::create_with_id(
        "session_discard_1".to_string(),
        None,
        Some("discard partial".to_string()),
    );
    session.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "do the thing".to_string(),
            cache_control: None,
        }],
    );
    session.add_message(
        crate::message::Role::Assistant,
        vec![crate::message::ContentBlock::Text {
            text: "half a sen".to_string(),
            cache_control: None,
        }],
    );
    let total_before = session.messages.len();

    let (reminder, discarded) = prepare_resume_turn(&mut session);

    assert_eq!(discarded, 1, "the partial assistant message is discarded");
    assert_eq!(
        session.messages.len(),
        total_before - 1,
        "history is truncated, not stitched"
    );
    assert_eq!(
        session
            .messages
            .last()
            .map(|m| m.role.clone())
            .as_ref(),
        Some(&crate::message::Role::User),
        "the turn replays from the last user message"
    );
    assert!(
        !session
            .messages
            .iter()
            .any(|m| m.content.iter().any(|b| matches!(
                b,
                crate::message::ContentBlock::Text { text, .. } if text.contains("half a sen")
            ))),
        "no partial text survives into history"
    );
    assert!(
        reminder.contains("died mid-turn"),
        "the reminder names the death: {reminder}"
    );
    assert!(
        reminder.contains("Do NOT blindly re-issue"),
        "design §5 poison-input guard must ride in the reminder: {reminder}"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn resume_digest_names_tools_but_never_their_arguments() {
    // Design §5: a crash caused by the INPUT itself must not be replayed
    // verbatim. The digest names the tool; the args never appear.
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let mut session = crate::session::Session::create_with_id(
        "session_digest_1".to_string(),
        None,
        Some("digest".to_string()),
    );
    session.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "go".to_string(),
            cache_control: None,
        }],
    );
    session.add_message(
        crate::message::Role::Assistant,
        vec![crate::message::ContentBlock::ToolUse {
            id: "call_poison".to_string(),
            name: "bash".to_string(),
            input: serde_json::json!({ "command": "SECRET_POISON_PAYLOAD" }),
            thought_signature: None,
        }],
    );

    let (reminder, _) = prepare_resume_turn(&mut session);
    assert!(reminder.contains("bash"), "digest names the tool: {reminder}");
    assert!(
        !reminder.contains("SECRET_POISON_PAYLOAD"),
        "the crashed attempt's args must never be replayed: {reminder}"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn resume_with_no_tool_activity_still_reminds_without_a_digest() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let mut session = crate::session::Session::create_with_id(
        "session_nodigest_1".to_string(),
        None,
        Some("no digest".to_string()),
    );
    session.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "hello".to_string(),
            cache_control: None,
        }],
    );
    let (reminder, discarded) = prepare_resume_turn(&mut session);
    assert_eq!(discarded, 0);
    assert!(reminder.contains("died mid-turn"), "{reminder}");
    assert!(!reminder.contains("during "), "no phantom tool digest: {reminder}");

    crate::env::remove_var("JCODE_HOME");
}

/// Design §2 offload rule: a resumed turn writes into a FRESH namespace, so it
/// can never append to (or overwrite) the crashed attempt's offload file.
#[test]
fn resumed_turn_offloads_into_a_fresh_namespace() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let session_id = "session_offload_1";
    let crash_at = "2026-10-17T12:00:00Z";
    let namespace = offload_run_namespace(session_id, crash_at);

    // The crashed attempt's directory, as the pre-crash turn wrote it.
    let crashed_dir = temp
        .path()
        .join("sessions")
        .join("offloaded")
        .join(crate::agent::Agent::sanitize_offload_component(session_id));
    std::fs::create_dir_all(&crashed_dir).expect("crashed offload dir");
    std::fs::write(crashed_dir.join("call_c_c00.txt"), "crashed attempt bytes").expect("partial");

    assert!(
        namespace != crate::agent::Agent::sanitize_offload_component(session_id),
        "the resume namespace must differ from the crashed attempt's directory"
    );
    assert!(
        !namespace.is_empty() && namespace.starts_with(session_id),
        "namespace stays session-scoped for GC: {namespace}"
    );
    // Same crash → same namespace, so replanning is idempotent.
    assert_eq!(
        namespace,
        offload_run_namespace(session_id, crash_at),
        "re-planning the same crash must not invent a new namespace"
    );
    // A different crash gets a different namespace, so a second attempt (which
    // is dead-lettered and never runs) could never collide either.
    assert_ne!(
        namespace,
        offload_run_namespace(session_id, "2026-10-17T13:00:00Z"),
        "each crash gets its own namespace"
    );

    crate::env::remove_var("JCODE_HOME");
}

/// Design §2 rule-episode rule: the resumed turn must run read-only-rules. This
/// test drives the STORE's own write point, because that is where the guarantee
/// has to hold for every resume path.
///
/// Note the session ids: the withheld append uses a session that has NOT been
/// recorded yet. Re-appending an already-recorded session would return 0 for
/// P0-1's `already_recorded` dedupe instead, and the assertion would pass even
/// with the resume gate deleted — which is exactly what a first draft of this
/// test did (its mutation stayed green).
#[test]
fn resumed_turn_writes_no_rule_episodes() {
    use jcode_base::transcript_recorder;
    use jcode_base::transcript_rules::{Episode, RuleKind, RuleScope};

    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let withheld = Episode::now(
        RuleKind::Correction,
        RuleScope::Project,
        "session_rule_withheld",
        "that's wrong",
    );

    // With a resumed turn in flight, a FRESH session's episode is withheld.
    let previous = transcript_recorder::enter_auto_resume_rules_read_only();
    assert!(transcript_recorder::auto_resume_rules_read_only());
    assert_eq!(
        transcript_recorder::append_episodes(std::slice::from_ref(&withheld)),
        0,
        "a resumed turn must not write rule episodes: they have no dedupe, so a \
         replayed turn would double-add the episode"
    );
    // The identical append after the resumed turn lands, proving the withheld
    // result came from the resume gate and not from dedupe or a missing buffer.
    transcript_recorder::exit_auto_resume_rules_read_only(previous);
    assert!(
        !transcript_recorder::auto_resume_rules_read_only(),
        "the latch must be restored on exit"
    );
    assert_eq!(
        transcript_recorder::append_episodes(std::slice::from_ref(&withheld)),
        1,
        "the same episode must record once the resumed turn is over — so the \
         withheld append above was the resume gate, not a dedupe artifact"
    );
    // And the latch must not leak: a DIFFERENT fresh session still records.
    let after = Episode::now(
        RuleKind::Correction,
        RuleScope::Project,
        "session_rule_after",
        "that's wrong",
    );
    assert_eq!(
        transcript_recorder::append_episodes(&[after]),
        1,
        "the latch must not leak past the resumed turn"
    );

    crate::env::remove_var("JCODE_HOME");
}

/// The offload namespace latch is RAII, so a dead attempt cannot leak a fresh
/// namespace onto an unrelated later turn.
#[test]
fn offload_namespace_scope_restores_on_drop() {
    assert!(
        crate::storage::active_auto_resume_offload_namespace().is_none(),
        "no resume in flight by default"
    );
    {
        let _scope = AutoResumeOffloadScope::enter("session_x__autoresume_abc");
        assert_eq!(
            crate::storage::active_auto_resume_offload_namespace().as_deref(),
            Some("session_x__autoresume_abc")
        );
    }
    assert!(
        crate::storage::active_auto_resume_offload_namespace().is_none(),
        "the scope must restore the previous namespace on drop"
    );
}

// ---------------------------------------------------------------------------
// A4 CRITICAL #1: the keep-point must not orphan a tool_use.
//
// The naive `rposition(role == User)` is wrong for EVERY tool-using turn, because
// a tool result is stored with Role::User. These two tests pin both halves:
//   - crash AFTER the result arrived (naive keeps nothing back, discards nothing)
//   - crash BETWEEN the tool_use and its result (naive orphans the result)
// Reverting `trailing_user_message_index` fails BOTH.
// ---------------------------------------------------------------------------

fn tool_use_block(id: &str) -> crate::message::ContentBlock {
    crate::message::ContentBlock::ToolUse {
        id: id.to_string(),
        name: "read_file".to_string(),
        input: serde_json::json!({"path": "x"}),
        thought_signature: None,
    }
}

fn tool_result_block(id: &str) -> crate::message::ContentBlock {
    crate::message::ContentBlock::ToolResult {
        tool_use_id: id.to_string(),
        content: "file contents".to_string(),
        is_error: None,
    }
}

/// A tool result with no issuing `tool_use` is rejected by every provider, and the
/// persisting full-checkpoint save deletes the journal that held the rest.
fn assert_no_orphaned_tool_result(session: &crate::session::Session) {
    let mut issued: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for message in &session.messages {
        for block in &message.content {
            if let crate::message::ContentBlock::ToolUse { id, .. } = block {
                issued.insert(id.as_str());
            }
        }
    }
    for message in &session.messages {
        for block in &message.content {
            if let crate::message::ContentBlock::ToolResult { tool_use_id, .. } = block {
                assert!(
                    issued.contains(tool_use_id.as_str()),
                    "tool_result `{tool_use_id}` has no issuing tool_use in the kept history \
— providers reject this and the journal is gone"
                );
            }
        }
    }
}

#[test]
fn a4_keeps_tool_use_when_crash_lands_before_its_result() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let mut session = crate::session::Session::create_with_id(
        "session_a4_tooluse".to_string(),
        None,
        Some("a4".to_string()),
    );
    // user instruction
    session.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "read the file".to_string(),
            cache_control: None,
        }],
    );
    // assistant emitted the tool_use, then the process died BEFORE the result.
    session.add_message(
        crate::message::Role::Assistant,
        vec![tool_use_block("call_1")],
    );

    let (_reminder, _discarded) = prepare_resume_turn(&mut session);

    assert_no_orphaned_tool_result(&session);
    let kept_tool_uses: usize = session
        .messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter(|b| matches!(b, crate::message::ContentBlock::ToolUse { .. }))
        .count();
    assert_eq!(
        kept_tool_uses, 1,
        "the issuing tool_use must SURVIVE truncation: the naive index sat right \
after it and dropped it, orphaning the result"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn a4_discards_trailing_tool_result_and_replays_the_turn() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let mut session = crate::session::Session::create_with_id(
        "session_a4_result".to_string(),
        None,
        Some("a4".to_string()),
    );
    session.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "read the file".to_string(),
            cache_control: None,
        }],
    );
    session.add_message(
        crate::message::Role::Assistant,
        vec![tool_use_block("call_1")],
    );
    // The tool result is stored as Role::User — this is the trap.
    session.add_message(
        crate::message::Role::User,
        vec![tool_result_block("call_1")],
    );
    // partial assistant output after it, which is what we discard
    session.add_message(
        crate::message::Role::Assistant,
        vec![crate::message::ContentBlock::Text {
            text: "it says the file is".to_string(),
            cache_control: None,
        }],
    );

    let (reminder, discarded) = prepare_resume_turn(&mut session);

    assert_eq!(
        discarded, 2,
        "the trailing tool result AND the partial assistant message are discarded; \
the naive index found the tool result (Role::User) and discarded NOTHING"
    );
    assert!(
        !reminder.is_empty(),
        "the reminder must still be produced"
    );
    assert_no_orphaned_tool_result(&session);
    assert_eq!(
        session.messages.len(),
        2,
        "kept: the user instruction and the issuing tool_use"
    );

    crate::env::remove_var("JCODE_HOME");
}

/// A4 §5-E: the rules latch must be restored even when the resumed turn PANICS.
/// Rust runs `Drop` during unwinding, so the RAII guard is what makes this true;
/// the old two-statement manual restore never ran at all.
#[test]
fn a4_rules_latch_restores_when_the_turn_panics() {
    assert!(
        !jcode_base::transcript_recorder::auto_resume_rules_read_only(),
        "clean slate"
    );
    let result = std::panic::catch_unwind(|| {
        let _guard =
            jcode_base::transcript_recorder::AutoResumeRulesReadOnly::enter();
        assert!(
            jcode_base::transcript_recorder::auto_resume_rules_read_only(),
            "latch is live inside the guard"
        );
        panic!("simulated provider panic inside the resumed turn");
    });
    assert!(result.is_err(), "the closure must actually panic");
    assert!(
        !jcode_base::transcript_recorder::auto_resume_rules_read_only(),
        "A4 §5-E: a panic in the resumed turn must NOT leave the process-wide \
rules latch stuck true for the life of the process"
    );
}

/// A4 §5-E: nesting must not let an inner resume clear an outer one's mode.
#[test]
fn a4_rules_latch_guard_restores_previous_value_on_nested_drop() {
    assert!(!jcode_base::transcript_recorder::auto_resume_rules_read_only());
    let _outer = jcode_base::transcript_recorder::AutoResumeRulesReadOnly::enter();
    {
        let _inner = jcode_base::transcript_recorder::AutoResumeRulesReadOnly::enter();
        assert!(jcode_base::transcript_recorder::auto_resume_rules_read_only());
    }
    assert!(
        jcode_base::transcript_recorder::auto_resume_rules_read_only(),
        "the inner guard must restore the OUTER value (true), not clear the latch"
    );
}


