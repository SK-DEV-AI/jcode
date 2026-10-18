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
