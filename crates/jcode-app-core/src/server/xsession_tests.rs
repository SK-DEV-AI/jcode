// The env lock is held across awaits on purpose: these tests mutate
// `JCODE_HOME` and must not run concurrently with any other test that reads it.
#![allow(clippy::await_holding_lock)]

use super::{
    Envelope, MAX_AUTO_HOPS, ReplyRoute, ResolvedTarget, WakeOutcome, XsessionContext,
    append_mailbox, append_thread_message, build_envelope, commit, drain, drain_into_session,
    finish_auto_reply, pending_count, render_thread, resolve_session, rollback, send_envelope,
};
use super::super::live_turn::LiveTurnSwarmContext;
use crate::agent::Agent;
use crate::message::{Message, ToolDefinition};
use crate::provider::{EventStream, Provider};
use crate::tool::Registry;
use anyhow::Result;
use async_trait::async_trait;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use tokio::sync::{RwLock, broadcast};

struct TestProvider;

#[async_trait]
impl Provider for TestProvider {
    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        Err(anyhow::anyhow!("test provider should not be called"))
    }

    fn name(&self) -> &str {
        "test"
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(TestProvider)
    }
}

async fn test_agent() -> Agent {
    let provider: Arc<dyn Provider> = Arc::new(TestProvider);
    let registry = Registry::new(provider.clone()).await;
    Agent::new(provider, registry)
}

struct HomeGuard {
    prev: Option<std::ffi::OsString>,
    _dir: tempfile::TempDir,
}

impl HomeGuard {
    fn new() -> Self {
        let dir = tempfile::tempdir().expect("temp home");
        let prev = std::env::var_os("JCODE_HOME");
        crate::env::set_var("JCODE_HOME", dir.path());
        Self { prev, _dir: dir }
    }
}

impl Drop for HomeGuard {
    fn drop(&mut self) {
        match &self.prev {
            Some(prev) => crate::env::set_var("JCODE_HOME", prev),
            None => crate::env::remove_var("JCODE_HOME"),
        }
    }
}

fn empty_context() -> XsessionContext {
    XsessionContext {
        sessions: Arc::new(RwLock::new(HashMap::new())),
        soft_interrupt_queues: Arc::new(RwLock::new(HashMap::new())),
        swarm: LiveTurnSwarmContext::new(
            &Arc::new(RwLock::new(HashMap::new())),
            &Arc::new(RwLock::new(HashMap::new())),
            &Arc::new(RwLock::new(std::collections::VecDeque::new())),
            &Arc::new(AtomicU64::new(0)),
            &broadcast::channel(8).0,
        ),
    }
}

fn envelope(id: &str, thread: &str, from: &str, to: &str, kind: &str) -> Envelope {
    Envelope {
        id: id.to_string(),
        thread_id: thread.to_string(),
        in_reply_to: None,
        from_session: from.to_string(),
        from_name: Some("falcon".to_string()),
        to_session: to.to_string(),
        to_name: Some("oak".to_string()),
        kind: kind.to_string(),
        body: "the body".to_string(),
        created_at: "2026-12-13T00:00:00Z".to_string(),
        hops: 0,
        reply_requested: kind == "question",
    }
}

#[tokio::test]
async fn mailbox_claim_survives_a_crash_and_commit_clears_it() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let target = "session_target";
    let envelope = envelope("xmsg_1", "xthread_1", "session_from", target, "message");
    append_thread_message(&envelope).expect("thread append");
    append_mailbox(target, &envelope).expect("mailbox append");
    assert_eq!(pending_count(target), 1);

    // First claim moves the envelope to the in-flight file.
    let claimed = drain(target).expect("drain");
    assert_eq!(claimed.len(), 1);
    // A crash before commit leaves the in-flight claim; the next claim must see
    // the same envelope rather than losing it.
    let claimed_again = drain(target).expect("second drain");
    assert_eq!(claimed_again.len(), 1, "in-flight claim must not be lost");
    assert_eq!(claimed_again[0].id, "xmsg_1");

    let mut agent = test_agent().await;
    assert_eq!(drain_into_session(target, &mut agent).unwrap(), 1);
    // The marker now prevents a second insertion.
    assert_eq!(drain_into_session(target, &mut agent).unwrap(), 0);
    commit(target);
    assert_eq!(pending_count(target), 0);
}

#[tokio::test]
async fn rollback_returns_claimed_envelopes_to_pending() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let target = "session_rollback";
    let envelope = envelope("xmsg_2", "xthread_2", "session_from", target, "message");
    append_mailbox(target, &envelope).expect("mailbox append");
    assert_eq!(drain(target).unwrap().len(), 1);
    rollback(target);
    assert_eq!(pending_count(target), 1, "a failed turn re-queues the message");
    assert_eq!(drain(target).unwrap().len(), 1);
}

#[tokio::test]
async fn send_without_a_revive_context_is_durable_and_threaded() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let ctx = empty_context();
    let to = ResolvedTarget {
        session_id: "session_stopped".to_string(),
        display_name: Some("oak".to_string()),
    };
    let envelope = build_envelope(
        "session_from",
        Some("falcon"),
        &to,
        "message",
        "hello from across the wall",
        "xthread_send",
        None,
        0,
    );
    let (outcome, status) = send_envelope(envelope, &ctx, true)
        .await
        .expect("send");
    assert_eq!(outcome, WakeOutcome::StoredOnly("session_not_loadable"));
    assert_eq!(status, "session_not_loadable");
    assert_eq!(pending_count("session_stopped"), 1, "must stay deliverable");

    let rendered = render_thread("xthread_send").expect("render thread");
    assert!(rendered.contains("hello from across the wall"));
    assert!(rendered.contains("kind=message"));
    assert!(rendered.contains("delivery session_not_loadable"));
}

#[tokio::test]
async fn auto_reply_returns_the_answer_to_the_asker_mailbox() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let ctx = empty_context();
    let question = envelope("xmsg_q", "xthread_reply", "session_asker", "session_peer", "question");
    append_thread_message(&question).expect("thread append");
    let route = ReplyRoute {
        question: question.clone(),
        context: ctx,
    };
    finish_auto_reply(&route, Some("the answer is 42".to_string())).await;

    let answers = drain("session_asker").expect("drain asker mailbox");
    assert_eq!(answers.len(), 1);
    assert_eq!(answers[0].kind, "answer");
    assert_eq!(answers[0].in_reply_to.as_deref(), Some("xmsg_q"));
    assert_eq!(answers[0].body, "the answer is 42");
    assert!(!answers[0].reply_requested, "an answer must never reply");

    let rendered = render_thread("xthread_reply").expect("render thread");
    assert!(rendered.contains("kind=answer"));
}

#[tokio::test]
async fn auto_reply_stops_waking_past_the_hop_limit() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let ctx = empty_context();
    let mut question = envelope(
        "xmsg_hop",
        "xthread_hop",
        "session_asker",
        "session_peer",
        "question",
    );
    question.hops = MAX_AUTO_HOPS;
    append_thread_message(&question).expect("thread append");
    finish_auto_reply(
        &ReplyRoute {
            question,
            context: ctx,
        },
        Some("late answer".to_string()),
    )
    .await;

    // Stored, not woken: the asker still sees it on its next turn.
    assert_eq!(pending_count("session_asker"), 1);
    let rendered = render_thread("xthread_hop").expect("render thread");
    assert!(
        rendered.contains("delivery hop_limit"),
        "hop limit must be recorded: {rendered}"
    );
}

#[tokio::test]
async fn resolve_session_accepts_an_exact_persisted_id() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let mut session = crate::session::Session::create_with_id(
        "session_resolvable".to_string(),
        None,
        Some("mcp keeper".to_string()),
    );
    session.save().expect("save session");

    let resolved = resolve_session("session_resolvable").expect("resolve exact id");
    assert_eq!(resolved.session_id, "session_resolvable");
}

#[test]
fn thread_cap_refuses_further_appends() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let path = crate::storage::jcode_dir()
        .unwrap()
        .join("xsession")
        .join("threads");
    std::fs::create_dir_all(&path).unwrap();
    let filler = "{\"event\":\"delivery\"}\n".repeat(500);
    std::fs::write(path.join("xthread_full.jsonl"), filler).unwrap();
    let envelope = envelope("xmsg_cap", "xthread_full", "a", "b", "message");
    let err = append_thread_message(&envelope).expect_err("must refuse at the cap");
    assert!(err.to_string().contains("cap"));
}

#[test]
fn live_member_detection_reads_the_swarm_directory() {
    // Sanity: the helper used by callers to decide durable vs live routing.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let swarms = Arc::new(RwLock::new(HashMap::from([(
            "session:peer".to_string(),
            HashSet::from(["session_peer".to_string()]),
        )])));
        assert!(super::is_live_member("session_peer", &swarms).await);
        assert!(!super::is_live_member("session_absent", &swarms).await);
    });
}
