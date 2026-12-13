use super::{InboxMessage, append, drain, drain_into_session, pending_count};
use crate::agent::Agent;
use crate::message::{Message, ToolDefinition};
use crate::provider::{EventStream, Provider};
use crate::tool::Registry;
use anyhow::Result;
use async_trait::async_trait;
use std::sync::Arc;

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

/// Point `JCODE_HOME` at a temporary directory for the duration of a test and
/// restore it on drop, so inbox paths never touch the real user home.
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

fn sample(id: &str) -> InboxMessage {
    InboxMessage {
        id: id.to_string(),
        sender_session: "session_sender".to_string(),
        sender: "falcon".to_string(),
        swarm: Some("swarm-test".to_string()),
        kind: "dm".to_string(),
        body: "hello".to_string(),
        timestamp: "2026-12-12T00:00:00Z".to_string(),
        notice: "You just received a direct swarm message from falcon.".to_string(),
    }
}

#[tokio::test]
async fn stopped_session_message_is_persisted_and_delivered_once_on_next_start() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let target = "session_stopped_target";

    append(target, &sample("msg-1")).expect("append inbox message");
    assert_eq!(pending_count(target), 1, "one durable message must be waiting");

    let mut agent = test_agent().await;
    let before = agent.messages().len();
    let delivered = drain_into_session(target, &mut agent).expect("drain inbox");
    assert_eq!(delivered, 1, "next start must deliver the queued message exactly once");
    assert_eq!(agent.messages().len(), before + 1);
    assert_eq!(pending_count(target), 0, "delivered messages must be removed");
    let text = match &agent.messages().last().expect("delivered message").content[0] {
        crate::message::ContentBlock::Text { text, .. } => text.clone(),
        other => panic!("unexpected block: {other:?}"),
    };
    assert!(text.contains("[swarm-inbox-id:msg-1]"));
    assert!(text.contains("You just received a direct swarm message from falcon."));
}

#[tokio::test]
async fn second_drain_does_not_duplicate_delivery() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let target = "session_second_drain";

    append(target, &sample("msg-2")).expect("append inbox message");
    let mut agent = test_agent().await;
    assert_eq!(drain_into_session(target, &mut agent).unwrap(), 1);
    let after_first = agent.messages().len();

    assert_eq!(drain_into_session(target, &mut agent).unwrap(), 0);
    assert_eq!(agent.messages().len(), after_first, "second drain must add nothing");
}

#[tokio::test]
async fn already_delivered_id_is_not_replayed() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    let target = "session_already_delivered";
    let mut agent = test_agent().await;
    // Simulate a transcript that already carries this id (a crash after insert
    // but before truncation, or a duplicated inbox line).
    agent.add_message(
        crate::message::Role::User,
        vec![crate::message::ContentBlock::Text {
            text: "[swarm-inbox-id:msg-3]\nold notice".to_string(),
            cache_control: None,
        }],
    );
    let before = agent.messages().len();
    append(target, &sample("msg-3")).expect("append inbox message");

    assert_eq!(drain_into_session(target, &mut agent).unwrap(), 0);
    assert_eq!(agent.messages().len(), before, "known id must not be re-inserted");
    assert_eq!(pending_count(target), 0, "replayed line must still be cleared");
}

#[test]
fn drain_of_missing_inbox_is_empty() {
    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();
    assert!(drain("session_never_messaged").unwrap().is_empty());
    assert_eq!(pending_count("session_never_messaged"), 0);
}

#[tokio::test]
async fn live_notify_delivery_reports_delivered_live_and_leaves_no_inbox_file() {
    use crate::protocol::{CommDeliveryMode, CommDeliveryStatus, ServerEvent};
    use crate::server::{
        ClientConnectionInfo, SessionInterruptQueues, SwarmEvent, SwarmMember,
        client_comm_message::handle_comm_message,
    };
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::AtomicU64;
    use std::time::Instant;
    use tokio::sync::{Mutex, RwLock, broadcast, mpsc};

    let _lock = crate::storage::lock_test_env();
    let _home = HomeGuard::new();

    let provider: Arc<dyn Provider> = Arc::new(TestProvider);
    let registry = Registry::new(provider.clone()).await;
    let sender = Arc::new(Mutex::new(Agent::new(provider.clone(), registry.clone())));
    let target = Arc::new(Mutex::new(Agent::new(provider, registry)));
    let sender_id = sender.lock().await.session_id().to_string();
    let target_id = target.lock().await.session_id().to_string();

    let sessions = Arc::new(RwLock::new(HashMap::from([
        (sender_id.clone(), sender.clone()),
        (target_id.clone(), target.clone()),
    ])));
    let (sender_tx, _sender_rx) = mpsc::unbounded_channel();
    let (target_tx, _target_rx) = mpsc::unbounded_channel();
    let swarm_id = "swarm-live".to_string();
    let member = |id: &str, tx, role: &str| SwarmMember {
        session_id: id.to_string(),
        event_tx: tx,
        event_txs: HashMap::new(),
        working_dir: None,
        swarm_id: Some(swarm_id.clone()),
        swarm_enabled: true,
        status: "ready".to_string(),
        detail: None,
        friendly_name: Some(id.to_string()),
        report_back_to_session_id: None,
        latest_completion_report: None,
        role: role.to_string(),
        joined_at: Instant::now(),
        last_status_change: Instant::now(),
        is_headless: false,
        output_tail: None,
        todo_progress: None,
        todo_items: Vec::new(),
        runtime: crate::protocol::SwarmMemberRuntime::default(),
        task_label: None,
    };
    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (sender_id.clone(), member(&sender_id, sender_tx.clone(), "coordinator")),
        (target_id.clone(), member(&target_id, target_tx, "agent")),
    ])));
    let swarms_by_id = Arc::new(RwLock::new(HashMap::from([(
        swarm_id.clone(),
        HashSet::from([sender_id.clone(), target_id.clone()]),
    )])));
    let channel_subscriptions = Arc::new(RwLock::new(HashMap::new()));
    let event_history = Arc::new(RwLock::new(std::collections::VecDeque::new()));
    let event_counter = Arc::new(AtomicU64::new(0));
    let (swarm_event_tx, _) = broadcast::channel::<SwarmEvent>(16);
    let client_connections: Arc<RwLock<HashMap<String, ClientConnectionInfo>>> =
        Arc::new(RwLock::new(HashMap::new()));
    let (client_event_tx, mut client_event_rx) = mpsc::unbounded_channel();
    let soft_interrupt_queues: SessionInterruptQueues = Arc::new(RwLock::new(HashMap::new()));

    handle_comm_message(
        1,
        sender_id.clone(),
        "hello".to_string(),
        Some(target_id.clone()),
        None,
        Some(CommDeliveryMode::Notify),
        None,
        None,
        None,
        false,
        None,
        None,
        false,
        &client_event_tx,
        &sessions,
        &soft_interrupt_queues,
        &swarm_members,
        &swarms_by_id,
        &channel_subscriptions,
        &event_history,
        &event_counter,
        &swarm_event_tx,
        &client_connections,
    )
    .await;

    match client_event_rx.recv().await.expect("delivery status event") {
        ServerEvent::CommMessageStatus {
            id,
            targets,
            thread_id: _,
        } => {
            assert_eq!(id, 1);
            assert_eq!(targets.len(), 1);
            assert_eq!(targets[0].target, target_id);
            assert_eq!(targets[0].status, CommDeliveryStatus::DeliveredLive);
        }
        other => panic!("expected delivery status, got {other:?}"),
    }
    assert!(matches!(
        client_event_rx.recv().await,
        Some(ServerEvent::Done { id: 1 })
    ));
    assert_eq!(
        pending_count(&target_id),
        0,
        "a live delivery must not leave a durable inbox record"
    );
}
