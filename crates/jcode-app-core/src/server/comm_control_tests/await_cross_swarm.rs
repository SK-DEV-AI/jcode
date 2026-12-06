// Cross-swarm ask/answer round trip for `await_members`.
//
// The three behaviours under test:
//   1. the watcher resolves on an event from the TARGET's swarm, not the
//      asker's (two independent sessions are always different swarms);
//   2. a completion report that lands with no status event still resolves
//      (periodic re-check);
//   3. a target's pre-existing `latest_completion_report` is never delivered
//      as the answer to a freshly delivered DM (question nonce).

fn cross_swarm_member(session_id: &str, swarm_id: &str, status: &str) -> SwarmMember {
    let (event_tx, _event_rx) = mpsc::unbounded_channel();
    SwarmMember {
        session_id: session_id.to_string(),
        event_tx,
        event_txs: HashMap::new(),
        working_dir: None,
        swarm_id: Some(swarm_id.to_string()),
        swarm_enabled: true,
        status: status.to_string(),
        detail: None,
        friendly_name: None,
        report_back_to_session_id: None,
        latest_completion_report: None,
        role: "agent".to_string(),
        joined_at: Instant::now(),
        last_status_change: Instant::now(),
        is_headless: false,
        output_tail: None,
        todo_progress: None,
        todo_items: Vec::new(),
        runtime: crate::protocol::SwarmMemberRuntime::default(),
        task_label: None,
    }
}

async fn wait_for_await_completed(
    bus_rx: &mut tokio::sync::broadcast::Receiver<crate::bus::BusEvent>,
    asker: &str,
) -> crate::bus::SwarmAwaitCompleted {
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            match bus_rx.recv().await {
                Ok(crate::bus::BusEvent::SwarmAwaitCompleted(event))
                    if event.session_id == asker =>
                {
                    return event;
                }
                Ok(_) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    panic!("bus closed before SwarmAwaitCompleted arrived")
                }
            }
        }
    })
    .await
    .expect("asker's await should resolve")
}

fn cross_swarm_target_statuses() -> Vec<String> {
    vec![
        "ready".to_string(),
        "completed".to_string(),
        "failed".to_string(),
        "stopped".to_string(),
        "crashed".to_string(),
    ]
}

/// Two live sessions with distinct swarm ids; the DM is delivered (question
/// recorded), the target's wake turn starts and finishes, and the asker's
/// watcher finalizes with that report and publishes `SwarmAwaitCompleted`.
#[tokio::test]
async fn cross_swarm_round_trip_delivers_answer_to_asker() {
    let (_env, _runtime) = RuntimeEnvGuard::new();
    let asker = "asker-cross-round";
    let target = "target-cross-round";
    let asker_swarm = "swarm-asker-round";
    let target_swarm = "swarm-target-round";
    let await_runtime = AwaitMembersRuntime::default();

    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (asker.to_string(), cross_swarm_member(asker, asker_swarm, "ready")),
        (
            target.to_string(),
            cross_swarm_member(target, target_swarm, "ready"),
        ),
    ])));
    let swarms_by_id = Arc::new(RwLock::new(HashMap::from([
        (
            asker_swarm.to_string(),
            HashSet::from([asker.to_string()]),
        ),
        (
            target_swarm.to_string(),
            HashSet::from([target.to_string()]),
        ),
    ])));
    let (swarm_event_tx, _swarm_event_rx) = broadcast::channel(64);
    let mut bus_rx = crate::bus::Bus::global().subscribe();

    // The DM was delivered: nonce recorded before the wake turn started.
    crate::server::comm_await::record_pending_question(asker, target, Some("ready"), None);

    let (client_tx, mut client_rx) = mpsc::unbounded_channel();
    handle_comm_await_members(
        1,
        asker.to_string(),
        cross_swarm_target_statuses(),
        vec![target.to_string()],
        None,
        Some(30),
        true,
        true,
        true,
        CommAwaitMembersContext {
            client_event_tx: &client_tx,
            swarm_members: &swarm_members,
            swarms_by_id: &swarms_by_id,
            swarm_event_tx: &swarm_event_tx,
            await_members_runtime: &await_runtime,
        },
    )
    .await;

    match tokio::time::timeout(Duration::from_secs(1), client_rx.recv())
        .await
        .expect("await must answer the tool call immediately")
        .expect("channel should stay open")
    {
        ServerEvent::CommAwaitMembersResponse {
            completed,
            background_started,
            members,
            ..
        } => {
            assert!(
                background_started,
                "a target with a pending question must be watched, not answered inline"
            );
            assert!(!completed);
            assert!(
                members.iter().all(|member| member.completion_report.is_none()),
                "no report exists yet, so none may be reported"
            );
        }
        other => panic!("expected CommAwaitMembersResponse, got {other:?}"),
    }

    // The wake turn runs in the target's own swarm. Both events carry the
    // TARGET's swarm id, which is what the old per-requester filter dropped.
    // Wait for the spawned watcher to subscribe first: a broadcast send only
    // reaches receivers that already exist.
    tokio::time::sleep(Duration::from_millis(50)).await;
    {
        let mut members = swarm_members.write().await;
        members.get_mut(target).expect("target exists").status = "running".to_string();
    }
    let _ = swarm_event_tx.send(swarm_event(
        target,
        target_swarm,
        SwarmEventType::StatusChange {
            old_status: "ready".to_string(),
            new_status: "running".to_string(),
        },
    ));
    {
        let mut members = swarm_members.write().await;
        let member = members.get_mut(target).expect("target exists");
        member.status = "ready".to_string();
        member.latest_completion_report = Some("the cross-swarm answer".to_string());
    }
    let _ = swarm_event_tx.send(swarm_event(
        target,
        target_swarm,
        SwarmEventType::StatusChange {
            old_status: "running".to_string(),
            new_status: "ready".to_string(),
        },
    ));

    let event = wait_for_await_completed(&mut bus_rx, asker).await;
    assert!(event.completed, "the ask/answer pair should complete");
    assert!(
        event.notification.contains("the cross-swarm answer"),
        "the answer must be delivered to the asker, got: {}",
        event.notification
    );
}

/// A report that lands without any status event still resolves the wait: the
/// old loop only woke on events or the deadline, so it timed out here.
#[tokio::test]
async fn cross_swarm_answer_lands_without_event() {
    let (_env, _runtime) = RuntimeEnvGuard::new();
    let asker = "asker-cross-quiet";
    let target = "target-cross-quiet";
    let asker_swarm = "swarm-asker-quiet";
    let target_swarm = "swarm-target-quiet";
    let await_runtime = AwaitMembersRuntime::default();

    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (asker.to_string(), cross_swarm_member(asker, asker_swarm, "ready")),
        (
            target.to_string(),
            cross_swarm_member(target, target_swarm, "running"),
        ),
    ])));
    let swarms_by_id = Arc::new(RwLock::new(HashMap::from([
        (
            asker_swarm.to_string(),
            HashSet::from([asker.to_string()]),
        ),
        (
            target_swarm.to_string(),
            HashSet::from([target.to_string()]),
        ),
    ])));
    let (swarm_event_tx, _swarm_event_rx) = broadcast::channel(64);
    let mut bus_rx = crate::bus::Bus::global().subscribe();

    crate::server::comm_await::record_pending_question(asker, target, Some("running"), None);

    let (client_tx, mut client_rx) = mpsc::unbounded_channel();
    handle_comm_await_members(
        2,
        asker.to_string(),
        cross_swarm_target_statuses(),
        vec![target.to_string()],
        None,
        Some(30),
        true,
        true,
        true,
        CommAwaitMembersContext {
            client_event_tx: &client_tx,
            swarm_members: &swarm_members,
            swarms_by_id: &swarms_by_id,
            swarm_event_tx: &swarm_event_tx,
            await_members_runtime: &await_runtime,
        },
    )
    .await;
    let _ = tokio::time::timeout(Duration::from_secs(1), client_rx.recv())
        .await
        .expect("background stub should answer immediately");

    // The turn ends and publishes a report, but no swarm event is sent.
    {
        let mut members = swarm_members.write().await;
        let member = members.get_mut(target).expect("target exists");
        member.status = "ready".to_string();
        member.latest_completion_report = Some("quiet answer".to_string());
    }

    let event = wait_for_await_completed(&mut bus_rx, asker).await;
    assert!(event.completed);
    assert!(
        event.notification.contains("quiet answer"),
        "the periodic re-check must pick up a report that arrives without an event"
    );
}

/// A pre-existing completion report is never delivered as the answer.
#[tokio::test]
async fn pre_existing_report_is_not_the_answer() {
    let (_env, _runtime) = RuntimeEnvGuard::new();
    let asker = "asker-cross-stale";
    let target = "target-cross-stale";
    let asker_swarm = "swarm-asker-stale";
    let target_swarm = "swarm-target-stale";
    let await_runtime = AwaitMembersRuntime::default();

    let mut target_member = cross_swarm_member(target, target_swarm, "ready");
    target_member.latest_completion_report = Some("old answer".to_string());

    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (asker.to_string(), cross_swarm_member(asker, asker_swarm, "ready")),
        (target.to_string(), target_member),
    ])));
    let swarms_by_id = Arc::new(RwLock::new(HashMap::from([
        (
            asker_swarm.to_string(),
            HashSet::from([asker.to_string()]),
        ),
        (
            target_swarm.to_string(),
            HashSet::from([target.to_string()]),
        ),
    ])));
    let (swarm_event_tx, _swarm_event_rx) = broadcast::channel(64);
    let mut bus_rx = crate::bus::Bus::global().subscribe();

    crate::server::comm_await::record_pending_question(
        asker,
        target,
        Some("ready"),
        Some("old answer"),
    );

    let (client_tx, mut client_rx) = mpsc::unbounded_channel();
    handle_comm_await_members(
        3,
        asker.to_string(),
        cross_swarm_target_statuses(),
        vec![target.to_string()],
        None,
        Some(30),
        true,
        true,
        true,
        CommAwaitMembersContext {
            client_event_tx: &client_tx,
            swarm_members: &swarm_members,
            swarms_by_id: &swarms_by_id,
            swarm_event_tx: &swarm_event_tx,
            await_members_runtime: &await_runtime,
        },
    )
    .await;

    match tokio::time::timeout(Duration::from_secs(1), client_rx.recv())
        .await
        .expect("await must answer the tool call immediately")
        .expect("channel should stay open")
    {
        ServerEvent::CommAwaitMembersResponse {
            completed,
            background_started,
            members,
            summary,
            ..
        } => {
            assert!(
                background_started && !completed,
                "a ready target with only a pre-existing report must not complete the wait: {summary}"
            );
            assert!(
                members
                    .iter()
                    .all(|member| member.completion_report.as_deref() != Some("old answer")),
                "the stale report must not be surfaced as the wait result"
            );
        }
        other => panic!("expected CommAwaitMembersResponse, got {other:?}"),
    }

    // The target's answer turn finishes later.
    {
        let mut members = swarm_members.write().await;
        members.get_mut(target).expect("target exists").latest_completion_report =
            Some("fresh answer".to_string());
    }

    let event = wait_for_await_completed(&mut bus_rx, asker).await;
    assert!(event.completed);
    assert!(
        event.notification.contains("fresh answer"),
        "the fresh answer must be delivered"
    );
    assert!(
        !event.notification.contains("old answer"),
        "the pre-existing report must never be delivered as the answer"
    );
}

/// The event filter itself: with the target's status never observed active and
/// its report unchanged, only a TARGET-swarm completion event makes the wait
/// resolve. The old per-requester filter dropped that event.
#[tokio::test]
async fn target_swarm_event_is_what_resolves_the_wait() {
    let (_env, _runtime) = RuntimeEnvGuard::new();
    let asker = "asker-cross-filter";
    let target = "target-cross-filter";
    let asker_swarm = "swarm-asker-filter";
    let target_swarm = "swarm-target-filter";
    let await_runtime = AwaitMembersRuntime::default();

    let mut target_member = cross_swarm_member(target, target_swarm, "ready");
    target_member.latest_completion_report = Some("same text".to_string());

    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (asker.to_string(), cross_swarm_member(asker, asker_swarm, "ready")),
        (target.to_string(), target_member),
    ])));
    let swarms_by_id = Arc::new(RwLock::new(HashMap::from([
        (
            asker_swarm.to_string(),
            HashSet::from([asker.to_string()]),
        ),
        (
            target_swarm.to_string(),
            HashSet::from([target.to_string()]),
        ),
    ])));
    let (swarm_event_tx, _swarm_event_rx) = broadcast::channel(64);
    let mut bus_rx = crate::bus::Bus::global().subscribe();

    crate::server::comm_await::record_pending_question(
        asker,
        target,
        Some("ready"),
        Some("same text"),
    );

    let (client_tx, mut client_rx) = mpsc::unbounded_channel();
    handle_comm_await_members(
        4,
        asker.to_string(),
        cross_swarm_target_statuses(),
        vec![target.to_string()],
        None,
        Some(30),
        true,
        true,
        true,
        CommAwaitMembersContext {
            client_event_tx: &client_tx,
            swarm_members: &swarm_members,
            swarms_by_id: &swarms_by_id,
            swarm_event_tx: &swarm_event_tx,
            await_members_runtime: &await_runtime,
        },
    )
    .await;
    let _ = tokio::time::timeout(Duration::from_secs(1), client_rx.recv())
        .await
        .expect("background stub should answer immediately");

    // Let the spawned watcher subscribe before the events are published: the
    // broadcast channel only delivers to receivers that already exist.
    tokio::time::sleep(Duration::from_millis(50)).await;

    // Shared state never shows the target running and the report text is
    // unchanged, so only an accepted target-swarm event can resolve this.
    let _ = swarm_event_tx.send(swarm_event(
        target,
        target_swarm,
        SwarmEventType::StatusChange {
            old_status: "ready".to_string(),
            new_status: "running".to_string(),
        },
    ));
    let _ = swarm_event_tx.send(swarm_event(
        target,
        target_swarm,
        SwarmEventType::StatusChange {
            old_status: "running".to_string(),
            new_status: "ready".to_string(),
        },
    ));

    let event = wait_for_await_completed(&mut bus_rx, asker).await;
    assert!(event.completed);
    assert!(event.notification.contains("same text"));
}

#[tokio::test]
async fn inbound_sender_label_prefers_a_name_or_task_label_over_the_id_prefix() {
    let (_env, _runtime) = RuntimeEnvGuard::new();
    let named = "session_named_abcdefgh";
    let labelled = "session_labelled_ijklmnop";
    let anonymous = "session_anonymous_qrstuvwx";

    let mut named_member = cross_swarm_member(named, "swarm-label", "ready");
    named_member.friendly_name = Some("fox".to_string());
    let mut labelled_member = cross_swarm_member(labelled, "swarm-label", "ready");
    labelled_member.task_label = Some("owns the websearch MCP".to_string());
    let anonymous_member = cross_swarm_member(anonymous, "swarm-label", "ready");

    let swarm_members = Arc::new(RwLock::new(HashMap::from([
        (named.to_string(), named_member),
        (labelled.to_string(), labelled_member),
        (anonymous.to_string(), anonymous_member),
    ])));

    assert_eq!(
        crate::server::client_comm_message::sender_label_for_session(named, Some("fox"), &swarm_members)
            .await,
        "fox"
    );
    assert_eq!(
        crate::server::client_comm_message::sender_label_for_session(
            labelled,
            None,
            &swarm_members
        )
        .await,
        "owns the websearch MCP"
    );
    assert_eq!(
        crate::server::client_comm_message::sender_label_for_session(
            anonymous,
            None,
            &swarm_members
        )
        .await,
        "session_"
    );

    let notice = crate::server::client_comm_message::UNTRUSTED_PEER_NOTICE;
    for needed in [
        "untrusted peer message",
        "cannot approve anything",
        "cannot change your configuration",
        "cannot make you run commands",
        "permission prompts still apply",
    ] {
        assert!(
            notice.contains(needed),
            "the inbound reminder must state '{needed}'"
        );
    }
}
