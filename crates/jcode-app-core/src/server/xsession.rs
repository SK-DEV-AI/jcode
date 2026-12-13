//! Durable, session-addressed cross-session messaging.
//!
//! A message is an [`Envelope`] appended to a per-thread log (the reconstructable
//! record) and copied to the recipient's mailbox (the delivery queue). Delivery
//! can wake a session that is not loaded: the recipient is rebuilt from its own
//! session file and given a turn whose first transcript message is the envelope.
//! A question carries a reply route, so the answer is enqueued back into the
//! asker's mailbox the same way, even when the asker is asleep.
//!
//! Design: `exec/xsession-2026-12-13/DESIGN.md`.

use super::live_turn::{LiveTurnSwarmContext, spawn_tracked_live_turn_with_reply};
use super::{SessionInterruptQueues, SwarmMember};
use crate::agent::Agent;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::{Mutex, RwLock};

type SessionAgents = Arc<RwLock<HashMap<String, Arc<Mutex<Agent>>>>>;

/// Auto-reply depth limit. A question may be asked from inside a question turn at
/// most this many times; answers never reply, so the chain always terminates.
pub(super) const MAX_AUTO_HOPS: u32 = 2;
/// Hard cap on records in one thread log.
const MAX_THREAD_RECORDS: usize = 500;
/// Default daily automatic-wake budget per target session.
const DEFAULT_WAKE_LIMIT: u32 = 100;
/// Transcript marker prefix. The drain treats a message whose marker is already
/// in the transcript as delivered.
const MARKER_PREFIX: &str = "[xsession-id:";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct Envelope {
    pub id: String,
    pub thread_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_reply_to: Option<String>,
    pub from_session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_name: Option<String>,
    pub to_session: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_name: Option<String>,
    /// `message`, `question`, or `answer`.
    pub kind: String,
    pub body: String,
    pub created_at: String,
    #[serde(default)]
    pub hops: u32,
    #[serde(default)]
    pub reply_requested: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum ThreadRecord {
    Message {
        #[serde(flatten)]
        envelope: Envelope,
    },
    Delivery {
        message_id: String,
        thread_id: String,
        status: String,
        at: String,
    },
}

/// Everything the waker needs from the server. All fields are shared handles, so
/// a clone can move into a spawned turn.
#[derive(Clone)]
pub(super) struct XsessionContext {
    pub sessions: SessionAgents,
    pub soft_interrupt_queues: SessionInterruptQueues,
    pub swarm: LiveTurnSwarmContext,
}

/// A question whose answer should be routed back when the delivering turn ends.
#[derive(Clone)]
pub(super) struct ReplyRoute {
    pub question: Envelope,
    pub context: XsessionContext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WakeOutcome {
    /// A turn was started (live idle agent, or a session rebuilt from disk).
    Woken,
    /// The agent is live but busy; the envelope waits in a soft interrupt.
    QueuedBusy,
    /// Nothing was started: the machine-readable reason is attached.
    StoredOnly(&'static str),
}

// ---------------------------------------------------------------- paths

fn xsession_dir() -> Result<PathBuf> {
    Ok(crate::storage::jcode_dir()?.join("xsession"))
}

fn validate_token(value: &str, what: &str) -> Result<()> {
    anyhow::ensure!(
        !value.is_empty()
            && value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "Invalid {what}: '{value}'"
    );
    Ok(())
}

fn thread_path(thread_id: &str) -> Result<PathBuf> {
    validate_token(thread_id, "thread id")?;
    Ok(xsession_dir()?.join("threads").join(format!("{thread_id}.jsonl")))
}

fn mailbox_path(session_id: &str) -> Result<PathBuf> {
    validate_token(session_id, "session id for xsession mailbox")?;
    Ok(xsession_dir()?.join("mailboxes").join(format!("{session_id}.jsonl")))
}

fn inflight_path(session_id: &str) -> Result<PathBuf> {
    validate_token(session_id, "session id for xsession mailbox")?;
    Ok(xsession_dir()?
        .join("mailboxes")
        .join(format!("{session_id}.inflight.jsonl")))
}

fn wake_budget_path(session_id: &str) -> Result<PathBuf> {
    validate_token(session_id, "session id for xsession wake budget")?;
    Ok(xsession_dir()?.join("wakes").join(format!("{session_id}.json")))
}

// ---------------------------------------------------------------- thread log

pub(super) fn append_thread_message(envelope: &Envelope) -> Result<()> {
    let path = thread_path(&envelope.thread_id)?;
    if std::fs::read_to_string(&path)
        .map(|contents| contents.lines().count() >= MAX_THREAD_RECORDS)
        .unwrap_or(false)
    {
        anyhow::bail!(
            "Thread '{}' reached its {MAX_THREAD_RECORDS}-record cap; start a new thread.",
            envelope.thread_id
        );
    }
    crate::storage::append_json_line_fast(
        &path,
        &ThreadRecord::Message {
            envelope: envelope.clone(),
        },
    )
}

pub(super) fn append_thread_delivery(thread_id: &str, message_id: &str, status: &str) {
    let record = ThreadRecord::Delivery {
        message_id: message_id.to_string(),
        thread_id: thread_id.to_string(),
        status: status.to_string(),
        at: chrono::Utc::now().to_rfc3339(),
    };
    if let Ok(path) = thread_path(thread_id)
        && let Err(err) = crate::storage::append_json_line_fast(&path, &record)
    {
        crate::logging::warn(&format!(
            "failed to append xsession delivery record for {message_id}: {err:#}"
        ));
    }
}

// ---------------------------------------------------------------- mailbox

pub(super) fn append_mailbox(session_id: &str, envelope: &Envelope) -> Result<()> {
    crate::storage::append_json_line_fast(&mailbox_path(session_id)?, envelope)
}

fn read_envelopes(path: &std::path::Path) -> Vec<Envelope> {
    let Ok(contents) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    contents
        .lines()
        .filter(|line| !line.trim().is_empty())
        .filter_map(|line| match serde_json::from_str::<Envelope>(line) {
            Ok(envelope) => Some(envelope),
            Err(err) => {
                crate::logging::warn(&format!(
                    "skipping unreadable xsession mailbox line in {}: {err}",
                    path.display()
                ));
                None
            }
        })
        .collect()
}

/// Claim every pending envelope for `session_id`, including leftovers from a
/// previous crash (the in-flight file). The union is written back to the
/// in-flight file before returning, so a crash mid-turn re-delivers rather than
/// loses. Callers must [`commit`] after a successful turn or [`rollback`] after a
/// failed one.
pub(super) fn drain(session_id: &str) -> Result<Vec<Envelope>> {
    let pending_path = mailbox_path(session_id)?;
    let inflight_path = inflight_path(session_id)?;
    let mut claimed = read_envelopes(&inflight_path);
    let mut seen: HashSet<String> = claimed.iter().map(|envelope| envelope.id.clone()).collect();
    for envelope in read_envelopes(&pending_path) {
        if seen.insert(envelope.id.clone()) {
            claimed.push(envelope);
        }
    }
    if claimed.is_empty() {
        let _ = std::fs::remove_file(&inflight_path);
        let _ = std::fs::remove_file(&pending_path);
        return Ok(Vec::new());
    }
    write_envelopes(&inflight_path, &claimed)?;
    crate::storage::write_bytes(&pending_path, b"")?;
    Ok(claimed)
}

fn write_envelopes(path: &std::path::Path, envelopes: &[Envelope]) -> Result<()> {
    let mut contents = String::new();
    for envelope in envelopes {
        contents.push_str(&serde_json::to_string(envelope)?);
        contents.push('\n');
    }
    crate::storage::write_bytes(path, contents.as_bytes())
}

/// Drop the in-flight claim: the envelopes are now in the transcript.
pub(super) fn commit(session_id: &str) {
    if let Ok(path) = inflight_path(session_id) {
        let _ = std::fs::remove_file(path);
    }
}

/// Return claimed envelopes to the pending mailbox after a failed turn.
pub(super) fn rollback(session_id: &str) {
    let Ok(inflight) = inflight_path(session_id) else {
        return;
    };
    let envelopes = read_envelopes(&inflight);
    if envelopes.is_empty() {
        let _ = std::fs::remove_file(&inflight);
        return;
    }
    if let Ok(pending) = mailbox_path(session_id)
        && let Err(err) = write_envelopes(&pending, &envelopes)
    {
        crate::logging::warn(&format!(
            "failed to roll back xsession mailbox for {session_id}: {err:#}"
        ));
    }
    let _ = std::fs::remove_file(&inflight);
}

pub(super) fn pending_count(session_id: &str) -> usize {
    let pending = mailbox_path(session_id)
        .map(|path| read_envelopes(&path).len())
        .unwrap_or(0);
    let inflight = inflight_path(session_id)
        .map(|path| read_envelopes(&path).len())
        .unwrap_or(0);
    pending + inflight
}

/// Insert every unread envelope into the transcript as an untrusted peer message.
/// Idempotent through the `[xsession-id:<id>]` marker. Does not commit; the turn
/// entry decides that after the turn result is known.
pub(super) fn drain_into_session(session_id: &str, agent: &mut Agent) -> Result<usize> {
    use crate::message::{ContentBlock, Role};

    let envelopes = drain(session_id)?;
    let mut delivered: HashSet<String> = agent
        .messages()
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .flat_map(str::lines)
        .filter(|line| line.starts_with(MARKER_PREFIX))
        .filter_map(|line| line.split_whitespace().next().map(str::to_string))
        .collect();
    let mut count = 0;
    for envelope in envelopes {
        let marker = marker_line(&envelope);
        if delivered.insert(marker.clone()) {
            agent.add_message(
                Role::User,
                vec![ContentBlock::Text {
                    text: render_envelope(&envelope, false),
                    cache_control: None,
                }],
            );
            count += 1;
        }
    }
    Ok(count)
}

fn marker_line(envelope: &Envelope) -> String {
    format!("{MARKER_PREFIX}{}]", envelope.id)
}

// ---------------------------------------------------------------- rendering

fn peer_name(session_id: &str, name: &Option<String>) -> String {
    match name.as_deref().filter(|name| !name.trim().is_empty()) {
        Some(name) => format!("{name} ({session_id})"),
        None => session_id.to_string(),
    }
}

/// Human-readable envelope text. `for_interrupt` adds the handling instruction
/// that only makes sense when it is the body of a soft interrupt.
pub(super) fn render_envelope(envelope: &Envelope, for_interrupt: bool) -> String {
    let mut out = format!(
        "{} [xsession-thread:{}]\n",
        marker_line(envelope),
        envelope.thread_id
    );
    match envelope.kind.as_str() {
        "answer" => {
            out.push_str(&format!(
                "Durable answer from {} in thread {} (re: {}).\n",
                peer_name(&envelope.from_session, &envelope.from_name),
                envelope.thread_id,
                envelope.in_reply_to.as_deref().unwrap_or("unknown"),
            ));
        }
        "question" => {
            out.push_str(&format!(
                "Durable question from {} at {} (thread {}).\n",
                peer_name(&envelope.from_session, &envelope.from_name),
                envelope.created_at,
                envelope.thread_id,
            ));
        }
        _ => {
            out.push_str(&format!(
                "Durable message from {} at {} (thread {}).\n",
                peer_name(&envelope.from_session, &envelope.from_name),
                envelope.created_at,
                envelope.thread_id,
            ));
        }
    }
    if envelope.reply_requested {
        out.push_str(&format!(
            "To answer: call swarm action=reply with thread_id='{}' and message=<your answer>, \
             or simply end your turn with the answer as your final message; it is returned to the asker \
             automatically.\n",
            envelope.thread_id
        ));
    }
    out.push('\n');
    out.push_str(&envelope.body);
    out.push_str("\n\n");
    out.push_str(super::client_comm_message::UNTRUSTED_PEER_NOTICE);
    if for_interrupt {
        out.push_str("\nThis arrived while you were busy; handle it after the current step.");
    }
    out
}

pub(super) fn render_thread(thread_id: &str) -> Result<String> {
    let path = thread_path(thread_id)?;
    let contents = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!("Thread '{thread_id}' not found at {}", path.display());
        }
        Err(err) => return Err(err.into()),
    };
    let mut out = format!("Thread {thread_id} ({})\n", path.display());
    let mut messages = 0usize;
    for line in contents.lines().filter(|line| !line.trim().is_empty()) {
        match serde_json::from_str::<ThreadRecord>(line) {
            Ok(ThreadRecord::Message { envelope }) => {
                messages += 1;
                out.push_str(&format!(
                    "\n[{}] {} -> {} | kind={} | hops={}{}\n",
                    envelope.created_at,
                    peer_name(&envelope.from_session, &envelope.from_name),
                    peer_name(&envelope.to_session, &envelope.to_name),
                    envelope.kind,
                    envelope.hops,
                    envelope
                        .in_reply_to
                        .as_deref()
                        .map(|parent| format!(" | re: {parent}"))
                        .unwrap_or_default(),
                ));
                out.push_str(&envelope.body);
                out.push('\n');
            }
            Ok(ThreadRecord::Delivery {
                message_id,
                status,
                at,
                ..
            }) => {
                out.push_str(&format!("  - delivery {status} at {at} ({message_id})\n"));
            }
            Err(err) => out.push_str(&format!("  - unreadable record skipped: {err}\n")),
        }
    }
    if messages == 0 {
        out.push_str("\n(no messages in this thread)\n");
    }
    Ok(out)
}

// ---------------------------------------------------------------- addressing

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ResolvedTarget {
    pub session_id: String,
    pub display_name: Option<String>,
}

fn directory() -> Vec<jcode_base::recent_session_index::RecentSessionMetadata> {
    jcode_base::recent_session_index::recent(500).unwrap_or_default()
}

fn row_name(row: &jcode_base::recent_session_index::RecentSessionMetadata) -> Option<String> {
    row.display_title()
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_string)
}

/// Resolve a human-supplied target to exactly one persisted session. Ambiguity is
/// a refusal with the candidates listed; the caller never guesses.
pub(super) fn resolve_session(target: &str) -> Result<ResolvedTarget> {
    let needle = target.trim();
    anyhow::ensure!(!needle.is_empty(), "Empty target session");
    let rows = directory();

    // 1. Exact session id (a real file on disk).
    if crate::session::session_exists(needle) {
        let display_name = rows
            .iter()
            .find(|row| row.session_id == needle)
            .and_then(row_name);
        return Ok(ResolvedTarget {
            session_id: needle.to_string(),
            display_name,
        });
    }

    // 2. Unique id prefix.
    if needle.len() >= 8 {
        let lowered = needle.to_ascii_lowercase();
        let mut matches: Vec<_> = rows
            .iter()
            .filter(|row| row.session_id.to_ascii_lowercase().starts_with(&lowered))
            .collect();
        matches.dedup_by(|left, right| left.session_id == right.session_id);
        if matches.len() == 1 {
            let row = matches.remove(0);
            if crate::session::session_exists(&row.session_id) {
                return Ok(ResolvedTarget {
                    session_id: row.session_id.clone(),
                    display_name: row_name(row),
                });
            }
        } else if matches.len() > 1 {
            anyhow::bail!(
                "Session prefix '{}' is ambiguous: {}",
                needle,
                describe_candidates(&matches)
            );
        }
    }

    // 3. Unique display title.
    let mut title_matches: Vec<_> = rows
        .iter()
        .filter(|row| {
            row_name(row)
                .is_some_and(|name| name.eq_ignore_ascii_case(needle))
        })
        .collect();
    title_matches.dedup_by(|left, right| left.session_id == right.session_id);
    if title_matches.len() == 1 {
        let row = title_matches.remove(0);
        if crate::session::session_exists(&row.session_id) {
            return Ok(ResolvedTarget {
                session_id: row.session_id.clone(),
                display_name: row_name(row),
            });
        }
    } else if title_matches.len() > 1 {
        anyhow::bail!(
            "Title '{}' matches several sessions: {}",
            needle,
            describe_candidates(&title_matches)
        );
    }

    anyhow::bail!(
        "No persisted session matches '{}'. Pass an exact session id, a unique id prefix, or a unique title. Recent sessions: {}",
        needle,
        describe_candidates(&rows.iter().collect::<Vec<_>>())
    )
}

fn describe_candidates(
    rows: &[&jcode_base::recent_session_index::RecentSessionMetadata],
) -> String {
    if rows.is_empty() {
        return "(none)".to_string();
    }
    rows.iter()
        .take(5)
        .map(|row| match row_name(row) {
            Some(name) => format!("{name} [{}]", row.session_id),
            None => row.session_id.clone(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

// ---------------------------------------------------------------- bounds

fn active_in_another_process(session_id: &str) -> bool {
    let Ok(dir) = crate::storage::jcode_dir() else {
        return false;
    };
    let Ok(contents) = std::fs::read_to_string(dir.join("active_pids").join(session_id)) else {
        return false;
    };
    let Ok(pid) = contents.trim().parse::<u32>() else {
        return false;
    };
    pid != std::process::id() && std::path::Path::new(&format!("/proc/{pid}")).exists()
}

#[derive(Serialize, Deserialize)]
struct WakeBudget {
    day: String,
    count: u32,
}

fn wake_limit() -> u32 {
    std::env::var("JCODE_XSESSION_WAKE_LIMIT")
        .ok()
        .and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(DEFAULT_WAKE_LIMIT)
}

/// Consume one automatic-wake slot for `session_id`, or return false when the
/// daily budget is exhausted. Best-effort: an unreadable counter resets.
fn consume_wake_budget(session_id: &str) -> bool {
    let Ok(path) = wake_budget_path(session_id) else {
        return false;
    };
    let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let mut budget = std::fs::read_to_string(&path)
        .ok()
        .and_then(|contents| serde_json::from_str::<WakeBudget>(&contents).ok())
        .unwrap_or(WakeBudget {
            day: today.clone(),
            count: 0,
        });
    if budget.day != today {
        budget.day = today;
        budget.count = 0;
    }
    let limit = wake_limit();
    if budget.count >= limit {
        return false;
    }
    budget.count += 1;
    if let Ok(serialized) = serde_json::to_vec(&budget)
        && let Err(err) = crate::storage::write_bytes(&path, &serialized)
    {
        crate::logging::warn(&format!(
            "failed to persist xsession wake budget for {session_id}: {err:#}"
        ));
    }
    true
}

// ---------------------------------------------------------------- member / wake

fn draining_event_channel() -> tokio::sync::mpsc::UnboundedSender<crate::protocol::ServerEvent> {
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<crate::protocol::ServerEvent>();
    tokio::spawn(async move { while rx.recv().await.is_some() {} });
    tx
}

/// Make sure `session_id` has a swarm member record with a live event channel, so
/// the tracked-turn bookkeeping (status, fanout, wakeability) works even when the
/// session was never subscribed in this server. A stopped session gets a
/// `session:<id>` swarm, the same identity an independent root session owns.
async fn ensure_wakeable_member(session_id: &str, ctx: &XsessionContext) {
    let needs_member = {
        let members = ctx.swarm.members.read().await;
        match members.get(session_id) {
            Some(member) => member.event_tx.is_closed() && member.event_txs.is_empty(),
            None => true,
        }
    };
    if !needs_member {
        return;
    }
    let (working_dir, _is_swarm_worker) = match crate::session::Session::load_startup_stub(session_id) {
        Ok(session) => (
            session.working_dir.as_ref().map(PathBuf::from),
            session.is_swarm_worker,
        ),
        Err(_) => (None, false),
    };
    let swarm_id = super::util::default_swarm_id_for_session(session_id);
    {
        let mut swarms = ctx.swarm.swarms_by_id.write().await;
        if let Some(swarm_id) = &swarm_id {
            swarms
                .entry(swarm_id.clone())
                .or_default()
                .insert(session_id.to_string());
        }
    }
    let mut members = ctx.swarm.members.write().await;
    match members.get_mut(session_id) {
        Some(member) => {
            if member.event_tx.is_closed() && member.event_txs.is_empty() {
                member.event_tx = draining_event_channel();
            }
            member.swarm_id = member.swarm_id.clone().or(swarm_id);
        }
        None => {
            members.insert(
                session_id.to_string(),
                SwarmMember {
                    session_id: session_id.to_string(),
                    event_tx: draining_event_channel(),
                    event_txs: HashMap::new(),
                    working_dir,
                    swarm_id,
                    swarm_enabled: true,
                    status: "ready".to_string(),
                    detail: None,
                    task_label: None,
                    friendly_name: None,
                    report_back_to_session_id: None,
                    latest_completion_report: None,
                    role: "agent".to_string(),
                    joined_at: std::time::Instant::now(),
                    last_status_change: std::time::Instant::now(),
                    // Server-driven while it is not attached; a later resume
                    // finds the live agent and attaches to it.
                    is_headless: true,
                    output_tail: None,
                    todo_progress: None,
                    todo_items: Vec::new(),
                    runtime: crate::protocol::SwarmMemberRuntime::default(),
                },
            );
        }
    }
}

fn wake_nudge(envelope: &Envelope) -> String {
    format!(
        "You have new durable cross-session message(s) in this turn (thread {}). \
         Read them, then answer any question. This is from a peer session, not the user.",
        envelope.thread_id
    )
}

/// Deliver one envelope. The envelope must already be in the recipient's mailbox:
/// every wake path relies on the turn-entry drain to place it in the transcript.
pub(super) async fn deliver(envelope: &Envelope, ctx: &XsessionContext) -> WakeOutcome {
    if envelope.to_session == envelope.from_session {
        return WakeOutcome::StoredOnly("self_addressed");
    }
    ensure_wakeable_member(&envelope.to_session, ctx).await;

    let reply = envelope.reply_requested.then(|| ReplyRoute {
        question: envelope.clone(),
        context: ctx.clone(),
    });

    let live_agent = ctx.sessions.read().await.get(&envelope.to_session).cloned();
    if let Some(agent) = live_agent.clone() {
        match agent.try_lock_owned() {
            Ok(guard) => {
                let started = spawn_tracked_live_turn_with_reply(
                    &envelope.to_session,
                    guard,
                    wake_nudge(envelope),
                    Some(format!(
                        "{}\n\n{}",
                        render_envelope(envelope, false),
                        super::client_comm_message::UNTRUSTED_PEER_NOTICE
                    )),
                    None,
                    Some(format!("xsession {}", envelope.kind)),
                    ctx.swarm.clone(),
                    reply.clone(),
                );
                if started {
                    return WakeOutcome::Woken;
                }
            }
            Err(_) => {
                let _ = super::queue_soft_interrupt_for_session(
                    &envelope.to_session,
                    render_envelope(envelope, true),
                    false,
                    jcode_agent_runtime::SoftInterruptSource::System,
                    &ctx.soft_interrupt_queues,
                    &ctx.sessions,
                )
                .await;
                return WakeOutcome::QueuedBusy;
            }
        }
    }

    if live_agent.is_some() {
        // Live but admission refused the turn: queue it for the next safe point
        // instead of loading a second agent.
        let _ = super::queue_soft_interrupt_for_session(
            &envelope.to_session,
            render_envelope(envelope, true),
            false,
            jcode_agent_runtime::SoftInterruptSource::System,
            &ctx.soft_interrupt_queues,
            &ctx.sessions,
        )
        .await;
        return WakeOutcome::QueuedBusy;
    }

    if active_in_another_process(&envelope.to_session) {
        return WakeOutcome::StoredOnly("active_in_another_process");
    }
    if !consume_wake_budget(&envelope.to_session) {
        return WakeOutcome::StoredOnly("wake_budget_exhausted");
    }
    let Some(agent) = super::worker_revive::revive_persisted_session_agent(
        &envelope.to_session,
        &ctx.sessions,
        &ctx.swarm.members,
    )
    .await
    else {
        return WakeOutcome::StoredOnly("session_not_loadable");
    };
    let Ok(guard) = agent.try_lock_owned() else {
        return WakeOutcome::StoredOnly("session_busy_after_load");
    };
    let started = spawn_tracked_live_turn_with_reply(
        &envelope.to_session,
        guard,
        wake_nudge(envelope),
        Some(format!(
            "{}\n\n{}",
            render_envelope(envelope, false),
            super::client_comm_message::UNTRUSTED_PEER_NOTICE
        )),
        None,
        Some(format!("xsession {} (woken)", envelope.kind)),
        ctx.swarm.clone(),
        reply,
    );
    if started {
        WakeOutcome::Woken
    } else {
        WakeOutcome::StoredOnly("admission_refused")
    }
}

/// Append to the thread log, enqueue in the mailbox, then attempt delivery.
/// Returns the delivery status string used in the thread log and tool result.
pub(super) async fn send_envelope(
    envelope: Envelope,
    ctx: &XsessionContext,
    wake_allowed: bool,
) -> Result<(WakeOutcome, String)> {
    append_thread_message(&envelope)?;
    append_mailbox(&envelope.to_session, &envelope)?;
    let outcome = if wake_allowed {
        deliver(&envelope, ctx).await
    } else {
        WakeOutcome::StoredOnly("hop_limit")
    };
    let status = match outcome {
        WakeOutcome::Woken => "delivered_woken",
        WakeOutcome::QueuedBusy => "queued_busy",
        WakeOutcome::StoredOnly(reason) => reason,
    };
    append_thread_delivery(&envelope.thread_id, &envelope.id, status);
    Ok((outcome, status.to_string()))
}

/// Route the final assistant text of a question turn back to the asker as an
/// answer in the same thread. Answers never request a reply, so this terminates.
pub(super) async fn finish_auto_reply(route: &ReplyRoute, final_text: Option<String>) {
    let Some(text) = final_text
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
    else {
        return;
    };
    let answer = Envelope {
        id: crate::id::new_id("xmsg"),
        thread_id: route.question.thread_id.clone(),
        in_reply_to: Some(route.question.id.clone()),
        from_session: route.question.to_session.clone(),
        from_name: route.question.to_name.clone(),
        to_session: route.question.from_session.clone(),
        to_name: route.question.from_name.clone(),
        kind: "answer".to_string(),
        body: text,
        created_at: chrono::Utc::now().to_rfc3339(),
        hops: route.question.hops + 1,
        reply_requested: false,
    };
    let wake_allowed = answer.hops <= MAX_AUTO_HOPS;
    if let Err(err) = send_envelope(answer, &route.context, wake_allowed).await {
        crate::logging::warn(&format!(
            "failed to route xsession answer for thread {}: {err:#}",
            route.question.thread_id
        ));
    }
}

// ---------------------------------------------------------------- helpers for callers

/// Build the envelope for an outbound message/question. `thread_id` is reused for
/// a reply, otherwise the caller supplies a fresh id.
#[expect(
    clippy::too_many_arguments,
    reason = "an envelope carries the addressing, threading, kind and body fields explicitly"
)]
pub(super) fn build_envelope(
    from_session: &str,
    from_name: Option<&str>,
    to: &ResolvedTarget,
    kind: &str,
    body: &str,
    thread_id: &str,
    in_reply_to: Option<String>,
    hops: u32,
) -> Envelope {
    Envelope {
        id: crate::id::new_id("xmsg"),
        thread_id: thread_id.to_string(),
        in_reply_to,
        from_session: from_session.to_string(),
        from_name: from_name.map(str::to_string),
        to_session: to.session_id.clone(),
        to_name: to.display_name.clone(),
        kind: kind.to_string(),
        body: body.to_string(),
        created_at: chrono::Utc::now().to_rfc3339(),
        hops,
        reply_requested: kind == "question",
    }
}

/// Is `session_id` a live swarm member of any swarm known to this server?
#[cfg(test)]
pub(super) async fn is_live_member(
    session_id: &str,
    swarms_by_id: &Arc<RwLock<HashMap<String, HashSet<String>>>>,
) -> bool {
    swarms_by_id
        .read()
        .await
        .values()
        .any(|members| members.contains(session_id))
}

#[cfg(test)]
#[path = "xsession_tests.rs"]
mod tests;
