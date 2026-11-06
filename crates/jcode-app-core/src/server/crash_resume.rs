//! AUTORESUME executor — the only place in jcode that spends a resume turn.
//!
//! Design: `docs/AUTORESUME-DESIGN.md`. The *policy* (which crash class is
//! eligible) lives in [`crate::autoresume`]; this module owns the per-store
//! idempotency rules and the single-attempt budget.
//!
//! ## Where the spent calls go
//!
//! A resumed turn is a normal model turn, so its tokens and dollars land in the
//! ordinary metering path (design §7 asks for a resume-attempt tag; that tag
//! needs a metering file outside this lane's ownership, so this slice ships the
//! attempt id in the resume record + log lines instead — see the report's §6).
//!
//! ## Per-store idempotency (design §2)
//!
//! - **Messages**: discard the crashed attempt's partial assistant messages and
//!   replay the turn from the top (`RetryRollback` precedent). Never stitch.
//! - **Memory**: `[auto]`/injected-prefix filtering already runs before any
//!   episode write (`transcript_recorder::is_user_authored`), and the direct
//!   memory-tool path already dedupes exact dupes inside `remember_in_graph`
//!   (same category + same trimmed content → reinforce, no new row). No new
//!   filter is added here; adding a second one in the resume path would be the
//!   duplicate mechanism the design is trying to avoid.
//! - **Rule episodes**: NO `already_recorded` equivalent exists, so a resumed
//!   turn must not write rule episodes. Enforced by a process-wide latch
//!   consulted at the buffer's SINGLE write point
//!   (`transcript_recorder::append_episodes`), so no resume path can bypass it.
//! - **Offload files**: resume starts a fresh offload run directory, so it can
//!   never append to (or overwrite) the crashed attempt's partial. Enforced by an
//!   RAII namespace latch consulted inside the offload writer itself.
//! - **Ledger**: keyed by run timestamp, so a resumed turn emits NEW lines and
//!   never rewrites the crashed attempt's. Nothing to do.

use super::{SwarmEvent, SwarmMember, update_member_status};
use crate::agent::Agent;
use crate::autoresume::{AutoResumeRecord, AutoResumeStatus, boot_backoff, write_record};
use crate::storage::AutoResumeOffloadScope;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use tokio::sync::{Mutex, RwLock, broadcast};

/// Re-export of the reload-recovery presence fence so the crash-side policy can
/// consult it without reaching into the server's private module tree.
pub(crate) use super::reload_recovery::has_record_for_session as has_reload_recovery_record;

/// Design §2 (offload rule): the fresh namespace for one resumed attempt.
///
/// Derived from the crash timestamp so re-planning the same crash yields the
/// same directory (idempotent), and so a resumed attempt that itself crashes and
/// is dead-lettered never reuses a spent attempt's namespace.
pub(crate) fn offload_run_namespace(session_id: &str, crash_at: &str) -> String {
    let stamp: String = crash_at
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect();
    let tail: String = stamp.chars().rev().take(8).collect();
    let tag: String = tail.chars().rev().collect();
    format!("{session_id}__autoresume_{tag}")
}

// ---------------------------------------------------------------------------
// Continuation reminder (design §2 messages rule + §5 poison-input variant)
// ---------------------------------------------------------------------------

/// Index of the first message to KEEP: everything from here on is the crashed
/// attempt's unacknowledged output, which is discarded rather than replayed or
/// stitched.
///
/// The obvious implementation is `rposition(role == User)` + 1. That is WRONG,
/// and wrong for the common case (A4 CRITICAL #1, 2026-10-18). In a tool-using
/// turn the assistant emits `ToolUse` and the runtime answers with a message
/// carrying `ContentBlock::ToolResult`, which is stored with `Role::User`. So the
/// LAST user message is the tool RESULT, not the user's instruction — the naive
/// index keeps `[.. , assistant(tool_use), user(tool_result)]` and discards
/// nothing. When the crash instead lands between the tool_use and its result,
/// that naive index sits immediately after the `tool_use`, so
/// `truncate_messages` drops the assistant message and leaves a `tool_result`
/// with no issuing `tool_use`. Providers reject that shape outright, and the
/// subsequent full-checkpoint save deletes the journal that held the rest, so
/// the turn is unrecoverable rather than merely broken.
///
/// So: walk back over any run of trailing tool-result messages, then take the
/// last genuine user message after them. The result is the same keep-point as
/// before for a plain prompt, and a tool-use-safe one for a tool turn.
///
/// Note this also means the discarded span may now INCLUDE a tool result the
/// crashed attempt already received — which is correct: the digest below is
/// computed before truncation, so the resume still learns which tools were in
/// flight.
///
/// Note this also means the discarded span now INCLUDES a tool result the
/// crashed attempt already received — which is correct: the digest below is
/// computed before truncation, so the resume still learns which tools were in
/// flight.
///
/// The `keep` clamp is the part the first revision got wrong, and its own tests
/// caught it. Two shapes pin it, and they pull in opposite directions:
///
/// - `[user, assistant(tool_use)]` — the crash landed BETWEEN the tool_use and
///   its result. The assistant turn must SURVIVE, or truncation drops the issuing
///   `tool_use` and any later `tool_result` is orphaned — a shape every provider
///   rejects.
/// - `[user, assistant(tool_use), user(tool_result), assistant(partial)]` — the
///   partial assistant output AND the tool result must both go (2 discarded),
///   because keeping them preserves the crashed attempt's unacknowledged output,
///   which the design forbids.
///
/// So the keep-point is the last genuine user message (tool results are stored
/// as `Role::User` and must be excluded by content), extended FORWARD over a
/// trailing assistant turn that issues `tool_use`. Trailing tool RESULTS are
/// never preserved: an unanswered `tool_use` is fine (the replayed turn re-issues
/// it), an unanswered `tool_result` is not.
pub(crate) fn trailing_user_message_index(session: &crate::session::Session) -> usize {
    // The orphan clamp belongs to TRUNCATION only, so it is applied here and not
    // inside the shared boundary helper. `summarize_crashed_tool_activity` needs
    // the RAW boundary — see its comment for why clamping would erase the digest.
    raw_user_message_index(session).max(last_tool_use_turn_end(session))
}

/// The last GENUINE user message, ignoring trailing tool results. A tool result
/// is stored with `Role::User`, so role alone cannot tell "the user spoke" from
/// "the runtime answered a tool call" — the content check is what separates them.
fn raw_user_message_index(session: &crate::session::Session) -> usize {
    let messages = &session.messages;
    let mut cursor = messages.len();
    while cursor > 0 && is_tool_result_message(&messages[cursor - 1]) {
        cursor -= 1;
    }
    messages[..cursor]
        .iter()
        .rposition(|message| {
            message.role == crate::message::Role::User && !is_tool_result_message(message)
        })
        .map(|index| index + 1)
        .unwrap_or(0)
}

/// End index (exclusive) just past the last assistant turn that issues a
/// `tool_use`, or 0 when there is none.
///
/// The clamp extends FORWARD. An assistant turn that issues `tool_use` is a
/// COMPLETE turn, not partial output: it emitted tool calls and stopped. So when
/// the crash landed while such a turn was the last real work, it is kept and
/// there is nothing to discard. Extending forward (not backward) is what
/// satisfies both pinned shapes:
///   [user, assistant(tool_use)]                             -> keep 2, discard 0
///   [user, assistant(tool_use), result, assistant(partial)]  -> keep 2, discard 2
/// The second case also shows why the clamp stops at the tool_use turn: the tool
/// RESULT after it is discarded along with the partial assistant output, and the
/// surviving `tool_use` is simply re-issued by the replayed turn. A `tool_use`
/// without its result is safe; a `tool_result` without its issuing `tool_use` is
/// not, and `assert_no_orphaned_tool_result` pins exactly that asymmetry.
fn last_tool_use_turn_end(session: &crate::session::Session) -> usize {
    session
        .messages
        .iter()
        .rposition(issues_tool_use)
        .map(|index| index + 1)
        .unwrap_or(0)
}

fn is_tool_result_message(message: &jcode_base::session::StoredMessage) -> bool {
    message
        .content
        .iter()
        .any(|block| matches!(block, crate::message::ContentBlock::ToolResult { .. }))
}

fn issues_tool_use(message: &jcode_base::session::StoredMessage) -> bool {
    message.role == crate::message::Role::Assistant
        && message
            .content
            .iter()
            .any(|block| matches!(block, crate::message::ContentBlock::ToolUse { .. }))
}

/// Design §5 poison-input variant: a *digest* of the crashed attempt's tool
/// activity, never its arguments. A crash caused by the input itself (malformed
/// tool result, adversarial content, OOM-shaped context) must not be replayed
/// verbatim or the resume burns 2x spend for zero progress.
pub(crate) fn summarize_crashed_tool_activity(session: &crate::session::Session) -> Option<String> {
    // Deliberately the RAW boundary, NOT `trailing_user_message_index`. That one
    // carries the orphan clamp, which extends the keep-point over a trailing
    // assistant `tool_use` turn because truncation must never drop the issuing
    // tool_use. But the digest describes the DISCARDED span — the crashed
    // attempt's tool activity — so clamping first would shrink the tail to empty
    // and silently lose the digest entirely. That is precisely what
    // `resume_digest_names_tools_but_never_their_arguments` catches. Digest the
    // raw span; truncate the clamped span.
    let keep = raw_user_message_index(session);
    let tail = session.messages.get(keep..)?;
    let mut tools: Vec<String> = Vec::new();
    for message in tail {
        for block in &message.content {
            if let crate::message::ContentBlock::ToolUse { name, .. } = block {
                let name = name.trim();
                if !name.is_empty() && !tools.iter().any(|seen| seen == name) {
                    tools.push(name.to_string());
                }
            }
        }
    }
    if tools.is_empty() {
        return None;
    }
    Some(crate::util::truncate_str(&tools.join(", "), 120).to_string())
}

/// Build the continuation reminder and DISCARD the crashed attempt's partial
/// assistant messages (design §2 messages rule).
///
/// `truncate_messages` is the only state mutation, and it is the
/// `RetryRollback` precedent: partial output is disposable, the turn replays
/// cleanly. Never stitch — the user saw at most a truncated stream, and
/// stitching would fabricate a turn boundary that never existed. The discarded
/// partial stays in the journal append log for forensics.
///
/// Returns `(reminder, discarded_count)`.
pub(crate) fn prepare_resume_turn(session: &mut crate::session::Session) -> (String, usize) {
    let keep = trailing_user_message_index(session);
    let total = session.messages.len();
    let digest = summarize_crashed_tool_activity(&*session);
    let discarded = total.saturating_sub(keep);
    if discarded > 0 {
        session.truncate_messages(keep);
        crate::logging::info(&format!(
            "auto-resume: discarded {discarded} partial assistant message(s) from session {} (design §2: replay the turn, never stitch partial output)",
            session.id
        ));
    }
    let detail = match digest {
        Some(activity) => format!("during {activity}"),
        None => String::new(),
    };
    let reminder = format!(
        "The previous attempt at this task died mid-turn {detail}. Its partial output was \
discarded and the turn replays from the top. Re-derive what still needs doing from the \
conversation above rather than assuming any step completed. Do NOT blindly re-issue the \
previous attempt's last tool call with identical arguments: if that input is what killed \
the process (malformed tool result, adversarial content, or an oversized payload), retry \
with a smaller scope or stop and say what you need."
    );
    (reminder, discarded)
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

type SessionAgents = Arc<RwLock<HashMap<String, Arc<Mutex<Agent>>>>>;

/// Everything the executor needs to run one resume attempt.
pub(crate) struct CrashResumeContext<'a> {
    pub sessions: &'a SessionAgents,
    pub members: &'a Arc<RwLock<HashMap<String, SwarmMember>>>,
    pub swarms_by_id: &'a Arc<RwLock<HashMap<String, HashSet<String>>>>,
    pub event_history: &'a Arc<RwLock<VecDeque<SwarmEvent>>>,
    pub event_counter: &'a Arc<AtomicU64>,
    pub swarm_event_tx: &'a broadcast::Sender<SwarmEvent>,
}

/// Run one auto-resume attempt for `record`. Returns `true` when the attempt
/// actually started (so a caller can count it against the boot budget).
///
/// Every failure path here is fail-closed: it dead-letters the record rather
/// than retrying, so a resume can never loop.
pub(crate) async fn run_resume_attempt(
    record: &AutoResumeRecord,
    context: CrashResumeContext<'_>,
) -> bool {
    let session_id = record.session_id.clone();

    // Design §6 user preemption: yield while any foreground user turn is
    // active, so background spend never competes with a user paying attention.
    while crate::turn_cancel_registry::has_any_active_turn() {
        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
    }

    // Re-check the budget at the last possible moment: the plan is computed at
    // boot, but the attempt fires later, and a resumed turn can itself die and
    // leave a record that must not be re-spent.
    if crate::autoresume::is_attempt_spent(&session_id) {
        crate::logging::info(&format!(
            "crash_resume_decision session={session_id} eligible=false class=attempt_budget_spent \
reason=attempt was consumed between plan and execution"
        ));
        return false;
    }

    let agent = {
        let guard = context.sessions.read().await;
        guard.get(&session_id).cloned()
    };
    let Some(agent) = agent else {
        dead_letter(&record, "no agent for this session in the daemon");
        return false;
    };

    let mut running = record.clone();
    running.status = AutoResumeStatus::Running;
    running.attempts = 1;
    running.started_at = Some(chrono::Utc::now().to_rfc3339());
    if let Err(error) = write_record(&running) {
        // A record we cannot write is a budget we cannot enforce: refuse to
        // spend rather than risk an unbounded loop.
        crate::logging::error(&format!(
            "auto-resume: refusing to spend on session {session_id}: resume record could not be written: {error}"
        ));
        return false;
    }

    // Design §3: minimum boot backoff before the attempt.
    let backoff = boot_backoff();
    if !backoff.is_zero() {
        crate::logging::info(&format!(
            "auto-resume: session {session_id} waiting {backoff:?} of boot backoff before attempt 1/1"
        ));
        tokio::time::sleep(backoff).await;
    }

    // Design §2: rule episodes read-only (checked at the buffer's single write
    // point) + a fresh offload namespace, for the whole attempt. Both are RAII
    // guards, so BOTH are restored on every exit path — including a panic in the
    // resumed turn, which previously unwound past the two manual restore
    // statements and left the process-wide rules latch stuck true for the life of
    // the process (A4 §5-E).
    let _rules_mode = jcode_base::transcript_recorder::AutoResumeRulesReadOnly::enter();
    let offload_scope = AutoResumeOffloadScope::enter(offload_run_namespace(
        &session_id,
        &record.crash_at,
    ));

    let Ok(mut guard) = Arc::clone(&agent).try_lock_owned() else {
        // A turn is already running: the owned guard IS the reservation (#1152),
        // so a busy agent means another path already owns this session.
        drop(offload_scope);
        crate::logging::info(&format!(
            "crash_resume_decision session={session_id} eligible=false class=already_live \
reason=agent is busy; another path already owns this session"
        ));
        return false;
    };

    let (reminder, discarded) = {
        let agent_ref = &mut *guard;
        prepare_resume_turn(agent_ref.session_mut())
    };

    let event_tx =
        crate::server::state::session_event_fanout_sender(session_id.clone(), Arc::clone(context.members));

    let members = Arc::clone(context.members);
    let swarms_by_id = Arc::clone(context.swarms_by_id);
    let event_history = Arc::clone(context.event_history);
    let event_counter = Arc::clone(context.event_counter);
    let swarm_event_tx = context.swarm_event_tx.clone();
    let resume_session_id = session_id.clone();
    // Both latches move INTO the task so they span the resumed turn itself, not
    // just the synchronous setup above. A guard created and dropped in this
    // function would restore the latches before the spawned turn even starts.
    let _rules_mode = _rules_mode;

    let handle = tokio::spawn(async move {
        update_member_status(
            &resume_session_id,
            "running",
            Some("auto-resuming crashed session".to_string()),
            &members,
            &swarms_by_id,
            Some(&event_history),
            Some(&event_counter),
            Some(&swarm_event_tx),
        )
        .await;
        let event_tx_inner = event_tx.clone();
        let result = crate::server::client_lifecycle::process_locked_message_streaming_mpsc(
            &mut guard,
            "",
            vec![],
            Some(reminder),
            event_tx_inner,
        )
        .await;
        match result {
            Ok(()) => {
                crate::logging::info(&format!(
                    "auto_resume_done session={resume_session_id} discarded_partials={discarded}"
                ));
                finish_record(
                    &running,
                    AutoResumeStatus::Done,
                    Some(format!(
                        "resumed turn completed after discarding {discarded} partial message(s)"
                    )),
                );
            }
            Err(error) => {
                crate::logging::error(&format!(
                    "auto_resume_dead_letter session={resume_session_id} reason={error:#}"
                ));
                finish_record(
                    &running,
                    AutoResumeStatus::DeadLetter,
                    Some(error.to_string()),
                );
            }
        }
        // Design §4: historian runs exactly once, after the resumed turn
        // completes or dead-letters (suppressed on the crash path). Fire the
        // session_end hook now so the historian consolidates the resumed
        // transcript.
        guard.fire_session_lifecycle_hook("session_end", "close");
        drop(offload_scope);
    });
    // The turn runs detached (it is a background spend path with its own
    // bookkeeping), so "started" means the task was spawned, not that it
    // finished.
    let _ = handle.await;
    // Design §6: jittered gap between consecutive resumes.
    tokio::time::sleep(crate::autoresume::inter_resume_jitter()).await;
    true
}

fn finish_record(record: &AutoResumeRecord, status: AutoResumeStatus, outcome: Option<String>) {
    let mut final_record = record.clone();
    final_record.status = status;
    final_record.completed_at = Some(chrono::Utc::now().to_rfc3339());
    final_record.outcome = outcome;
    if let Err(error) = write_record(&final_record) {
        crate::logging::error(&format!(
            "auto-resume: could not persist final resume record for {}: {error}",
            record.session_id
        ));
    }
    crate::logging::info(&format!(
        "crash_resume_decision session={} final_status={}",
        record.session_id,
        status.as_str()
    ));
}

/// Dead-letter without spending: the record is terminal, so no future boot can
/// auto-fire this session again.
fn dead_letter(record: &AutoResumeRecord, reason: &str) {
    crate::logging::error(&format!(
        "auto_resume_dead_letter session={} reason={reason} (no spend)",
        record.session_id
    ));
    finish_record(record, AutoResumeStatus::DeadLetter, Some(reason.to_string()));
}

#[cfg(test)]
#[path = "crash_resume_tests.rs"]
mod crash_resume_tests;
