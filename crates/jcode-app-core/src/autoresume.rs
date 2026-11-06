//! AUTORESUME — crashed sessions finish their interrupted turn instead of dying.
//!
//! Design: `docs/AUTORESUME-DESIGN.md` (fork root `docs/`). This module holds
//! the *policy* half: the eligibility predicate, the durable resume record, and
//! the boot-time decision sweep. The executor that actually spends the resume
//! turn lives in [`crate::server::crash_resume`], which needs server swarm
//! state this module deliberately does not know about.
//!
//! ## The disposition rule (design §1)
//!
//! Resume **iff** the PID detector stamped `Crashed` via the *streaming-marker
//! branch*, and only with **positive** marker evidence. A leftover streaming
//! marker proves mid-turn death because `StreamingGuard` clears it on every
//! orderly exit (normal return, `?`, interrupt, panic). Idle orphans (dead PID,
//! no marker) never resume: nothing was in flight, and resuming them would spend
//! the user's calls on a session with no pending work.
//!
//! ## Fail-closed posture
//!
//! Every gate below answers "ineligible" unless it has positive evidence. This
//! feature spends the user's inference budget with nobody watching, so firing
//! when uncertain is worse than not firing at all. Every decision — eligible or
//! not — is logged loudly (design §7: silent skips are how users lose trust in a
//! feature that spends money).

use crate::server::crash_resume::has_reload_recovery_record;
use crate::session::{MarkerEvidence, Session, SessionStatus};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Design §5: crash-resume eligibility is STRICTER than `arm_auto_restore`'s
/// 24h window. A turn interrupted 20 hours ago resumes into a world where its
/// context is stale. Policy constant, not a magic number.
pub const AUTO_RESUME_MAX_AGE_SECS: i64 = 60 * 60;

/// Design §3: exactly ONE auto-resume attempt per crash. If that attempt itself
/// dies, the session is dead-lettered forever.
pub const AUTO_RESUME_MAX_ATTEMPTS: u32 = 1;

/// Design §3: cap the blast radius per boot — bounds worst-case background
/// spend on a box that crashed with 20 workers alive.
pub const AUTO_RESUME_MAX_PER_BOOT: usize = 3;

/// Design §3: backoff before the attempt, so a poison-input crash loop (§5)
/// cannot spin faster than a human can intervene.
pub const AUTO_RESUME_MIN_BACKOFF: std::time::Duration = std::time::Duration::from_secs(60);

/// Kill switch (design §3: "no flag = no ship").
///
/// Default OFF in this slice: boot stagger (jitter + foreground preemption)
/// landed here, but the feature stays off until the user flips it on, so
/// measurement can happen before any default change. The user turns it on
/// deliberately.
///
/// This module only ever READS the environment. It never writes
/// `~/.jcode/config.toml`.
pub const AUTO_RESUME_KILL_SWITCH_ENV: &str = "JCODE_AUTO_RESUME";

/// Test-only shrink knob for the backoff so the executor is testable without
/// sleeping 60s. Unset in production; never consulted when unset.
pub const AUTO_RESUME_BACKOFF_OVERRIDE_ENV: &str = "JCODE_AUTO_RESUME_BACKOFF_SECS";

/// Design §6: jittered gap (30-90s) between consecutive resumed attempts, so
/// a poison-input crash loop cannot lockstep with proxy rate-limit windows.
pub const AUTO_RESUME_INTER_RESUME_JITTER_MIN_SECS: u64 = 30;
pub const AUTO_RESUME_INTER_RESUME_JITTER_MAX_SECS: u64 = 90;

/// A single jittered gap for the boot stagger. Randomised per call so
/// consecutive resumes do not align with proxy rate-limit windows.
pub fn inter_resume_jitter() -> std::time::Duration {
    use rand::Rng;
    let secs = rand::rng().random_range(
        AUTO_RESUME_INTER_RESUME_JITTER_MIN_SECS..=AUTO_RESUME_INTER_RESUME_JITTER_MAX_SECS,
    );
    std::time::Duration::from_secs(secs)
}
fn resume_records_dir() -> Result<PathBuf> {
    Ok(crate::storage::jcode_dir()?.join("auto-resume"))
}

/// The kill switch, read fresh each time so it can be flipped between boots
/// without editing config or restarting a daemon.
pub fn auto_resume_enabled() -> bool {
    match std::env::var(AUTO_RESUME_KILL_SWITCH_ENV) {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Boot backoff, with the test override honored only when explicitly set.
pub fn boot_backoff() -> std::time::Duration {
    match std::env::var(AUTO_RESUME_BACKOFF_OVERRIDE_ENV) {
        Ok(value) => match value.trim().parse::<u64>() {
            Ok(secs) => std::time::Duration::from_secs(secs),
            Err(_) => AUTO_RESUME_MIN_BACKOFF,
        },
        Err(_) => AUTO_RESUME_MIN_BACKOFF,
    }
}

// ---------------------------------------------------------------------------
// Resume record (design §7: ONE struct is both the picker view and the
// permanent forensic view — no second bookkeeping system)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AutoResumeStatus {
    /// Eligible and armed, waiting out the boot backoff.
    Armed,
    /// Attempt 1/1 is running.
    Running,
    /// The resumed turn completed.
    Done,
    /// The resumed attempt died or errored. No further auto-fire, ever.
    DeadLetter,
}

impl AutoResumeStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Armed => "armed",
            Self::Running => "running",
            Self::Done => "done",
            Self::DeadLetter => "dead_letter",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MarkerEvidenceWire {
    Positive,
    Unverifiable,
}

impl MarkerEvidenceWire {
    fn from_evidence(evidence: MarkerEvidence) -> Self {
        match evidence {
            MarkerEvidence::Positive => Self::Positive,
            MarkerEvidence::Unverifiable => Self::Unverifiable,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutoResumeRecord {
    pub session_id: String,
    /// The crash this resume is for (design §3 `auto_resume_of`).
    pub crash_at: String,
    /// Design §7: which crash class fired, and on what evidence.
    pub class: String,
    pub marker_evidence: MarkerEvidenceWire,
    pub attempts: u32,
    pub status: AutoResumeStatus,
    /// Human-readable reason, reused verbatim in the picker/log lines.
    pub reason: String,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub started_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<String>,
    /// Design §7: outcome detail (error text on dead-letter, nothing on done).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<String>,
}

impl AutoResumeRecord {
    /// Design §3: a terminal record means never auto-fire again for this crash.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.status,
            AutoResumeStatus::Done | AutoResumeStatus::DeadLetter
        )
    }
}

fn sanitize_session_id(session_id: &str) -> String {
    session_id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

pub fn record_path(session_id: &str) -> Result<PathBuf> {
    Ok(resume_records_dir()?.join(format!(
        "{}.json",
        sanitize_session_id(session_id)
    )))
}

/// Load this session's resume record. A corrupt or unreadable record returns
/// `None`, which callers MUST treat as *unknown*, not as "budget available" —
/// the executor fail-closes on it (see `is_attempt_spent`).
pub fn load_record(session_id: &str) -> Option<AutoResumeRecord> {
    let path = record_path(session_id).ok()?;
    let raw = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Persist (create-or-replace) the resume record.
pub fn write_record(record: &AutoResumeRecord) -> Result<()> {
    crate::storage::write_json(&record_path(&record.session_id)?, record)
}

/// Design §3: has this crash's single attempt already been consumed?
///
/// Fail-closed: a record file that exists but cannot be parsed counts as SPENT.
/// We would rather skip one resume than spend twice.
pub fn is_attempt_spent(session_id: &str) -> bool {
    let Ok(path) = record_path(session_id) else {
        return true;
    };
    if !path.exists() {
        return false;
    }
    match load_record(session_id) {
        Some(record) => record.is_terminal() || record.attempts >= AUTO_RESUME_MAX_ATTEMPTS,
        None => true,
    }
}

// ---------------------------------------------------------------------------
// Eligibility predicate (design §8 step 1 — pure, no spend, no behavior change)
// ---------------------------------------------------------------------------

/// Which crash class this is (design §1 table).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashClass {
    /// Dead owner PID + leftover streaming marker. The one class that resumes.
    MidTurn,
    /// Dead PID, no marker: nothing was in flight, so there is nothing to finish.
    IdleOrphan,
    /// Dead PID, marker dir unreadable: the fail-noisy guess branch (§5).
    FailNoisyMarkerDir,
    /// A `session_recovery_*` copy already holds this crash's work.
    AlreadyRecovered,
    /// Interrupted by a planned `exec-reload` and already continued by the
    /// reload-recovery path (double-fire fence).
    ReloadInterrupted,
    /// Crashed too long ago for its context to be trustworthy.
    TooOld,
    /// The single attempt for this crash is already spent.
    AttemptBudgetSpent,
    /// The kill switch is off.
    KillSwitchOff,
    /// Per-boot cap reached.
    BootCapReached,
    /// Automation run (hook-spawned historian, parented worker).
    Automation,
    /// Session unloadable, or not in `Crashed` state at all.
    Unloadable,
    /// A prior boot already started this resume.
    AlreadyLive,
}

impl CrashClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MidTurn => "mid_turn",
            Self::IdleOrphan => "idle_orphan",
            Self::FailNoisyMarkerDir => "fail_noisy_marker_dir",
            Self::AlreadyRecovered => "already_recovered",
            Self::ReloadInterrupted => "reload_interrupted",
            Self::TooOld => "too_old",
            Self::AttemptBudgetSpent => "attempt_budget_spent",
            Self::KillSwitchOff => "kill_switch_off",
            Self::BootCapReached => "boot_cap_reached",
            Self::Automation => "automation",
            Self::Unloadable => "unloadable",
            Self::AlreadyLive => "already_live",
        }
    }
}

/// Everything the predicate needs, gathered once so the decision is unit
/// testable without a filesystem dance.
#[derive(Debug, Clone)]
pub struct CrashResumeInputs {
    pub session_id: String,
    pub status: SessionStatus,
    /// When the session was last active (the crash timestamp proxy).
    pub last_active_at: chrono::DateTime<chrono::Utc>,
    /// Marker evidence for this session.
    pub marker_evidence: MarkerEvidence,
    /// Whether the marker DIRECTORY itself could be read. `false` means the
    /// fail-noisy branch, which §5 forbids auto-spending on even though
    /// `marker_evidence` may look positive.
    pub marker_dir_readable: bool,
    /// A `session_recovery_*` copy exists for this session.
    pub has_recovery_copy: bool,
    /// A reload-recovery record exists (pending OR delivered) for this session.
    pub has_reload_record: bool,
    /// This session's single attempt is already consumed.
    pub attempt_spent: bool,
    /// The daemon already holds a live agent for this session.
    pub already_live: bool,
    /// Automation session (hook-triggered or parented worker).
    pub is_automation: bool,
    /// Kill switch state.
    pub enabled: bool,
    /// Remaining per-boot resume budget.
    pub boot_budget: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutoResumeDecision {
    Eligible { class: CrashClass },
    Ineligible { class: CrashClass, reason: String },
}

impl AutoResumeDecision {
    pub fn is_eligible(&self) -> bool {
        matches!(self, Self::Eligible { .. })
    }

    pub fn class(&self) -> CrashClass {
        match self {
            Self::Eligible { class } | Self::Ineligible { class, .. } => *class,
        }
    }

    /// Design §7 trace line. Ineligible is phrased exactly as loudly as
    /// eligible so "why didn't X resume?" is answerable without re-deriving.
    pub fn trace_line(&self, session_id: &str) -> String {
        match self {
            Self::Eligible { class } => format!(
                "crash_resume_decision session={session_id} eligible=true class={} evidence=leftover_streaming_marker reason=mid-turn death proved by marker left behind by a killed owner",
                class.as_str()
            ),
            Self::Ineligible { class, reason } => format!(
                "crash_resume_decision session={session_id} eligible=false class={} reason={reason}",
                class.as_str()
            ),
        }
    }
}

/// The eligibility predicate. Fail-closed: every branch must PROVE its
/// condition before returning [`AutoResumeDecision::Eligible`].
pub fn decide_auto_resume(inputs: &CrashResumeInputs) -> AutoResumeDecision {
    if !inputs.enabled {
        return ineligible(
            CrashClass::KillSwitchOff,
            "kill switch off (set JCODE_AUTO_RESUME=1 to enable)",
        );
    }
    if inputs.boot_budget == 0 {
        return ineligible(
            CrashClass::BootCapReached,
            format!("per-boot auto-resume cap of {AUTO_RESUME_MAX_PER_BOOT} reached"),
        );
    }
    if !matches!(inputs.status, SessionStatus::Crashed { .. }) {
        return ineligible(
            CrashClass::Unloadable,
            "session is not in Crashed state; an idle orphan has no pending work to finish",
        );
    }
    if inputs.already_live {
        return ineligible(
            CrashClass::AlreadyLive,
            "daemon already holds a live agent for this session",
        );
    }
    if inputs.is_automation {
        return ineligible(
            CrashClass::Automation,
            "automation run (hook-triggered or parented worker): never auto-spent",
        );
    }
    if inputs.has_recovery_copy {
        return ineligible(
            CrashClass::AlreadyRecovered,
            "a session_recovery_* copy already holds this crash's work",
        );
    }
    if inputs.has_reload_record {
        return ineligible(
            CrashClass::ReloadInterrupted,
            "reload-recovery record exists; the planned-reload path already continued it",
        );
    }
    if inputs.attempt_spent {
        return ineligible(
            CrashClass::AttemptBudgetSpent,
            "the single auto-resume attempt for this crash is already spent",
        );
    }
    if !inputs.marker_dir_readable {
        return ineligible(
            CrashClass::FailNoisyMarkerDir,
            "marker directory unreadable: the fail-noisy crash guess is not evidence to auto-spend on",
        );
    }
    if !inputs.marker_evidence.is_positive() {
        return ineligible(
            CrashClass::IdleOrphan,
            "no leftover streaming marker: StreamingGuard clears it on every orderly exit, so nothing was in flight",
        );
    }
    if age_secs(inputs.last_active_at) > AUTO_RESUME_MAX_AGE_SECS {
        return ineligible(
            CrashClass::TooOld,
            format!(
                "crash is older than the strict {AUTO_RESUME_MAX_AGE_SECS}s window (design §5); old crashes get terminal restore, not headless resume"
            ),
        );
    }
    AutoResumeDecision::Eligible {
        class: CrashClass::MidTurn,
    }
}

fn ineligible(class: CrashClass, reason: impl Into<String>) -> AutoResumeDecision {
    AutoResumeDecision::Ineligible {
        class,
        reason: reason.into(),
    }
}

fn age_secs(at: chrono::DateTime<chrono::Utc>) -> i64 {
    (chrono::Utc::now() - at).num_seconds()
}

// ---------------------------------------------------------------------------
// Boot sweep (design §3 backoff + §6 bounded blast radius)
// ---------------------------------------------------------------------------

/// Decide for every recently-crashed session on disk. Zero spend: this only
/// reads state and writes `Armed` records. Returns the eligible records, most
/// recent crash first (design §6 ordering).
pub fn plan_auto_resume(now: chrono::DateTime<chrono::Utc>) -> Vec<AutoResumeRecord> {
    let _ = sweep_stale_records(now);

    let enabled = auto_resume_enabled();
    let mut budget = boot_budget_remaining(now);
    let mut plan = Vec::new();

    // `find_recent_crashed_sessions` is already sorted most-recent-crash-first
    // by the PID detector, which is the ordering design §6 asks for.
    for (session_id, _display_name) in crate::session::find_recent_crashed_sessions() {
        if budget == 0 {
            crate::logging::info(&format!(
                "crash_resume_decision eligible=false class={} reason=per-boot auto-resume cap of {AUTO_RESUME_MAX_PER_BOOT} reached; remaining candidates wait for manual restore",
                CrashClass::BootCapReached.as_str()
            ));
            break;
        }
        if let Some(record) = evaluate_candidate(&session_id, enabled, budget) {
            budget = budget.saturating_sub(1);
            plan.push(record);
        }
    }
    plan
}

/// Evaluate one session id. Returns the armed record when eligible; otherwise
/// logs the reason at info level (design §7) and returns `None`.
pub fn evaluate_candidate(
    session_id: &str,
    enabled: bool,
    boot_budget: usize,
) -> Option<AutoResumeRecord> {
    // EXPLICIT `Restore`: this handle is SAVED below (`detect_crash` stamps the
    // status and `session.save()` persists it), so it owns the transcript and
    // may truncate the replayed journal. `Session::load` is deliberately
    // `Inspect` so read-only callers cannot lose data, so a caller that
    // writes must ask for `Restore` by name.
    let mut session = match Session::load_for_restore(session_id) {
        Ok(session) => session,
        Err(error) => {
            crate::logging::warn(&format!(
                "crash_resume_decision session={session_id} eligible=false class={} reason=could not load session: {error}",
                CrashClass::Unloadable.as_str()
            ));
            return None;
        }
    };
    // Run the detector's own disposition FIRST so `Crashed` is already stamped
    // (and idle orphans already stamped `Closed`) by the time we decide.
    if session.detect_crash() {
        let _ = session.save();
    }
    let marker_evidence = crate::session::positive_streaming_marker(session_id);
    let decision = decide_auto_resume(&CrashResumeInputs {
        session_id: session_id.to_string(),
        status: session.status.clone(),
        last_active_at: session.last_active_at.unwrap_or(session.updated_at),
        marker_evidence,
        marker_dir_readable: streaming_marker_dir_readable(),
        has_recovery_copy: has_recovery_copy(session_id),
        has_reload_record: has_reload_recovery_record(session_id),
        attempt_spent: is_attempt_spent(session_id),
        already_live: false,
        is_automation: session.hook_trigger.is_some() || session.parent_id.is_some(),
        enabled,
        boot_budget,
    });
    let line = decision.trace_line(session_id);
    if !decision.is_eligible() {
        crate::logging::info(&line);
        return None;
    }

    let record = AutoResumeRecord {
        session_id: session_id.to_string(),
        crash_at: session
            .last_active_at
            .unwrap_or(session.updated_at)
            .to_rfc3339(),
        class: decision.class().as_str().to_string(),
        marker_evidence: MarkerEvidenceWire::from_evidence(marker_evidence),
        attempts: 0,
        status: AutoResumeStatus::Armed,
        reason: "leftover streaming marker proves mid-turn death".to_string(),
        created_at: chrono::Utc::now().to_rfc3339(),
        started_at: None,
        completed_at: None,
        outcome: None,
    };
    crate::logging::info(&format!(
        "{line} armed_at={} backoff={:?}",
        record.created_at,
        boot_backoff()
    ));
    Some(record)
}

/// Whether the streaming-marker directory can be read at all. `false` is the
/// fail-noisy branch from `crash::had_streaming_marker`, which design §5 forbids
/// auto-spending on.
pub fn streaming_marker_dir_readable() -> bool {
    match crate::storage::streaming_pids_dir() {
        Some(dir) => std::fs::read_dir(&dir).is_ok(),
        None => false,
    }
}

/// How many resumes this boot may still fire (design §3 per-boot cap).
///
/// The durable resume records ARE the spend ledger: a record that reached
/// `Running`/`Done`/`DeadLetter` spent an attempt. Records older than the crash
/// window are swept first, so this cannot drift upward forever.
pub fn boot_budget_remaining(now: chrono::DateTime<chrono::Utc>) -> usize {
    AUTO_RESUME_MAX_PER_BOOT.saturating_sub(spent_attempts(now))
}

fn spent_attempts(now: chrono::DateTime<chrono::Utc>) -> usize {
    let Ok(dir) = resume_records_dir() else {
        return 0;
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(".json"))
        })
        .filter_map(|entry| std::fs::read_to_string(entry.path()).ok())
        .filter_map(|raw| serde_json::from_str::<AutoResumeRecord>(&raw).ok())
        .filter(|record| record.status != AutoResumeStatus::Armed)
        .filter(|record| {
            record
                .created_at
                .parse::<chrono::DateTime<chrono::Utc>>()
                .map(|created| created >= now - chrono::Duration::hours(24))
                .unwrap_or(false)
        })
        .count()
}

/// Drop records older than the strict crash window so a week-old crash can
/// never be resumed later and so the boot budget cannot be permanently pinned.
fn sweep_stale_records(now: chrono::DateTime<chrono::Utc>) -> Result<usize> {
    let dir = resume_records_dir()?;
    if !dir.exists() {
        return Ok(0);
    }
    let cutoff = now - chrono::Duration::seconds(AUTO_RESUME_MAX_AGE_SECS * 2);
    let mut removed = 0usize;
    for entry in std::fs::read_dir(&dir)?.flatten() {
        let path = entry.path();
        let file_name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        if !file_name.ends_with(".json") {
            continue;
        }
        let stale = std::fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<AutoResumeRecord>(&raw).ok())
            .and_then(|record| record.created_at.parse::<chrono::DateTime<chrono::Utc>>().ok())
            .map(|created| created < cutoff)
            .unwrap_or(true);
        if !stale {
            continue;
        }
        match std::fs::remove_file(&path) {
            Ok(()) => removed += 1,
            Err(error) => crate::logging::warn(&format!(
                "auto-resume: could not remove stale record {}: {error}",
                path.display()
            )),
        }
    }
    Ok(removed)
}

/// Does a `session_recovery_*` copy already hold this session's work? Design §1
/// says resuming the parent AND keeping the recovery copy double-counts.
pub fn has_recovery_copy(session_id: &str) -> bool {
    let Ok(dir) = crate::storage::jcode_dir().map(|dir| dir.join("sessions")) else {
        return false;
    };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !stem.starts_with("session_recovery_") {
            return false;
        }
        Session::load_startup_stub(&stem)
            .map(|session| session.parent_id.as_deref() == Some(session_id))
            .unwrap_or(false)
    })
}

#[cfg(test)]
#[path = "autoresume_tests.rs"]
mod autoresume_tests;
