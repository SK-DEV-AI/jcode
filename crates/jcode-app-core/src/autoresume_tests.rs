//! AUTORESUME eligibility tests (design §1 table + §3/§5 gates).
//!
//! The half that matters most is the NEGATIVE one: an idle orphan must NOT
//! resume. Resuming a session with nothing in flight spends the user's calls on
//! a session with no pending work, which is the failure mode this feature exists
//! to avoid.

use super::*;
use crate::session::MarkerEvidence;

fn base_inputs() -> CrashResumeInputs {
    CrashResumeInputs {
        session_id: "session_midturn_1".to_string(),
        status: SessionStatus::Crashed {
            message: Some("Process 1234 exited unexpectedly".to_string()),
        },
        last_active_at: chrono::Utc::now() - chrono::Duration::seconds(30),
        marker_evidence: MarkerEvidence::Positive,
        marker_dir_readable: true,
        has_recovery_copy: false,
        has_reload_record: false,
        attempt_spent: false,
        already_live: false,
        is_automation: false,
        enabled: true,
        boot_budget: 3,
    }
}

#[test]
fn mid_turn_death_with_leftover_marker_resumes() {
    let decision = decide_auto_resume(&base_inputs());
    assert!(
        decision.is_eligible(),
        "a leftover streaming marker proves mid-turn death, which is exactly the class worth spending on: {:?}",
        decision
    );
    assert_eq!(decision.class(), CrashClass::MidTurn);
}

#[test]
fn idle_orphan_does_not_resume() {
    // THE regression this feature must never get wrong. Dead PID + no marker:
    // `StreamingGuard` cleared it on an orderly exit, so nothing was in flight.
    // Resuming would spend the user's calls on a session with no pending work.
    let mut inputs = base_inputs();
    inputs.marker_evidence = MarkerEvidence::Unverifiable;
    let decision = decide_auto_resume(&inputs);
    assert!(
        !decision.is_eligible(),
        "idle orphans must never resume: {decision:?}"
    );
    assert_eq!(decision.class(), CrashClass::IdleOrphan);
    let line = decision.trace_line("session_idle_1");
    assert!(line.contains("eligible=false"), "{line}");
    assert!(
        line.contains("StreamingGuard"),
        "the ineligibility must be self-explaining so 'why didn't X resume?' needs no re-deriving: {line}"
    );
}

#[test]
fn idle_orphan_persisted_closed_never_reaches_the_predicate() {
    // The detector stamps Closed for a dead PID with no marker, so the status
    // gate alone already excludes the class end-to-end.
    let mut inputs = base_inputs();
    inputs.status = SessionStatus::Closed;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::Unloadable);
}

#[test]
fn unreadable_marker_dir_never_auto_spends() {
    // Design §5: the fail-noisy branch is a guess, not evidence. Even with a
    // positive-looking marker, an unreadable directory must not fire spend.
    let mut inputs = base_inputs();
    inputs.marker_dir_readable = false;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::FailNoisyMarkerDir);
}

#[test]
fn kill_switch_off_blocks_every_class() {
    // Design §3: "no flag = no ship", and it is the FIRST thing checked.
    let mut inputs = base_inputs();
    inputs.enabled = false;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::KillSwitchOff);
}

#[test]
fn spent_attempt_blocks_a_second_resume() {
    // Design §3: exactly 1 attempt, then dead-letter forever.
    let mut inputs = base_inputs();
    inputs.attempt_spent = true;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::AttemptBudgetSpent);
}

#[test]
fn reload_recovery_record_fences_out_double_continuation() {
    // Design §5: the planned-reload path already continued this session;
    // resuming it again is double spend plus two writers on one turn.
    let mut inputs = base_inputs();
    inputs.has_reload_record = true;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::ReloadInterrupted);
}

#[test]
fn recovery_copy_fences_out_the_parent() {
    // Design §1: resuming the parent AND keeping the recovery copy
    // double-counts the work.
    let mut inputs = base_inputs();
    inputs.has_recovery_copy = true;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::AlreadyRecovered);
}

#[test]
fn automation_runs_never_auto_spend() {
    // Design §1: historian-hook runs are MAYBE/default NO. Parented swarm
    // workers are in the same class — their transcript is not user behavior.
    let mut inputs = base_inputs();
    inputs.is_automation = true;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::Automation);
}

#[test]
fn stale_crash_is_stricter_than_the_restore_window() {
    // Design §5: 24h restore window, but resume only within 1h — a turn
    // interrupted 20h ago resumes into stale context.
    let mut inputs = base_inputs();
    inputs.last_active_at =
        chrono::Utc::now() - chrono::Duration::seconds(AUTO_RESUME_MAX_AGE_SECS + 60);
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::TooOld);
}

#[test]
fn boot_cap_blocks_further_resumes() {
    let mut inputs = base_inputs();
    inputs.boot_budget = 0;
    let decision = decide_auto_resume(&inputs);
    assert!(!decision.is_eligible(), "{decision:?}");
    assert_eq!(decision.class(), CrashClass::BootCapReached);
}

#[test]
fn boot_budget_starts_at_the_design_cap() {
    let now = chrono::Utc::now();
    assert_eq!(boot_budget_remaining(now), AUTO_RESUME_MAX_PER_BOOT);
    assert_eq!(AUTO_RESUME_MAX_PER_BOOT, 3);
}

#[test]
fn kill_switch_parses_truthy_and_rejects_junk() {
    let _guard = crate::storage::lock_test_env();
    let previous = std::env::var_os(AUTO_RESUME_KILL_SWITCH_ENV);
    for truthy in ["1", "true", "TRUE", "yes", "on", " on "] {
        crate::env::set_var(AUTO_RESUME_KILL_SWITCH_ENV, truthy);
        assert!(auto_resume_enabled(), "{truthy} should enable");
    }
    for falsy in ["0", "false", "no", "", "maybe"] {
        crate::env::set_var(AUTO_RESUME_KILL_SWITCH_ENV, falsy);
        assert!(!auto_resume_enabled(), "{falsy} must not enable");
    }
    crate::env::remove_var(AUTO_RESUME_KILL_SWITCH_ENV);
    assert!(!auto_resume_enabled(), "unset must default OFF");
    if let Some(value) = previous {
        crate::env::set_var(AUTO_RESUME_KILL_SWITCH_ENV, value);
    }
}

#[test]
fn record_roundtrips_and_terminal_states_block_further_spend() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let record = AutoResumeRecord {
        session_id: "session_roundtrip_1".to_string(),
        crash_at: chrono::Utc::now().to_rfc3339(),
        class: CrashClass::MidTurn.as_str().to_string(),
        marker_evidence: MarkerEvidenceWire::Positive,
        attempts: 1,
        status: AutoResumeStatus::DeadLetter,
        reason: "attempt failed".to_string(),
        created_at: chrono::Utc::now().to_rfc3339(),
        started_at: None,
        completed_at: None,
        outcome: None,
    };
    assert!(record.is_terminal());
    write_record(&record).expect("record writes");
    let loaded = load_record(&record.session_id).expect("record reloads");
    assert_eq!(loaded.status, AutoResumeStatus::DeadLetter);
    assert_eq!(loaded.marker_evidence, MarkerEvidenceWire::Positive);
    assert_eq!(loaded.attempts, 1);
    assert!(is_attempt_spent(&record.session_id));
    assert!(!loaded.is_terminal() == false);

    // An armed record (attempts = 0) has NOT spent the budget.
    let armed = AutoResumeRecord {
        status: AutoResumeStatus::Armed,
        attempts: 0,
        session_id: "session_armed_1".to_string(),
        ..record.clone()
    };
    write_record(&armed).expect("armed record writes");
    assert!(
        !is_attempt_spent(&armed.session_id),
        "arming must not consume the single attempt"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn corrupt_record_fails_closed_as_spent() {
    // A record we cannot parse is a budget we cannot enforce. Skipping one
    // resume beats spending twice.
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let session_id = "session_corrupt_record_1";
    let path = record_path(session_id).expect("record path");
    std::fs::create_dir_all(path.parent().expect("record dir")).expect("dir");
    std::fs::write(&path, b"{ not json").expect("garbage record");
    assert!(
        is_attempt_spent(session_id),
        "a corrupt record must count as spent (fail-closed)"
    );

    crate::env::remove_var("JCODE_HOME");
}

#[test]
fn spent_attempts_drive_the_boot_budget() {
    let _guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", temp.path());

    let now = chrono::Utc::now();
    assert_eq!(boot_budget_remaining(now), AUTO_RESUME_MAX_PER_BOOT);
    for index in 0..AUTO_RESUME_MAX_PER_BOOT {
        write_record(&AutoResumeRecord {
            session_id: format!("session_spent_{index}"),
            crash_at: now.to_rfc3339(),
            class: CrashClass::MidTurn.as_str().to_string(),
            marker_evidence: MarkerEvidenceWire::Positive,
            attempts: 1,
            status: AutoResumeStatus::Done,
            reason: "resumed".to_string(),
            created_at: now.to_rfc3339(),
            started_at: None,
            completed_at: None,
            outcome: None,
        })
        .expect("record writes");
    }
    assert_eq!(
        boot_budget_remaining(now),
        0,
        "a boot that already resumed {AUTO_RESUME_MAX_PER_BOOT} times must not resume again"
    );

    crate::env::remove_var("JCODE_HOME");
}
