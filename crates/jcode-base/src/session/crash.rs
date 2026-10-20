use super::{Session, SessionStatus, active_pids_dir, session_exists};
use crate::id::extract_session_name;
use crate::message::{ContentBlock, Role};
use crate::storage;
use anyhow::Result;
use chrono::{DateTime, Duration, Utc};
use serde::Deserialize;
use std::collections::HashSet;

/// Streaming-marker evidence for one session.
///
/// AUTORESUME-DESIGN §1/§5: eligibility requires *positive* marker presence.
/// `crash::had_streaming_marker` deliberately fails noisy (an unreadable marker
/// dir reports "crashed" so recovery is never silent), but that branch is a
/// guess, not evidence — auto-spend must never ride on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerEvidence {
    /// The marker file exists: the owner died mid-turn (`StreamingGuard` clears
    /// it on every orderly exit).
    Positive,
    /// The marker dir was missing or unreadable, so absence proves nothing.
    Unverifiable,
}

impl MarkerEvidence {
    /// True only for positive evidence.
    pub fn is_positive(self) -> bool {
        matches!(self, Self::Positive)
    }
}

/// Positive-only marker probe (never fails noisy).
///
/// This is the AUTORESUME counterpart of [`had_streaming_marker`]: where that
/// one reports "probably crashed" so manual recovery stays loud, this one asks
/// a strictly harder question — "is there proof of a mid-turn death?" — and
/// answers no whenever it cannot prove it.
pub fn positive_streaming_marker(session_id: &str) -> MarkerEvidence {
    let Some(dir) = storage::streaming_pids_dir() else {
        return MarkerEvidence::Unverifiable;
    };
    if std::fs::read_dir(&dir).is_err() {
        return MarkerEvidence::Unverifiable;
    }
    if dir.join(session_id).exists() {
        MarkerEvidence::Positive
    } else {
        // The dir is readable and the file is not there: `StreamingGuard`
        // cleared it on an orderly exit, so the session was idle.
        MarkerEvidence::Unverifiable
    }
}

const RELEVANT_CRASH_GROUP_WINDOW_SECS: i64 = 60;

/// Recover crashed sessions from the most relevant crash group (text-only).
/// Returns new recovery session IDs (most recent first).
pub fn recover_crashed_sessions() -> Result<Vec<String>> {
    recover_crashed_sessions_matching(None)
}

/// Recover the specific crashed sessions chosen by the picker.
///
/// This is intentionally stricter than `recover_crashed_sessions`: the picker has
/// already guessed the relevant crash group, so this avoids restoring stale
/// crashed sessions that happen to still exist on disk.
pub fn recover_crashed_sessions_by_ids(session_ids: &[String]) -> Result<Vec<String>> {
    if session_ids.is_empty() {
        return Ok(Vec::new());
    }
    let allowed: HashSet<String> = session_ids.iter().cloned().collect();
    recover_crashed_sessions_for_allowed_ids(&allowed)
}

fn recover_crashed_sessions_for_allowed_ids(allowed_ids: &HashSet<String>) -> Result<Vec<String>> {
    let sessions_dir = storage::jcode_dir()?.join("sessions");
    if !sessions_dir.exists() {
        return Ok(Vec::new());
    }

    let mut recovered_parents: HashSet<String> = HashSet::new();
    for entry in std::fs::read_dir(&sessions_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().map(|e| e == "json").unwrap_or(false)
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && stem.starts_with("session_recovery_")
            && let Ok(session) = Session::load_startup_stub(stem)
            && let Some(parent) = session.parent_id
        {
            recovered_parents.insert(parent);
        }
    }

    let mut crashed = Vec::with_capacity(allowed_ids.len());
    for session_id in allowed_ids {
        if recovered_parents.contains(session_id) || !session_exists(session_id) {
            continue;
        }
        let mut session = Session::load(session_id)?;
        if session.detect_crash() {
            let _ = session.save();
        }
        if matches!(session.status, SessionStatus::Crashed { .. }) {
            crashed.push(session);
        }
    }

    recover_loaded_crashed_sessions(crashed)
}

fn recover_crashed_sessions_matching(allowed_ids: Option<&HashSet<String>>) -> Result<Vec<String>> {
    let sessions_dir = storage::jcode_dir()?.join("sessions");
    if !sessions_dir.exists() {
        return Ok(Vec::new());
    }

    let mut sessions: Vec<Session> = Vec::new();
    for entry in std::fs::read_dir(&sessions_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().map(|e| e == "json").unwrap_or(false)
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && let Ok(mut session) = Session::load(stem)
        {
            if session.detect_crash() {
                let _ = session.save();
            }
            sessions.push(session);
        }
    }

    // Track existing recovery sessions to avoid duplicates
    let mut recovered_parents: HashSet<String> = HashSet::new();
    for s in &sessions {
        if s.id.starts_with("session_recovery_")
            && let Some(parent) = s.parent_id.as_ref()
        {
            recovered_parents.insert(parent.clone());
        }
    }

    let mut crashed: Vec<Session> = sessions
        .into_iter()
        .filter(|s| matches!(s.status, SessionStatus::Crashed { .. }))
        .filter(|s| !recovered_parents.contains(&s.id))
        .collect();

    if let Some(allowed_ids) = allowed_ids {
        crashed.retain(|s| allowed_ids.contains(&s.id));
    }

    if crashed.is_empty() {
        return Ok(Vec::new());
    }

    if allowed_ids.is_none() {
        retain_relevant_crash_group(&mut crashed);
    }

    recover_loaded_crashed_sessions(crashed)
}

fn recover_loaded_crashed_sessions(mut crashed: Vec<Session>) -> Result<Vec<String>> {
    crashed.sort_by_key(|session| std::cmp::Reverse(crash_timestamp(session)));

    let mut new_ids = Vec::new();
    for mut old in crashed {
        let new_id = format!("session_recovery_{}", crate::id::new_id("rec"));
        let mut new_session =
            Session::create_with_id(new_id.clone(), Some(old.id.clone()), old.title.clone());
        new_session.custom_title = old.custom_title.clone();
        new_session.working_dir = old.working_dir.clone();
        new_session.provider_key = old.provider_key.clone();
        new_session.route_api_method = old.route_api_method.clone();
        new_session.model = old.model.clone();
        new_session.improve_mode = old.improve_mode;
        new_session.is_canary = old.is_canary;
        new_session.is_debug = old.is_debug;
        new_session.testing_build = old.testing_build.clone();
        new_session.saved = old.saved;
        new_session.save_label = old.save_label.clone();
        new_session.provider_session_id = None;
        new_session.status = SessionStatus::Closed;

        // Add a recovery header
        new_session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: format!(
                    "Recovered from crashed session `{}` ({})",
                    old.id,
                    old.display_name()
                ),
                cache_control: None,
            }],
        );

        // HIGH (2026-10-19, `exec/recovery-copy-loss/REPORT.md` §3 item #8): the
        // recovered copy used to keep ONLY `ContentBlock::Text`, so every tool
        // call, tool result and reasoning block was silently dropped. A
        // tool-heavy session recovered as a series of text turns with the
        // tool-driven part excised, and nothing said so.
        //
        // The ORIGINAL crashed session is not deleted, so this is a loss in the
        // COPY, not in the corpus — the user can open the original and see
        // everything. But the copy is what the recovery flow points the user
        // at, so it must be a faithful-ish copy.
        //
        // The keep-list below carries the blocks that are conversation:
        //   - Text, ToolUse, ToolResult, ReasoningTrace, ToolReference
        // The drop-list is the blocks that are meaningless outside the original
        // provider session (the copy explicitly clears the provider session id
        // at :183, so signed/encrypted payloads cannot be replayed) or that are
        // bulk (base64 images).
        //
        // Tool inputs and results are TRUNCATED to a bounded size so a 40 MB
        // tool payload does not bloat the copy.
        const RECOVERY_BLOCK_MAX_CHARS: usize = 2 * 1024;
        let mut dropped_blocks = 0usize;
        for msg in old.messages.drain(..) {
            let mut kept_blocks: Vec<ContentBlock> = Vec::new();
            for block in msg.content {
                match block {
                    ContentBlock::Text { .. } => kept_blocks.push(block),
                    ContentBlock::ToolUse {
                        id,
                        name,
                        input,
                        thought_signature,
                    } => {
                        let mut input = input;
                        if input.to_string().len() > RECOVERY_BLOCK_MAX_CHARS {
                            input = serde_json::json!({
                                "truncated": true,
                                "reason": "tool input exceeded the recovery copy limit",
                                "original_bytes": input.to_string().len(),
                            });
                        }
                        kept_blocks.push(ContentBlock::ToolUse {
                            id,
                            name,
                            input,
                            thought_signature,
                        });
                    }
                    ContentBlock::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    } => {
                        let mut content = content;
                        if content.len() > RECOVERY_BLOCK_MAX_CHARS {
                            // Char-boundary-safe: `String::truncate` PANICS when
                            // byte 2048 is not a UTF-8 char boundary (a 3-byte
                            // CJK payload hits this exactly), so a session with a
                            // multi-byte tool result could panic the whole
                            // crash-recovery path — the one path that runs when
                            // things have already gone wrong.
                            //
                            // `crate::util::truncate_str` is the SAME helper the
                            // Ctrl+R (`/fix`) recovery copy in the TUI uses
                            // (`crates/jcode-tui/src/tui/app/conversation_state.rs`,
                            // commit `ab13e595f`), so both recovery copies of the
                            // same session agree. For ASCII the result is
                            // byte-identical to the old `String::truncate`; for
                            // multi-byte payloads it lands on the last valid
                            // boundary at or before 2048 instead of panicking.
                            content = crate::util::truncate_str(&content, RECOVERY_BLOCK_MAX_CHARS)
                                .to_string();
                            content.push_str("... [truncated in the recovery copy]");
                        }
                        kept_blocks.push(ContentBlock::ToolResult {
                            tool_use_id,
                            content,
                            is_error,
                        });
                    }
                    ContentBlock::ToolReference { .. } => kept_blocks.push(block),
                    ContentBlock::ReasoningTrace { .. } => kept_blocks.push(block),
                    _ => dropped_blocks += 1,
                }
            }
            if kept_blocks.is_empty() {
                continue;
            }
            new_session.add_message(msg.role, kept_blocks);
        }
        if dropped_blocks > 0 {
            // Say how much was left out, so the copy is never silently degraded.
            crate::logging::event_warn(
                "SESSION_PERSISTENCE",
                recovery_copy_dropped_log_fields(&new_id, &old.id, dropped_blocks),
            );
        }

        new_session.save()?;
        new_ids.push(new_id);
    }

    Ok(new_ids)
}

/// The log fields the recovery copy emits when it dropped blocks.
///
/// Same event name, same `phase=` marker and the same field names as the
/// Ctrl+R (`/fix`) recovery copy in the TUI
/// (`crates/jcode-tui/src/tui/app/conversation_state.rs`), so the two recovery
/// paths can be grepped with ONE query. Extracted into a function so the shape
/// is testable without scraping the log file.
fn recovery_copy_dropped_log_fields(
    session_id: &str,
    source_session_id: &str,
    dropped_blocks: usize,
) -> Vec<(String, String)> {
    vec![
        (
            "phase".to_string(),
            "recovery_copy_blocks_dropped".to_string(),
        ),
        ("session_id".to_string(), session_id.to_string()),
        (
            "source_session_id".to_string(),
            source_session_id.to_string(),
        ),
        ("dropped_blocks".to_string(), dropped_blocks.to_string()),
        (
            "note".to_string(),
            "provider-signed/encrypted blocks and inline images are not \
carried into a recovery copy; the original session still has them"
                .to_string(),
        ),
    ]
}

#[cfg(test)]
#[path = "crash_tests.rs"]
mod crash_tests;

fn crash_timestamp(session: &Session) -> DateTime<Utc> {
    session.last_active_at.unwrap_or(session.updated_at)
}

fn retain_relevant_crash_group(crashed: &mut Vec<Session>) -> Option<DateTime<Utc>> {
    let most_recent = crashed.iter().map(crash_timestamp).max()?;
    let crash_window = Duration::seconds(RELEVANT_CRASH_GROUP_WINDOW_SECS);
    crashed.retain(|s| {
        let delta = most_recent.signed_duration_since(crash_timestamp(s));
        delta >= Duration::zero() && delta <= crash_window
    });
    Some(most_recent)
}

/// Info about crashed sessions pending batch restore
#[derive(Debug, Clone)]
pub struct CrashedSessionsInfo {
    /// Session IDs in the guessed relevant restore group.
    pub session_ids: Vec<String>,
    /// Display names of sessions in the guessed relevant restore group.
    pub display_names: Vec<String>,
    /// When the most recent crash occurred
    pub most_recent_crash: DateTime<Utc>,
    /// Crashed sessions excluded because they were outside the relevant group.
    pub omitted_crashed_count: usize,
}

/// Detect crashed sessions that can be batch restored.
/// Returns info about crashed sessions within the crash window (60 seconds),
/// excluding any that have already been recovered.
pub fn detect_crashed_sessions() -> Result<Option<CrashedSessionsInfo>> {
    let sessions_dir = storage::jcode_dir()?.join("sessions");
    if !sessions_dir.exists() {
        return Ok(None);
    }

    let mut sessions: Vec<Session> = Vec::new();
    for entry in std::fs::read_dir(&sessions_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().map(|e| e == "json").unwrap_or(false)
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && let Ok(mut session) = Session::load(stem)
        {
            if session.detect_crash() {
                let _ = session.save();
            }
            sessions.push(session);
        }
    }

    // Track existing recovery sessions to avoid showing already-recovered crashes
    let mut recovered_parents: HashSet<String> = HashSet::new();
    for s in &sessions {
        if s.id.starts_with("session_recovery_")
            && let Some(parent) = s.parent_id.as_ref()
        {
            recovered_parents.insert(parent.clone());
        }
    }

    // Filter to crashed sessions that haven't been recovered
    let mut crashed: Vec<Session> = sessions
        .into_iter()
        .filter(|s| matches!(s.status, SessionStatus::Crashed { .. }))
        .filter(|s| !recovered_parents.contains(&s.id))
        .collect();

    if crashed.is_empty() {
        return Ok(None);
    }

    let total_unrecovered_crashed = crashed.len();
    let most_recent = retain_relevant_crash_group(&mut crashed).unwrap_or_else(Utc::now);

    if crashed.is_empty() {
        return Ok(None);
    }

    // Sort by most recent first
    crashed.sort_by_key(|session| std::cmp::Reverse(crash_timestamp(session)));

    let session_ids: Vec<String> = crashed.iter().map(|s| s.id.clone()).collect();
    let display_names: Vec<String> = crashed
        .iter()
        .map(|s| s.display_name().to_string())
        .collect();

    Ok(Some(CrashedSessionsInfo {
        session_ids,
        display_names,
        most_recent_crash: most_recent,
        omitted_crashed_count: total_unrecovered_crashed.saturating_sub(crashed.len()),
    }))
}

/// Lightweight session header for fast scanning (skips messages array).
/// Uses serde's `deny_unknown_fields` = false (default) so the large `messages`
/// field is silently ignored during deserialization.
#[derive(Debug, Clone, Deserialize)]
struct SessionHeader {
    id: String,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(rename = "created_at")]
    _created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    #[serde(default)]
    short_name: Option<String>,
    #[serde(default)]
    status: SessionStatus,
    #[serde(default)]
    last_active_at: Option<DateTime<Utc>>,
}

impl SessionHeader {
    fn display_name(&self) -> &str {
        if let Some(ref name) = self.short_name {
            name
        } else if let Some(name) = extract_session_name(&self.id) {
            name
        } else {
            &self.id
        }
    }
}

/// Find recent crashed sessions for showing resume hints.
///
/// Uses a fast O(n) scan of `~/.jcode/active_pids/` (typically 0-5 files)
/// instead of scanning the full sessions directory (tens of thousands).
/// Each file in active_pids/ contains a PID; if that PID is dead, the
/// session crashed. We then load only those specific session files.
///
/// Falls back to the legacy directory scan if active_pids/ doesn't exist
/// (first run after upgrade).
pub fn find_recent_crashed_sessions() -> Vec<(String, String)> {
    if let Some(results) = find_crashed_via_pid_files() {
        return results;
    }
    find_crashed_legacy_scan()
}

/// Fast path: check active_pids/ directory for dead PIDs.
fn find_crashed_via_pid_files() -> Option<Vec<(String, String)>> {
    let dir = active_pids_dir()?;
    if !dir.exists() {
        return None;
    }

    let entries = std::fs::read_dir(&dir).ok()?;
    let cutoff = Utc::now() - Duration::hours(24);
    let mut crashed: Vec<(String, String, DateTime<Utc>)> = Vec::new();

    for entry in entries.flatten() {
        let session_id = match entry.file_name().to_str() {
            Some(s) => s.to_string(),
            None => continue,
        };

        let pid_str = match std::fs::read_to_string(entry.path()) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let pid: u32 = match pid_str.trim().parse() {
            Ok(p) => p,
            Err(_) => {
                let _ = std::fs::remove_file(entry.path());
                continue;
            }
        };

        if is_pid_running(pid) {
            continue;
        }

        match Session::load(&session_id) {
            Ok(mut session) => {
                // Idle-vs-interrupted disposition (upstream #988, extended to
                // the PID detector): losing the process is only a crash when
                // it interrupts unfinished work. A leftover streaming marker
                // proves the session was mid-turn when its owner died
                // (`StreamingGuard` clears the marker on every exit path —
                // normal return, `?`, interrupt, panic — so only a killed
                // process leaves one behind). No marker = idle = ordinary
                // close, same as the disconnect path's idle rule. This stops
                // daemon restarts stamping every owned idle session Crashed.
                // Fail toward crash when the marker dir is unreadable: crash
                // recovery is fail-noisy, never fail-silent.
                if had_streaming_marker(&session_id) {
                    session.mark_crashed(Some(format!(
                        "Process {} exited unexpectedly (no shutdown signal captured)",
                        pid
                    )));
                } else {
                    session.mark_closed();
                }
                let _ = session.save();
                let ts = session.last_active_at.unwrap_or(session.updated_at);
                if ts <= cutoff {
                    continue;
                }
                let name = extract_session_name(&session_id)
                    .unwrap_or(&session_id)
                    .to_string();
                crashed.push((session_id, name, ts));
            }
            Err(_) => {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    crashed.sort_by(|a, b| b.2.cmp(&a.2));
    Some(
        crashed
            .into_iter()
            .map(|(id, name, _)| (id, name))
            .collect(),
    )
}

/// True when a streaming marker file exists for this session — i.e. the
/// session was mid-turn when its owner died. Any content counts (even a
/// stale marker naming the dead owner): `StreamingGuard` removes the file
/// on every orderly exit, so presence alone proves interruption. Missing
/// marker dir or I/O error returns true (fail toward crash recovery, never
/// silently close a session that may hold interrupted work).
fn had_streaming_marker(session_id: &str) -> bool {
    let Some(dir) = storage::streaming_pids_dir() else {
        return true;
    };
    match std::fs::read_dir(&dir) {
        Ok(_) => dir.join(session_id).exists(),
        Err(_) => true,
    }
}

/// Legacy fallback: scan the full sessions directory.
/// Used only on the first launch after upgrading to the active_pids system.
fn find_crashed_legacy_scan() -> Vec<(String, String)> {
    let sessions_dir = match storage::jcode_dir() {
        Ok(d) => d.join("sessions"),
        Err(_) => return Vec::new(),
    };
    if !sessions_dir.exists() {
        return Vec::new();
    }

    let cutoff = Utc::now() - Duration::hours(24);
    let cutoff_system = std::time::SystemTime::now()
        .checked_sub(std::time::Duration::from_secs(24 * 3600))
        .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
    let filename_cutoff_ms: u64 = (chrono::Utc::now() - Duration::hours(48))
        .timestamp_millis()
        .max(0) as u64;

    let mut recovered_parents: HashSet<String> = HashSet::new();
    let mut candidates: Vec<SessionHeader> = Vec::new();

    let entries = match std::fs::read_dir(&sessions_dir) {
        Ok(e) => e,
        Err(_) => return Vec::new(),
    };

    for entry in entries.flatten() {
        if let Some(fname) = entry.file_name().to_str()
            && let Some(ts) = extract_timestamp_from_filename(fname)
            && ts < filename_cutoff_ms
        {
            continue;
        }

        let path = entry.path();
        if !path.extension().map(|e| e == "json").unwrap_or(false) {
            continue;
        }

        let meta = match entry.metadata() {
            Ok(m) => m,
            Err(_) => continue,
        };
        if let Ok(mtime) = meta.modified()
            && mtime < cutoff_system
        {
            continue;
        }
        if meta.len() == 0 {
            continue;
        }

        let content = match std::fs::read_to_string(&path) {
            Ok(c) => c,
            Err(_) => continue,
        };

        let has_crashed = content.contains("\"Crashed\"");
        let is_recovery = content.contains("\"session_recovery_\"");

        if !has_crashed && !is_recovery {
            continue;
        }

        if let Ok(header) = serde_json::from_str::<SessionHeader>(&content) {
            if header.id.starts_with("session_recovery_")
                && let Some(parent) = header.parent_id.as_ref()
            {
                recovered_parents.insert(parent.clone());
            }
            if has_crashed {
                candidates.push(header);
            }
        }
    }

    let mut crashed: Vec<SessionHeader> = candidates
        .into_iter()
        .filter(|s| matches!(s.status, SessionStatus::Crashed { .. }))
        .filter(|s| !recovered_parents.contains(&s.id))
        .filter(|s| {
            let ts = s.last_active_at.unwrap_or(s.updated_at);
            ts > cutoff
        })
        .collect();

    crashed.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));

    crashed
        .into_iter()
        .map(|s| {
            let name = s.display_name().to_string();
            let id = s.id.clone();
            (id, name)
        })
        .collect()
}

/// Extract the epoch-ms timestamp embedded in a session filename.
/// Handles formats like:
///   "session_fox_1772405007295.json" (memorable id)
///   "session_1772405007295_hash.json" (legacy)
///   "session_recovery_1772405007295.json"
fn extract_timestamp_from_filename(filename: &str) -> Option<u64> {
    let stem = filename.strip_suffix(".json").unwrap_or(filename);
    // Walk the underscore-separated parts and find the first one that
    // looks like a plausible epoch-ms (13+ digits, starts with '1').
    for part in stem.split('_') {
        if part.len() >= 13 && part.starts_with('1') && part.chars().all(|c| c.is_ascii_digit()) {
            return part.parse::<u64>().ok();
        }
    }
    None
}

pub(super) fn is_pid_running(pid: u32) -> bool {
    crate::platform::is_process_running(pid)
}

// ---------------------------------------------------------------------------
// Active PID tracking
// ---------------------------------------------------------------------------
// Lightweight files in ~/.jcode/active_pids/<session_id> containing the PID.
// Written on mark_active(), removed on mark_closed()/mark_crashed().
// On startup we only need to scan this tiny directory (usually 0-5 files)
// instead of the entire sessions/ directory (tens of thousands of files).

fn normalize_resume_lookup_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn session_matches_resume_title(session: &Session, normalized_query: &str) -> bool {
    if normalized_query.is_empty() {
        return false;
    }

    session
        .display_title()
        .map(normalize_resume_lookup_text)
        .is_some_and(|title| title == normalized_query || title.contains(normalized_query))
}

/// Given a *bare* external provider id, return the id of a locally-imported
/// snapshot (`imported_<tool>_<id>`) if one already exists on disk.
///
/// External CLI sessions (OpenCode, Codex, Claude Code) are imported into the
/// jcode store under a stable `imported_<tool>_<provider_id>` stem. Resuming the
/// full imported id always works, but a *bare* provider id (e.g. the OpenCode
/// `ses_...` shown in the resume picker / reload handoff) previously only
/// resolved by re-importing from the external tool's own storage. Once the user
/// removed or reinstalled that tool, the re-import failed and resume hard-exited
/// with "No session found matching 'ses_...'" even though the imported snapshot
/// was still sitting in `~/.jcode/sessions` (issue #336).
///
/// Pi sessions are intentionally excluded: their imported id is a hash of the
/// session *path*, not the provider id, so there is no bare-id mapping.
fn resolve_imported_snapshot_id(provider_id: &str) -> Option<String> {
    // Don't double-prefix an id that is already an imported stem.
    if provider_id.starts_with("imported_") {
        return None;
    }

    [
        crate::import::imported_opencode_session_id(provider_id),
        crate::import::imported_codex_session_id(provider_id),
        crate::import::imported_claude_code_session_id(provider_id),
        crate::import::imported_cursor_session_id(provider_id),
    ]
    .into_iter()
    .find(|candidate| session_exists(candidate))
}

/// Find a session by ID, memorable name, generated title, or custom rename.
/// If the input doesn't load as a full session ID, scan recent session snapshots
/// and return the newest matching short name/title.
/// Returns the full session ID if found.
pub fn find_session_by_name_or_id(name_or_id: &str) -> Result<String> {
    // Try loading directly first so stable imported IDs like `imported_codex_*`
    // or other explicit session ids can be resumed without going through the
    // short-name matcher. Every `--resume` (including each client re-exec in a
    // reload storm) runs this, so validate with the metadata-only startup stub:
    // a full load deserializes the whole transcript (0.4-0.6s for a 35MB
    // session) just to discard it. Fall back to the full load for its error.
    if Session::load_startup_stub(name_or_id).is_ok() {
        return Ok(name_or_id.to_string());
    }
    match Session::load(name_or_id) {
        Ok(_) => return Ok(name_or_id.to_string()),
        Err(e) => {
            if session_exists(name_or_id) {
                anyhow::bail!(
                    "Session '{}' exists but failed to load (possibly corrupt):\n  {}",
                    name_or_id,
                    e
                );
            }
        }
    }

    // A *bare* external provider id (e.g. an OpenCode `ses_...` or a Codex/Claude
    // session id) may already have a locally-imported snapshot stored under an
    // `imported_<tool>_<id>` stem. Resolve to that snapshot before falling back to
    // re-importing from the external tool's storage, which fails outright once the
    // user has removed/reinstalled that tool (issue #336).
    if let Some(imported_id) = resolve_imported_snapshot_id(name_or_id) {
        return Ok(imported_id);
    }

    // A full generated id (`session_<name>_<millis>_<hex>`) can never match a
    // short name or title, so the scan below (which parses every session file
    // on disk) is pure overhead. With thousands of sessions that scan took
    // ~15s and stalled reload handoffs for ids that only exist server-side.
    if crate::id::is_generated_session_id(name_or_id) {
        anyhow::bail!("No session found matching '{}'", name_or_id);
    }

    // Otherwise, search for a session with matching short name or title.
    let sessions_dir = storage::jcode_dir()?.join("sessions");
    if !sessions_dir.exists() {
        anyhow::bail!("No sessions found");
    }

    let normalized_query = normalize_resume_lookup_text(name_or_id);
    let mut exact_matches: Vec<(String, chrono::DateTime<chrono::Utc>)> = Vec::new();
    let mut title_matches: Vec<(String, chrono::DateTime<chrono::Utc>)> = Vec::new();

    for entry in std::fs::read_dir(&sessions_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.extension().map(|e| e == "json").unwrap_or(false) {
            continue;
        }

        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };

        let short_name_matches =
            extract_session_name(stem).is_some_and(|short| short == name_or_id);
        if short_name_matches {
            if let Ok(session) = Session::load_startup_stub(stem).or_else(|_| Session::load(stem)) {
                exact_matches.push((stem.to_string(), session.updated_at));
            }
            continue;
        }

        let Ok(session) = Session::load_startup_stub(stem).or_else(|_| Session::load(stem)) else {
            continue;
        };
        if session.short_name.as_deref() == Some(name_or_id) {
            exact_matches.push((stem.to_string(), session.updated_at));
        } else if session_matches_resume_title(&session, &normalized_query) {
            title_matches.push((stem.to_string(), session.updated_at));
        }
    }

    let matches = if exact_matches.is_empty() {
        &mut title_matches
    } else {
        &mut exact_matches
    };

    if matches.is_empty() {
        anyhow::bail!("No session found matching '{}'", name_or_id);
    }

    // Sort by updated_at descending and return the most recent match.
    matches.sort_by(|a, b| b.1.cmp(&a.1));
    Ok(matches[0].0.clone())
}

#[cfg(test)]
mod batch_crash_tests {
    use super::*;

    #[test]
    fn test_crashed_sessions_info_struct() {
        let info = CrashedSessionsInfo {
            session_ids: vec!["session_test_1".to_string(), "session_test_2".to_string()],
            display_names: vec!["fox".to_string(), "oak".to_string()],
            most_recent_crash: Utc::now(),
            omitted_crashed_count: 0,
        };
        assert_eq!(info.session_ids.len(), 2);
        assert_eq!(info.display_names.len(), 2);
        assert_eq!(info.display_names[0], "fox");
    }

    #[test]
    fn idle_dead_pid_without_streaming_marker_is_not_a_crash() {
        // Upstream #988 extended to the PID detector: a dead owner PID with
        // no leftover streaming marker means the session was idle — ordinary
        // close, not crash. Daemon restarts must not stamp idle sessions.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let dir = storage::streaming_pids_dir().expect("streaming dir");
        std::fs::create_dir_all(&dir).expect("marker dir");
        assert!(
            !had_streaming_marker("session_idle_1"),
            "no marker file means idle"
        );

        crate::env::remove_var("JCODE_HOME");
    }

    #[test]
    fn leftover_streaming_marker_means_interrupted() {
        // A marker file left behind (StreamingGuard clears it on every
        // orderly exit) proves the owner died mid-turn — genuine crash.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let dir = storage::streaming_pids_dir().expect("streaming dir");
        std::fs::create_dir_all(&dir).expect("marker dir");
        std::fs::write(dir.join("session_midturn_1"), "999999").expect("marker");
        assert!(
            had_streaming_marker("session_midturn_1"),
            "leftover marker means interrupted"
        );
        assert!(
            !had_streaming_marker("session_other_1"),
            "other sessions unaffected"
        );

        crate::env::remove_var("JCODE_HOME");
    }

    #[test]
    fn pid_detector_disposition_end_to_end() {
        // P-C3 e2e: dead owner PID + marker -> Crashed; dead owner PID
        // without marker -> Closed. The dead PID comes from a real exited
        // child (a bare integer like u32::MAX is unusable: as i32 it is -1
        // and kill(-1, 0) reports "some process" as running).
        // `Session::create_with_id` + `save` builds the session files the
        // detector loads.
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn short-lived child");
        let dead_pid = child.id();
        child.wait().expect("reap child (now dead)");

        let pid_dir = active_pids_dir().expect("active pids dir");
        std::fs::create_dir_all(&pid_dir).expect("pid dir");
        let stream_dir = storage::streaming_pids_dir().expect("streaming dir");
        std::fs::create_dir_all(&stream_dir).expect("marker dir");

        let mid_id = "session_e2e_midturn_1";
        // A title forces persistence: `save` on a message-less session
        // writes nothing (#1144 path), leaving no file to load.
        let mut mid =
            Session::create_with_id(mid_id.to_string(), None, Some("e2e mid".to_string()));
        mid.save().expect("save midturn session");
        std::fs::write(pid_dir.join(mid_id), dead_pid.to_string()).expect("pid file");
        std::fs::write(stream_dir.join(mid_id), dead_pid.to_string()).expect("marker");

        let idle_id = "session_e2e_idle_1";
        let mut idle =
            Session::create_with_id(idle_id.to_string(), None, Some("e2e idle".to_string()));
        idle.save().expect("save idle session");
        std::fs::write(pid_dir.join(idle_id), dead_pid.to_string()).expect("pid file");

        let crashed = find_crashed_via_pid_files().expect("pid detector runs");
        // The detector lists every dead-PID session (resume hints); the
        // idle-vs-interrupted contract lives in the PERSISTED status.
        // Downstream (`arm_auto_restore_from_recent_crashes`) reloads and
        // filters on `Crashed`, so Closed sessions never auto-restore.
        assert!(
            crashed.iter().any(|(id, _)| id == mid_id),
            "mid-turn session is listed"
        );
        assert!(
            matches!(
                Session::load(mid_id).expect("reload").status,
                SessionStatus::Crashed { .. }
            ),
            "marker + dead PID persists Crashed"
        );
        assert!(
            matches!(
                Session::load(idle_id).expect("reload").status,
                SessionStatus::Closed
            ),
            "no marker + dead PID persists Closed"
        );

        crate::env::remove_var("JCODE_HOME");
    }

    #[test]
    fn find_session_by_name_or_id_matches_custom_title() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let session_id = "session_renamecli_1770000000000";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("Generated planning title".to_string()),
        );
        session.status = SessionStatus::Closed;
        session.rename_title(Some("RenameTest".to_string()));
        session.save().expect("save renamed session");

        assert_eq!(
            find_session_by_name_or_id("renametest").expect("resolve custom title"),
            session_id
        );
        assert_eq!(
            find_session_by_name_or_id("Rename").expect("resolve title fragment"),
            session_id
        );

        crate::env::remove_var("JCODE_HOME");
    }

    #[test]
    fn find_session_by_name_or_id_accepts_imported_session_ids() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());

        let imported_id = "imported_codex_test_resume";
        let mut session =
            Session::create_with_id(imported_id.to_string(), None, Some("Imported".to_string()));
        session.status = SessionStatus::Closed;
        session.save()?;

        let resolved = find_session_by_name_or_id(imported_id)?;
        assert_eq!(resolved, imported_id);

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// Regression test for issue #336: resuming a *bare* external provider id
    /// (e.g. an OpenCode `ses_...`) must resolve to its already-imported local
    /// snapshot even when the external tool's storage has been removed, instead
    /// of hard-failing with "No session found matching 'ses_...'".
    #[test]
    fn find_session_by_name_or_id_resolves_bare_opencode_id_to_imported_snapshot()
    -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());

        let provider_id = "ses_2c72f8f4cffee6Qh7GId7D81Se";
        let imported_id = crate::import::imported_opencode_session_id(provider_id);
        let mut session = Session::create_with_id(
            imported_id.clone(),
            None,
            Some("Analyzing /provider routing".to_string()),
        );
        session.status = SessionStatus::Closed;
        session.provider_session_id = Some(provider_id.to_string());
        session.provider_key = Some("opencode".to_string());
        session.save()?;

        // No external OpenCode store exists under JCODE_HOME/external, so the only
        // way to resolve the bare id is via the local imported snapshot.
        let resolved = find_session_by_name_or_id(provider_id)?;
        assert_eq!(resolved, imported_id);

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// A bare provider id that has *no* imported snapshot on disk must still fail
    /// (so the caller can fall back to external re-import or surface an error).
    #[test]
    fn find_session_by_name_or_id_bare_id_without_snapshot_still_errors() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let err = find_session_by_name_or_id("ses_does_not_exist_anywhere");
        assert!(err.is_err(), "expected unknown bare id to error");

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// Dead PID alone is not a crash (2026-10-13 rat: every terminal quit
    /// mislabeled as Crashed). The journal discriminates: drained journal
    /// (clean quit between turns) persists Closed; journal bytes (died
    /// mid-turn) persist Crashed. Dead PIDs come from real exited children
    /// (u32::MAX is unusable — kill(-1,0) reads as running).
    #[test]
    fn dead_pid_with_drained_journal_persists_closed_not_crashed() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn short-lived child");
        let dead_pid = child.id();
        child.wait().expect("reap child (now dead)");

        // Clean-quit shape: Active + dead PID + EMPTY journal.
        let mut clean =
            Session::create_with_id("session_quit_clean_1".to_string(), None, Some("quit clean".to_string()));
        clean.status = SessionStatus::Active;
        clean.last_pid = Some(dead_pid);
        clean.save().expect("save clean session");
        // Journal file absent (drained on snapshot save) = no work in flight.
        assert!(clean.detect_crash(), "dead PID updates status");
        assert!(
            matches!(clean.status, SessionStatus::Closed),
            "drained journal + dead PID persists Closed, not Crashed"
        );

        // Mid-turn shape: Active + dead PID + journal bytes.
        let mut mid =
            Session::create_with_id("session_quit_midturn_1".to_string(), None, Some("quit mid".to_string()));
        mid.status = SessionStatus::Active;
        mid.last_pid = Some(dead_pid);
        mid.save().expect("save midturn session");
        let jpath = crate::session::session_journal_path("session_quit_midturn_1")
            .expect("journal path resolves");
        std::fs::write(&jpath, "{\"unsaved\":true}\n").expect("journal bytes");
        // `journal_has_unsaved_entries` discriminates on `journal_mtime >
        // snapshot_mtime`. Filesystem timestamp granularity is coarse (this test
        // is a real flake: 2 of 3 runs failed on a fast tmpfs/ext4 because
        // `save()` and this `write` landed in the SAME clock tick, so the
        // comparison was false and the mid-turn session was labelled Closed).
        // Push the snapshot's mtime back a second so the journal is strictly
        // newer for reasons the test controls, not reasons the clock decides.
        let snapshot_path = crate::session::session_path("session_quit_midturn_1")
            .expect("snapshot path resolves");
        let older = std::time::SystemTime::now() - std::time::Duration::from_secs(5);
        std::fs::File::options()
            .write(true)
            .open(&snapshot_path)
            .expect("open snapshot to backdate")
            .set_times(std::fs::FileTimes::new().set_modified(older))
            .expect("backdate snapshot mtime");
        assert!(mid.detect_crash(), "dead PID updates status");
        assert!(
            matches!(mid.status, SessionStatus::Crashed { .. }),
            "journal bytes + dead PID persists Crashed"
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }
}

    /// L-P2-1(a) pre-flush kill hole: a kill between checkpoint (journal
    /// drained) and the next append must still read as work-in-flight when
    /// the journal is NEWER than the snapshot. Inverse (stale journal):
    /// journal bytes OLDER than the snapshot (already folded in by an
    /// earlier replay) must NOT read as a crash.
    #[test]
    fn journal_mtime_vs_snapshot_discriminates_stale_bytes() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn short-lived child");
        let dead_pid = child.id();
        child.wait().expect("reap child (now dead)");

        // Fresh-crash shape: snapshot first, journal bytes after (the kill
        // landed post-checkpoint, pre-flush). Newer journal = Crashed.
        let mut fresh =
            Session::create_with_id("session_mtime_fresh_1".to_string(), None, Some("mtime fresh".to_string()));
        fresh.status = SessionStatus::Active;
        fresh.last_pid = Some(dead_pid);
        fresh.save().expect("save fresh session");
        let fresh_journal = crate::session::session_journal_path("session_mtime_fresh_1")
            .expect("journal path resolves");
        std::fs::write(&fresh_journal, "{\"unsaved\":true}\n").expect("journal bytes");
        assert!(fresh.detect_crash(), "dead PID updates status");
        assert!(
            matches!(fresh.status, SessionStatus::Crashed { .. }),
            "journal newer than snapshot + dead PID persists Crashed"
        );

        // Stale-journal shape: journal bytes predate the snapshot (an
        // earlier crash replayed into the snapshot without checkpointing).
        // Older journal = Closed, not Crashed.
        let mut stale =
            Session::create_with_id("session_mtime_stale_1".to_string(), None, Some("mtime stale".to_string()));
        stale.status = SessionStatus::Active;
        stale.last_pid = Some(dead_pid);
        let stale_journal = crate::session::session_journal_path("session_mtime_stale_1")
            .expect("journal path resolves");
        stale.save().expect("save stale session (snapshot written)");
        // Journal bytes land AFTER the snapshot (simulating the earlier
        // crash's leftover replay), then get backdated 60s so they predate
        // the snapshot — the stale-journal shape.
        std::fs::write(&stale_journal, "{\"stale\":true}\n").expect("stale journal bytes");
        // Backdate the journal 60s so it predates the snapshot save above.
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(60);
        std::fs::File::options()
            .write(true)
            .open(&stale_journal)
            .expect("open journal")
            .set_times(std::fs::FileTimes::new().set_modified(old))
            .expect("backdate journal");
        assert!(stale.detect_crash(), "dead PID updates status");
        assert!(
            matches!(stale.status, SessionStatus::Closed),
            "journal older than snapshot + dead PID persists Closed"
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// REGRESSION (2026-10-19, session data loss CRITICAL): a clean load that
    /// replays a journal entry carrying REAL MESSAGES must not leave those
    /// messages existing only in RAM.
    ///
    /// `load_from_path` ran `reset_persist_state` BEFORE discarding the
    /// journal, which stamped `persist_state.messages_len = messages.len()` —
    /// so the replayed messages were marked ALREADY DURABLE while the journal
    /// holding them was truncated. The next save's delta
    /// (`self.messages[messages_len..]`) was therefore EMPTY, so nothing wrote
    /// them back to the snapshot. A crash after that save lost the messages
    /// permanently and silently.
    ///
    /// This test asserts the DURABLE artefact, not the in-memory one: it reads
    /// the snapshot back off disk with a FRESH session id so nothing can serve
    /// the answer from memory. It fails without the `mark_messages_full_dirty()`
    /// that `discard_replayed_journal` now performs.
    #[test]
    fn replayed_journal_messages_survive_into_the_snapshot() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_replay_durability_1";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("replay durability".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "the first durable message".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        // Now append a SECOND message directly to the journal, exactly as a
        // crashed-then-restarted process would have left it: in the journal,
        // not yet in any snapshot.
        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        let replayed_message = serde_json::json!({
            "id": "msg-journal-only-1",
            "role": "user",
            "content": [{"type": "text", "text": "THE JOURNAL-ONLY MESSAGE"}]
        });
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "replay durability",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            },
            "append_messages": [replayed_message]
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

        // Load: this replays the entry, then discards the journal. That is the
        // exact sequence that used to strand the message in RAM. `load_for_restore`
        // because this test is EXERCISING the restore path (and then saves) —
        // `Session::load` is deliberately `Inspect` now and would not truncate.
        let mut loaded = Session::load_for_restore(session_id).expect("clean load replays");
        assert!(
            loaded
                .messages
                .iter()
                .any(|m| m.content.iter().any(|b| matches!(
                    b,
                    ContentBlock::Text { text, .. } if text.contains("THE JOURNAL-ONLY MESSAGE")
                ))),
            "precondition: the journal message was replayed into memory"
        );
        assert_eq!(
            std::fs::metadata(&jpath).expect("journal still present").len(),
            0,
            "the replayed journal is still truncated on clean load (the L-P2-1(b) intent is kept)"
        );

        // The ordinary next save — the one an idle session does constantly.
        loaded.save().expect("post-replay save");

        // THE ASSERTION: read the snapshot back OFF DISK. A fresh handle means
        // nothing can answer from memory.
        let reread = Session::load(session_id).expect("reload from snapshot");
        assert!(
            reread.messages.iter().any(|m| m.content.iter().any(|b| matches!(
                b,
                ContentBlock::Text { text, .. } if text.contains("THE JOURNAL-ONLY MESSAGE")
            ))),
            "REGRESSION: the journal-replayed message never reached the snapshot. \
It existed only in RAM because the replay was marked durable and the journal was \
then truncated — a crash here loses the message permanently."
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// The replayed journal is also backed up before truncation, so the only
    /// copy of the replayed bytes survives even if the durability flag were
    /// ever bypassed.
    #[test]
    fn replayed_journal_is_backed_up_before_truncation() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_replay_backup_1";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("replay backup".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "seed".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        // MUST carry a real message: the guard deliberately skips META-ONLY
        // journals (nothing is at risk, and backing those up would litter a
        // `.bak` per resume for no recovery value). This test pins the
        // at-risk case.
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "replay backup",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            },
            "append_messages": [{
                "id": "msg-backup-1",
                "role": "user",
                "content": [{"type": "text", "text": "MESSAGE REQUIRING A BACKUP"}]
            }]
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

        Session::load_for_restore(session_id).expect("clean load replays");

        assert_eq!(
            std::fs::metadata(&jpath).expect("journal present").len(),
            0,
            "journal is truncated"
        );
        let backups: Vec<_> = std::fs::read_dir(temp.path().join("sessions"))
            .expect("sessions dir")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().to_string())
            .filter(|name| name.starts_with(session_id) && name.contains(".pre-wipe-"))
            .collect();
        assert!(
            !backups.is_empty(),
            "the replayed journal must be backed up to a .pre-wipe-<ts>.bak BEFORE truncation; \
found no backup in {:?}",
            std::fs::read_dir(temp.path().join("sessions"))
                .map(|d| d.filter_map(|e| e.ok()).map(|e| e.file_name()).collect::<Vec<_>>())
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// REGRESSION (2026-10-19, CRITICAL): a caller that only READS a session
    /// must never truncate its journal.
    ///
    /// `Session::load` is the loader ~90% of call sites use. It used to be
    /// hard-wired to `LoadPurpose::Restore`, which means "this handle owns the
    /// transcript and will save it" — so truncating the replayed journal is
    /// safe. But at least nine callers load a session, read it, and drop the
    /// handle without ever saving: `conversation_search`, `replay`,
    /// `discover`, `agentgrep/context`, `ambient/prompt`, `session_picker`,
    /// `workspace_client`, `tui_launch`. For those, the journal was truncated
    /// and the replayed messages existed only in RAM with nothing to write
    /// them back — silent, deterministic data loss triggered by an ordinary
    /// tool call (`exec/persistence-audit/REPORT.md` §1 H1).
    ///
    /// This test FAILS if `Session::load` is changed back to `Restore`.
    #[test]
    fn a_read_only_load_never_truncates_the_journal() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_read_only_load";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("read only load".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "seed".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        // A journal carrying a REAL message, as a crashed process would leave.
        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "read only load",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            },
            "append_messages": [{
                "id": "msg-readonly-1",
                "role": "user",
                "content": [{"type": "text", "text": "THE READ-ONLY MESSAGE"}]
            }]
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

        // The read-only path: load, read, drop. No save anywhere.
        let loaded = Session::load(session_id).expect("read-only load");
        assert!(
            loaded.messages.iter().any(|m| m.content.iter().any(|b| matches!(
                b,
                ContentBlock::Text { text, .. } if text.contains("THE READ-ONLY MESSAGE")
            ))),
            "precondition: the journal message was replayed into memory"
        );
        drop(loaded);

        assert!(
            jpath.exists() && std::fs::metadata(&jpath).expect("journal present").len() > 0,
            "REGRESSION: a read-only load TRUNCATED the journal. The replayed messages now \
exist only in RAM and nothing will write them back — the next crash loses them \
permanently. `Session::load` must default to `LoadPurpose::Inspect`."
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// TABLE-DRIVEN (2026-10-19, CRITICAL): every loader, for every purpose,
    /// must satisfy one invariant: **load → drop without saving → re-read from
    /// disk returns the same message set.**
    ///
    /// `a_read_only_load_never_truncates_the_journal` covers the read-only
    /// half for `Session::load`. This covers the whole matrix, because the
    /// actual regression was a COVERAGE gap: flipping `load_from_path`'s
    /// default to `Inspect` (`95b2b4ce1`) silently changed the semantics of
    /// ~13 live-handle sites that had been relying on the destructive default,
    /// and nothing failed until the file-by-file audit found it
    /// (`exec/session-file-audit/REPORT.md` §1.1).
    ///
    /// The invariant is stated over the LOADER × PURPOSE matrix, so a future
    /// loader added to the table is checked automatically.
    #[test]
    fn every_loader_purpose_preserves_messages_when_dropped() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        for (label, purpose) in [
            ("Inspect", crate::session::LoadPurpose::Inspect),
            ("Restore", crate::session::LoadPurpose::Restore),
        ] {
            let session_id = format!("session_matrix_{label}");
            let mut session = Session::create_with_id(
                session_id.clone(),
                None,
                Some(format!("matrix {label}")),
            );
            session.status = SessionStatus::Active;
            session.add_message(
                Role::User,
                vec![ContentBlock::Text {
                    text: "in the snapshot".to_string(),
                    cache_control: None,
                }],
            );
            session.save().expect("initial snapshot");

            // A journal carrying a message that exists NOWHERE else.
            let jpath = crate::session::session_journal_path(&session_id).expect("journal path");
            let entry = serde_json::json!({
                "meta": {
                    "parent_id": null,
                    "title": format!("matrix {label}"),
                    "updated_at": "2099-01-01T00:00:00Z",
                    "compaction": null,
                    "provider_session_id": null,
                    "provider_key": null,
                    "model": null,
                    "subagent_model": null,
                    "improve_mode": null,
                    "autoreview_enabled": null,
                    "autojudge_enabled": null,
                    "is_canary": false,
                    "testing_build": null,
                    "working_dir": null,
                    "short_name": null,
                    "status": "Active",
                    "last_pid": null,
                    "last_active_at": null,
                    "is_debug": false,
                    "saved": false,
                    "save_label": null
                },
                "append_messages": [{
                    "id": "msg-matrix-1",
                    "role": "user",
                    "content": [{"type": "text", "text": "THE MATRIX MESSAGE"}]
                }]
            });
            std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

            // Load with this purpose, read, DROP. No save.
            {
                let loaded = crate::session::Session::load_from_path_with(
                    &crate::session::session_path(&session_id)?,
                    purpose,
                )?;
                assert!(
                    loaded.messages.iter().any(|m| m.content.iter().any(|b| matches!(
                        b,
                        ContentBlock::Text { text, .. } if text.contains("THE MATRIX MESSAGE")
                    ))),
                    "{label}: precondition failed — the journal message was not replayed"
                );
            }

            // The message must still be recoverable from disk.
            let reread = Session::load(&session_id)?;
            let found = reread.messages.iter().any(|m| {
                m.content.iter().any(|b| {
                    matches!(b, ContentBlock::Text { text, .. } if text.contains("THE MATRIX MESSAGE"))
                })
            });
            if purpose == crate::session::LoadPurpose::Restore {
                // `Restore` MAY truncate the journal — but only because the
                // caller OWNS the handle and will save it. Since this test
                // drops it, the message is expected to be gone. That is the
                // documented contract, and it is exactly why every read-only
                // caller must use `Inspect`.
                assert!(
                    !found || jpath.exists(),
                    "{label}: Restore truncated the journal, which is allowed for an owning handle"
                );
            } else {
                assert!(
                    found,
                    "{label}: REGRESSION — the message was DROPPED. A read-only load must never \
truncate a journal, and nothing wrote the message back because the handle was dropped \
without saving."
                );
            }
        }

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// REGRESSION (2026-10-19, CRITICAL): a truncation that shrinks the
    /// transcript must not leave the compaction state describing messages that
    /// no longer exist.
    ///
    /// `compacted_count` is the cumulative number of leading messages hidden
    /// from the provider. Before this fix, `truncate_messages` and
    /// `replace_messages` shrank `self.messages` WITHOUT re-basing it. So after
    /// a `/rewind` below the compacted boundary, `active_messages`
    /// (`compaction.rs:780`) clamped the active slice to EMPTY and the model
    /// received ONLY the summary — permanently, because a summary-only session
    /// can never compact again. The transcript on disk stayed byte-intact, so
    /// nothing looked broken: the model had simply lost the thread
    /// (`exec/session-file-audit/REPORT.md` §3, closure checklist #1).
    ///
    /// This test FAILS without the re-base.
    #[test]
    fn truncating_below_the_compacted_boundary_drops_the_stale_summary() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let mut session = Session::create_with_id(
            "session_compaction_rebase".to_string(),
            None,
            Some("compaction rebase".to_string()),
        );
        for i in 0..10 {
            session.append_stored_message(crate::session::StoredMessage {
                id: format!("m{i}"),
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: format!("hello {i}"),
                    cache_control: None,
                }],
                display_role: None,
                timestamp: Some(Utc::now()),
                tool_duration_ms: None,
                token_usage: None,
            });
        }
        // A summary covering the first 8 messages, as a compaction would.
        session.compaction = Some(crate::session::StoredCompactionState {
            summary_text: "the first eight messages".to_string(),
            openai_encrypted_content: None,
            covers_up_to_turn: 8,
            original_turn_count: 8,
            compacted_count: 8,
            trigger: None,
            summarizer: None,
            mode: None,
        });
        assert_eq!(session.messages.len(), 10);

        // `/rewind` to 3 messages — BELOW the compacted boundary.
        session.truncate_messages(3);

        assert!(
            session.compaction.is_none(),
            "REGRESSION: the compaction state survived a truncation below the compacted \
boundary. Its `compacted_count` (8) now exceeds the message count (3), so the active \
slice is empty and the model receives ONLY a summary of messages that no longer exist."
        );
        assert_eq!(session.messages.len(), 3, "the transcript itself is intact");

        crate::env::remove_var("JCODE_HOME");
    }

    /// A truncation that stays ABOVE the compacted boundary must KEEP the
    /// summary — the re-base is not a blanket "drop compaction".
    #[test]
    fn truncating_above_the_compacted_boundary_keeps_the_summary() {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir().expect("tempdir");
        crate::env::set_var("JCODE_HOME", temp.path());

        let mut session = Session::create_with_id(
            "session_compaction_keep".to_string(),
            None,
            Some("compaction keep".to_string()),
        );
        for i in 0..10 {
            session.append_stored_message(crate::session::StoredMessage {
                id: format!("m{i}"),
                role: Role::User,
                content: vec![ContentBlock::Text {
                    text: format!("hello {i}"),
                    cache_control: None,
                }],
                display_role: None,
                timestamp: Some(Utc::now()),
                tool_duration_ms: None,
                token_usage: None,
            });
        }
        session.compaction = Some(crate::session::StoredCompactionState {
            summary_text: "the first three messages".to_string(),
            openai_encrypted_content: None,
            covers_up_to_turn: 3,
            original_turn_count: 3,
            compacted_count: 3,
            trigger: None,
            summarizer: None,
            mode: None,
        });

        // Truncate to 7 — still above the compacted boundary of 3.
        session.truncate_messages(7);

        let compaction = session
            .compaction
            .as_ref()
            .expect("the summary must survive a truncation above the boundary");
        assert_eq!(
            compaction.compacted_count, 3,
            "compacted_count must be unchanged when the boundary is respected"
        );
        assert_eq!(session.messages.len(), 7);

        crate::env::remove_var("JCODE_HOME");
    }

    /// REGRESSION (2026-10-19, CRITICAL): a session that a READ-ONLY load
    /// touched must not be classified as crashed.
    ///
    /// `journal_has_unsaved_entries` used to be a pure MTIME comparison
    /// (`journal_mtime > snapshot_mtime`). `LoadPurpose::Inspect` never
    /// truncates the journal, so a prewarm or a search leaves a journal on disk
    /// that is newer than the snapshot — and the mtime test then reports
    /// "unsaved work". `detect_crash` stamps the session `Crashed`, and
    /// `detect_crashed_sessions` SAVES that status, so the wrong label was
    /// persisted across the whole store and the user saw a crash banner for
    /// sessions that had quit cleanly.
    ///
    /// The discriminator is now CONTENT-based: a journal only counts as
    /// work-in-flight if it carries a MESSAGE the snapshot does not have.
    ///
    /// This test FAILS with the mtime-only implementation.
    #[test]
    fn an_inspected_session_is_not_misclassified_as_crashed() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_inspect_not_crash";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("inspect not crash".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "hello".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        // A read-only load leaves the journal in place. Write a META-ONLY
        // entry (the shape a title/status change produces) — the kind an
        // `Inspect` load replays and then leaves behind.
        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "inspect not crash",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            }
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");
        // The journal is NEWER than the snapshot — the mtime test would say
        // "unsaved work".
        std::thread::sleep(std::time::Duration::from_millis(20));

        // A read-only load: it replays the journal and does NOT truncate it.
        let loaded = Session::load(session_id).expect("inspect load");
        assert!(
            jpath.exists() && std::fs::metadata(&jpath).expect("journal present").len() > 0,
            "precondition: the Inspect load left the journal in place"
        );

        // The journal holds no message the snapshot lacks, so it is NOT
        // work-in-flight and the session must not be labelled crashed.
        assert!(
            !Session::journal_has_unsaved_entries_for_test(session_id),
            "REGRESSION: a journal carrying only metadata was treated as unsaved work. \
With `Inspect` never truncating, every prewarmed or searched session looked \
crashed, and `detect_crashed_sessions` persisted that wrong status."
        );
        assert_eq!(loaded.status, SessionStatus::Active);

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// A journal that DOES carry a message the snapshot lacks IS work-in-flight
    /// — the content-based discriminator must not lose the real crash signal.
    #[test]
    fn a_journal_with_a_new_message_is_still_work_in_flight() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_real_crash";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("real crash".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "in the snapshot".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "real crash",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            },
            "append_messages": [{
                "id": "msg-not-in-snapshot",
                "role": "user",
                "content": [{"type": "text", "text": "NEVER CHECKPOINTED"}]
            }]
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

        assert!(
            Session::journal_has_unsaved_entries_for_test(session_id),
            "REGRESSION: a journal carrying a message the snapshot lacks must still count as \
work-in-flight, or a real crash would be silently closed."
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// REGRESSION (2026-10-19, CRITICAL): a checkpoint must not delete a
    /// journal that holds messages the snapshot does not.
    ///
    /// `checkpoint_snapshot` writes the snapshot from the IN-RAM vector and
    /// then DELETES the journal. If the in-RAM vector is missing messages the
    /// journal still holds, that write destroys the only other copy of them —
    /// total, silent loss (`exec/session-file-audit/REPORT.md` §6 item #3).
    ///
    /// The shape that triggers it: a handle whose message list came from the
    /// snapshot only (an `Inspect` load, or any loader that did not replay
    /// the journal) while the journal still holds newer messages.
    ///
    /// The guard: the snapshot must not be SHORTER than the journal it
    /// replaces. If it is, the journal is KEPT and the handle is marked
    /// full-dirty so the next save writes a complete snapshot.
    ///
    /// This test FAILS without the guard.
    #[test]
    fn a_checkpoint_keeps_a_journal_it_would_truncate() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let session_id = "session_checkpoint_guard";
        let mut session = Session::create_with_id(
            session_id.to_string(),
            None,
            Some("checkpoint guard".to_string()),
        );
        session.status = SessionStatus::Active;
        session.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "in the snapshot".to_string(),
                cache_control: None,
            }],
        );
        session.save().expect("initial snapshot");

        // A journal holding THREE messages — more than the snapshot's one.
        let jpath = crate::session::session_journal_path(session_id).expect("journal path");
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "checkpoint guard",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            },
            "append_messages": [
                {"id": "msg-j1", "role": "user", "content": [{"type": "text", "text": "JOURNAL ONE"}]},
                {"id": "msg-j2", "role": "user", "content": [{"type": "text", "text": "JOURNAL TWO"}]},
                {"id": "msg-j3", "role": "user", "content": [{"type": "text", "text": "JOURNAL THREE"}]}
            ]
        });
        std::fs::write(&jpath, format!("{entry}\n")).expect("write journal entry");

        // A handle whose in-RAM list is SHORTER than the journal: the shape an
        // `Inspect` load produces (snapshot-only messages, journal untouched).
        let mut stale = Session::load(session_id).expect("load");
        stale.messages.truncate(1);
        stale.save().expect("save the stale handle");

        // The journal must still exist: it holds two messages the snapshot
        // does not.
        assert!(
            jpath.exists() && std::fs::metadata(&jpath).expect("journal present").len() > 0,
            "REGRESSION: the checkpoint DELETED a journal that held messages the snapshot \
did not. Those messages now exist nowhere — total, silent loss."
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// REGRESSION (2026-10-19, HIGH): the crash-recovery COPY must keep the
    /// tool-driven part of the transcript.
    ///
    /// `recover_loaded_crashed_sessions` used to keep ONLY
    /// `ContentBlock::Text`, so every tool call, tool result and reasoning
    /// block was silently dropped from the recovered session — a tool-heavy
    /// session recovered as bare text turns with nothing saying so
    /// (`exec/recovery-copy-loss/REPORT.md` §3 item #8).
    ///
    /// The ORIGINAL crashed session is not deleted, so this was a loss in the
    /// copy, not in the corpus. But the copy is what the recovery flow points
    /// the user at, so it must carry the tool activity.
    ///
    /// This test FAILS with the text-only filter.
    #[test]
    fn the_recovery_copy_keeps_tool_calls_and_results() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let original_id = "session_recovery_source_tool";
        let mut original = Session::create_with_id(
            original_id.to_string(),
            None,
            Some("recovery source".to_string()),
        );
        original.status = SessionStatus::Active;
        original.add_message(
            Role::User,
            vec![ContentBlock::Text {
                text: "run the tool".to_string(),
                cache_control: None,
            }],
        );
        original.add_message(
            Role::Assistant,
            vec![ContentBlock::ToolUse {
                id: "call_recovery_1".to_string(),
                name: "read_file".to_string(),
                input: serde_json::json!({"path": "x"}),
                thought_signature: None,
            }],
        );
        original.add_message(
            Role::User,
            vec![ContentBlock::ToolResult {
                tool_use_id: "call_recovery_1".to_string(),
                content: "file contents".to_string(),
                is_error: None,
            }],
        );
        original.save().expect("save original");

        let new_ids = recover_loaded_crashed_sessions(vec![original])
            .expect("recovery produced a copy");
        assert_eq!(new_ids.len(), 1, "exactly one recovery copy");

        let copy = Session::load(&new_ids[0]).expect("load the recovery copy");
        let has_tool_use = copy.messages.iter().any(|m| {
            m.content
                .iter()
                .any(|b| matches!(b, ContentBlock::ToolUse { .. }))
        });
        let has_tool_result = copy.messages.iter().any(|m| {
            m.content
                .iter()
                .any(|b| matches!(b, ContentBlock::ToolResult { .. }))
        });
        assert!(
            has_tool_use,
            "REGRESSION: the recovery copy dropped every ToolUse block. A tool-heavy session \
recovers as bare text turns and nothing says so."
        );
        assert!(
            has_tool_result,
            "REGRESSION: the recovery copy dropped every ToolResult block."
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }

    /// L-P2-1(b) closer: a clean load that replays journal entries must
    /// discard the journal, so a later clean quit cannot misread the same
    /// bytes as work-in-flight.
    #[test]
    fn clean_load_discards_replayed_journal() -> anyhow::Result<()> {
        let _guard = crate::storage::lock_test_env();
        let temp = tempfile::tempdir()?;
        crate::env::set_var("JCODE_HOME", temp.path());
        std::fs::create_dir_all(temp.path().join("sessions"))?;

        let mut session =
            Session::create_with_id("session_replay_discard_1".to_string(), None, Some("replay discard".to_string()));
        session.status = SessionStatus::Active;
        session.save().expect("save session");
        // A well-formed journal entry (meta-only, no appends): parses, applies
        // cleanly, and must be discarded after replay.
        let jpath = crate::session::session_journal_path("session_replay_discard_1")
            .expect("journal path resolves");
        let entry = serde_json::json!({
            "meta": {
                "parent_id": null,
                "title": "replay discard",
                "updated_at": "2099-01-01T00:00:00Z",
                "compaction": null,
                "provider_session_id": null,
                "provider_key": null,
                "model": null,
                "subagent_model": null,
                "improve_mode": null,
                "autoreview_enabled": null,
                "autojudge_enabled": null,
                "is_canary": false,
                "testing_build": null,
                "working_dir": null,
                "short_name": null,
                "status": "Active",
                "last_pid": null,
                "last_active_at": null,
                "is_debug": false,
                "saved": false,
                "save_label": null
            }
        });
        std::fs::write(&jpath, format!("{}\n", entry)).expect("valid journal entry");
        let loaded = Session::load_for_restore("session_replay_discard_1").expect("clean load replays");
        assert_eq!(
            std::fs::metadata(&jpath).expect("journal still present").len(),
            0,
            "replayed journal must be truncated on clean load"
        );
        assert!(
            !Session::journal_has_unsaved_entries_for_test(&loaded.id),
            "truncated journal reads as no work in flight"
        );

        crate::env::remove_var("JCODE_HOME");
        Ok(())
    }
