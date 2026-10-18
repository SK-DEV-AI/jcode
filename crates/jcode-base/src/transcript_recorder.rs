//! Session-end episode recorder for transcript rule proposals (R3 wiring).
//!
//! Scans closing transcripts for HIGH-SIGNAL patterns only and records
//! episodes into the [`RuleBuffer`]. Deliberately conservative: an empty
//! buffer is fine (nothing to propose yet), a garbage buffer poisons
//! Phase-2 wordsmithing. Every pattern requires an explicit marker phrase;
//! casual "no", "thanks", "wrong file?" never match.
//!
//! Noise history (2026-10-04, 2,474-episode audit): three compounding
//! defects flooded the buffer — triple-append on every re-close, tool/hook
//! boilerplate matching preference markers, and procedure runs of one tool
//! name carrying zero actionable content. Fixes, in audit order:
//! - P0-1 idempotency: `already_recorded` skips sessions already present.
//! - P0-3 user-authored-only gate: skip system-reminder blocks and long
//!   tool-description-shaped texts before marker matching.
//! - P0-2 procedure drop: `scan_tool_runs` stays only as a shim returning
//!   nothing; same-name runs never become standing rules (no goal, no
//!   context, no prescription). Kept (not deleted) so the call site and old
//!   tests read as intent, and a future heterogeneous-sequence detector has
//!   a home.
//!
//! Fail-open everywhere: I/O errors, missing dirs, and empty transcripts
//! record nothing and change nothing.

use crate::transcript_rules::{Episode, RuleBuffer, RuleKind, RuleScope};

/// On-disk file name for the episode buffer under `~/.jcode/rules/`.
pub const BUFFER_FILE_NAME: &str = "rule-buffer.json";

/// User-role texts at or above this char count are never user-authored:
/// they are pasted tool-description JSON, system-reminder walls, or audit
/// boilerplate. Real corrections/preferences are short; the audit's top
/// noise trigger lived inside a 38KB system-reminder block.
pub const MAX_USER_AUTHORED_TEXT_CHARS: usize = 2000;

/// Correction markers: explicit wrongness + replacement signal. Each must
/// appear as a substring (case-insensitive) in user text. Bare "no" or
/// "wrong" alone never match — too noisy.
const CORRECTION_MARKERS: &[&str] = &[
    "that's wrong",
    "thats wrong",
    "that is wrong",
    "you got it wrong",
    "you're wrong",
    "you are wrong",
    "no, it should be",
    "no it should be",
    "should actually be",
    "actually it should be",
    "not that, ",
    "i meant ",
    "i said ",
];

/// Preference markers: durable instruction signal, not one-off requests.
/// "please ..." alone never matches — politeness is not preference.
const PREFERENCE_MARKERS: &[&str] = &[
    "always ",
    "never ",
    "from now on",
    "prefer ",
    "don't do that again",
    "dont do that again",
    "do not do that again",
    "remember to always",
    "remember to never",
];

/// Scan user text messages for episodes. Returns episodes in transcript
/// order. Pure function — no I/O, no globals.
///
/// P0-3 user-authored-only gate: skip texts that cannot be the user's own
/// words — `<system-reminder>` blocks (MCP tool descriptions ride inside
/// them under the user role) and texts at/over
/// [`MAX_USER_AUTHORED_TEXT_CHARS`] (pasted JSON/schema walls, audit
/// boilerplate). The audit's top noise trigger (fetch tool description,
/// "never use focus", 10/10 sessions) dies here; short user corrections
/// and preferences pass through.
pub fn scan_user_text(
    user_texts: &[String],
    session_id: &str,
    scope: RuleScope,
) -> Vec<Episode> {
    let mut episodes = Vec::new();
    for text in user_texts {
        if !is_user_authored(text) {
            continue;
        }
        let lower = text.to_lowercase();
        if let Some(trigger) = first_correction_trigger(&lower) {
            episodes.push(Episode::now(
                RuleKind::Correction,
                scope,
                session_id,
                &trigger,
            ));
        } else if let Some(trigger) = first_preference_trigger(&lower) {
            episodes.push(Episode::now(
                RuleKind::Preference,
                scope,
                session_id,
                &trigger,
            ));
        }
    }
    episodes
}

/// True when a user-role text could be the user's own words. Rejects the
/// two shapes the audit proved are machine text wearing the user role:
/// `<system-reminder>` blocks (hook/tool injections) and long pasted walls
/// (tool-description JSON, `input_schema` shapes, audit boilerplate).
/// Char count (not bytes): CJK-heavy pastes must not slip under a byte cap.
fn is_user_authored(text: &str) -> bool {
    // P0-5: `[auto]` per-turn harness injections arrive as user-role text
    // with no `<system-reminder>` tag and under the char cap, so they pass
    // the gate above; their preference markers ("never closed its feedback
    // loop") then record noise. Reject the injected prefix
    // (case-insensitive, leading-whitespace-tolerant).
    let trimmed = text.trim_start();
    if trimmed
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("[auto]"))
    {
        return false;
    }
    if text.contains("<system-reminder>") {
        return false;
    }
    if text.contains("input_schema") {
        return false;
    }
    text.chars().count() < MAX_USER_AUTHORED_TEXT_CHARS
}

/// The sentence containing the first correction marker, clipped to the
/// trigger budget. `None` when no marker matches.
fn first_correction_trigger(lower: &str) -> Option<String> {
    first_marker_sentence(lower, CORRECTION_MARKERS)
}

/// The sentence containing the first preference marker. `None` when none.
fn first_preference_trigger(lower: &str) -> Option<String> {
    first_marker_sentence(lower, PREFERENCE_MARKERS)
}

/// Find the first marker hit and return its enclosing sentence.
fn first_marker_sentence(lower: &str, markers: &[&str]) -> Option<String> {
    let hit = markers.iter().find(|m| lower.contains(*m))?;
    let pos = lower.find(hit)?;
    Some(clip_sentence(lower, pos))
}

/// Extract the sentence around `pos`: back to the previous `.`/`!`/`?`/`\n`,
/// forward to the next one. Bounded so triggers stay short patterns.
fn clip_sentence(text: &str, pos: usize) -> String {
    let bytes = text.as_bytes();
    let mut start = pos;
    while start > 0
        && !matches!(bytes[start - 1], b'.' | b'!' | b'?' | b'\n')
    {
        start -= 1;
    }
    let mut end = pos;
    while end < bytes.len()
        && !matches!(bytes[end], b'.' | b'!' | b'?' | b'\n')
    {
        end += 1;
    }
    text[start..end.min(text.len())].trim().to_string()
}

/// Scan assistant tool-call name sequences for procedure runs.
///
/// P0-2 DROP (2026-10-04 audit): same-name runs never record. A trigger of
/// "run of N bash calls" names no goal, no context, no prescription — it
/// can never become a standing rule, so identical triggers recur across
/// every session by construction and deterministically trip the N>=3
/// promotion bar. The audit: 96.1% of a 2,474-episode buffer was this
/// channel. A future heterogeneous-sequence detector (A→B→C, a real "way
/// of doing something") belongs here; until then this returns nothing.
/// Signature kept so the call site reads as intent and old tests pin it.
pub fn scan_tool_runs(
    _tool_names: &[String],
    _session_id: &str,
    _scope: RuleScope,
) -> Vec<Episode> {
    Vec::new()
}

/// Load the persisted buffer, append `episodes`, save back.
///
/// AUTORESUME-DESIGN §2 (rule-episode rule): while a crashed session is being
/// auto-resumed, the resumed turn must run in READ-ONLY-RULES mode — it may
/// read rules, it may not write rule episodes. Rule episodes have no
/// `already_recorded` equivalent, so a resumed turn that re-derives a rule from
/// the same transcript double-adds it, and the buffer's whole value depends on
/// episode counts being honest. The gate lives HERE, at the single write point,
/// rather than at each caller, so no resume path can bypass it.
///
/// The latch is set by `jcode_app_core::server::crash_resume` for the duration
/// of the resumed turn and restored on every exit path.
///
/// B-P1-4: the whole load-modify-save holds ONE blocking flock on the
/// buffer's sibling lock (`rule-buffer.json.lock`), mirroring the graph path
/// (`MemoryManager::update_graph_file`) — concurrent session closes
/// serialize instead of losing one writer's episodes last-writer-wins while
/// both report success. B-P1-5: the save goes through
/// [`crate::storage::write_json`] (pid+nonce tmp, fsync, `.bak` hard-link),
/// not a fixed-name tmp+rename that let concurrent writers share one tmp.
///
/// Fail-open on control, fail-closed on data: save errors report `0` and
/// keep the old file; an unreadable file is never overwritten with an empty
/// buffer unless its bytes were first preserved aside (corrupt case) or
/// there was no file at all (first run).
///
/// P0-1 idempotency: a session that already contributed is skipped whole.
/// Episodes are transcript-deterministic (same input rescans to the same
/// output), so a re-close appends only duplicates — the audit's mega-session
/// held 3.1x its transcript via three closes. Unreadable-but-present files
/// are never defaulted over: corrupt JSON is preserved aside (loud warn)
/// and other read errors skip the append (loud warn), so the unknown old
/// bytes always survive.
pub fn append_episodes(episodes: &[Episode]) -> usize {
    if episodes.is_empty() {
        return 0;
    }
    if auto_resume_rules_read_only() {
        crate::logging::info(&format!(
            "rule buffer append skipped: {} episode(s) withheld because an auto-resumed turn is running in read-only-rules mode (design §2: rule episodes have no dedupe, so a replayed turn must not re-derive them)",
            episodes.len()
        ));
        return 0;
    }
    let path = match buffer_path() {
        Some(p) => p,
        None => return 0,
    };
    let _guard = match BufferFileLock::acquire(&path) {
        Ok(guard) => guard,
        Err(error) => {
            crate::logging::warn(&format!(
                "rule buffer append skipped: lock failed on {}: {error:#}",
                path.display()
            ));
            return 0;
        }
    };
    let mut buffer = match load_buffer(&path) {
        Ok(BufferLoad::Loaded(buffer)) => buffer,
        // First run: no file yet, nothing to preserve, no warning.
        Ok(BufferLoad::Missing) => RuleBuffer::new(),
        // Corrupt JSON: preserve the bytes aside and start empty LOUDLY —
        // never silent-default (a silent empty start would let the save
        // below overwrite months of Phase-C signal with no recovery).
        Ok(BufferLoad::Corrupt { raw }) => match preserve_corrupt_buffer(&path) {
            Ok(backup) => {
                crate::logging::warn(&format!(
                    "rule buffer {} is corrupt: preserved {} bytes aside at {}, starting empty",
                    path.display(),
                    raw.len(),
                    backup.display()
                ));
                RuleBuffer::new()
            }
            Err(error) => {
                crate::logging::warn(&format!(
                    "rule buffer append skipped: corrupt file {} could not be preserved: {error:#}",
                    path.display()
                ));
                return 0;
            }
        },
        // Any other read error (permissions, I/O): leave the file alone.
        Err(error) => {
            crate::logging::warn(&format!(
                "rule buffer append skipped: unreadable file {}: {error:#}",
                path.display()
            ));
            return 0;
        }
    };
    let session_id = episodes
        .first()
        .map(|episode| episode.session_id.as_str())
        .unwrap_or("");
    if already_recorded(&buffer, session_id) {
        return 0;
    }
    for episode in episodes {
        buffer.record(episode.clone());
    }
    if save_buffer(&path, &buffer).is_err() {
        return 0;
    }
    episodes.len()
}

/// True when the buffer already holds episodes for this session (any kind).
/// Mixed-session batches never occur (one scan = one session), so the
/// first episode's session id represents the batch.
fn already_recorded(buffer: &RuleBuffer, session_id: &str) -> bool {
    !session_id.is_empty() && !buffer.episodes_for_session(session_id).is_empty()
}

/// Process latch set by the auto-resume executor (design §2 read-only-rules
/// mode). `true` only while a resumed turn is in flight; default `false` so
/// ordinary session closes are unaffected.
static AUTO_RESUME_RULES_READ_ONLY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Enter read-only-rules mode for the current process, returning the previous
/// value so the caller restores it on every exit path.
pub fn enter_auto_resume_rules_read_only() -> bool {
    AUTO_RESUME_RULES_READ_ONLY.swap(true, std::sync::atomic::Ordering::SeqCst)
}

/// Leave read-only-rules mode, restoring `previous`.
pub fn exit_auto_resume_rules_read_only(previous: bool) {
    AUTO_RESUME_RULES_READ_ONLY.store(previous, std::sync::atomic::Ordering::SeqCst);
}

/// True when an auto-resumed turn is in flight and rule-episode writes must be
/// withheld. Checked at the single buffer write point so no resume path can
/// bypass it.
pub fn auto_resume_rules_read_only() -> bool {
    AUTO_RESUME_RULES_READ_ONLY.load(std::sync::atomic::Ordering::SeqCst)
}

/// RAII guard for [`AUTO_RESUME_RULES_READ_ONLY`] (A4 finding §5-E, HIGH).
///
/// The latch is a bare `AtomicBool` with no RAII wrapper, so restoring it was two
/// statements at the tail of the resumed turn's async block. A PANIC inside
/// `process_locked_message_streaming_mpsc` unwinds past them and the latch stays
/// `true` for the life of the process — every later session close silently
/// records zero rule episodes, and `already_recorded` cannot tell that apart
/// from "nothing new was learned", so the rule buffer quietly stops growing with
/// no error anywhere.
///
/// This mirrors `storage::AutoResumeOffloadScope`, which already restores its own
/// latch in `Drop` and therefore survives unwinding. Holding the guard for the
/// scope of the resumed turn makes the restore unconditional; the explicit
/// `exit_auto_resume_rules_read_only` calls are then redundant but harmless
/// (they run before the drop and the guard restores the value it saved).
///
/// Nested resumes keep working: `enter` returns the PREVIOUS value and `Drop`
/// restores exactly that, so an inner resume cannot clear an outer one's mode.
/// It is still a process-wide latch — that is §5-G and is not addressed here.
#[must_use = "the read-only-rules latch is restored only while the guard is alive"]
pub struct AutoResumeRulesReadOnly {
    previous: bool,
}

impl AutoResumeRulesReadOnly {
    /// Enter read-only-rules mode, restoring the previous value on drop.
    pub fn enter() -> Self {
        let previous = enter_auto_resume_rules_read_only();
        Self { previous }
    }
}

impl Drop for AutoResumeRulesReadOnly {
    fn drop(&mut self) {
        exit_auto_resume_rules_read_only(self.previous);
    }
}

/// Resolve `~/.jcode/rules/rule-buffer.json`. `None` when the home dir
/// cannot be resolved (fail-open: record nothing).
fn buffer_path() -> Option<std::path::PathBuf> {
    let dir = crate::storage::jcode_dir().ok()?;
    Some(dir.join("rules").join(BUFFER_FILE_NAME))
}

/// RAII exclusive flock on the buffer file's sibling lock
/// (`rule-buffer.json.lock`), mirroring the graph path's `GraphFileLock`
/// and the ambient queue's `QueueFileLock` discipline. Blocking: a contender
/// waits rather than racing. Dropped (unlocked) at end of scope — including
/// on early return and `?`. Cross-process AND cross-thread: flock locks are
/// associated with the open file description, and each `acquire` opens
/// separately. Crash-safe with no stale-lock handling: flock releases on
/// close(2), so a dead holder's lock dies with its fd, and the `.lock` file
/// itself is never the data file.
///
/// Never nest: the load-modify-save inside the hold must not call back into
/// `append_episodes` (a second fd would self-deadlock on the blocking
/// LOCK_EX). No current caller does — the only caller is the
/// session-close recorder.
struct BufferFileLock {
    file: std::fs::File,
}

impl BufferFileLock {
    fn acquire(buffer_path: &std::path::Path) -> anyhow::Result<Self> {
        use std::os::fd::AsRawFd;
        let lock_path = buffer_path.with_extension("json.lock");
        if let Some(parent) = lock_path.parent() {
            crate::storage::ensure_dir(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)?;
        let wait_started = std::time::Instant::now();
        // LOCK_EX blocks until exclusive; unsafe is the raw fd only.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            anyhow::bail!(
                "rule buffer lock flock failed on {}: {}",
                lock_path.display(),
                std::io::Error::last_os_error()
            );
        }
        let waited = wait_started.elapsed();
        // Contention log (log-only, never fail): a non-trivial wait means two
        // session closes overlapped on the buffer and serialized here
        // instead of racing.
        if waited >= std::time::Duration::from_millis(100) {
            crate::logging::info(&format!(
                "rule buffer lock contention on {}: waited {}ms",
                lock_path.display(),
                waited.as_millis()
            ));
        }
        Ok(Self { file })
    }
}

impl Drop for BufferFileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // LOCK_UN then close (close also releases). Errors ignored: unlock
        // failure on scope exit has no recovery and must not panic.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// What the buffer file held when we tried to read it.
enum BufferLoad {
    /// Valid JSON: the working buffer.
    Loaded(RuleBuffer),
    /// No file at all: first run.
    Missing,
    /// Bytes present but unparseable: the raw bytes travel along so the
    /// caller can preserve them without re-reading (which could race).
    Corrupt { raw: Vec<u8> },
}

fn load_buffer(path: &std::path::Path) -> anyhow::Result<BufferLoad> {
    let data = match std::fs::read(path) {
        Ok(data) => data,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(BufferLoad::Missing);
        }
        Err(error) => return Err(anyhow::Error::from(error)),
    };
    match serde_json::from_slice::<Vec<Episode>>(&data) {
        Ok(episodes) => {
            let mut buffer = RuleBuffer::new();
            for episode in episodes {
                buffer.record(episode);
            }
            Ok(BufferLoad::Loaded(buffer))
        }
        Err(_) => Ok(BufferLoad::Corrupt { raw: data }),
    }
}

/// Copy the corrupt buffer bytes to `rule-buffer.json.corrupt-<unix-ms>`
/// and return the backup path. The corrupt original stays in place until
/// the append's save atomically replaces it (B-P1-5's `write_json` keeps a
/// `.bak` hard-link too), so a crash between backup and save loses nothing.
/// A fresh timestamp per call means concurrent preservers never collide.
fn preserve_corrupt_buffer(path: &std::path::Path) -> anyhow::Result<std::path::PathBuf> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis())
        .unwrap_or(0);
    let file_name = path
        .file_name()
        .map(|name| {
            let mut name = name.to_os_string();
            name.push(format!(".corrupt-{stamp}"));
            name
        })
        .unwrap_or_else(|| format!("rule-buffer.json.corrupt-{stamp}").into());
    let backup = path.with_file_name(file_name);
    std::fs::copy(path, &backup)?;
    Ok(backup)
}

/// B-P1-5: atomic durable save via [`crate::storage::write_json`]
/// (pid+nonce tmp, fsync, `.bak` hard-link of the previous version) — the
/// fixed-name `json.tmp` + bare rename is gone, so concurrent holders of
/// the lock can no longer share one tmp and power loss after rename can no
/// longer leave a zero-length file with no recovery.
fn save_buffer(path: &std::path::Path, buffer: &RuleBuffer) -> anyhow::Result<()> {
    crate::storage::write_json(path, buffer.episodes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project() -> RuleScope {
        RuleScope::Project
    }

    #[test]
    fn correction_markers_hit_explicit_wrongness() {
        let texts = vec!["That's wrong, the port should be 8080.".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kind, RuleKind::Correction);
    }

    #[test]
    fn casual_no_and_thanks_never_match() {
        let texts = vec![
            "no worries, thanks!".to_string(),
            "no, let me check that file".to_string(),
            "wrong file? let me look".to_string(),
            "please show me the logs".to_string(),
            "can you explain this error".to_string(),
        ];
        let got = scan_user_text(&texts, "s1", project());
        assert!(got.is_empty(), "casual text must not propose: {got:?}");
    }

    #[test]
    fn preference_markers_hit_durable_instruction() {
        let texts = vec!["From now on always use fish shell.".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kind, RuleKind::Preference);
    }

    #[test]
    fn politeness_alone_never_matches() {
        let texts = vec![
            "please run the tests".to_string(),
            "could you check this?".to_string(),
            "i like fish shell".to_string(),
        ];
        let got = scan_user_text(&texts, "s1", project());
        assert!(got.is_empty(), "politeness must not propose: {got:?}");
    }

    #[test]
    fn one_episode_per_text_first_marker_wins() {
        let texts = vec!["That's wrong. Never do that again.".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1, "correction takes precedence");
        assert_eq!(got[0].kind, RuleKind::Correction);
    }

    #[test]
    fn same_name_runs_record_nothing_p0_2_drop() {
        // P0-2: any same-name run (3, 6, 10) records nothing — the trigger
        // carries no actionable content, so it can never become a rule.
        for name in ["read", "bash", "bg", "mcp_call"] {
            let names = vec![name.to_string(); 10];
            assert!(
                scan_tool_runs(&names, "s1", project()).is_empty(),
                "{name} runs must not record"
            );
        }
        let mixed = vec![
            "read".to_string(),
            "bash".to_string(),
            "bash".to_string(),
            "bash".to_string(),
            "read".to_string(),
        ];
        assert!(scan_tool_runs(&mixed, "s1", project()).is_empty());
    }

    #[test]
    fn system_reminder_and_long_texts_are_not_user_authored() {
        // P0-3: the audit's top noise shape — fetch tool-description text
        // (with a "never" marker) inside a system-reminder wall — is skipped.
        let reminder = format!(
            "<system-reminder>\n{}\n</system-reminder>",
            "misses drop content the page's own ctrl-f would find \
             (focus is semantic, not literal) — never use focus when the \
             full content is the deliverable"
        );
        assert!(!is_user_authored(&reminder));
        assert!(scan_user_text(&[reminder], "s1", project()).is_empty());
        // Long pasted walls (tool JSON / audit boilerplate) are skipped even
        // without a reminder tag.
        let long = format!("please always do this. {}", "x".repeat(3000));
        assert!(!is_user_authored(&long));
        assert!(scan_user_text(&[long], "s1", project()).is_empty());
        // Short genuine user text still passes.
        assert!(is_user_authored("From now on always use fish shell."));
    }

    #[test]
    fn short_correction_and_preference_still_fire() {
        // P0-3 must not kill the channels the design needs: the audit's 3
        // genuine corrections + short preferences keep working.
        let texts = vec!["i meant our fork, that's wrong".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kind, RuleKind::Correction);
        let texts = vec!["never force-push to main".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kind, RuleKind::Preference);
    }

    #[test]
    fn auto_prefixed_injections_record_nothing() {
        // P0-5: `[auto]` per-turn harness injections (user role, no
        // system-reminder tag, under the char cap) carry preference markers
        // ("never closed its feedback loop") that must not record.
        let injection = "[auto] Before you treat this turn as finished, \
            double-check the weak points: the agent never closed its feedback loop."
            .to_string();
        assert!(!is_user_authored(&injection));
        assert!(scan_user_text(&[injection], "s1", project()).is_empty());
        // Case-insensitive and leading-whitespace-tolerant.
        let variants = vec![
            "  [auto] never skip verification.".to_string(),
            "[AUTO] never skip verification.".to_string(),
            "\n\t[Auto] never skip verification.".to_string(),
        ];
        for text in &variants {
            assert!(!is_user_authored(text), "must reject: {text:?}");
        }
        assert!(scan_user_text(&variants, "s1", project()).is_empty());
    }

    #[test]
    fn genuine_short_preference_still_records() {
        // P0-5 must not kill the genuine channel: short user preferences
        // without the `[auto]` prefix keep recording.
        let texts = vec!["never force-push to main".to_string()];
        let got = scan_user_text(&texts, "s1", project());
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].kind, RuleKind::Preference);
    }

    #[test]
    fn already_recorded_session_skips_second_append() {
        // P0-1: same session twice → second batch contributes nothing.
        let mut buffer = RuleBuffer::new();
        buffer.record(Episode::now(
            RuleKind::Correction,
            project(),
            "s-dup",
            "that's wrong",
        ));
        assert!(already_recorded(&buffer, "s-dup"));
        assert!(!already_recorded(&buffer, "s-fresh"));
        assert!(!already_recorded(&buffer, ""));
        assert!(!already_recorded(&RuleBuffer::new(), "s-dup"));
    }

    #[test]
    fn empty_inputs_propose_nothing() {
        assert!(scan_user_text(&[], "s1", project()).is_empty());
        assert!(scan_tool_runs(&[], "s1", project()).is_empty());
    }

    /// Sandbox `JCODE_HOME` into a fresh temp dir for the duration of `run`,
    /// restoring the old value (and removing the dir) even on panic. Holds
    /// the process-wide test-env lock so parallel tests cannot observe the
    /// swapped home — and so scoped threads spawned inside `run` see a
    /// stable home for their whole lifetime.
    fn with_sandboxed_home<F, T>(run: F) -> T
    where
        F: FnOnce(&std::path::Path) -> T,
    {
        let _guard = crate::storage::lock_test_env();
        let old = std::env::var_os("JCODE_HOME");
        let dir = tempfile::tempdir().expect("sandbox home");
        crate::env::set_var("JCODE_HOME", dir.path());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(dir.path())));
        match old {
            Some(value) => crate::env::set_var("JCODE_HOME", value),
            None => crate::env::remove_var("JCODE_HOME"),
        }
        match result {
            Ok(value) => value,
            Err(payload) => std::panic::resume_unwind(payload),
        }
    }

    #[test]
    fn concurrent_appends_lose_nothing() {
        // B-P1-4: N threads x M appends with distinct sessions, released at
        // once through a barrier for maximum overlap. Every episode must be
        // present afterwards. Pre-fix the unlocked load-modify-save lost
        // episodes last-writer-wins while every caller got Ok.
        const THREADS: usize = 8;
        const PER_THREAD: usize = 10;
        with_sandboxed_home(|_| {
            let barrier = std::sync::Barrier::new(THREADS);
            let barrier_ref = &barrier;
            std::thread::scope(|scope| {
                for thread in 0..THREADS {
                    scope.spawn(move || {
                        barrier_ref.wait();
                        for row in 0..PER_THREAD {
                            let episode = Episode::now(
                                RuleKind::Correction,
                                project(),
                                &format!("conc-t{thread}-r{row}"),
                                "that's wrong",
                            );
                            assert_eq!(
                                append_episodes(&[episode]),
                                1,
                                "append must succeed under contention"
                            );
                        }
                    });
                }
            });
            let path = buffer_path().expect("sandboxed buffer path");
            let loaded = load_buffer(&path).expect("reload after concurrent appends");
            let super::BufferLoad::Loaded(buffer) = loaded else {
                panic!("buffer must parse after concurrent appends");
            };
            assert_eq!(
                buffer.len(),
                THREADS * PER_THREAD,
                "all concurrent episodes present, none lost"
            );
            for thread in 0..THREADS {
                for row in 0..PER_THREAD {
                    let session = format!("conc-t{thread}-r{row}");
                    assert!(
                        !buffer.episodes_for_session(&session).is_empty(),
                        "missing episode from session {session}"
                    );
                }
            }
        });
    }

    #[test]
    fn load_buffer_classifies_missing_and_corrupt_without_error() {
        // B-P1-4: a missing file is Missing (first run), garbage bytes are
        // Corrupt (preservable) — neither is an Err, so callers never
        // confuse "no history yet" with "history destroyed".
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("absent.json");
        assert!(matches!(
            load_buffer(&missing),
            Ok(super::BufferLoad::Missing)
        ));
        let corrupt_path = dir.path().join("rule-buffer.json");
        std::fs::write(&corrupt_path, b"{ not valid json \x00\xff").unwrap();
        match load_buffer(&corrupt_path) {
            Ok(super::BufferLoad::Corrupt { raw }) => {
                assert_eq!(raw, b"{ not valid json \x00\xff");
            }
            _ => panic!("garbage bytes must classify as Corrupt, not error or load"),
        }
    }

    #[test]
    fn corrupt_buffer_preserves_backup_and_starts_empty_loudly() {
        // B-P1-4: one corrupt byte must not silently restart Phase-C's sole
        // input empty. The corrupt bytes are preserved aside, the append
        // succeeds (returns the new count, not 0/error), and the new file
        // holds exactly the fresh episodes — the old content is in the
        // backup, never silently dropped. Pre-fix: no backup existed and
        // the save overwrote the good file with an empty-defaulted buffer.
        with_sandboxed_home(|_| {
            let seed = Episode::now(
                RuleKind::Correction,
                project(),
                "seed-session",
                "that's wrong",
            );
            assert_eq!(append_episodes(&[seed]), 1);
            let path = buffer_path().expect("sandboxed buffer path");
            let garbage = b"{\"seed\": valid json, then truncated".to_vec();
            std::fs::write(&path, &garbage).unwrap();

            let fresh = Episode::now(
                RuleKind::Preference,
                project(),
                "fresh-session",
                "never force-push to main",
            );
            assert_eq!(
                append_episodes(&[fresh]),
                1,
                "corrupt buffer must preserve-then-record, not skip with 0"
            );

            let rules_dir = path.parent().expect("buffer parent");
            let mut backups = Vec::new();
            for entry in std::fs::read_dir(rules_dir).expect("list rules dir") {
                let entry = entry.expect("dir entry");
                let name = entry.file_name();
                let name = name.to_str().expect("utf8 file name").to_string();
                if name.starts_with("rule-buffer.json.corrupt-") {
                    backups.push(entry.path());
                }
            }
            assert_eq!(backups.len(), 1, "exactly one corrupt backup: {backups:?}");
            assert_eq!(
                std::fs::read(&backups[0]).expect("read backup"),
                garbage,
                "backup must hold the exact corrupt bytes"
            );

            let data = std::fs::read(&path).expect("read new buffer");
            let episodes: Vec<Episode> = serde_json::from_slice(&data).expect("new buffer parses");
            assert_eq!(episodes.len(), 1, "fresh start: only the new episode");
            assert_eq!(episodes[0].session_id, "fresh-session");
        });
    }
}
