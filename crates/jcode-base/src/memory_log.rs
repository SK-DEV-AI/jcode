//! Persistent memory event log for post-session analysis.
//!
//! Writes structured JSONL (one JSON object per line) to:
//!   `~/.jcode/logs/memory-events-YYYY-MM-DD.jsonl`
//!
//! Every memory pipeline event - embedding search, sidecar verification,
//! injection, extraction, maintenance, tool actions - is captured with
//! wall-clock timestamps, session ID, and full details.
//!
//! Logs are kept for 14 days (separate from general log rotation).

use crate::memory_types::MemoryEventKind;
use chrono::Local;
use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Mutex;

static MEMORY_LOGGER: Mutex<Option<MemoryLogger>> = Mutex::new(None);

struct MemoryLogger {
    file: File,
    current_date: String,
}

impl MemoryLogger {
    fn open(date: &str) -> Option<Self> {
        let dir = log_dir()?;
        fs::create_dir_all(&dir).ok()?;
        let path = dir.join(format!("memory-events-{}.jsonl", date));
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .ok()?;
        Some(Self {
            file,
            current_date: date.to_string(),
        })
    }

    fn write_entry(&mut self, entry: &LogEntry) {
        if let Ok(json) = serde_json::to_string(entry) {
            let _ = writeln!(self.file, "{}", json);
            let _ = self.file.flush();
        }
    }
}

fn log_dir() -> Option<PathBuf> {
    // JCODE_HOME-aware (same as every other log path): tests that sandbox
    // JCODE_HOME must not spill lines into the user's real ~/.jcode/logs/.
    // Proven 2026-10-10: the raw dirs::home_dir() form let the
    // note_shadow_tail_rejudged snapshot test write 2 synthetic rejudge
    // lines to the live window on every verify run (160 total, Oct 1-9),
    // poisoning the flip gate's persisted input.
    crate::storage::logs_dir().ok()
}

fn ensure_logger(date: &str) -> bool {
    if let Ok(mut guard) = MEMORY_LOGGER.lock() {
        if let Some(ref logger) = *guard
            && logger.current_date == date
        {
            return true;
        }
        *guard = MemoryLogger::open(date);
        guard.is_some()
    } else {
        false
    }
}

/// Test-only: drop the cached open log file so the next write re-resolves
/// `log_dir()` (which honors `JCODE_HOME`). A test that sandboxes
/// `JCODE_HOME` must call this after swapping the env, or its lines ride
/// the stale handle opened by an earlier test under a different home
/// (proven 2026-10-10: sandbox file missing in full-suite runs, present
/// solo). Never call in production: the daemon's home never changes, and
/// reopening per write would waste a file open on every log line.
#[cfg(test)]
pub fn reset_logger_for_tests() {
    if let Ok(mut guard) = MEMORY_LOGGER.lock() {
        *guard = None;
    }
}

#[derive(Serialize)]
struct LogEntry {
    timestamp: String,
    session_id: Option<String>,
    event: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<serde_json::Value>,
}

fn current_session_id() -> Option<String> {
    crate::logging::current_session()
}

fn write_log(event: &str, detail: Option<serde_json::Value>) {
    let now = Local::now();
    let date = now.format("%Y-%m-%d").to_string();

    if !ensure_logger(&date) {
        return;
    }

    let entry = LogEntry {
        timestamp: now.format("%Y-%m-%dT%H:%M:%S%.3f%z").to_string(),
        session_id: current_session_id(),
        event: event.to_string(),
        detail,
    };

    if let Ok(mut guard) = MEMORY_LOGGER.lock()
        && let Some(logger) = guard.as_mut()
    {
        logger.write_entry(&entry);
    }
}

/// Log a memory event from the in-memory event system.
pub fn log_event(kind: &MemoryEventKind) {
    let (event, detail) = match kind {
        MemoryEventKind::EmbeddingStarted => ("embedding_started", None),

        MemoryEventKind::EmbeddingComplete { latency_ms, hits } => (
            "embedding_complete",
            Some(serde_json::json!({
                "latency_ms": latency_ms,
                "hits": hits,
            })),
        ),

        MemoryEventKind::SidecarStarted => ("sidecar_started", None),

        MemoryEventKind::SidecarRelevant { memory_preview } => (
            "sidecar_relevant",
            Some(serde_json::json!({
                "memory_preview": memory_preview,
            })),
        ),

        MemoryEventKind::SidecarNotRelevant => ("sidecar_not_relevant", None),

        MemoryEventKind::SidecarComplete { latency_ms } => (
            "sidecar_complete",
            Some(serde_json::json!({
                "latency_ms": latency_ms,
            })),
        ),

        MemoryEventKind::MemorySurfaced { memory_preview } => (
            "memory_surfaced",
            Some(serde_json::json!({
                "memory_preview": memory_preview,
            })),
        ),

        MemoryEventKind::MemoryInjected {
            count,
            prompt_chars,
            age_ms,
            preview,
            items,
        } => (
            "memory_injected",
            Some(serde_json::json!({
                "count": count,
                "prompt_chars": prompt_chars,
                "age_ms": age_ms,
                "preview": preview,
                "items": items.iter().map(|i| serde_json::json!({
                    "section": i.section,
                    "content": i.content,
                })).collect::<Vec<_>>(),
            })),
        ),

        MemoryEventKind::MaintenanceStarted { verified, rejected } => (
            "maintenance_started",
            Some(serde_json::json!({
                "verified": verified,
                "rejected": rejected,
            })),
        ),

        MemoryEventKind::MaintenanceLinked { links } => (
            "maintenance_linked",
            Some(serde_json::json!({ "links": links })),
        ),

        MemoryEventKind::MaintenanceConfidence { boosted, decayed } => (
            "maintenance_confidence",
            Some(serde_json::json!({
                "boosted": boosted,
                "decayed": decayed,
            })),
        ),

        MemoryEventKind::MaintenanceCluster { clusters, members } => (
            "maintenance_cluster",
            Some(serde_json::json!({
                "clusters": clusters,
                "members": members,
            })),
        ),

        MemoryEventKind::MaintenanceTagInferred { tag, applied } => (
            "maintenance_tag_inferred",
            Some(serde_json::json!({
                "tag": tag,
                "applied": applied,
            })),
        ),

        MemoryEventKind::MaintenanceGap { candidates } => (
            "maintenance_gap",
            Some(serde_json::json!({ "candidates": candidates })),
        ),

        MemoryEventKind::MaintenanceComplete { latency_ms } => (
            "maintenance_complete",
            Some(serde_json::json!({ "latency_ms": latency_ms })),
        ),

        MemoryEventKind::ExtractionStarted { reason } => (
            "extraction_started",
            Some(serde_json::json!({ "reason": reason })),
        ),

        MemoryEventKind::ExtractionComplete { count } => (
            "extraction_complete",
            Some(serde_json::json!({ "count": count })),
        ),

        MemoryEventKind::Error { message } => {
            ("error", Some(serde_json::json!({ "message": message })))
        }

        MemoryEventKind::ToolRemembered {
            content,
            scope,
            category,
        } => (
            "tool_remembered",
            Some(serde_json::json!({
                "content": content,
                "scope": scope,
                "category": category,
            })),
        ),

        MemoryEventKind::ToolRecalled { query, count } => (
            "tool_recalled",
            Some(serde_json::json!({
                "query": query,
                "count": count,
            })),
        ),

        MemoryEventKind::ToolForgot { id } => {
            ("tool_forgot", Some(serde_json::json!({ "id": id })))
        }

        MemoryEventKind::ToolTagged { id, tags } => (
            "tool_tagged",
            Some(serde_json::json!({
                "id": id,
                "tags": tags,
            })),
        ),

        MemoryEventKind::ToolLinked { from, to } => (
            "tool_linked",
            Some(serde_json::json!({
                "from": from,
                "to": to,
            })),
        ),

        MemoryEventKind::ToolListed { count } => {
            ("tool_listed", Some(serde_json::json!({ "count": count })))
        }
    };

    write_log(event, detail);
}

/// Log when a pending memory is prepared (before it's actually injected).
pub fn log_pending_prepared(session_id: &str, prompt: &str, count: usize, memory_ids: &[String]) {
    write_log(
        "pending_prepared",
        Some(serde_json::json!({
            "target_session": session_id,
            "count": count,
            "prompt_chars": prompt.chars().count(),
            "prompt_preview": jcode_core::util::truncate_str(prompt, 500),
            "memory_ids": memory_ids,
        })),
    );
}

/// Log when memories are marked as injected (dedup tracking).
pub fn log_marked_injected(session_id: &str, ids: &[String]) {
    if ids.is_empty() {
        return;
    }
    write_log(
        "marked_injected",
        Some(serde_json::json!({
            "target_session": session_id,
            "memory_ids": ids,
        })),
    );
}

/// Log when memories are marked as already known to a session without an
/// injection (e.g. extracted from that session's own transcript).
pub fn log_marked_known(session_id: &str, ids: &[String], reason: &str) {
    if ids.is_empty() {
        return;
    }
    write_log(
        "marked_known",
        Some(serde_json::json!({
            "target_session": session_id,
            "memory_ids": ids,
            "reason": reason,
        })),
    );
}

/// Log when a pending memory is consumed (actually injected into context).
pub fn log_pending_consumed(session_id: &str, count: usize, age_ms: u64, prompt_chars: usize) {
    write_log(
        "pending_consumed",
        Some(serde_json::json!({
            "target_session": session_id,
            "count": count,
            "age_ms": age_ms,
            "prompt_chars": prompt_chars,
        })),
    );
}

/// Log when a pending memory is discarded (stale, duplicate, etc.)
pub fn log_pending_discarded(session_id: &str, reason: &str) {
    write_log(
        "pending_discarded",
        Some(serde_json::json!({
            "target_session": session_id,
            "reason": reason,
        })),
    );
}

/// Log topic change detection (which triggers extraction).
pub fn log_topic_change(session_id: &str, old_topic: &str, new_topic: &str) {
    write_log(
        "topic_change",
        Some(serde_json::json!({
            "target_session": session_id,
            "old_topic": old_topic,
            "new_topic": new_topic,
        })),
    );
}

/// Log final extraction trigger (session end).
pub fn log_final_extraction(session_id: &str, transcript_chars: usize) {
    write_log(
        "final_extraction_started",
        Some(serde_json::json!({
            "target_session": session_id,
            "transcript_chars": transcript_chars,
        })),
    );
}

/// Log embedding candidate filtering results.
pub fn log_candidate_filter(
    session_id: &str,
    total_candidates: usize,
    after_dedup: usize,
    context_preview: &str,
) {
    write_log(
        "candidate_filter",
        Some(serde_json::json!({
            "target_session": session_id,
            "total_candidates": total_candidates,
            "after_dedup": after_dedup,
            "context_preview": jcode_core::util::truncate_str(context_preview, 200),
        })),
    );
}

/// Log the terminal judge decision for a memory surfacing turn. This is the
/// per-session attribution record backing the no-LLM conversion metric (see
/// `memory_judge_metrics`).
pub fn log_judge_decision(
    session_id: &str,
    decision: &str,
    no_llm: bool,
    degradation: bool,
    candidate_count: usize,
) {
    write_log(
        "judge_decision",
        Some(serde_json::json!({
            "target_session": session_id,
            "decision": decision,
            "no_llm": no_llm,
            "degradation": degradation,
            "candidate_count": candidate_count,
        })),
    );
}

/// Log one shadow-sampled engaged prefilter query's drop tail
/// (SHADOW-GATE Metric 2 numerator plumbing). The detail carries a query
/// hash (never raw text), kept/tail IDs (tail bounded), top_k, rate, and
/// split tag; see `memory::PrefilterTailDetail`. The re-judge hook (item 5)
/// joins its `tail_accepts` output to this line via `query_hash`.
pub fn log_prefilter_tail(detail: &crate::memory::PrefilterTailDetail) {
    write_log(
        "prefilter_shadow_tail",
        Some(serde_json::json!({
            "query_hash": detail.query_hash,
            "kept_ids": detail.kept_ids,
            "kept_total": detail.kept_total,
            "tail_ids": detail.tail_ids,
            "tail_total": detail.tail_total,
            "tail_truncated": detail.tail_truncated,
            "top_k": detail.top_k,
            "rate": detail.rate,
            "split_tag": detail.split_tag,
        })),
    );
}

/// Log one shadow tail re-judgment outcome (SHADOW-GATE Metric 2
/// numerator). Joins the `prefilter_shadow_tail` line via `query_hash`.
/// `tail_accepts` is the judge-relevant tail count (`> 0` = query-level
/// tail hit); `split_tag` carries the train/test tag so window
/// aggregation can gate on test-split queries only.
pub fn log_prefilter_rejudge(
    query_hash: &str,
    split_tag: &str,
    tail_accepts: usize,
    rate: f32,
) {
    write_log(
        "prefilter_shadow_rejudge",
        Some(serde_json::json!({
            "query_hash": query_hash,
            "split_tag": split_tag,
            "tail_accepts": tail_accepts,
            "tail_hit": tail_accepts > 0,
            "rate": rate,
        })),
    );
}

/// Aggregated tail-hit window over the persisted `memory-events-*.jsonl`
/// `prefilter_shadow_rejudge` lines (SHADOW-GATE Metric 2 flip input).
///
/// The flip decision reads THIS, not the in-process atomics: a fresh CLI
/// process starts with zeroed counters, while these log lines survive
/// daemon restarts (14-day retention). Malformed lines and non-rejudge
/// events are skipped, never fatal. `live_only` gates on the `"live"`
/// split tag (the flip bar is test-split only).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PrefilterWindowAggregate {
    /// `prefilter_shadow_rejudge` lines read (after the split filter).
    pub rejudged: u64,
    /// Lines with `tail_accepts > 0` (query-level tail hit).
    pub tail_hits: u64,
    /// `tail_hits / rejudged` (0.0 when the window is empty).
    pub tail_hit: f64,
    /// Wilson 95% upper bound on the rate (1.0 when empty: vacuous).
    pub tail_hit_upper_95: f64,
    /// Distinct dates (YYYY-MM-DD) contributing lines.
    pub dates: Vec<String>,
    /// Files scanned (for the report footer).
    pub files_scanned: u64,
}

impl PrefilterWindowAggregate {
    /// Empty window: zero rate, vacuous bound.
    pub fn empty() -> Self {
        Self {
            rejudged: 0,
            tail_hits: 0,
            tail_hit: 0.0,
            tail_hit_upper_95: 1.0,
            dates: Vec::new(),
            files_scanned: 0,
        }
    }
}

/// Read the persisted tail-hit window: scan every
/// `memory-events-*.jsonl` in the log dir, count `prefilter_shadow_rejudge`
/// lines (optionally `split_tag == "live"` only), and aggregate with the
/// same Wilson bound the in-process snapshot uses. Pure file I/O, no
/// scoring, no mutation.
pub fn read_prefilter_window(live_only: bool) -> PrefilterWindowAggregate {
    let Some(dir) = log_dir() else {
        return PrefilterWindowAggregate::empty();
    };
    read_prefilter_window_in(&dir, live_only)
}

/// Core of [`read_prefilter_window`], parameterized on the directory for
/// unit testing without touching the real log directory.
pub fn read_prefilter_window_in(
    dir: &std::path::Path,
    live_only: bool,
) -> PrefilterWindowAggregate {
    let mut agg = PrefilterWindowAggregate::empty();
    let mut dates: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return agg;
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("memory-events-") && n.ends_with(".jsonl"))
        .collect();
    names.sort();
    for name in names {
        agg.files_scanned += 1;
        let Ok(content) = std::fs::read_to_string(dir.join(&name)) else {
            continue;
        };
        for line in content.lines() {
            let Ok(entry): Result<serde_json::Value, _> = serde_json::from_str(line) else {
                continue;
            };
            if entry.get("event").and_then(|v| v.as_str()) != Some("prefilter_shadow_rejudge") {
                continue;
            }
            let detail = entry.get("detail");
            if live_only
                && detail.and_then(|d| d.get("split_tag")).and_then(|v| v.as_str()) != Some("live")
            {
                continue;
            }
            let accepts = detail
                .and_then(|d| d.get("tail_accepts"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            agg.rejudged += 1;
            if accepts > 0 {
                agg.tail_hits += 1;
            }
            if let Some(ts) = entry.get("timestamp").and_then(|v| v.as_str())
                && ts.len() >= 10
            {
                dates.insert(ts[..10].to_string());
            }
        }
    }
    agg.tail_hit = if agg.rejudged == 0 {
        0.0
    } else {
        agg.tail_hits as f64 / agg.rejudged as f64
    };
    agg.tail_hit_upper_95 = crate::memory::MemoryManager::wilson_upper_95(agg.tail_hits, agg.rejudged);
    agg.dates = dates.into_iter().collect();
    agg
}

/// Remove `memory-events-*.jsonl` files older than the documented 14-day
/// retention window. The general log rotation deliberately leaves these files
/// alone (they are analysis data, not debug logs), so this is the only place
/// that prunes them.
pub fn cleanup_old_memory_logs() {
    if let Some(dir) = log_dir() {
        cleanup_old_memory_logs_in(&dir, Local::now());
    }
}

/// Core of [`cleanup_old_memory_logs`], parameterized on the directory and
/// "now" for unit testing without touching the real log directory.
fn cleanup_old_memory_logs_in(dir: &std::path::Path, now: chrono::DateTime<Local>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let cutoff = now - chrono::Duration::days(14);
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !(name.starts_with("memory-events-") && name.ends_with(".jsonl")) {
            continue;
        }
        if let Ok(metadata) = entry.metadata()
            && metadata.is_file()
            && let Ok(modified) = metadata.modified()
        {
            let modified: chrono::DateTime<Local> = modified.into();
            if modified < cutoff {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, SystemTime};

    #[test]
    fn memory_log_cleanup_respects_14_day_window() {
        let dir = std::env::temp_dir().join(format!(
            "jcode-mem-cleanup-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");

        let write = |name: &str, age_days: u64| {
            let path = dir.join(name);
            let mut f = File::create(&path).expect("create");
            f.write_all(b"{}\n").ok();
            if age_days > 0 {
                let mtime = SystemTime::now() - Duration::from_secs(age_days * 24 * 60 * 60);
                f.set_modified(mtime).expect("set mtime");
            }
            path
        };

        // 20 days old: past the 14-day window -> deleted.
        let old = write("memory-events-2000-01-01.jsonl", 20);
        // 10 days old: within the window -> kept.
        let recent = write("memory-events-2000-02-01.jsonl", 10);
        // Old, but not a memory-events file -> must be left alone here.
        let other = write("jcode-2000-01-01.log", 20);

        cleanup_old_memory_logs_in(&dir, Local::now());

        assert!(!old.exists(), "20-day-old memory log should be deleted");
        assert!(recent.exists(), "10-day-old memory log must survive");
        assert!(
            other.exists(),
            "non-memory files are out of scope for this cleanup"
        );

        fs::remove_dir_all(&dir).ok();
    }

    fn window_test_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "jcode-mem-window-test-{}-{}-{}",
            std::process::id(),
            tag,
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_window_file(dir: &std::path::Path, name: &str, lines: &[&str]) {
        let mut f = File::create(dir.join(name)).expect("create");
        for line in lines {
            writeln!(f, "{line}").expect("write line");
        }
    }

    fn rejudge_line(ts: &str, hash: &str, split: &str, accepts: u64) -> String {
        serde_json::json!({
            "timestamp": ts,
            "session_id": null,
            "event": "prefilter_shadow_rejudge",
            "detail": {
                "query_hash": hash,
                "split_tag": split,
                "tail_accepts": accepts,
                "tail_hit": accepts > 0,
                "rate": 0.01,
            },
        })
        .to_string()
    }

    #[test]
    fn prefilter_window_aggregates_live_split_with_wilson() {
        let dir = window_test_dir("live");
        write_window_file(
            &dir,
            "memory-events-2026-10-08.jsonl",
            &[
                &rejudge_line("2026-10-08T10:00:00.000+0000", "aaa", "live", 2),
                &rejudge_line("2026-10-08T10:01:00.000+0000", "bbb", "live", 0),
                &rejudge_line("2026-10-08T10:02:00.000+0000", "ccc", "train", 5),
                r#"{"timestamp":"2026-10-08T10:03:00.000+0000","event":"memory_injected","detail":{}}"#,
                "not json at all",
            ],
        );

        // live_only: the train line is excluded; the foreign event and the
        // malformed line are skipped, never fatal.
        let agg = read_prefilter_window_in(&dir, true);
        assert_eq!(agg.rejudged, 2);
        assert_eq!(agg.tail_hits, 1);
        assert!((agg.tail_hit - 0.5).abs() < 1e-9);
        assert_eq!(agg.dates, vec!["2026-10-08".to_string()]);
        assert_eq!(agg.files_scanned, 1);
        let expected_upper =
            crate::memory::MemoryManager::wilson_upper_95(1, 2);
        assert!((agg.tail_hit_upper_95 - expected_upper).abs() < 1e-12);

        // all splits: train line joins.
        let agg_all = read_prefilter_window_in(&dir, false);
        assert_eq!(agg_all.rejudged, 3);
        assert_eq!(agg_all.tail_hits, 2);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prefilter_window_empty_dir_is_vacuous() {
        let dir = window_test_dir("empty");
        let agg = read_prefilter_window_in(&dir, true);
        assert_eq!(agg, PrefilterWindowAggregate::empty());
        assert_eq!(agg.tail_hit, 0.0);
        assert_eq!(agg.tail_hit_upper_95, 1.0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prefilter_window_missing_detail_counts_as_clean_miss() {
        let dir = window_test_dir("nodetail");
        write_window_file(
            &dir,
            "memory-events-2026-10-08.jsonl",
            &[r#"{"timestamp":"2026-10-08T10:00:00.000+0000","event":"prefilter_shadow_rejudge"}"#],
        );
        let agg = read_prefilter_window_in(&dir, false);
        assert_eq!(agg.rejudged, 1);
        assert_eq!(agg.tail_hits, 0);
        assert_eq!(agg.tail_hit, 0.0);
        fs::remove_dir_all(&dir).ok();
    }
}
