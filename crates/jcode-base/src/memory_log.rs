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

        MemoryEventKind::ToolUnlinked { from, to } => (
            "tool_unlinked",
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

/// Origin of one shadow-window line (probe lane, reviewer D3, pinned
/// 2026-10-10; interim rule T3 2026-10-10: build NOW, interim read Oct 24).
///
/// Organic single-user traffic may never fill the window (tail flows only on
/// 65+-candidate turns; one human's pools run small), so nightly
/// bench-derived probe queries force engagement and are logged with
/// `Probe`, scored SEPARATELY from organic. Serialized flat inside `detail`
/// (same rule as the debug-JSON precedent: readers that ignore the field
/// keep working, old lines without it read back as `Live`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum WindowSource {
    /// Real daemon traffic through the shipped stage (the flip bar input).
    #[default]
    Live,
    /// Offline bench arms (recalled corpora, pool sweeps).
    Bench,
    /// Unit/integration test seams (`note_shadow_tail_rejudged` etc).
    Test,
    /// Nightly bench-derived probe queries forcing high-candidate
    /// engagement (`probe_prefilter` bin). Interim evidence Oct 24,
    /// backstop Nov 6; post-flip monitor after.
    Probe,
}

impl WindowSource {
    /// Stable lowercase tag as written into `detail.source`.
    pub fn as_tag(self) -> &'static str {
        match self {
            WindowSource::Live => "live",
            WindowSource::Bench => "bench",
            WindowSource::Test => "test",
            WindowSource::Probe => "probe",
        }
    }

    /// Parse a persisted tag; unknown or missing tags fall back to `Live`
    /// so pre-schema lines keep their old meaning (flat-merge default).
    pub fn parse_tag(tag: Option<&str>) -> Self {
        match tag {
            Some("bench") => WindowSource::Bench,
            Some("test") => WindowSource::Test,
            Some("probe") => WindowSource::Probe,
            _ => WindowSource::Live,
        }
    }
}

/// Log one shadow-sampled engaged prefilter query's drop tail
/// (SHADOW-GATE Metric 2 numerator plumbing). The detail carries a query
/// hash (never raw text), kept/tail IDs (tail bounded), top_k, rate, and
/// split tag; see `memory::PrefilterTailDetail`. The re-judge hook (item 5)
/// joins its `tail_accepts` output to this line via `query_hash`.
///
/// Source defaults to [`WindowSource::Live`]: the shipped stage call site
/// passes nothing, so existing readers keep their shape.
pub fn log_prefilter_tail(detail: &crate::memory::PrefilterTailDetail) {
    log_prefilter_tail_with_source(detail, WindowSource::Live);
}

/// [`log_prefilter_tail`] with an explicit origin tag. The probe runner
/// passes [`WindowSource::Probe`]; test seams pass [`WindowSource::Test`].
pub fn log_prefilter_tail_with_source(
    detail: &crate::memory::PrefilterTailDetail,
    source: WindowSource,
) {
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
            "source": source.as_tag(),
        })),
    );
}

/// Log one shadow tail re-judgment outcome (SHADOW-GATE Metric 2
/// numerator). Joins the `prefilter_shadow_tail` line via `query_hash`.
/// `tail_accepts` is the judge-relevant tail count (`> 0` = query-level
/// tail hit); `split_tag` carries the train/test tag so window
/// aggregation can gate on test-split queries only.
///
/// Source defaults to [`WindowSource::Live`] (see [`log_prefilter_tail`]).
pub fn log_prefilter_rejudge(
    query_hash: &str,
    split_tag: &str,
    tail_accepts: usize,
    rate: f32,
) {
    log_prefilter_rejudge_with_source(query_hash, split_tag, tail_accepts, rate, WindowSource::Live);
}

/// [`log_prefilter_rejudge`] with an explicit origin tag. Joins its
/// `prefilter_shadow_tail` line on `(query_hash, source)`: the probe
/// runner writes both lines as [`WindowSource::Probe`].
pub fn log_prefilter_rejudge_with_source(
    query_hash: &str,
    split_tag: &str,
    tail_accepts: usize,
    rate: f32,
    source: WindowSource,
) {
    write_log(
        "prefilter_shadow_rejudge",
        Some(serde_json::json!({
            "query_hash": query_hash,
            "split_tag": split_tag,
            "tail_accepts": tail_accepts,
            "tail_hit": tail_accepts > 0,
            "rate": rate,
            "source": source.as_tag(),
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

/// Which window lines one aggregation reads (probe lane scoring
/// separation, 2026-10-10). The flip bar reads [`WindowScope::Organic`]
/// ONLY; the probe scope is read separately and never mixes into the bar
/// until the interim rule explicitly decides on probe evidence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowScope {
    /// Post-fix genuine traffic: `split_tag == "live"` AND `source ==
    /// live` (missing `source` predates the schema and defaults to live)
    /// AND a 16-hex `query_hash` (excludes the pre-2026-10-10 synthetic
    /// `hash-hit`/`hash-clean` unit-test exhaust, which carries split
    /// live but is not traffic — REMAINING §3 flip hygiene, self-enforcing
    /// here so the bar can never count it).
    Organic,
    /// Nightly probe-runner lines (`source == probe`), any split tag.
    Probe,
    /// Every `prefilter_shadow_rejudge` line (diagnostic view only).
    All,
}

/// Numeric flip bar P-pre3 (REMAINING §3, written 2026-10-09, BEFORE the
/// decision) + T3 interim amendment (2026-10-10): flip to default-ON iff
/// ALL hold on the ORGANIC scope — (1) `rejudged >= 100` (Wilson bound
/// tight enough to mean something), (2) `tail_hit_upper_95 <= 0.05`
/// (worst-plausible tail loss under 5%), (3) window spans >= 3 distinct
/// dates (not one session's burst). Otherwise STAY OFF and re-check.
/// Post-fix data ONLY (pre-fix window data on <=96 corpora was VACUOUS).
pub const FLIP_MIN_REJUDGED: u64 = 100;
/// Worst-plausible tail-loss ceiling for the flip (organic scope).
pub const FLIP_MAX_TAIL_HIT_UPPER_95: f64 = 0.05;
/// Minimum distinct dates in the organic window (anti-burst rule).
pub const FLIP_MIN_DATES: usize = 3;
/// Interim read: probe `n >= 100` + `upper <= 0.05` flips on PROBE
/// evidence with organic as post-flip monitor (T3: nobody waits for 100
/// organic tail events; the probe answers sooner).
pub const PROBE_INTERIM_MIN_REJUDGED: u64 = 100;
/// Probe-scope upper-bound ceiling for the interim flip.
pub const PROBE_INTERIM_MAX_UPPER_95: f64 = 0.05;
/// Interim checkpoint date (probe + bench + whatever organic exists).
pub const PROBE_INTERIM_DATE: &str = "2026-10-24";
/// Starvation rule: if organic lines are below this on the backstop date,
/// the flip decides on probe + bench evidence — stop re-checking weekly
/// on an empty mailbox.
pub const ORGANIC_STARVATION_MIN_LINES: u64 = 30;
/// Backstop date for the starvation rule (plan was interim Oct 24).
pub const ORGANIC_BACKSTOP_DATE: &str = "2026-11-06";
/// Post-flip revert criteria (kill-switch the field uses, T3 §3): with
/// the flip ON, the weekly `memory-prefilter-stats` read reverts to OFF
/// if the organic monitor breaches this upper bound. Fail-open makes ON
/// the safe direction, so the revert — not pre-flip certainty — is the
/// backstop. Exact revert wiring (monitor job + auto-off) is a
/// documented follow-up (see REPORT); the threshold is pinned here so
/// the monitor and the bar cannot drift apart.
pub const POST_FLIP_REVERT_UPPER_95: f64 = 0.05;
/// Minimum organic monitor lines before the revert rule can fire (avoids
/// reverting on a 2-line burst the week after the flip). A6-1: reconciled
/// 30 → 100 to match the REMAINING §3 / config-types comment contract
/// (revert only on 100+ organic rejudged).
pub const POST_FLIP_REVERT_MIN_REJUDGED: u64 = 100;

/// Verdict of the numeric flip bar over one organic + one probe window.
/// Pure evaluation over already-read aggregates: no I/O, no mutation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct FlipBarVerdict {
    /// Organic bar (P-pre3): rejudged + bound + dates all hold.
    pub organic_flip: bool,
    /// Interim probe bar (T3): probe n + bound hold (organic becomes
    /// post-flip monitor, not a pre-flip blocker).
    pub probe_interim_flip: bool,
    /// Starvation rule input: organic lines below the minimum.
    pub organic_starved: bool,
}

/// Evaluate the flip bar. `organic` must be the [`WindowScope::Organic`]
/// aggregate, `probe` the [`WindowScope::Probe`] aggregate; mixing scopes
/// here would let probe evidence leak into the organic bar silently.
/// Verdict of the post-flip revert bar (A6-1 kill-switch reader).
/// Pure evaluation over the already-read ORGANIC aggregate: no I/O, no mutation.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RevertBarVerdict {
    /// Fires ONLY on 100+ organic rejudged AND upper bound breach.
    pub revert: bool,
    /// Below the 100-line minimum — the monitor cannot speak yet.
    pub organic_starved: bool,
}

/// Evaluate the post-flip revert bar over the ORGANIC aggregate.
/// The flip is ON: revert to OFF iff organic evidence (100+ rejudged)
/// shows tail_hit_upper_95 above the pinned bound. Starved input holds
/// (no revert on thin evidence — the same fail-open direction as the flip).
pub fn evaluate_revert_bar(organic: &PrefilterWindowAggregate) -> RevertBarVerdict {
    let starved = organic.rejudged < POST_FLIP_REVERT_MIN_REJUDGED;
    RevertBarVerdict {
        revert: !starved && organic.tail_hit_upper_95 > POST_FLIP_REVERT_UPPER_95,
        organic_starved: starved,
    }
}

pub fn evaluate_flip_bar(organic: &PrefilterWindowAggregate, probe: &PrefilterWindowAggregate) -> FlipBarVerdict {
    FlipBarVerdict {
        organic_flip: organic.rejudged >= FLIP_MIN_REJUDGED
            && organic.tail_hit_upper_95 <= FLIP_MAX_TAIL_HIT_UPPER_95
            && organic.dates.len() >= FLIP_MIN_DATES,
        probe_interim_flip: probe.rejudged >= PROBE_INTERIM_MIN_REJUDGED
            && probe.tail_hit_upper_95 <= PROBE_INTERIM_MAX_UPPER_95,
        organic_starved: organic.rejudged < ORGANIC_STARVATION_MIN_LINES,
    }
}

/// True for the shipped `{:016x}` query hashes: exactly 16 lowercase hex
/// digits. Rejects the pre-schema synthetic placeholders (`hash-hit`,
/// `hash-clean`) and any hand-written line, so the organic scope counts
/// genuine stage output only.
fn is_genuine_query_hash(hash: &str) -> bool {
    hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Read the persisted tail-hit window: scan every
/// `memory-events-*.jsonl` in the log dir, count `prefilter_shadow_rejudge`
/// lines in `scope`, and aggregate with the same Wilson bound the
/// in-process snapshot uses. Pure file I/O, no scoring, no mutation.
///
/// `live_only = true` reads the [`WindowScope::Organic`] scope (the flip
/// bar); `false` reads [`WindowScope::All`] (diagnostic view). Probe
/// evidence reads [`WindowScope::Probe`] via [`read_prefilter_window_in`]
/// and is scored separately — never mixed into the flip input.
pub fn read_prefilter_window(live_only: bool) -> PrefilterWindowAggregate {
    let scope = if live_only {
        WindowScope::Organic
    } else {
        WindowScope::All
    };
    let Some(dir) = log_dir() else {
        return PrefilterWindowAggregate::empty();
    };
    read_prefilter_window_in(&dir, scope)
}

/// Core of [`read_prefilter_window`], parameterized on the directory for
/// unit testing without touching the real log directory.
pub fn read_prefilter_window_in(
    dir: &std::path::Path,
    scope: WindowScope,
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
            // Scoring separation: each scope admits only its own lines.
            // Organic additionally requires a genuine 16-hex query hash so
            // the pre-schema synthetic exhaust never counts as traffic.
            let source = WindowSource::parse_tag(
                detail
                    .and_then(|d| d.get("source"))
                    .and_then(|v| v.as_str()),
            );
            let split_is_live = detail
                .and_then(|d| d.get("split_tag"))
                .and_then(|v| v.as_str())
                == Some("live");
            let hash = detail
                .and_then(|d| d.get("query_hash"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let in_scope = match scope {
                WindowScope::Organic => {
                    split_is_live && source == WindowSource::Live && is_genuine_query_hash(hash)
                }
                WindowScope::Probe => source == WindowSource::Probe,
                WindowScope::All => true,
            };
            if !in_scope {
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
        rejudge_line_sourced(ts, hash, split, accepts, None)
    }

    fn rejudge_line_sourced(
        ts: &str,
        hash: &str,
        split: &str,
        accepts: u64,
        source: Option<&str>,
    ) -> String {
        let mut detail = serde_json::json!({
            "query_hash": hash,
            "split_tag": split,
            "tail_accepts": accepts,
            "tail_hit": accepts > 0,
            "rate": 0.01,
        });
        if let Some(source) = source {
            detail["source"] = serde_json::json!(source);
        }
        serde_json::json!({
            "timestamp": ts,
            "session_id": null,
            "event": "prefilter_shadow_rejudge",
            "detail": detail,
        })
        .to_string()
    }

    #[test]
    fn prefilter_window_aggregates_live_split_with_wilson() {
        let dir = window_test_dir("live");
        // Organic scope needs genuine 16-hex hashes (self-enforcing flip
        // hygiene: pre-schema synthetic exhaust never counts). Pre-schema
        // lines carry no `source` and default to live.
        write_window_file(
            &dir,
            "memory-events-2026-10-08.jsonl",
            &[
                &rejudge_line("2026-10-08T10:00:00.000+0000", "aaaaaaaaaaaaaaaa", "live", 2),
                &rejudge_line("2026-10-08T10:01:00.000+0000", "bbbbbbbbbbbbbbbb", "live", 0),
                &rejudge_line("2026-10-08T10:02:00.000+0000", "cccccccccccccccc", "train", 5),
                r#"{"timestamp":"2026-10-08T10:03:00.000+0000","event":"memory_injected","detail":{}}"#,
                "not json at all",
            ],
        );

        // Organic: the train line is excluded; the foreign event and the
        // malformed line are skipped, never fatal.
        let agg = read_prefilter_window_in(&dir, WindowScope::Organic);
        assert_eq!(agg.rejudged, 2);
        assert_eq!(agg.tail_hits, 1);
        assert!((agg.tail_hit - 0.5).abs() < 1e-9);
        assert_eq!(agg.dates, vec!["2026-10-08".to_string()]);
        assert_eq!(agg.files_scanned, 1);
        let expected_upper =
            crate::memory::MemoryManager::wilson_upper_95(1, 2);
        assert!((agg.tail_hit_upper_95 - expected_upper).abs() < 1e-12);

        // all splits: train line joins.
        let agg_all = read_prefilter_window_in(&dir, WindowScope::All);
        assert_eq!(agg_all.rejudged, 3);
        assert_eq!(agg_all.tail_hits, 2);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prefilter_window_empty_dir_is_vacuous() {
        let dir = window_test_dir("empty");
        let agg = read_prefilter_window_in(&dir, WindowScope::Organic);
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
        // All scope keeps the old lenient shape (missing detail counts as
        // a clean miss); Organic requires split + hash + source, so the
        // detail-less line drops out there.
        let agg = read_prefilter_window_in(&dir, WindowScope::All);
        assert_eq!(agg.rejudged, 1);
        assert_eq!(agg.tail_hits, 0);
        assert_eq!(agg.tail_hit, 0.0);
        let organic = read_prefilter_window_in(&dir, WindowScope::Organic);
        assert_eq!(organic.rejudged, 0);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn window_source_tags_probe_lines_and_separates_scopes() {
        // Probe-lane schema test: probe lines read back source=probe, old
        // lines default to live, and the scopes never mix. Fails without
        // the schema (no `source` field, no scope split, synthetic
        // placeholders counted as organic).
        let dir = window_test_dir("source");
        write_window_file(
            &dir,
            "memory-events-2026-10-09.jsonl",
            &[
                // Genuine organic traffic (pre-schema shape: no source).
                &rejudge_line("2026-10-09T10:00:00.000+0000", "dddddddddddddddd", "live", 0),
                // Pre-schema synthetic exhaust: split live, placeholder hash.
                &rejudge_line("2026-10-09T10:01:00.000+0000", "hash-hit", "live", 3),
                &rejudge_line("2026-10-09T10:02:00.000+0000", "hash-clean", "live", 0),
                // Probe runner output (schema-tagged).
                &rejudge_line_sourced(
                    "2026-10-09T10:03:00.000+0000",
                    "eeeeeeeeeeeeeeee",
                    "live",
                    1,
                    Some("probe"),
                ),
                &rejudge_line_sourced(
                    "2026-10-09T10:04:00.000+0000",
                    "ffffffffffffffff",
                    "live",
                    0,
                    Some("probe"),
                ),
                // Explicit live tag behaves like the missing-tag default.
                &rejudge_line_sourced(
                    "2026-10-09T10:05:00.000+0000",
                    "0123456789abcdef",
                    "live",
                    0,
                    Some("live"),
                ),
            ],
        );

        let organic = read_prefilter_window_in(&dir, WindowScope::Organic);
        assert_eq!(organic.rejudged, 2, "only genuine live lines count");
        assert_eq!(organic.tail_hits, 0);

        let probe = read_prefilter_window_in(&dir, WindowScope::Probe);
        assert_eq!(probe.rejudged, 2, "probe lines read back separately");
        assert_eq!(probe.tail_hits, 1);
        assert_eq!(probe.dates, vec!["2026-10-09".to_string()]);

        let all = read_prefilter_window_in(&dir, WindowScope::All);
        assert_eq!(all.rejudged, 6, "diagnostic view sees everything");
        assert_eq!(all.tail_hits, 2);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn window_source_tag_round_trips() {
        assert_eq!(WindowSource::default(), WindowSource::Live);
        assert_eq!(WindowSource::Probe.as_tag(), "probe");
        assert_eq!(WindowSource::parse_tag(None), WindowSource::Live);
        assert_eq!(
            WindowSource::parse_tag(Some("probe")),
            WindowSource::Probe
        );
        assert_eq!(
            WindowSource::parse_tag(Some("bench")),
            WindowSource::Bench
        );
        assert_eq!(WindowSource::parse_tag(Some("test")), WindowSource::Test);
        // Unknown future tags fall back to live (flat-merge default).
        assert_eq!(
            WindowSource::parse_tag(Some("nightly")),
            WindowSource::Live
        );
        assert!(is_genuine_query_hash("0123456789abcdef"));
        assert!(!is_genuine_query_hash("hash-hit"));
        assert!(!is_genuine_query_hash("aaa"));
        assert!(!is_genuine_query_hash(""));
    }

    #[test]
    fn flip_bar_evaluates_organic_probe_and_starvation() {
        // Interim rule encoded as constants: Oct 24 probe read (n>=100 +
        // upper<=0.05 flips on probe evidence), Nov-6 organic backstop
        // (starved below 30 lines decides on probe + bench).
        assert_eq!(FLIP_MIN_REJUDGED, 100);
        assert_eq!(PROBE_INTERIM_MIN_REJUDGED, 100);
        assert_eq!(PROBE_INTERIM_DATE, "2026-10-24");
        assert_eq!(ORGANIC_STARVATION_MIN_LINES, 30);
        assert_eq!(ORGANIC_BACKSTOP_DATE, "2026-11-06");
        let full = |rejudged: u64, hits: u64, dates: usize| PrefilterWindowAggregate {
            rejudged,
            tail_hits: hits,
            tail_hit: hits as f64 / rejudged.max(1) as f64,
            tail_hit_upper_95: crate::memory::MemoryManager::wilson_upper_95(hits, rejudged),
            dates: (0..dates).map(|d| format!("2026-10-0{d}")).collect(),
            files_scanned: 1,
        };
        // Empty windows: nothing flips, organic reads starved.
        let verdict = evaluate_flip_bar(
            &PrefilterWindowAggregate::empty(),
            &PrefilterWindowAggregate::empty(),
        );
        assert!(!verdict.organic_flip);
        assert!(!verdict.probe_interim_flip);
        assert!(verdict.organic_starved);
        // Clean probe window at interim n flips on probe evidence while a
        // thin organic window stays a monitor, not a blocker.
        let verdict = evaluate_flip_bar(&full(12, 0, 2), &full(120, 1, 5));
        assert!(!verdict.organic_flip);
        assert!(verdict.probe_interim_flip, "probe n=120 clean flips interim");
        assert!(verdict.organic_starved);
        // Dirty probe window holds the interim flip.
        let verdict = evaluate_flip_bar(&full(12, 0, 2), &full(120, 30, 5));
        assert!(!verdict.probe_interim_flip);
        // Full organic window flips on its own evidence.
        let verdict = evaluate_flip_bar(&full(140, 1, 4), &full(0, 0, 0));
        assert!(verdict.organic_flip);
        assert!(!verdict.organic_starved);
    }

    #[test]
    fn a61_revert_bar_fires_only_on_100_plus_and_breach() {
        // Kill-switch contract: floor reconciled to 100 (was 30).
        assert_eq!(POST_FLIP_REVERT_MIN_REJUDGED, 100);
        assert_eq!(POST_FLIP_REVERT_UPPER_95, 0.05);
        let window = |rejudged: u64, upper: f64| PrefilterWindowAggregate {
            rejudged,
            tail_hits: 0,
            tail_hit: 0.0,
            tail_hit_upper_95: upper,
            dates: vec!["2026-10-16".to_string()],
            files_scanned: 1,
        };
        // Starved input holds even on breach (no revert on thin evidence).
        let v = evaluate_revert_bar(&window(30, 0.50));
        assert!(!v.revert);
        assert!(v.organic_starved);
        let v = evaluate_revert_bar(&window(99, 0.50));
        assert!(!v.revert);
        assert!(v.organic_starved);
        // 100+ clean holds.
        let v = evaluate_revert_bar(&window(150, 0.0183));
        assert!(!v.revert);
        assert!(!v.organic_starved);
        // 100+ breached reverts.
        let v = evaluate_revert_bar(&window(150, 0.09));
        assert!(v.revert);
        assert!(!v.organic_starved);
        // Boundary: exactly at bound holds (strict >).
        let v = evaluate_revert_bar(&window(100, 0.05));
        assert!(!v.revert);
    }
}
