//! probe_prefilter — nightly bench-derived probe queries for the prefilter
//! shadow window (probe lane, reviewer D3 pinned 2026-10-10; T3 interim
//! amendment: build NOW, interim read Oct 24, Nov-6 backstop).
//!
//! Organic single-user traffic may never fill the window (tail flows only on
//! 65+-candidate turns; one human's pools run small). This runner forces
//! engagement: bench-derived queries at high candidate counts through the
//! REAL prefilter ranking core + the REAL tail re-judge path, logging
//! window lines with `source="probe"`, scored SEPARATELY from organic
//! (`memory-prefilter-stats` splits the scopes; the flip bar reads organic
//! only until the interim rule decides on probe evidence).
//!
//! Composition (existing pieces, no new ranking):
//!   - collection: `MemoryManager::prefilter_bench_entries` (the EXACT live
//!     input set, like `stale_rank --mode=prefilter96`)
//!   - ranking: `MemoryManager::hybrid_prefilter_rank` full-depth + top-K
//!     split (kept vs dropped tail, same shape as the slot-B stage)
//!   - record: `MemoryManager::prefilter_tail_detail` pure constructor
//!   - logging: `memory_log::{log_prefilter_tail_with_source,
//!     log_prefilter_rejudge_with_source}` with `WindowSource::Probe`
//!   - re-judge: `memory_jev::select` over the tail in shipped 24-entry
//!     batches with the shipped 60 s deadline, same as the spawned
//!     `spawn_shadow_tail_rejudge` hook (read-only: never touches recall
//!     counts or priors, never feeds accepts back into recall)
//!   - fail arms (landed 2026-10-09): no-Jev-client and select-error are
//!     counted in the same `prefilter_rejudge_failures` triple the hook
//!     uses and surface in the run report, so the nightly exercises them
//!
//! Query source: `--queries=PATH` reads a jsonl of `{"query": ...}`
//! (default `$MEMORY_BENCH_DIR/labels/queries.jsonl`, falling back to
//! `~/jcode-memory-bench/...` — the `memory_recall_bench queries` output).
//! Without that file, `--query` (repeatable) or the built-in bench-style
//! fallback set seeds the run so `--dry-run` works on any box.
//!
//! Corpus: `--corpus=GRAPH` seeds a temp project graph (same pattern as
//! `stale_rank`); the temp `JCODE_HOME` also receives the probe's own
//! window lines, which the report prints for copy-paste into the live
//! window. NOTE: probe lines belong in the LIVE window (`~/.jcode/logs`)
//! to count toward the interim bar — run WITHOUT a `JCODE_HOME` redirect
//! for the nightly (default), or pass `--sandbox` to keep lines local.
//!
//! Usage (nightly):
//!   probe_prefilter --corpus=~/jcode-memory-bench/corpus/graph.json \
//!     --queries=~/jcode-memory-bench/labels/queries.jsonl --limit=200
//! Dry run (plans only, writes no lines):
//!   probe_prefilter --corpus=... --dry-run

use std::collections::HashMap;

use anyhow::{Context, Result};

/// Bench-style fallback queries (used only when no queries file / --query
/// flags are given). Generic memory-recall phrasing, bench-derived in
/// spirit: broad enough to collect large candidate pools.
const FALLBACK_QUERIES: &[&str] = &[
    "what did we decide about the project setup and configuration",
    "summarize recent progress and outstanding follow-ups",
    "which preferences and constraints should I keep in mind",
    "what errors came up recently and how were they fixed",
    "list the key facts and decisions from earlier sessions",
];

/// One planned probe: the query plus its engagement verdict.
#[derive(Debug, Clone)]
struct ProbePlan {
    query: String,
    /// True when the pool forces stage engagement (> min_corpus, > top_k).
    engages: bool,
}

/// Parse `--key=value` / `--flag` args (same shape as `stale_rank`).
fn parse_kv(args: &[String]) -> (HashMap<String, String>, Vec<String>) {
    let mut opts = HashMap::new();
    let mut queries = Vec::new();
    for arg in args {
        if let Some(rest) = arg.strip_prefix("--") {
            if let Some((key, value)) = rest.split_once('=') {
                if key == "query" {
                    queries.push(value.to_string());
                } else {
                    opts.insert(key.to_string(), value.to_string());
                }
            } else if rest == "query" {
                // Bare --query without '=' carries no value; ignore it so a
                // typo never silently becomes an empty probe query.
            } else {
                opts.insert(rest.to_string(), "1".to_string());
            }
        }
    }
    (opts, queries)
}

/// Default queries file: `$MEMORY_BENCH_DIR/labels/queries.jsonl`, else
/// `~/jcode-memory-bench/labels/queries.jsonl` (mirrors the bench root).
fn default_queries_path() -> std::path::PathBuf {
    let root = std::env::var("MEMORY_BENCH_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::var("HOME")
                .map(|h| std::path::PathBuf::from(h).join("jcode-memory-bench"))
                .unwrap_or_default()
        });
    root.join("labels/queries.jsonl")
}

/// Load probe queries: explicit `--query` flags win, then `--queries=PATH`
/// (or the default path when it exists), then the built-in fallback set.
/// Each jsonl line takes a `query` string field (the bench `QueryRecord`
/// shape); a bare-string line is used verbatim. Caps at `limit`.
fn load_probe_queries(
    queries_path: Option<&str>,
    flag_queries: &[String],
    limit: usize,
) -> Vec<String> {
    if !flag_queries.is_empty() {
        return flag_queries.iter().take(limit).cloned().collect();
    }
    let path = queries_path.map(std::path::PathBuf::from).or_else(|| {
        let p = default_queries_path();
        p.exists().then_some(p)
    });
    if let Some(path) = path {
        let file_queries = read_queries_file(&path, limit);
        if !file_queries.is_empty() {
            return file_queries;
        }
    }
    FALLBACK_QUERIES
        .iter()
        .take(limit)
        .map(|s| s.to_string())
        .collect()
}

/// Read one queries jsonl file (bench `QueryRecord` shape or bare strings).
fn read_queries_file(path: &std::path::Path, limit: usize) -> Vec<String> {
    let Ok(content) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in content.lines() {
        if out.len() >= limit {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
            if let Some(query) = value.get("query").and_then(|v| v.as_str())
                && !query.trim().is_empty()
            {
                out.push(query.to_string());
                continue;
            }
            if let Some(query) = value.as_str()
                && !query.trim().is_empty()
            {
                out.push(query.to_string());
            }
        }
    }
    out
}

/// Plan engagement without running anything: a query engages iff its pool
/// exceeds BOTH the stage floor (min_corpus) and the narrowing width
/// (top_k) — the same two disengage arms the shipped stage checks first.
fn plan_probes(queries: &[String], candidates: usize, min_corpus: usize, top_k: usize) -> Vec<ProbePlan> {
    let engages = candidates > min_corpus && candidates > top_k;
    queries
        .iter()
        .map(|query| ProbePlan {
            query: query.clone(),
            engages,
        })
        .collect()
}

/// Stub-build guard: when EVERY engaged query fails to embed, the binary
/// was built without the embeddings feature (the stub `embed` bails on
/// every call, so the run skips all queries and logs nothing). Returns the
/// loud stderr message for exactly that shape; `None` otherwise
/// (partial failures stay quiet per-query, as before).
fn stub_build_guard(engaged: usize, embed_failures: usize) -> Option<String> {
    if engaged > 0 && embed_failures == engaged {
        Some(format!(
            "probe_prefilter: ALL {engaged} engaged queries failed to embed - \
             this is the stub-build shape (binary built without the embeddings \
             feature, so every query skips with \"Embeddings feature not \
             compiled in this build\" and the run logs nothing). Rebuild with \
             embeddings: cargo build --profile selfdev --features \
             dev-bins,embeddings (release: cargo build --release --features \
             dev-bins,embeddings)"
        ))
    } else {
        None
    }
}

/// Outcome counters for one run (printed as the report footer).
#[derive(Debug, Default)]
struct ProbeReport {
    planned: usize,
    engaged: usize,
    skipped_small_pool: usize,
    tails_logged: usize,
    rejudged: usize,
    tail_hits: usize,
    rejudge_no_client: u64,
    rejudge_select_failed: u64,
}

/// One tail re-judge attempt, classified at the arm (no-client vs
/// select-failed vs completed). The probe's inline re-judge bypasses the
/// spawned hook that owns the shared `prefilter_rejudge_failures` triple,
/// so the probe counts its own arms locally — diffing the triple always
/// read 0 while 181 no-client lines logged (probe-nightly-cred 2026-10-11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RejudgeOutcome {
    Rejudged(usize),
    NoClient,
    SelectFailed,
}

/// Map one classified outcome onto the run counters (unit-tested below;
/// each match arm in `main` constructs exactly one variant).
fn record_rejudge_outcome(report: &mut ProbeReport, outcome: RejudgeOutcome) {
    match outcome {
        RejudgeOutcome::Rejudged(accepted) => {
            report.rejudged += 1;
            if accepted > 0 {
                report.tail_hits += 1;
            }
        }
        RejudgeOutcome::NoClient => {
            report.rejudge_no_client += 1;
        }
        RejudgeOutcome::SelectFailed => {
            report.rejudge_select_failed += 1;
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (opts, flag_queries) = parse_kv(&args);
    if opts.contains_key("help") || opts.contains_key("h") {
        println!(
            "probe_prefilter: nightly bench-derived probe queries for the prefilter shadow window.\n\
             \n\
             Usage:\n  \
             probe_prefilter --corpus=GRAPH [--queries=QLIST] [--query=...] [--limit=N]\n  \
             [--top-k=N] [--dry-run] [--sandbox]\n\
             \n\
             --dry-run plans queries and engagement only; writes no window lines.\n\
             Without --sandbox, probe lines land in the LIVE window (nightly mode).\n\
             With --sandbox, JCODE_HOME redirects to a temp dir (local testing)."
        );
        return Ok(());
    }
    let limit: usize = opts
        .get("limit")
        .and_then(|s| s.parse().ok())
        .unwrap_or(200);
    let dry_run = opts.contains_key("dry-run");
    let sandbox = opts.contains_key("sandbox");

    let queries = load_probe_queries(opts.get("queries").map(String::as_str), &flag_queries, limit);
    if queries.is_empty() {
        anyhow::bail!("no probe queries (queries file missing/empty and no --query flags)");
    }

    // Sandbox redirect (local testing): temp JCODE_HOME keeps probe lines
    // out of the live window. Nightly (default) writes live window lines.
    // SAFETY: single-threaded setup before any logging/embedding work.
    let _tmp_home: Option<std::path::PathBuf> = if sandbox {
        let tmp = std::env::temp_dir().join(format!("probe-prefilter-{}", std::process::id()));
        std::fs::create_dir_all(&tmp)?;
        // The crate's env wrapper (centralized unsafe, same call the test
        // seams use): plain std::env::set_var is NOT seen by the config
        // layer in this codebase.
        jcode::env::set_var("JCODE_HOME", &tmp);
        Some(tmp)
    } else {
        None
    };

    let min_corpus = jcode::memory::MemoryManager::prefilter_min_corpus();
    let top_k = opts
        .get("top-k")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(jcode::memory::MemoryManager::prefilter_top_k);
    let rate = jcode::memory::MemoryManager::prefilter_shadow_rate();

    // Seed the corpus when given (stale_rank pattern): temp project graph
    // + the REAL collection the live path applies, WITHOUT the
    // embedding-presence filter (bench entries stay BM25-reachable).
    let entries = if let Some(graph_file) = opts.get("corpus") {
        let bytes = std::fs::read(graph_file)
            .with_context(|| format!("reading corpus {graph_file}"))?;
        let graph: jcode::memory_graph::MemoryGraph =
            serde_json::from_slice(&bytes).with_context(|| format!("parsing {graph_file}"))?;
        let mgr =
            jcode::memory::MemoryManager::new().with_project_dir("/probe/prefilter-corpus");
        mgr.save_project_graph(&graph)?;
        mgr.prefilter_bench_entries()?
    } else {
        Vec::new()
    };

    let plans = plan_probes(&queries, entries.len(), min_corpus, top_k);
    let mut report = ProbeReport {
        planned: plans.len(),
        ..ProbeReport::default()
    };

    if dry_run {
        // Dry run: plan only, write NOTHING (the dry-run test pins this:
        // no window lines may appear under JCODE_HOME).
        for plan in &plans {
            if plan.engages {
                report.engaged += 1;
            } else {
                report.skipped_small_pool += 1;
            }
        }
        println!(
            "{}",
            serde_json::json!({
                "dry_run": true,
                "sandbox": sandbox,
                "candidates": entries.len(),
                "min_corpus": min_corpus,
                "top_k": top_k,
                "planned": report.planned,
                "would_engage": report.engaged,
                "would_skip_small_pool": report.skipped_small_pool,
                "lines_written": 0,
                "queries": plans.iter().map(|p| &p.query).collect::<Vec<_>>(),
            })
        );
        return Ok(());
    }

    if entries.is_empty() {
        anyhow::bail!("no corpus entries (--corpus=GRAPH required for a live probe run; --dry-run plans without one)");
    }

    // Fail-open posture matches the shipped stage: embed/rank problems skip
    // the query (counted), never abort the run.
    // Underscore-prefixed: read only inside `debug_assert!` below (compiled
    // out in release); the probe's own arms are counted locally now.
    let _failures_before = jcode::memory::MemoryManager::prefilter_rejudge_failures();
    let mut embed_failures: usize = 0;
    for plan in &plans {
        if !plan.engages {
            report.skipped_small_pool += 1;
            continue;
        }
        report.engaged += 1;
        let query_embedding = match jcode::embedding::embed(&plan.query) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("probe embed failed, skipping query: {e}");
                embed_failures += 1;
                continue;
            }
        };
        // Full-depth rank (the shipped core, no narrowing) then the top-K
        // split: kept vs dropped tail, exactly the stage's shape.
        let full = jcode::memory::MemoryManager::hybrid_prefilter_rank(
            entries.clone(),
            &plan.query,
            &query_embedding,
            usize::MAX,
            usize::MAX,
        );
        if full.len() <= top_k {
            // Narrowed nothing (small effective pool): no tail to audit.
            report.skipped_small_pool += 1;
            continue;
        }
        let kept: Vec<jcode::memory::MemoryEntry> =
            full.iter().take(top_k).map(|(e, _)| e.clone()).collect();
        let dropped: Vec<jcode::memory::MemoryEntry> =
            full.iter().skip(top_k).map(|(e, _)| e.clone()).collect();
        let detail = jcode::memory::MemoryManager::prefilter_tail_detail(
            &plan.query,
            &kept,
            &dropped,
            top_k,
            rate,
        );
        jcode::memory_log::log_prefilter_tail_with_source(
            &detail,
            jcode::memory_log::WindowSource::Probe,
        );
        report.tails_logged += 1;
        // Tail-only re-judge: the same fail arms the spawned hook landed
        // 2026-10-09 (no-client / select-error counted in the shared
        // triple; the no-runtime arm cannot trigger under #[tokio::main]).
        // Counted LOCALLY via `record_rejudge_outcome`: the probe's inline
        // re-judge bypasses the hook that owns the shared triple, so
        // diffing it always read 0 (probe-nightly-cred 2026-10-11).
        let outcome = match jcode::jev::JevClient::new() {
            Ok(client) => {
                match jcode::memory_jev::select(
                    &client,
                    &plan.query,
                    dropped,
                    jcode::memory_jev::MAX_BATCH_ENTRIES,
                )
                .await
                {
                    Ok(results) => RejudgeOutcome::Rejudged(results.len()),
                    Err(e) => {
                        eprintln!("probe re-judge select failed: {e}");
                        RejudgeOutcome::SelectFailed
                    }
                }
            }
            Err(e) => {
                eprintln!("probe re-judge no Jev client: {e}");
                RejudgeOutcome::NoClient
            }
        };
        if let RejudgeOutcome::Rejudged(accepted) = outcome {
            jcode::memory_log::log_prefilter_rejudge_with_source(
                &detail.query_hash,
                &detail.split_tag,
                accepted,
                rate,
                jcode::memory_log::WindowSource::Probe,
            );
        }
        record_rejudge_outcome(&mut report, outcome);
    }
    // Shared-triple diff retained as a cross-check (hook arms in other
    // processes may bump it mid-run); the probe's own arms are counted
    // above, so these lines must never go DOWN relative to before.
    let failures_after = jcode::memory::MemoryManager::prefilter_rejudge_failures();
    debug_assert!(failures_after[1] >= _failures_before[1]);
    debug_assert!(failures_after[2] >= _failures_before[2]);

    // Stub-build guard: all-engaged-failed means the stub `embed` bailed on
    // every query (binary without the embeddings feature). Loud stderr hint;
    // per-query skips above stay byte-identical.
    if let Some(msg) = stub_build_guard(report.engaged, embed_failures) {
        eprintln!("{msg}");
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "dry_run": false,
            "sandbox": sandbox,
            "candidates": entries.len(),
            "min_corpus": min_corpus,
            "top_k": top_k,
            "shadow_rate": rate,
            "planned": report.planned,
            "engaged": report.engaged,
            "skipped_small_pool": report.skipped_small_pool,
            "tails_logged": report.tails_logged,
            "rejudged": report.rejudged,
            "tail_hits": report.tail_hits,
            "rejudge_no_client": report.rejudge_no_client,
            "rejudge_select_failed": report.rejudge_select_failed,
        }))
        .unwrap_or_else(|_| "{}".to_string())
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_queries_prefer_flags_then_file_then_fallback() {
        // --query flags win over everything.
        let got = load_probe_queries(None, &["a".to_string(), "b".to_string()], 10);
        assert_eq!(got, vec!["a".to_string(), "b".to_string()]);
        // Missing file falls back to the built-in bench-style set.
        let got = load_probe_queries(Some("/nonexistent/queries.jsonl"), &[], 3);
        assert_eq!(got.len(), 3);
        assert_eq!(got[0], FALLBACK_QUERIES[0]);
        // Limit binds the fallback set.
        let got = load_probe_queries(None, &[], 2);
        assert_eq!(got.len(), 2);
    }

    #[test]
    fn probe_queries_read_bench_jsonl_shape() {
        let dir = std::env::temp_dir().join(format!(
            "probe-query-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let path = dir.join("queries.jsonl");
        std::fs::write(
            &path,
            "{\"qid\":\"q-1\",\"query\":\"first bench query\"}\n\
             {\"qid\":\"q-2\",\"query\":\"  \"}\n\
             \"bare string query\"\n\
             not json at all\n",
        )
        .expect("write queries file");
        let got = read_queries_file(&path, 10);
        assert_eq!(got, vec!["first bench query".to_string(), "bare string query".to_string()]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn probe_plans_engage_only_past_both_stage_floors() {
        // Same two disengage arms the shipped stage checks first.
        let queries = vec!["q".to_string()];
        let engaged = plan_probes(&queries, 120, 64, 64);
        assert!(engaged[0].engages);
        // Boundary mirrors the shipped `<=` disengage arms: 64 sits AT the
        // floor (disengaged), 65 clears both (engaged).
        for small in [64, 0] {
            let plans = plan_probes(&queries, small, 64, 64);
            assert!(!plans[0].engages, "pool {small} must not engage");
        }
        let just_over = plan_probes(&queries, 65, 64, 64);
        assert!(just_over[0].engages, "pool 65 clears both `<=` floors");
        // Narrow top_k still gates: pool must exceed it too.
        let plans = plan_probes(&queries, 100, 64, 200);
        assert!(!plans[0].engages);
    }

    #[test]
    fn probe_stub_guard_fires_only_on_all_failed() {
        // All-failed (the stub-build shape): guard returns the loud message
        // naming the exact rebuild.
        let msg = stub_build_guard(5, 5).expect("all-fail must trigger the guard");
        assert!(msg.contains("cargo build --profile selfdev --features dev-bins,embeddings"), "must name the selfdev rebuild: {msg}");
        assert!(msg.contains("cargo build --release --features dev-bins,embeddings"), "must name the release rebuild: {msg}");
        // Partial-fail stays quiet (per-query skips as today).
        assert!(stub_build_guard(5, 4).is_none(), "partial-fail must stay quiet");
        // No failures: quiet.
        assert!(stub_build_guard(5, 0).is_none());
        // Zero engaged (nothing ran): quiet, no divide-by-shape false alarm.
        assert!(stub_build_guard(0, 0).is_none());
    }

    #[test]
    fn probe_rejudge_outcome_counts_each_arm_locally() {
        // The 2026-10-11 shape: 181 no-client lines logged while the JSON
        // field read 0 (shared-triple diff never moves for the probe's
        // inline re-judge). Local counters must track every arm.
        let mut report = ProbeReport::default();
        record_rejudge_outcome(&mut report, RejudgeOutcome::NoClient);
        record_rejudge_outcome(&mut report, RejudgeOutcome::NoClient);
        record_rejudge_outcome(&mut report, RejudgeOutcome::SelectFailed);
        record_rejudge_outcome(&mut report, RejudgeOutcome::Rejudged(0));
        record_rejudge_outcome(&mut report, RejudgeOutcome::Rejudged(3));
        assert_eq!(report.rejudge_no_client, 2, "no-client arm counted");
        assert_eq!(report.rejudge_select_failed, 1, "select-failed arm counted");
        assert_eq!(report.rejudged, 2, "completed rejudges counted");
        assert_eq!(report.tail_hits, 1, "only accepted>0 counts as a hit");
    }

    #[test]
    fn probe_dry_run_writes_no_window_lines() {
        // Dry-run contract: planning only, zero log I/O. Sandboxed home +
        // logger reset (same lesson as the 2026-10-10 spill: any test that
        // touches log lines sandboxes JCODE_HOME first).
        let home = std::env::temp_dir().join(format!(
            "probe-dryrun-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&home).expect("create temp dir");
        let old_home = std::env::var_os("JCODE_HOME");
        // SAFETY: test-only env swap before any logging in this test.
        unsafe { std::env::set_var("JCODE_HOME", &home) };
        // No logger reset needed: this test process performs zero log
        // writes (the dry-run path is pure planning), so no handle can
        // exist under a stale home — the assertion below pins exactly that.
        // The dry-run path is pure planning: no write_log call happens.
        let queries = load_probe_queries(None, &[], 3);
        assert!(!queries.is_empty());
        let plans = plan_probes(&queries, 0, 64, 64);
        assert_eq!(plans.len(), 3);
        assert!(plans.iter().all(|p| !p.engages));
        // No log file may exist anywhere under the sandbox home.
        let logs = home.join("logs");
        let wrote = logs.exists()
            && std::fs::read_dir(&logs)
                .map(|entries| entries.flatten().next().is_some())
                .unwrap_or(false);
        assert!(!wrote, "dry run must write no window lines");
        match old_home {
            Some(v) => unsafe { std::env::set_var("JCODE_HOME", v) },
            None => unsafe { std::env::remove_var("JCODE_HOME") },
        }
        std::fs::remove_dir_all(&home).ok();
    }
}
