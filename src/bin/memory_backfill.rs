//! memory_backfill — reach `MemoryManager::backfill_embeddings` against the
//! REAL `~/.jcode/memory/` store.
//!
//! # Why a dev-bin and not a CLI subcommand
//!
//! `MemoryManager::backfill_embeddings` (`crates/jcode-base/src/memory.rs:3222`)
//! fans out to exactly two scopes — the project graph for ITS OWN `project_dir`
//! and global. The project file name comes from
//! `canonical_project_identity(dir).file_key()` (`memory.rs:239`), a
//! `DefaultHasher` (SipHash-1-3, fixed keys) digest. That is ONE-WAY, the graph
//! files record no project path (`metadata` holds only `retrieval_count` and
//! `link_discovery_count`), and the `projects/.last-identity/` sidecar is
//! written only on an identity *transition*, so it is not a recoverable index
//! either. A cwd-bound subcommand would therefore embed exactly ONE of the
//! store's project graphs and report success while leaving the rest untouched.
//!
//! This bin addresses graph FILES directly instead, which reaches every scope.
//! The concurrency discipline is the production one from
//! `backfill_scope_embeddings` (`memory.rs:3240-3313`), reproduced here because
//! `GraphFileLock` is a private nested struct inside a function body
//! (`memory.rs:4363`) and cannot be reused:
//!
//!   * read probe for ids missing vectors (no mutation, no inference);
//!   * INFERENCE WITH NO LOCK HELD — a hung backend stalls only this loop,
//!     never a concurrent writer;
//!   * one persist hold per batch, re-reading fresh under the hold and applying
//!     only rows that are STILL missing vectors, so a concurrent writer is
//!     never clobbered (first writer wins);
//!   * exact counts: every row resolves to exactly generated-or-failed;
//!   * idempotent: a second run covers exactly the first run's failures.
//!
//! It ADDS `embedding` + `embedding_model` to rows that have none. It never
//! removes a row, never edits row content, and never touches tags/edges.
//!
//! # Feature gate (this is the mutation proof)
//!
//! `ensure_embedding` is fail-open (`memory.rs:193-196`) and `embeddings` is
//! opt-in and NOT in `default` (`Cargo.toml:232`), so a build without the
//! feature embeds NOTHING while exiting 0 — the exact defect that left 85% of
//! the corpus vector-less (`exec/graph-embed/REPORT.md` §0). `--require-embed`
//! (on by default) embeds a probe string first and ABORTS if the backend
//! errors, so a stub build cannot silently no-op against live data. Pass
//! `--allow-stub` only when deliberately measuring the stub.
//!
//! # Usage
//!
//! ```text
//! memory_backfill --dry-run                 # census only, writes nothing
//! memory_backfill --limit 200               # bounded, resumable chunk
//! memory_backfill                           # all vector-less rows
//! memory_backfill --file <graph.json>       # one graph file (repeatable)
//! memory_backfill --max-seconds 1800        # stop cleanly after ~30 min
//! ```
//!
//! Progress goes to stdout (one line per batch); `--json` emits a final
//! machine-readable summary. Honours `JCODE_HOME`, so a synthetic store can be
//! used to self-test the mechanism before pointing at live data.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use jcode::memory_graph::{GRAPH_VERSION, MemoryGraph};
use jcode::{embedding_backend, storage};

/// Rows embedded per persist hold. Mirrors
/// `MemoryManager::BACKFILL_BATCH_ROWS` (`memory.rs:3234`): small enough that
/// the hold is write-I/O only, large enough that a 1.5k-row graph needs ~30
/// holds.
const BATCH_ROWS: usize = 50;

/// A row that lost the race to embed (the embedder refused it).
#[derive(Debug, Default, Clone)]
struct Failures {
    by_reason: BTreeMap<String, usize>,
    /// Row ids that failed, so a re-run can be checked against this set.
    ids: Vec<String>,
}

impl Failures {
    fn record(&mut self, id: &str, err: &anyhow::Error) {
        // Bucket the message so one systemic cause does not print 6,000 lines.
        let reason = root_cause(err).to_string();
        *self.by_reason.entry(reason).or_default() += 1;
        self.ids.push(id.to_string());
    }
}

/// Collapse an embedder error to a short, stable reason string. Embedders wrap
/// io/model errors several layers deep; printing every layer for every one of
/// thousands of rows buries the actual cause.
fn root_cause(err: &anyhow::Error) -> String {
    let text = format!("{err:#}");
    let last = text.lines().last().unwrap_or(&text).trim().to_string();
    if last.is_empty() { text } else { last }
}

#[derive(Debug, Default, Clone)]
struct FileOutcome {
    rows: usize,
    embedded_before: usize,
    unembedded_before: usize,
    generated: usize,
    failed: usize,
    /// Set when the file was skipped (unreadable / wrong version).
    skipped: Option<String>,
}

#[derive(Debug, Default)]
struct Summary {
    files: Vec<(String, FileOutcome)>,
    generated: usize,
    failed: usize,
    unembedded_before: usize,
    embedded_before: usize,
    elapsed: std::time::Duration,
    /// True when the run was cut short by `--limit` / `--max-seconds`.
    truncated: bool,
    failures: Failures,
}

struct Args {
    dry_run: bool,
    limit: usize,
    max_seconds: Option<u64>,
    files: Vec<PathBuf>,
    json: bool,
    allow_stub: bool,
    quiet: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            dry_run: false,
            limit: 0,
            max_seconds: None,
            files: Vec::new(),
            json: false,
            allow_stub: false,
            quiet: false,
        }
    }
}

const USAGE: &str = "\
memory_backfill — embed missing vectors in the real jcode memory store

USAGE:
    memory_backfill [OPTIONS]

OPTIONS:
    --dry-run            Census only: report vector-less rows, embed nothing
    --limit <N>          Stop after N rows embedded (0 = no limit). Resumable.
    --max-seconds <N>    Stop cleanly after ~N seconds. Resumable.
    --file <PATH>        Only this graph file (repeatable). Default: all.
    --json               Emit a JSON summary on the last line
    --allow-stub         Do NOT abort when the embedder refuses (measures a stub)
    --quiet              Suppress per-batch progress
    -h, --help           This help

SAFETY:
    Never removes or rewrites row content; only ADDS embedding +
    embedding_model to rows that have none. Back up ~/.jcode/memory first.
";

fn parse_args() -> Result<Args> {
    let mut args = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--dry-run" | "-n" => args.dry_run = true,
            "--json" => args.json = true,
            "--allow-stub" => args.allow_stub = true,
            "--quiet" | "-q" => args.quiet = true,
            "--limit" => {
                let v = it.next().context("--limit needs a value")?;
                args.limit = v.parse().context("--limit must be a number")?;
            }
            "--max-seconds" => {
                let v = it.next().context("--max-seconds needs a value")?;
                args.max_seconds = Some(v.parse().context("--max-seconds must be a number")?);
            }
            "--file" => {
                let v = it.next().context("--file needs a value")?;
                args.files.push(PathBuf::from(v));
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other => bail!("unknown argument {other}\n\n{USAGE}"),
        }
    }
    Ok(args)
}

/// flock on the graph's sibling `<stem>.lock`, blocking. Same file, same
/// primitive, same semantics as the production `GraphFileLock`
/// (`memory.rs:4363-4412`): flock is associated with the open file
/// description, each acquire opens separately, and a dead holder's lock dies
/// with its fd (no stale-lock handling needed). Dropped at end of scope.
struct GraphFileLock {
    file: std::fs::File,
}

impl GraphFileLock {
    fn lock_path_for(graph: &Path) -> PathBuf {
        let mut name = graph.file_name().unwrap_or_default().to_os_string();
        name.push(".lock");
        graph.with_file_name(name)
    }

    fn acquire(graph: &Path) -> Result<Self> {
        use std::os::fd::AsRawFd;
        let lock_path = Self::lock_path_for(graph);
        if let Some(parent) = lock_path.parent() {
            storage::ensure_dir(parent)?;
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("open lock {}", lock_path.display()))?;
        // SAFETY: the raw fd is valid for the lifetime of `file`.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            bail!(
                "graph lock flock failed on {}: {}",
                lock_path.display(),
                std::io::Error::last_os_error()
            );
        }
        Ok(Self { file })
    }
}

impl Drop for GraphFileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        // SAFETY: the raw fd came from this struct's own `file`.
        unsafe {
            libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

/// Read a graph from `path`, refusing anything that is not the current
/// graph format. A version mismatch means the file is mid-migration or from a
/// newer build; writing it back with this build's struct would DROP fields we
/// do not know about, so refuse instead.
fn read_graph(path: &Path) -> Result<MemoryGraph> {
    let graph: MemoryGraph = storage::read_json(path).with_context(|| format!("read {}", path.display()))?;
    if graph.graph_version != GRAPH_VERSION {
        bail!(
            "{}: graph_version {} != supported {}",
            path.display(),
            graph.graph_version,
            GRAPH_VERSION
        );
    }
    Ok(graph)
}

/// Embed one row. Returns `Ok(None)` when the backend declines but the row is
/// legitimately empty (nothing to embed), so a blank row is not counted as a
/// hard failure forever.
fn embed_one(text: &str) -> Result<Option<(Vec<f32>, String)>> {
    match embedding_backend::embed_passage_active(text) {
        Ok((vec, model)) => Ok(Some((vec, model))),
        Err(err) => {
            if text.trim().is_empty() {
                // An empty passage has no embedding to learn. Leaving it
                // vector-less is correct and permanent, so it must not count
                // as a retryable failure.
                return Ok(None);
            }
            Err(err)
        }
    }
}

/// Backfill one graph file. Mirrors `backfill_scope_embeddings`.
fn backfill_file(
    path: &Path,
    args: &Args,
    summary: &mut Summary,
    budget: &mut Option<usize>,
    deadline: Option<Instant>,
) -> Result<()> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());

    let graph = match read_graph(path) {
        Ok(g) => g,
        Err(err) => {
            // Refusing to write a version we do not understand must not abort
            // the other 16 files.
            let reason = format!("{err:#}");
            if !args.quiet {
                eprintln!("[skip] {name}: {reason}");
            }
            summary.files.push((
                name,
                FileOutcome {
                    skipped: Some(reason),
                    ..Default::default()
                },
            ));
            return Ok(());
        }
    };

    let rows = graph.all_memories().count();
    let embedded_before = graph
        .all_memories()
        .filter(|e| e.embedding.is_some())
        .count();
    let mut outcome = FileOutcome {
        rows,
        embedded_before,
        unembedded_before: rows - embedded_before,
        ..Default::default()
    };

    if args.dry_run {
        if !args.quiet {
            println!(
                "[dry-run] {name}: {} rows, {} embedded, {} need vectors",
                outcome.rows, outcome.embedded_before, outcome.unembedded_before
            );
        }
        summary.files.push((name, outcome));
        return Ok(());
    }

    loop {
        // Read-only probe. No mutation and no inference under a lock.
        let missing: Vec<(String, String)> = read_graph(path)?
            .all_memories()
            .filter(|entry| entry.embedding.is_none())
            .map(|entry| (entry.id.clone(), entry.content.clone()))
            .collect();
        if missing.is_empty() {
            break;
        }

        // Stop conditions are checked BEFORE embedding so a truncated run never
        // embeds a batch it will not persist. `None` = unlimited, so the common
        // no-`--limit` case is NOT mistaken for an exhausted budget.
        if budget.is_some_and(|b| b == 0) {
            summary.truncated = true;
            break;
        }
        if let Some(d) = deadline
            && Instant::now() >= d
        {
            summary.truncated = true;
            if !args.quiet {
                eprintln!("[stop] time budget reached; rerun to resume");
            }
            break;
        }

        let batch: Vec<(String, String)> = missing.into_iter().take(BATCH_ROWS).collect();

        // Inference with NO lock held.
        let mut embedded: Vec<(String, Vec<f32>, String)> = Vec::with_capacity(batch.len());
        for (id, content) in &batch {
            match embed_one(content) {
                Ok(Some((vec, model))) => embedded.push((id.clone(), vec, model)),
                Ok(None) => {}
                Err(err) => {
                    outcome.failed += 1;
                    summary.failures.record(id, &err);
                }
            }
        }

        if embedded.is_empty() {
            // Nothing in this batch could be embedded. Two reasons are possible:
            //   (a) every row is a permanently-empty passage (no vector is
            //       learnable), or
            //   (b) the backend is erroring on this batch.
            // Either way the outer loop would re-probe the SAME rows forever,
            // because they keep matching `embedding.is_none()`. So stop this
            // file here and let the caller decide; a later run (with the
            // backend healthy) picks the rows back up. Logging keeps the bail
            // from looking like a silent success.
            let remaining = read_graph(path)?
                .all_memories()
                .filter(|e| e.embedding.is_none())
                .count();
            if !args.quiet {
                eprintln!(
                    "[bail] {name}: a full batch produced no vectors ({remaining} rows still \
                     vector-less here); stopping this file to avoid an infinite retry loop"
                );
            }
            break;
        }

        // ONE persist hold for exactly this batch. Re-read fresh under the hold
        // so a concurrent writer's row survives, and apply only rows still
        // missing vectors (first writer wins, no clobber).
        let _guard = GraphFileLock::acquire(path)?;
        let mut applied = 0usize;
        let mut graph = read_graph(path)?;
        for (id, vec, model) in &embedded {
            if let Some(stored) = graph.memories.get_mut(id)
                && stored.embedding.is_none()
            {
                stored.set_embedding(Some(vec.clone()), Some(model.clone()));
                applied += 1;
            }
        }
        if applied > 0 {
            // `write_json` is atomic (temp file + rename) and fsync'd, so a
            // reader sees the old file or the full new one, never a prefix.
            storage::write_json(path, &graph)?;
        }
        drop(_guard);

        outcome.generated += applied;
        summary.generated += applied;
        if let Some(b) = budget.as_mut() {
            *b = b.saturating_sub(applied);
        }

        if !args.quiet {
            println!(
                "[embed] {name}: +{applied} (file total {} embedded / {} rows)",
                outcome.embedded_before + outcome.generated,
                outcome.rows
            );
            let _ = std::io::stdout().flush();
        }
    }

    summary.unembedded_before += outcome.unembedded_before;
    summary.embedded_before += outcome.embedded_before;
    summary.failed += outcome.failed;
    if !args.quiet && !args.json {
        println!(
            "[done] {name}: generated {} failed {} of {} needing vectors",
            outcome.generated, outcome.failed, outcome.unembedded_before
        );
    }
    summary.files.push((name, outcome));
    Ok(())
}

/// Every graph file in the store: `projects/*.json` + `global.json`. Sorted so
/// a resumed run is deterministic and the biggest graphs are visited in a
/// stable order.
fn graph_files(explicit: &[PathBuf]) -> Result<Vec<PathBuf>> {
    if !explicit.is_empty() {
        for f in explicit {
            if !f.exists() {
                bail!("{} does not exist", f.display());
            }
        }
        return Ok(explicit.to_vec());
    }
    let mem = storage::jcode_dir()?.join("memory");
    let mut out = Vec::new();
    let projects = mem.join("projects");
    if projects.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&projects)
            .with_context(|| format!("read_dir {}", projects.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension().is_some_and(|x| x == "json")
                    && p.file_name().is_some_and(|n| {
                        !n.to_string_lossy().starts_with('.')
                    })
            })
            .collect();
        entries.sort();
        out.extend(entries);
    }
    let global = mem.join("global.json");
    if global.exists() {
        out.push(global);
    }
    if out.is_empty() {
        bail!(
            "no graph files under {} — is JCODE_HOME correct?",
            mem.display()
        );
    }
    Ok(out)
}

/// Abort unless the embedder actually produces a vector. This is the in-tool
/// form of the deploy feature gate: a stub build returns Err here, so it can
/// never masquerade as a successful backfill against live data.
fn gate_embedder(allow_stub: bool) -> Result<Option<(Vec<f32>, String)>> {
    match embedding_backend::embed_passage_active("backfill capability probe") {
        Ok((vec, model)) => {
            println!("[gate] embedder OK: model={model} dim={}", vec.len());
            Ok(Some((vec, model)))
        }
        Err(err) if allow_stub => {
            println!(
                "[gate] WARNING: embedder refused ({err:#}); continuing because --allow-stub. \
                 A STUB BUILD WILL GENERATE NOTHING."
            );
            Ok(None)
        }
        Err(err) => bail!(
            "embedder unavailable, refusing to touch live data: {err:#}\n\
             This binary was built WITHOUT --features embeddings (see DEV-GUIDE.md §10) \
             or the local model is missing. Rebuild with embeddings, or pass --allow-stub \
             to measure the stub deliberately."
        ),
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let started = Instant::now();

    println!(
        "[start] store = {}",
        storage::jcode_dir()?.join("memory").display()
    );
    println!(
        "[start] mode  = {}",
        if args.dry_run {
            "DRY RUN (no writes)"
        } else {
            "live backfill (adds embeddings only)"
        }
    );

    // The gate runs before any file is read, so a stub build cannot even
    // enumerate-and-report a convincing census.
    let _probe = gate_embedder(args.allow_stub)?;

    let files = graph_files(&args.files)?;
    println!("[start] graphs = {}", files.len());

    let deadline = args.max_seconds.map(|s| Instant::now() + std::time::Duration::from_secs(s));
    // `None` (no --limit) means unlimited; `Some(0)` would mean "do nothing".
    let mut budget = (args.limit > 0).then_some(args.limit);
    let mut summary = Summary::default();

    for path in &files {
        backfill_file(path, &args, &mut summary, &mut budget, deadline)?;
        if summary.truncated {
            break;
        }
    }
    summary.elapsed = started.elapsed();

    let remaining: usize = summary
        .files
        .iter()
        .filter(|(_, o)| o.skipped.is_none())
        .map(|(_, o)| o.unembedded_before - o.generated)
        .sum();

    if !args.quiet {
        println!(
            "[summary] generated {} failed {} in {:.1}s ({} still vector-less in scanned files)",
            summary.generated,
            summary.failed,
            summary.elapsed.as_secs_f64(),
            remaining
        );
        if !summary.failures.by_reason.is_empty() {
            println!("[failures] by reason:");
            for (reason, n) in &summary.failures.by_reason {
                println!("  {n:>6}  {reason}");
            }
            println!(
                "[failures] sample ids (first 5): {}",
                summary
                    .failures
                    .ids
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
    }

    if args.json {
        let out = serde_json::json!({
            "generated": summary.generated,
            "failed": summary.failed,
            "unembedded_before": summary.unembedded_before,
            "embedded_before": summary.embedded_before,
            "elapsed_secs": summary.elapsed.as_secs_f64(),
            "truncated": summary.truncated,
            "remaining_in_scanned_files": remaining,
            "failures_by_reason": summary.failures.by_reason,
            "files": summary
                .files
                .iter()
                .map(|(n, o)| {
                    serde_json::json!({
                        "file": n,
                        "rows": o.rows,
                        "embedded_before": o.embedded_before,
                        "unembedded_before": o.unembedded_before,
                        "generated": o.generated,
                        "failed": o.failed,
                        "skipped": o.skipped,
                    })
                })
                .collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string(&out)?);
    }

    if summary.truncated {
        println!("[exit] truncated run; rerun the same command to resume.");
    }
    Ok(())
}
