//! Explicit maintenance of on-disk graph files, independent of the current project.

use super::{GRAPH_VERSION, MemoryGraph, MemoryManager, storage};
use anyhow::{Context, Result, bail};
use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub struct EmbeddingBackfillCount {
    pub store: PathBuf,
    pub missing: usize,
    pub active: usize,
}

#[derive(Default)]
pub struct EmbeddingBackfillResult {
    pub generated: usize,
    pub failed: usize,
    pub backup_dir: Option<PathBuf>,
}

impl MemoryManager {
    /// Count exactly the rows the backfill engine considers missing. The
    /// normal graph loaders can migrate files, even on reads; do not use them.
    pub fn preview_embedding_backfill() -> Result<Vec<EmbeddingBackfillCount>> {
        let stores = Stores::discover()?;
        stores
            .graphs
            .iter()
            .map(|path| {
                let (_, graph) = read_graph(path)?;
                let mut count = EmbeddingBackfillCount {
                    store: path.strip_prefix(&stores.root)?.to_owned(),
                    missing: 0,
                    active: 0,
                };
                for entry in Self::missing_embeddings(&graph) {
                    count.missing += 1;
                    count.active += usize::from(entry.active);
                }
                Ok(count)
            })
            .collect()
    }

    /// Backfill the global graph and every persisted project graph. Never
    /// migrate legacy data here. Use the same batching and inference as the
    /// scoped backfill, but surface I/O and lock errors to the operator.
    pub fn backfill_store_embeddings(mut limit: Option<usize>) -> Result<EmbeddingBackfillResult> {
        let mut result = EmbeddingBackfillResult::default();
        if limit == Some(0) {
            return Ok(result);
        }
        let stores = Stores::discover()?;
        // Check every store before touching any of them, even a store whose
        // first graph write is in flight. Do not create missing lock files
        // during this check, so refusal leaves the tree unchanged.
        let probes = stores
            .locks
            .iter()
            .map(|path| try_graph_lock(path, false))
            .collect::<Result<Vec<_>>>()?;
        drop(probes);

        for path in stores.graphs {
            if limit == Some(0) {
                break;
            }
            let mut backed_up = false;
            let scope_result = Self::backfill_graph(
                || read_graph(&path).map(|(_, graph)| graph),
                |mutate| {
                    // A preflight check alone races. Take the same writer
                    // lock again for the fresh read, backup and commit. Never
                    // hold a lock across inference or wait on a busy writer.
                    let _lock = try_graph_lock(&super::graph_lock_path(&path), true)?;
                    let (original, mut graph) = read_graph(&path)?;
                    if mutate(&mut graph)? {
                        if !backed_up {
                            backup_graph(&stores.root, &mut result.backup_dir, &path, &original)?;
                            backed_up = true;
                        }
                        storage::write_json(&path, &graph)
                            .with_context(|| format!("write memory graph {}", path.display()))?;
                    }
                    Ok(())
                },
                &mut limit,
                true,
            );
            let (generated, failed) = match (scope_result, &result.backup_dir) {
                (Err(error), Some(backup)) => {
                    return Err(error)
                        .with_context(|| format!("backfill backup: {}", backup.display()));
                }
                (outcome, _) => outcome?,
            };
            result.generated += generated;
            result.failed += failed;
        }
        Ok(result)
    }
}

struct Stores {
    root: PathBuf,
    graphs: Vec<PathBuf>,
    locks: BTreeSet<PathBuf>,
}

impl Stores {
    fn discover() -> Result<Self> {
        let root = storage::jcode_dir()?.join("memory");
        let global = root.join("global.json");
        let mut graphs = Vec::new();
        let mut locks = BTreeSet::from([super::graph_lock_path(&global)]);
        if global.try_exists()? {
            graphs.push(global);
        }

        let projects = root.join("projects");
        match fs::read_dir(&projects) {
            Ok(entries) => {
                for entry in entries {
                    let path = entry?.path();
                    if path.extension().is_some_and(|ext| ext == "json") {
                        locks.insert(super::graph_lock_path(&path));
                        graphs.push(path);
                    } else if path.file_name().is_some_and(|name| {
                        name.to_str()
                            .is_some_and(|name| name.ends_with(".json.lock"))
                    }) {
                        locks.insert(path);
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => {
                return Err(error).with_context(|| format!("list {}", projects.display()));
            }
        }
        graphs.sort(); // global first, then stable project-file order
        Ok(Self {
            root,
            graphs,
            locks,
        })
    }
}

fn read_graph(path: &Path) -> Result<(Vec<u8>, MemoryGraph)> {
    let read = || -> Result<_> {
        if !fs::symlink_metadata(path)?.is_file() {
            bail!("not a regular file");
        }
        let bytes = fs::read(path)?;
        let graph: MemoryGraph = serde_json::from_slice(&bytes)?;
        if graph.graph_version != GRAPH_VERSION {
            bail!("unsupported graph version {}", graph.graph_version);
        }
        Ok((bytes, graph))
    };
    read().with_context(|| format!("read memory graph {}", path.display()))
}

/// `File::try_lock` uses `flock(LOCK_EX | LOCK_NB)` on Unix, the same lock
/// that the normal graph writer takes with `LOCK_EX`. Drop releases it.
fn try_graph_lock(path: &Path, create: bool) -> Result<Option<File>> {
    let lock = match OpenOptions::new()
        .write(true)
        .create(create)
        .truncate(false)
        .open(path)
    {
        Ok(lock) => lock,
        Err(error) if !create && error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("open store lock {}", path.display()));
        }
    };
    match lock.try_lock() {
        Ok(()) => Ok(Some(lock)),
        Err(TryLockError::WouldBlock) => {
            bail!(
                "memory store lock is held: {}; retry after the writer finishes",
                path.display()
            )
        }
        Err(TryLockError::Error(error)) => {
            Err(error).with_context(|| format!("try store lock {}", path.display()))
        }
    }
}

fn backup_graph(
    root: &Path,
    backup_dir: &mut Option<PathBuf>,
    path: &Path,
    bytes: &[u8],
) -> Result<()> {
    if backup_dir.is_none() {
        let stamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.9fZ");
        let dir = root.join(format!("backfill-backup-{stamp}"));
        let mut options = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            options.mode(0o700);
        }
        options
            .create(&dir)
            .with_context(|| format!("create backup directory {}", dir.display()))?;
        *backup_dir = Some(dir);
    }
    let dest = backup_dir.as_ref().unwrap().join(path.strip_prefix(root)?);
    storage::write_bytes(&dest, bytes)
        .with_context(|| format!("back up {} to {}", path.display(), dest.display()))?;
    // write_json rotates <stem>.bak. Save its previous contents too.
    let rotating = path.with_extension("bak");
    match fs::read(&rotating) {
        Ok(previous) => storage::write_bytes(&dest.with_extension("bak"), &previous)
            .with_context(|| format!("back up {}", rotating.display())),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error).with_context(|| format!("read {} for backup", rotating.display())),
    }
}
