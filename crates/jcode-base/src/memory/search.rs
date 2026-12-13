//! Explicit CLI-wide keyword search. The agent's two-scope recall is separate.

use super::{
    GRAPH_VERSION, MemoryEntry, MemoryGraph, MemoryManager, MemoryStore, graph_lock_path,
    memory_matches_search, normalize_search_text, recall_visible, storage,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{HashMap, hash_map::Entry};
use std::fs::{self, File, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

impl MemoryManager {
    /// Search the global graph and every persisted project graph, regardless of cwd.
    /// Unlike `search_scoped(All)`, this is an explicit cross-project scan.
    pub fn search_all_stores(query: &str) -> Result<Vec<MemoryEntry>> {
        let query = normalize_search_text(query);
        if query.is_empty() {
            return Ok(Vec::new());
        }

        let mut by_id = HashMap::<String, MemoryEntry>::new();
        for path in store_paths(&storage::jcode_dir()?.join("memory"))? {
            let graph = read_graph(&path)
                .with_context(|| format!("read memory store {}", path.display()))?;
            for row in graph.memories.into_values() {
                // Copy-forward can leave multiple versions of a row on disk.
                // Supersession can leave updated_at unchanged, so on ties an
                // inactive copy wins over an active one. Do not revive it by
                // filtering for active matches before resolving duplicate IDs.
                match by_id.entry(row.id.clone()) {
                    Entry::Vacant(slot) => {
                        slot.insert(row);
                    }
                    Entry::Occupied(mut slot)
                        if (row.updated_at, !row.active)
                            > (slot.get().updated_at, !slot.get().active) =>
                    {
                        slot.insert(row);
                    }
                    _ => {}
                }
            }
        }
        Ok(by_id
            .into_values()
            .filter(recall_visible)
            .filter_map(|mut row| {
                // The normal loader repairs search text on disk. Here normalize
                // only the in-memory copy and use the very same OR matcher.
                row.refresh_search_text();
                memory_matches_search(&row, &query).then_some(row)
            })
            .collect())
    }
}

fn store_paths(root: &Path) -> Result<Vec<PathBuf>> {
    let projects = root.join("projects");
    let mut paths = Vec::new();
    match fs::read_dir(&projects) {
        Ok(entries) => {
            for entry in entries {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "json") {
                    paths.push(path);
                }
            }
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("list {}", projects.display())),
    }
    let global = root.join("global.json");
    match fs::symlink_metadata(&global) {
        Ok(_) => paths.push(global),
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("inspect {}", global.display())),
    }
    paths.sort(); // Resolve otherwise equal duplicate versions in stable store order.
    Ok(paths)
}

fn read_graph(path: &Path) -> Result<MemoryGraph> {
    let bytes = {
        // Same sibling lock as update_graph_file. Never create a lock file on
        // read. For a legacy store with no lock file, the writer publishes
        // changes by atomic rename, so the opened file is still a snapshot.
        // Hold at most one store lock, and only while reading the bytes.
        let _lock = read_lock(&graph_lock_path(path))?;
        ensure!(fs::symlink_metadata(path)?.is_file(), "not a regular file");
        fs::read(path)?
    };
    match serde_json::from_slice::<MemoryGraph>(&bytes) {
        Ok(graph) => {
            ensure!(
                graph.graph_version == GRAPH_VERSION,
                "unsupported graph version {}",
                graph.graph_version
            );
            Ok(graph)
        }
        Err(graph_error) => serde_json::from_slice::<MemoryStore>(&bytes)
            .map(MemoryGraph::from_legacy_store)
            .with_context(|| format!("invalid graph ({graph_error}) or legacy store")),
    }
}

fn read_lock(path: &Path) -> Result<Option<File>> {
    match fs::symlink_metadata(path) {
        Ok(meta) => ensure!(
            meta.is_file(),
            "not a regular lock file: {}",
            path.display()
        ),
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
    }
    let lock = match File::open(path) {
        Ok(lock) => lock,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("open {}", path.display())),
    };
    // Rust's shared file lock uses flock(LOCK_SH) on Unix, interoperating
    // with graph writers' LOCK_EX. A busy store must not become a silent miss.
    match lock.try_lock_shared() {
        Ok(()) => Ok(Some(lock)),
        Err(TryLockError::WouldBlock) => {
            bail!(
                "memory store is busy: {}; retry after the writer finishes",
                path.display()
            )
        }
        Err(TryLockError::Error(error)) => {
            Err(error).with_context(|| format!("lock {}", path.display()))
        }
    }
}
