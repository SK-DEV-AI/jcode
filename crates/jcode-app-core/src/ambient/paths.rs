use anyhow::Result;
use std::path::PathBuf;

use crate::storage;

// ---------------------------------------------------------------------------
// Storage paths
// ---------------------------------------------------------------------------

pub(super) fn ambient_dir() -> Result<PathBuf> {
    let dir = storage::jcode_dir()?.join("ambient");
    storage::ensure_dir(&dir)?;
    Ok(dir)
}

pub(super) fn state_path() -> Result<PathBuf> {
    Ok(ambient_dir()?.join("state.json"))
}

pub(super) fn queue_path() -> Result<PathBuf> {
    Ok(ambient_dir()?.join("queue.json"))
}

pub(super) fn lock_path() -> Result<PathBuf> {
    Ok(ambient_dir()?.join("ambient.lock"))
}

/// SEPARATE flock for queue read-modify-write (P-F): never the cycle
/// `AmbientLock` — CLI cancels must not block behind long cycles.
/// Held across the version-check + write in `try_save` so two writers
/// cannot both read v and both write v+1.
pub(super) fn queue_lock_path() -> Result<PathBuf> {
    Ok(ambient_dir()?.join("queue.lock"))
}

pub(super) fn transcripts_dir() -> Result<PathBuf> {
    let dir = ambient_dir()?.join("transcripts");
    storage::ensure_dir(&dir)?;
    Ok(dir)
}
