//! Per-session file read hashes and changed-path tracking for swarm write safety.
//!
//! `write` is a compare-and-swap against the hash recorded when this session
//! last read (or wrote) a path. `edit` keeps its implicit CAS via `old_string`
//! but reports a hash mismatch with the same shape. Changed paths are tracked
//! per session so attribution no longer needs a hand-typed ownership list.

use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone)]
pub(crate) struct RecordedRead {
    pub hash: String,
    pub content: String,
}

#[derive(Default)]
struct State {
    /// (session_id, path) -> last read/written content + hash.
    reads: HashMap<(String, PathBuf), RecordedRead>,
    /// session_id -> set of paths this session actually modified.
    changed: HashMap<String, HashSet<PathBuf>>,
}

fn state() -> &'static Arc<Mutex<State>> {
    static S: OnceLock<Arc<Mutex<State>>> = OnceLock::new();
    S.get_or_init(|| Arc::new(Mutex::new(State::default())))
}

pub(crate) fn content_hash(content: &str) -> String {
    format!("{:x}", Sha256::digest(content.as_bytes()))
}

pub(crate) fn record_read(session_id: &str, path: PathBuf, content: &str) {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.reads.insert(
        (session_id.to_string(), path),
        RecordedRead {
            hash: content_hash(content),
            content: content.to_string(),
        },
    );
}

/// Update the recorded baseline after a successful write/edit so a second
/// write by the same session does not trip its own CAS.
pub(crate) fn record_write(session_id: &str, path: PathBuf, content: &str) {
    record_read(session_id, path.clone(), content);
    record_changed(session_id, path);
}

pub(crate) fn last_read(session_id: &str, path: &PathBuf) -> Option<RecordedRead> {
    let guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard
        .reads
        .get(&(session_id.to_string(), path.clone()))
        .cloned()
}

pub(crate) fn clear_session(session_id: &str) {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard.reads.retain(|(sid, _), _| sid != session_id);
    guard.changed.remove(session_id);
}

pub(crate) fn changed_paths(session_id: &str) -> Vec<PathBuf> {
    let guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard
        .changed
        .get(session_id)
        .map(|set| {
            let mut v: Vec<PathBuf> = set.iter().cloned().collect();
            v.sort();
            v
        })
        .unwrap_or_default()
}

pub(crate) fn record_changed(session_id: &str, path: PathBuf) {
    let mut guard = state().lock().unwrap_or_else(|e| e.into_inner());
    guard
        .changed
        .entry(session_id.to_string())
        .or_default()
        .insert(path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_round_trips() {
        assert_eq!(content_hash("a"), content_hash("a"));
        assert_ne!(content_hash("a"), content_hash("b"));
    }
}
