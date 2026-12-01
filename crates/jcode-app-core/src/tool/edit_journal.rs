//! Session-scoped byte journal of pre-edit file state, backing the `undo` tool.
//!
//! Every successful `edit` / `write` / `apply_patch` mutation appends one entry
//! holding the file's PREVIOUS bytes and the hash of the bytes the edit
//! produced. The journal lives beside `edit-stats/` under the same per-session
//! directory (`~/.jcode/sessions/edit-journal/<session>.json`), so the undo
//! boundary is exactly the session: another session's edits are invisible here
//! and cannot be reverted by this one.
//!
//! Retention is bounded: at most [`MAX_ENTRIES`] entries and at most
//! [`MAX_BYTES`] of stored previous-content bytes, evicted oldest-first. A
//! file whose previous content exceeds the whole byte budget is not journaled
//! (the cap is never exceeded, and `undo` simply reports nothing to undo for
//! that edit).
//!
//! Restore is a compare-and-swap: the on-disk state must still match the
//! `after` state this journal recorded, or `undo` refuses and leaves the file
//! untouched. That is the difference between undoing our own edit and silently
//! clobbering someone else's.

use super::ToolContext;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

pub(crate) const MAX_ENTRIES: usize = 20;
pub(crate) const MAX_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct JournalEntry {
    /// Monotonic per-session sequence, assigned on append.
    pub seq: u64,
    /// Resolved (absolute) path the edit touched.
    pub path: PathBuf,
    /// File bytes before the edit. `None` means the file did not exist.
    pub before: Option<String>,
    /// Whether the file existed after the edit (false for a delete).
    pub after_exists: bool,
    /// Hash of the bytes the edit produced; empty when the edit deleted it.
    pub after_hash: String,
}

impl JournalEntry {
    pub(crate) fn stored_bytes(&self) -> usize {
        self.before.as_ref().map(String::len).unwrap_or(0)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Journal {
    #[serde(default)]
    next_seq: u64,
    #[serde(default)]
    entries: Vec<JournalEntry>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

fn journal_dir() -> anyhow::Result<PathBuf> {
    Ok(crate::storage::jcode_dir()?.join("sessions/edit-journal"))
}

pub(crate) fn path_for(session_id: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        valid_id(session_id),
        "session id is not usable as a journal file name: {session_id:?}"
    );
    Ok(journal_dir()?.join(format!("{session_id}.json")))
}

/// Run `f` against the session journal under an exclusive file lock, then
/// atomically replace the journal file. Readers never observe a partial write.
fn with_journal<T>(
    session_id: &str,
    f: impl FnOnce(&mut Journal) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let path = path_for(session_id)?;
    let dir = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("journal path has no parent: {}", path.display()))?;
    std::fs::create_dir_all(dir)?;
    let lock_path = dir.join(format!("{session_id}.lock"));
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(lock_path)?;
    lock.lock()?;

    let mut journal: Journal = if path.exists() {
        let bytes = std::fs::read(&path)?;
        serde_json::from_slice(&bytes).map_err(|error| {
            anyhow::anyhow!("corrupt undo journal at {}: {error}", path.display())
        })?
    } else {
        Journal::default()
    };

    let value = f(&mut journal)?;

    let tmp = path.with_extension("json.tmp");
    let mut file = std::fs::File::create(&tmp)?;
    file.write_all(&serde_json::to_vec(&journal)?)?;
    file.sync_all()?;
    std::fs::rename(&tmp, &path)?;
    Ok(value)
}

/// Append one mutation. `before == None` when the file was created; `after ==
/// None` when the edit deleted it.
pub(crate) fn append(
    session_id: &str,
    path: &Path,
    before: Option<&str>,
    after: Option<&str>,
) -> anyhow::Result<()> {
    if before.is_none() && after.is_none() {
        return Ok(());
    }
    let stored = before.map(str::len).unwrap_or(0);
    if stored > MAX_BYTES {
        // Storing it would break the documented 1 MiB cap; the edit is simply
        // not undoable through the journal.
        return Ok(());
    }
    let after_hash = after.map(super::file_tracker::content_hash).unwrap_or_default();
    let entry = JournalEntry {
        seq: 0,
        path: path.to_path_buf(),
        before: before.map(str::to_owned),
        after_exists: after.is_some(),
        after_hash,
    };
    with_journal(session_id, |journal| {
        let seq = journal.next_seq;
        journal.next_seq = seq.saturating_add(1);
        journal.entries.push(JournalEntry { seq, ..entry });
        prune(journal);
        Ok(())
    })
}

/// Oldest-first eviction until both caps hold. The newest entry is always kept
/// even when it alone exceeds the byte cap, so the most recent edit remains
/// undoable (single entries above the cap are rejected on append, so this can
/// only be reached through a hand-edited journal).
fn prune(journal: &mut Journal) {
    let mut bytes: usize = journal.entries.iter().map(JournalEntry::stored_bytes).sum();
    while journal.entries.len() > MAX_ENTRIES || (bytes > MAX_BYTES && journal.entries.len() > 1) {
        let removed = journal.entries.remove(0);
        bytes = bytes.saturating_sub(removed.stored_bytes());
    }
}

/// The most recent entry for a session, without consuming it.
pub(crate) fn peek_last(session_id: &str) -> anyhow::Result<Option<JournalEntry>> {
    // Writers replace the file by atomic rename, so a plain read never sees a
    // partial journal and needs no lock (and must not rewrite it).
    let path = path_for(session_id)?;
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&path)?;
    let journal: Journal = serde_json::from_slice(&bytes).map_err(|error| {
        anyhow::anyhow!("corrupt undo journal at {}: {error}", path.display())
    })?;
    Ok(journal.entries.last().cloned())
}

/// Remove one entry after a successful restore. Removing by `seq` (not by
/// position) keeps a concurrent append from making this delete the wrong edit.
pub(crate) fn remove(session_id: &str, seq: u64) -> anyhow::Result<()> {
    with_journal(session_id, |journal| {
        journal.entries.retain(|entry| entry.seq != seq);
        Ok(())
    })
}

/// Number of entries currently journaled for a session (tests and reporting).
#[cfg(test)]
pub(crate) fn entry_count(session_id: &str) -> anyhow::Result<usize> {
    with_journal(session_id, |journal| Ok(journal.entries.len()))
}

/// Journal a successful mutation without failing the tool call if persistence
/// breaks: the file change already happened, so a journal error is a lost undo
/// entry, not a failed edit.
pub(super) async fn record(ctx: &ToolContext, path: PathBuf, before: Option<String>, after: Option<String>) {
    if before.is_none() && after.is_none() {
        return;
    }
    let id = ctx.session_id.clone();
    let result = tokio::task::spawn_blocking(move || {
        append(&id, &path, before.as_deref(), after.as_deref())
    })
    .await;
    match result {
        Ok(Ok(())) => (),
        other => crate::logging::warn(&format!("Could not persist undo journal entry: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prune_case(sizes: &[usize]) -> Vec<usize> {
        let mut journal = Journal::default();
        for (index, size) in sizes.iter().enumerate() {
            journal.entries.push(JournalEntry {
                seq: index as u64,
                path: PathBuf::from(format!("f{index}")),
                before: Some("x".repeat(*size)),
                after_exists: true,
                after_hash: String::new(),
            });
        }
        prune(&mut journal);
        journal
            .entries
            .iter()
            .map(|entry| entry.seq as usize)
            .collect()
    }

    #[test]
    fn prune_keeps_newest_twenty() {
        assert_eq!(prune_case(&vec![1; 25]), (5..25).collect::<Vec<_>>());
    }

    #[test]
    fn prune_evicts_oldest_by_bytes_but_keeps_newest() {
        // Two 600 KB entries are over the 1 MiB budget; the newest survives.
        assert_eq!(prune_case(&[600 * 1024, 600 * 1024]), vec![1]);
    }
}
