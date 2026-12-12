//! Durable inbox for swarm messages addressed to sessions that are not
//! currently available for immediate delivery.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub(super) struct InboxMessage {
    pub id: String,
    pub sender_session: String,
    pub sender: String,
    pub swarm: Option<String>,
    pub kind: String,
    pub body: String,
    pub timestamp: String,
    pub notice: String,
}

fn inbox_dir() -> anyhow::Result<PathBuf> {
    Ok(crate::storage::jcode_dir()?.join("swarm-inbox"))
}

fn inbox_path(session_id: &str) -> anyhow::Result<PathBuf> {
    anyhow::ensure!(
        !session_id.is_empty() && session_id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "Invalid session id for swarm inbox"
    );
    Ok(inbox_dir()?.join(format!("{session_id}.jsonl")))
}

pub(super) fn append(session_id: &str, message: &InboxMessage) -> anyhow::Result<()> {
    crate::storage::append_json_line_fast(&inbox_path(session_id)?, message)
}

pub(super) fn pending_count(session_id: &str) -> usize {
    let Ok(path) = inbox_path(session_id) else { return 0 };
    std::fs::read_to_string(path)
        .map(|contents| contents.lines().filter(|line| !line.trim().is_empty()).count())
        .unwrap_or(0)
}

/// Drain and truncate only after parsing every complete record. IDs already in
/// the transcript are filtered by the caller before insertion.
pub(super) fn drain(session_id: &str) -> anyhow::Result<Vec<InboxMessage>> {
    let path = inbox_path(session_id)?;
    let contents = match std::fs::read_to_string(&path) {
        Ok(contents) => contents,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err.into()),
    };
    let mut messages = Vec::new();
    for line in contents.lines().filter(|line| !line.trim().is_empty()) {
        messages.push(serde_json::from_str(line)?);
    }
    if !messages.is_empty() {
        crate::storage::write_bytes(&path, b"")?;
    }
    Ok(messages)
}

pub(super) fn drain_into_session(session_id: &str, agent: &mut crate::agent::Agent) -> anyhow::Result<usize> {
    use crate::message::{ContentBlock, Role};
    use std::collections::HashSet;

    let messages = drain(session_id)?;
    let mut delivered = agent
        .messages()
        .iter()
        .filter_map(|message| message.content.iter().find_map(|block| match block {
            ContentBlock::Text { text, .. } if text.starts_with("[swarm-inbox-id:") => {
                Some(text.lines().next().unwrap_or_default().to_string())
            }
            _ => None,
        }))
        .collect::<HashSet<_>>();
    let mut count = 0;
    for message in messages {
        let marker = format!("[swarm-inbox-id:{}]", message.id);
        if delivered.insert(marker.clone()) {
            agent.add_message(
                Role::User,
                vec![ContentBlock::Text {
                    text: format!("{}\n{}", marker, message.notice),
                    cache_control: None,
                }],
            );
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
#[path = "swarm_inbox_tests.rs"]
mod tests;
