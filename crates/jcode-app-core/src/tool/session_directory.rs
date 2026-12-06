//! Read-only discovery of recent sessions by their declared work purpose.
//!
//! This tool is for DISCOVERY, not for reading another session's content.

use super::{Tool, ToolContext, ToolOutput};
use anyhow::Result;
use async_trait::async_trait;
use chrono::Utc;
use jcode_base::recent_session_index::{self, RecentSessionMetadata};
use serde_json::{Value, json};
use std::time::Duration;

const RECENT_WINDOW: Duration = Duration::from_secs(7 * 24 * 60 * 60);
const MAX_ROWS: usize = 10;

pub struct SessionDirectoryTool;

impl SessionDirectoryTool {
    pub fn new() -> Self {
        Self
    }
}

fn eligible(row: &RecentSessionMetadata, now_ms: i64) -> bool {
    let title = row.display_title().unwrap_or_default().trim();
    let lower_title = title.to_ascii_lowercase();
    let lower_id = row.session_id.to_ascii_lowercase();
    let automation = lower_title.starts_with("consolidate session")
        || lower_title.contains("historian")
        || lower_title.contains("hook")
        || lower_id.contains("historian")
        || lower_id.contains("hook");
    let has_discovery_metadata = row
        .todo_title
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
        || row.purpose.as_deref().is_some_and(|s| !s.trim().is_empty())
        || row.saved;
    let activity_ms = row.last_active_at_ms.unwrap_or(row.updated_at_ms);
    let age_ms = now_ms.saturating_sub(activity_ms);
    !automation
        && has_discovery_metadata
        && age_ms >= 0
        && age_ms <= RECENT_WINDOW.as_millis() as i64
}

fn render(rows: &[RecentSessionMetadata], current_session: &str, now_ms: i64) -> String {
    let mut output = String::from("Recent sessions for discovery (not session content):\n");
    let mut shown = 0;
    for row in rows.iter().filter(|row| eligible(row, now_ms)) {
        if shown == MAX_ROWS {
            break;
        }
        let name = row.display_title().unwrap_or(&row.session_id);
        let purpose = row.purpose.as_deref().unwrap_or("(purpose not set)");
        let working_dir = row.working_dir.as_deref().unwrap_or("(unknown)");
        let activity_ms = row.last_active_at_ms.unwrap_or(row.updated_at_ms);
        let age = now_ms.saturating_sub(activity_ms).max(0) / 60_000;
        let live = if row.session_id == current_session {
            "live/current"
        } else {
            // The metadata index has no attachment-state signal. Do not claim
            // attachability based on a stale persisted row.
            "not known live; not confirmed attachable"
        };
        output.push_str(&format!(
            "- {name} | purpose: {purpose} | working_dir: {working_dir} | age: {age}m | {live}\n"
        ));
        shown += 1;
    }
    if shown == 0 {
        output.push_str("No eligible recent sessions found.\n");
    }
    output
}

#[async_trait]
impl Tool for SessionDirectoryTool {
    fn name(&self) -> &str {
        "session_directory"
    }

    fn description(&self) -> &str {
        "Discover recent sessions by their one-line purpose, title, and working directory. This is for DISCOVERY, not for reading another session's content."
    }

    fn parameters_schema(&self) -> Value {
        json!({"type":"object", "properties":{}})
    }

    async fn execute(&self, _input: Value, ctx: ToolContext) -> Result<ToolOutput> {
        let rows = recent_session_index::recent(500)?;
        let text = render(&rows, &ctx.session_id, Utc::now().timestamp_millis());
        Ok(ToolOutput::new(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        id: &str,
        title: &str,
        todo: Option<&str>,
        purpose: Option<&str>,
    ) -> RecentSessionMetadata {
        RecentSessionMetadata {
            session_id: id.into(),
            working_dir: Some("/work/demo".into()),
            generated_title: Some(title.into()),
            custom_title: None,
            todo_title: todo.map(str::to_owned),
            purpose: purpose.map(str::to_owned),
            saved: false,
            save_label: None,
            updated_at_ms: 1_000_000,
            last_active_at_ms: Some(1_000_000),
        }
    }

    #[test]
    fn filters_automation_and_keeps_purpose_row() {
        let fixture = vec![
            row("auto1", "Consolidate session session_a", Some("task"), None),
            row("hist-hook-1", "Historian hook run", Some("task"), None),
            row(
                "real",
                "Real work",
                None,
                Some("working on the index migration"),
            ),
        ];
        let rendered = render(&fixture, "current", 1_000_000);
        assert!(!rendered.contains("Consolidate session"));
        assert!(!rendered.contains("Historian"));
        assert!(rendered.contains("working on the index migration"));
        assert!(rendered.contains("Real work"));
    }
}
