use super::{Tool, ToolContext, ToolOutput};
use crate::bus::{Bus, BusEvent, FileOp, FileTouch};
use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use similar::{ChangeTag, TextDiff};
use std::path::Path;

const FILE_TOUCH_PREVIEW_MAX_LINES: usize = 6;
const FILE_TOUCH_PREVIEW_MAX_BYTES: usize = 240;

pub struct WriteTool;

impl WriteTool {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Deserialize)]
struct WriteInput {
    #[serde(default)]
    intent: Option<String>,
    #[serde(alias = "path")]
    file_path: String,
    content: String,
}

#[async_trait]
impl Tool for WriteTool {
    fn name(&self) -> &str {
        "write"
    }

    fn description(&self) -> &str {
        "Write a file."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "required": ["file_path", "content"],
            "properties": {
                "intent": super::intent_schema_property(),
                "file_path": {
                    "type": "string",
                    "description": "File path."
                },
                "content": {
                    "type": "string",
                    "description": "File content."
                }
            }
        })
    }

    async fn execute(&self, input: Value, ctx: ToolContext) -> Result<ToolOutput> {
        let params: WriteInput = serde_json::from_value(input)?;

        let path = ctx.resolve_path(Path::new(&params.file_path));

        // Create parent directories if needed
        if let Some(parent) = path.parent()
            && !parent.exists()
        {
            tokio::fs::create_dir_all(parent).await?;
        }

        // Check if file existed before and read old content for diff
        let _lock = super::file_lock::lock(&path).await;
        let existed = path.exists();
        let old_content = if existed {
            tokio::fs::read_to_string(&path).await.ok()
        } else {
            None
        };

        // Compare-and-swap: if this session previously read the file, the on-disk
        // content must still match that read. Otherwise refuse instead of
        // silently overwriting a sibling's change.
        if existed
            && let Some(on_disk) = old_content.as_ref()
        {
            let on_disk_hash = super::file_tracker::content_hash(on_disk);
            if let Some(recorded) = super::file_tracker::last_read(&ctx.session_id, &path) {
                if recorded.hash != on_disk_hash {
                    let diff = generate_diff_summary(&recorded.content, on_disk);
                    return Err(anyhow::anyhow!(
                        "write refused: {} changed since you last read it (compare-and-swap).\n  your read hash: {}\n  on-disk hash:  {}\n  changes since your read:\n{}\nRe-read the file with the read tool, then retry the write.",
                        params.file_path, recorded.hash, on_disk_hash, diff
                    ));
                }
            }
        }

        // Write the file
        tokio::fs::write(&path, &params.content).await?;
        super::file_tracker::record_write(&ctx.session_id, path.clone(), &params.content);
        // An existing file we could not read as UTF-8 has no restorable
        // previous state, so it is not journaled rather than journaled as
        // "did not exist" (which would make undo delete the file).
        if !existed || old_content.is_some() {
            super::edit_journal::record(
                &ctx,
                path.clone(),
                if existed { old_content.clone() } else { None },
                Some(params.content.clone()),
            )
            .await;
        }
        super::edit_stats::record(
            &ctx,
            old_content.as_deref().unwrap_or(""),
            &params.content,
            existed && old_content.is_none(),
        )
        .await;

        let _new_len = params.content.len();
        let line_count = params.content.lines().count();
        let diff = if let Some(old) = old_content.as_deref() {
            generate_diff_summary(old, &params.content)
        } else {
            generate_diff_summary("", &params.content)
        };
        let detail = build_file_touch_preview(&diff);

        // Publish file touch event for swarm coordination
        Bus::global().publish(BusEvent::FileTouch(FileTouch {
            session_id: ctx.session_id.clone(),
            path: path.to_path_buf(),
            op: FileOp::Write,
            intent: params
                .intent
                .clone()
                .filter(|value| !value.trim().is_empty()),
            summary: Some(if existed {
                format!("overwrote file ({} lines)", line_count)
            } else {
                format!("created new file ({} lines)", line_count)
            }),
            detail,
        }));

        let mut body = if existed {
            format!(
                "Updated {} ({} lines){}\n{}",
                params.file_path,
                line_count,
                if diff.is_empty() { "" } else { ":" },
                diff
            )
        } else {
            // For new files, show all lines as additions
            let diff = generate_diff_summary("", &params.content);
            format!(
                "Created {} ({} lines):\n{}",
                params.file_path, line_count, diff
            )
        };

        // A write that lands on the active config.toml states exactly which
        // settings changed and whether they are live, so neither the agent nor
        // the user has to guess whether the edit took effect.
        super::config_edit_notice::append_config_edit_notice(
            &mut body,
            &path,
            old_content.as_deref().unwrap_or(""),
            &params.content,
        );

        let output = ToolOutput::new(body).with_title(params.file_path.clone());
        // Do not claim an authoritative diff when the old file was unreadable.
        Ok(if !existed || old_content.is_some() {
            super::file_diff::attach(
                output,
                super::file_diff::unified(
                    if existed {
                        &params.file_path
                    } else {
                        "/dev/null"
                    },
                    &params.file_path,
                    old_content.as_deref().unwrap_or(""),
                    &params.content,
                ),
            )
        } else {
            output
        })
    }
}

/// Generate a compact diff: "42- old" / "42+ new" (max 20 lines)
fn generate_diff_summary(old: &str, new: &str) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut output = String::new();
    let mut lines_shown = 0;
    const MAX_LINES: usize = 20;

    let mut old_line = 1usize;
    let mut new_line = 1usize;

    for change in diff.iter_all_changes() {
        match change.tag() {
            ChangeTag::Equal => {
                old_line += 1;
                new_line += 1;
                continue;
            }
            ChangeTag::Delete => {
                let content = change.value().trim();
                old_line += 1;
                if content.is_empty() {
                    continue;
                }
                if lines_shown >= MAX_LINES {
                    output.push_str("...\n");
                    break;
                }
                output.push_str(&format!("{}- {}\n", old_line - 1, content));
                lines_shown += 1;
            }
            ChangeTag::Insert => {
                let content = change.value().trim();
                new_line += 1;
                if content.is_empty() {
                    continue;
                }
                if lines_shown >= MAX_LINES {
                    output.push_str("...\n");
                    break;
                }
                output.push_str(&format!("{}+ {}\n", new_line - 1, content));
                lines_shown += 1;
            }
        }
    }

    output.trim_end().to_string()
}

fn build_file_touch_preview(diff: &str) -> Option<String> {
    let trimmed = diff.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut lines = trimmed.lines();
    let mut preview = lines
        .by_ref()
        .take(FILE_TOUCH_PREVIEW_MAX_LINES)
        .collect::<Vec<_>>()
        .join("\n");
    let mut truncated = lines.next().is_some();

    if preview.len() > FILE_TOUCH_PREVIEW_MAX_BYTES {
        preview = crate::util::truncate_str(&preview, FILE_TOUCH_PREVIEW_MAX_BYTES)
            .trim_end()
            .to_string();
        truncated = true;
    }

    if truncated {
        preview.push_str("\n…");
    }

    Some(preview)
}

#[cfg(test)]
mod cas_tests {
    use super::*;
    use crate::tool::{Tool, ToolContext};
    use serde_json::json;
    use std::path::PathBuf;
    use tempfile::tempdir;

    fn ctx(session: &str, dir: &std::path::Path) -> ToolContext {
        ToolContext {
            session_id: session.to_string(),
            message_id: "m".to_string(),
            tool_call_id: "t".to_string(),
            working_dir: Some(dir.to_path_buf()),
            stdin_request_tx: None,
            graceful_shutdown_signal: None,
            execution_mode: crate::tool::ToolExecutionMode::AgentTurn,
        }
    }

    #[tokio::test]
    async fn single_writer_zero_friction() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("f.txt");
        std::fs::write(&file, "hello").unwrap();

        // A single session may write without a prior read (new/overwrite) with no refusal.
        let tool = WriteTool::new();
        let out = tool
            .execute(
                json!({"file_path": "f.txt", "content": "hello world"}),
                ctx("s1", dir.path()),
            )
            .await;
        assert!(out.is_ok(), "first write must succeed: {:?}", out.err());

        // Read then write again (re-read implicit) must also succeed.
        let read_tool = crate::tool::read::ReadTool::new();
        let _ = read_tool
            .execute(json!({"file_path": "f.txt"}), ctx("s1", dir.path()))
            .await
            .unwrap();
        let out2 = tool
            .execute(
                json!({"file_path": "f.txt", "content": "hello again"}),
                ctx("s1", dir.path()),
            )
            .await;
        assert!(out2.is_ok(), "second write after read must succeed: {:?}", out2.err());
    }

    #[tokio::test]
    async fn cas_refuses_stale_write() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("f.txt");
        std::fs::write(&file, "v1").unwrap();

        // Session A reads the file, recording its hash.
        let read_tool = crate::tool::read::ReadTool::new();
        read_tool
            .execute(json!({"file_path": "f.txt"}), ctx("A", dir.path()))
            .await
            .unwrap();

        // A sibling changes the file on disk.
        std::fs::write(&file, "v2 from sibling").unwrap();

        // Session A's write must be refused with a CAS message.
        let tool = WriteTool::new();
        let result = tool
            .execute(
                json!({"file_path": "f.txt", "content": "A's new content"}),
                ctx("A", dir.path()),
            )
            .await;
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("write refused") && err.contains("compare-and-swap"),
            "expected CAS refusal, got: {err}"
        );
        // File must remain sibling's version.
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "v2 from sibling");
    }

    #[tokio::test]
    async fn cas_allows_after_reread() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("f.txt");
        std::fs::write(&file, "v1").unwrap();

        let read_tool = crate::tool::read::ReadTool::new();
        read_tool
            .execute(json!({"file_path": "f.txt"}), ctx("A", dir.path()))
            .await
            .unwrap();
        std::fs::write(&file, "v2").unwrap();

        // Re-read picks up the new version.
        read_tool
            .execute(json!({"file_path": "f.txt"}), ctx("A", dir.path()))
            .await
            .unwrap();

        let tool = WriteTool::new();
        let result = tool
            .execute(
                json!({"file_path": "f.txt", "content": "A's content"}),
                ctx("A", dir.path()),
            )
            .await;
        assert!(result.is_ok(), "write after re-read must succeed: {:?}", result.err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "A's content");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_alias_deserializes_as_file_path() {
        let params: WriteInput = serde_json::from_value(serde_json::json!({
            "path": "a.txt",
            "content": "hi"
        }))
        .expect("path alias must deserialize");
        assert_eq!(params.file_path, "a.txt");
    }

    #[test]
    fn test_generate_diff_summary_single_change() {
        let old = "hello world";
        let new = "hello rust";
        let diff = generate_diff_summary(old, new);

        // Compact format: "1- content" / "1+ content"
        assert!(diff.contains("1- hello world"), "Should show deleted line");
        assert!(diff.contains("1+ hello rust"), "Should show added line");
    }

    #[test]
    fn test_generate_diff_summary_multi_line() {
        let old = "line one\nline two\nline three";
        let new = "line one\nchanged two\nline three";
        let diff = generate_diff_summary(old, new);

        assert!(diff.contains("2- line two"), "Should show deleted line");
        assert!(diff.contains("2+ changed two"), "Should show added line");
        // Equal lines should not appear
        assert!(
            !diff.contains("line one"),
            "Should not show unchanged lines"
        );
    }

    #[test]
    fn test_generate_diff_summary_new_file() {
        let old = "";
        let new = "line one\nline two\nline three";
        let diff = generate_diff_summary(old, new);

        assert!(diff.contains("1+ line one"), "Should show line 1 added");
        assert!(diff.contains("2+ line two"), "Should show line 2 added");
        assert!(diff.contains("3+ line three"), "Should show line 3 added");
    }

    #[test]
    fn test_generate_diff_summary_truncation() {
        // Create old and new with more than 20 changed lines
        let old = (1..=25)
            .map(|i| format!("old line {}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let new = (1..=25)
            .map(|i| format!("new line {}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let diff = generate_diff_summary(&old, &new);

        assert!(diff.contains("..."), "Should truncate after 20 lines");
    }

    #[test]
    fn test_generate_diff_summary_line_number_format() {
        let old = "old";
        let new = "new";
        let diff = generate_diff_summary(old, new);

        // Compact format: no padding
        assert!(
            diff.contains("1- old"),
            "Should have line number directly before minus"
        );
        assert!(
            diff.contains("1+ new"),
            "Should have line number directly before plus"
        );
    }

    #[test]
    fn test_generate_diff_summary_empty_result() {
        let old = "same content";
        let new = "same content";
        let diff = generate_diff_summary(old, new);

        assert!(diff.is_empty(), "No changes should produce empty diff");
    }
}
