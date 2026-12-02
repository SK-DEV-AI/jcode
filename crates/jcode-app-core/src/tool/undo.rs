//! `undo`: restore the previous bytes of this session's most recent file edit.
//!
//! The journal is written by `edit`, `write` and `apply_patch`
//! (`edit_journal.rs`) and is scoped to the calling session, so a session can
//! only undo its own edits. Restore is a compare-and-swap against the bytes
//! the edit produced: if the file moved since then, undo refuses and touches
//! nothing, because that change may belong to a sibling session or the user.

use super::{Tool, ToolContext, ToolOutput};
use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

pub struct UndoTool;

impl UndoTool {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Deserialize)]
struct UndoInput {
    #[serde(default)]
    intent: Option<String>,
    /// How many edits to undo, newest first. Defaults to 1, capped at the
    /// journal depth.
    #[serde(
        default,
        deserialize_with = "super::serde_coerce::opt_u32_from_string_or_number"
    )]
    steps: Option<u32>,
}

#[async_trait]
impl Tool for UndoTool {
    fn name(&self) -> &str {
        "undo"
    }

    fn description(&self) -> &str {
        "Undo this session's most recent file edits, newest first. Refuses when the file changed since that edit."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "intent": super::intent_schema_property(),
                "steps": {
                    "type": "integer",
                    "description": format!(
                        "How many recent edits to undo, newest first. Default 1, max {}.",
                        super::edit_journal::MAX_ENTRIES
                    ),
                    "minimum": 1
                }
            }
        })
    }

    async fn execute(&self, input: Value, ctx: ToolContext) -> Result<ToolOutput> {
        let params: UndoInput = serde_json::from_value(input)?;
        let steps = params.steps.unwrap_or(1);
        anyhow::ensure!(steps >= 1, "`steps` must be at least 1");
        let steps = steps.min(super::edit_journal::MAX_ENTRIES as u32) as usize;
        let session_id = ctx.session_id.clone();

        let mut restored: Vec<String> = Vec::new();
        for _ in 0..steps {
            let entry = super::edit_journal::peek_last(&session_id)?;
            let Some(entry) = entry else {
                break;
            };
            let _lock = super::file_lock::lock(&entry.path).await;

            // Compare-and-swap: the file must still hold exactly the bytes this
            // edit produced. Anything else is someone else's change.
            let current = tokio::fs::read_to_string(&entry.path).await;
            let (current_exists, current_content) = match current {
                Ok(content) => (true, Some(content)),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => (false, None),
                Err(error) => {
                    return Err(anyhow::anyhow!(
                        "undo: cannot read {} to verify it before restoring: {error}",
                        entry.path.display()
                    ));
                }
            };
            let mismatch = if entry.after_exists {
                match current_content.as_deref() {
                    Some(content)
                        if super::file_tracker::content_hash(content) == entry.after_hash =>
                    {
                        None
                    }
                    Some(content) => Some(format!(
                        "expected after-hash {}\n  on-disk hash:     {}",
                        entry.after_hash,
                        super::file_tracker::content_hash(content)
                    )),
                    None => Some("the file is now missing".to_string()),
                }
            } else if current_exists {
                Some("the file now exists (that edit deleted it)".to_string())
            } else {
                None
            };
            if let Some(reason) = mismatch {
                let prefix = if restored.is_empty() {
                    String::new()
                } else {
                    format!(
                        "Restored {} file(s) before the refusal: {}.\n",
                        restored.len(),
                        restored.join("; ")
                    )
                };
                return Err(anyhow::anyhow!(
                    "{prefix}undo refused: {} changed since this session's edit (compare-and-swap).\n  {reason}\nThe file was not touched. Re-read it, then undo again once it holds the edit's result; the journal entry is kept.",
                    entry.path.display()
                ));
            }

            // Restore the previous state: write the old bytes, or remove the
            // file the edit created.
            match entry.before.as_deref() {
                Some(before) => {
                    if let Some(parent) = entry.path.parent() {
                        tokio::fs::create_dir_all(parent).await?;
                    }
                    tokio::fs::write(&entry.path, before).await?;
                    super::file_tracker::record_write(
                        &session_id,
                        entry.path.clone(),
                        before,
                    );
                    restored.push(format!(
                        "restored {} ({} bytes)",
                        entry.path.display(),
                        before.len()
                    ));
                }
                None => {
                    if current_exists {
                        tokio::fs::remove_file(&entry.path).await?;
                    }
                    super::file_tracker::record_changed(&session_id, entry.path.clone());
                    restored.push(format!(
                        "deleted {} (that edit created it)",
                        entry.path.display()
                    ));
                }
            }
            // The restore already happened. A journal-removal failure must not turn
            // a successful undo into a reported error, or the entry stays and the
            // next undo CAS-fails against bytes it just wrote. Log it and move on.
            if let Err(e) = super::edit_journal::remove(&session_id, entry.seq) {
                crate::logging::warn(&format!(
                    "[undo] restored {} but could not drop journal entry {}: {e}",
                    entry.path.display(),
                    entry.seq
                ));
            }
        }

        if restored.is_empty() {
            return Ok(ToolOutput::new(
                "Nothing to undo: this session has no journaled file edits. The journal covers edit, write and apply_patch, keeps the 20 most recent edits per session, and is not shared across sessions.",
            ));
        }

        let intent = params
            .intent
            .clone()
            .filter(|value| !value.trim().is_empty());
        let mut body = format!("Undid {} edit(s):", restored.len());
        for line in &restored {
            body.push_str("\n  ");
            body.push_str(line);
        }
        if let Some(intent) = intent {
            body.push_str(&format!("\nintent: {intent}"));
        }
        Ok(ToolOutput::new(body).with_title(restored.len().to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::{Tool, ToolExecutionMode};

    struct HomeGuard {
        previous: Option<std::ffi::OsString>,
    }

    impl HomeGuard {
        fn new(path: &Path) -> Self {
            let previous = std::env::var_os("JCODE_HOME");
            crate::env::set_var("JCODE_HOME", path);
            Self { previous }
        }
    }

    impl Drop for HomeGuard {
        fn drop(&mut self) {
            match self.previous.take() {
                Some(value) => crate::env::set_var("JCODE_HOME", value),
                None => crate::env::remove_var("JCODE_HOME"),
            }
        }
    }

    struct Fixture {
        _lock: std::sync::MutexGuard<'static, ()>,
        _home: HomeGuard,
        dir: tempfile::TempDir,
    }

    fn fixture() -> Fixture {
        let lock = crate::storage::lock_test_env();
        let dir = tempfile::tempdir().unwrap();
        let home = HomeGuard::new(dir.path());
        Fixture {
            _lock: lock,
            _home: home,
            dir,
        }
    }

    fn ctx(fixture: &Fixture, session: &str) -> ToolContext {
        ToolContext {
            session_id: session.into(),
            message_id: "m".into(),
            tool_call_id: "t".into(),
            working_dir: Some(fixture.dir.path().into()),
            stdin_request_tx: None,
            graceful_shutdown_signal: None,
            execution_mode: ToolExecutionMode::Direct,
        }
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn edit_then_undo_restores_exact_bytes_and_names_the_file() {
        let fixture = fixture();
        let ctx = ctx(&fixture, "undo_restore");
        let path = fixture.dir.path().join("f.txt");
        std::fs::write(&path, "one\ntwo\n").unwrap();

        crate::tool::edit::EditTool
            .execute(
                json!({"file_path": "f.txt", "old_string": "two", "new_string": "TWO"}),
                ctx.clone(),
            )
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\nTWO\n");

        let output = UndoTool
            .execute(json!({}), ctx.clone())
            .await
            .unwrap()
            .output;
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\ntwo\n");
        assert!(output.contains("f.txt"), "{output}");
        assert!(output.contains("restored"), "{output}");

        // The entry is consumed: a second undo finds nothing.
        let again = UndoTool.execute(json!({}), ctx).await.unwrap().output;
        assert!(again.contains("Nothing to undo"), "{again}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn undo_refuses_after_out_of_band_change_with_the_reason() {
        let fixture = fixture();
        let ctx = ctx(&fixture, "undo_cas");
        let path = fixture.dir.path().join("g.txt");
        std::fs::write(&path, "before\n").unwrap();

        crate::tool::edit::EditTool
            .execute(
                json!({"file_path": "g.txt", "old_string": "before", "new_string": "after"}),
                ctx.clone(),
            )
            .await
            .unwrap();
        std::fs::write(&path, "someone else\n").unwrap();

        let error = UndoTool
            .execute(json!({}), ctx)
            .await
            .err()
            .expect("out-of-band change must be refused")
            .to_string();
        assert!(error.contains("undo refused"), "{error}");
        assert!(error.contains("g.txt"), "{error}");
        assert!(error.contains("changed since this session's edit"), "{error}");
        assert!(error.contains("on-disk hash"), "{error}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "someone else\n");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn journal_cap_keeps_only_the_newest_twenty_edits() {
        let fixture = fixture();
        let ctx = ctx(&fixture, "undo_cap");
        let path = fixture.dir.path().join("h.txt");

        for value in 1..=25 {
            crate::tool::write::WriteTool
                .execute(
                    json!({"file_path": "h.txt", "content": format!("v{value}\n")}),
                    ctx.clone(),
                )
                .await
                .unwrap();
        }
        assert_eq!(
            crate::tool::edit_journal::entry_count("undo_cap").unwrap(),
            20
        );

        // Steps are capped at the journal depth; the five oldest edits are gone,
        // so the oldest reachable state is the result of write 5.
        let output = UndoTool
            .execute(json!({"steps": 99}), ctx.clone())
            .await
            .unwrap()
            .output;
        assert!(output.contains("Undid 20 edit(s)"), "{output}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v5\n");

        let again = UndoTool.execute(json!({}), ctx).await.unwrap().output;
        assert!(again.contains("Nothing to undo"), "{again}");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn another_session_cannot_undo_this_sessions_edit() {
        let fixture = fixture();
        let owner = ctx(&fixture, "undo_owner");
        let sibling = ctx(&fixture, "undo_sibling");
        let path = fixture.dir.path().join("i.txt");
        std::fs::write(&path, "mine\n").unwrap();

        crate::tool::edit::EditTool
            .execute(
                json!({"file_path": "i.txt", "old_string": "mine", "new_string": "ours"}),
                owner,
            )
            .await
            .unwrap();

        let output = UndoTool
            .execute(json!({}), sibling)
            .await
            .unwrap()
            .output;
        assert!(output.contains("Nothing to undo"), "{output}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "ours\n");
    }

    #[tokio::test]
    #[allow(clippy::await_holding_lock)]
    async fn undo_of_a_created_or_deleted_file_restores_existence() {
        let fixture = fixture();
        let ctx = ctx(&fixture, "undo_existence");
        let created = fixture.dir.path().join("new.txt");
        let deleted = fixture.dir.path().join("old.txt");
        std::fs::write(&deleted, "keep me\n").unwrap();

        crate::tool::write::WriteTool
            .execute(json!({"file_path": "new.txt", "content": "hi\n"}), ctx.clone())
            .await
            .unwrap();
        assert!(created.exists());

        let output = UndoTool.execute(json!({}), ctx.clone()).await.unwrap().output;
        assert!(!created.exists(), "{output}");

        crate::tool::apply_patch::ApplyPatchTool
            .execute(
                json!({"patch_text": "*** Begin Patch\n*** Delete File: old.txt\n*** End Patch"}),
                ctx.clone(),
            )
            .await
            .unwrap();
        assert!(!deleted.exists());

        let output = UndoTool.execute(json!({}), ctx).await.unwrap().output;
        assert!(deleted.exists(), "{output}");
        assert_eq!(std::fs::read_to_string(&deleted).unwrap(), "keep me\n");
    }
}
