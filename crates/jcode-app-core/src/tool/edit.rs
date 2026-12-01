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
/// Cap on the "File diff:" tail lines in this tool's text result. The
/// compact `line-old/line+new` diff and the 3-line context above stay
/// authoritative for the model; the full unified diff still goes to metadata.
const FILE_DIFF_TEXT_MAX_LINES: usize = 40;

pub struct EditTool;

impl EditTool {
    pub fn new() -> Self {
        Self
    }
}

#[derive(Deserialize)]
struct EditInput {
    #[serde(default)]
    intent: Option<String>,
    // `filePath` is the same argument with a different case; the measured
    // `missing field file_path` failures were all this shape.
    #[serde(alias = "path", alias = "filePath")]
    file_path: String,
    // Accept the array, a JSON string containing it, `null`, or absent. See
    // `serde_coerce::opt_vec_from_array_or_string` for why (measured shape
    // failures, 2026-11-30 tool-surface report §2).
    #[serde(
        default,
        deserialize_with = "super::serde_coerce::opt_vec_from_array_or_string"
    )]
    edits: Option<Vec<EditOperation>>,
    #[serde(default, alias = "oldString")]
    old_string: Option<String>,
    #[serde(default, alias = "newString")]
    new_string: Option<String>,
    #[serde(default, alias = "replaceAll", deserialize_with = "super::serde_coerce::bool_from_string_or_bool")]
    replace_all: bool,
}

#[derive(Deserialize, Clone)]
struct EditOperation {
    #[serde(alias = "oldString")]
    old_string: String,
    #[serde(alias = "newString")]
    new_string: String,
    #[serde(
        default,
        alias = "replaceAll",
        deserialize_with = "super::serde_coerce::bool_from_string_or_bool"
    )]
    replace_all: bool,
}

impl EditInput {
    /// Accept either the `edits` array or the single-edit shorthand, never both.
    fn operations(&self) -> Result<Vec<EditOperation>> {
        let single = self.old_string.is_some() || self.new_string.is_some();
        match (&self.edits, single) {
            (Some(_), true) => Err(anyhow::anyhow!(
                "Use either `edits` or `old_string`/`new_string`, not both."
            )),
            (Some(edits), false) if edits.is_empty() => {
                Err(anyhow::anyhow!("`edits` must contain at least one edit."))
            }
            (Some(edits), false) => Ok(edits.clone()),
            (None, true) => Ok(vec![EditOperation {
                old_string: self.old_string.clone().ok_or_else(|| {
                    anyhow::anyhow!("`old_string` is required with `new_string`.")
                })?,
                new_string: self.new_string.clone().ok_or_else(|| {
                    anyhow::anyhow!("`new_string` is required with `old_string`.")
                })?,
                replace_all: self.replace_all,
            }]),
            (None, false) => Err(anyhow::anyhow!(
                "Provide `edits` (array of old_string/new_string) or `old_string` and `new_string`."
            )),
        }
    }
}

struct AppliedEdit {
    occurrences: usize,
    start_line: usize,
    whitespace_normalized: bool,
}

/// Find byte ranges in `content` where `old` matches up to trailing whitespace
/// on each line. Returns (start_byte, end_byte) for each match.
fn ws_normalized_match_ranges(content: &str, old: &str) -> Vec<(usize, usize)> {
    let old_lines: Vec<&str> = old.split('\n').collect();
    let content_lines: Vec<&str> = content.split('\n').collect();
    if old_lines.is_empty() || old_lines.len() > content_lines.len() {
        return Vec::new();
    }
    // Byte offset of the start of each content line.
    let mut line_starts: Vec<usize> = Vec::with_capacity(content_lines.len() + 1);
    let mut pos = 0usize;
    for line in &content_lines {
        line_starts.push(pos);
        pos += line.len() + 1; // +1 for the '\n'
    }
    let mut ranges = Vec::new();
    for i in 0..=content_lines.len().saturating_sub(old_lines.len()) {
        let mut ok = true;
        for (k, ol) in old_lines.iter().enumerate() {
            if content_lines[i + k].trim_end() != ol.trim_end() {
                ok = false;
                break;
            }
        }
        if ok {
            let start = line_starts[i];
            // End at the end of the last matched line, NOT at the start of the
            // following line: the range must not swallow the newline that
            // separates the match from the next line.
            let last_line = i + old_lines.len() - 1;
            let end = line_starts[last_line] + content_lines[last_line].trim_end().len();
            ranges.push((start, end));
        }
    }
    ranges
}

/// Apply every edit in order to an in-memory copy. Any failure aborts the whole
/// call so the file is never left half-edited.
fn apply_edits(
    original: &str,
    edits: &[EditOperation],
    file_path: &str,
) -> Result<(String, Vec<AppliedEdit>)> {
    let mut content = original.to_string();
    let mut applied = Vec::with_capacity(edits.len());
    let mut failures = Vec::new();
    let label = |index: usize| {
        if edits.len() == 1 {
            String::new()
        } else {
            format!("Edit {}: ", index + 1)
        }
    };

    for (index, edit) in edits.iter().enumerate() {
        if edit.old_string == edit.new_string {
            // No-op probe: if the file already contains the text, the edit is
            // already applied, so it is skipped instead of failing. It is NOT
            // counted as applied, so a call made only of these skips writes
            // nothing and leaves the CAS baseline untouched (see `execute`).
            if !edit.new_string.is_empty() && content.contains(&edit.new_string) {
                continue;
            }
            failures.push(format!(
                "{}old_string and new_string must be different",
                label(index)
            ));
            continue;
        }
        if edit.old_string.is_empty() {
            failures.push(format!("{}old_string must not be empty", label(index)));
            continue;
        }
        let exact_occurrences = content.matches(&edit.old_string).count();
        if exact_occurrences == 0 {
            // Trailing-whitespace-insensitive fallback: only apply when it yields
            // exactly one match, preserving the ambiguity refusal invariant.
            let ranges = ws_normalized_match_ranges(&content, &edit.old_string);
            if ranges.is_empty() {
                let hint = flexible_match_hint(&content, &edit.old_string, file_path);
                failures.push(format!("{}{hint}", label(index)));
                continue;
            }
            if ranges.len() > 1 && !edit.replace_all {
                let lines: Vec<String> = ranges
                    .iter()
                    .map(|(start, _)| {
                        (content[..*start].bytes().filter(|&b| b == b'\n').count() + 1)
                            .to_string()
                    })
                    .collect();
                failures.push(format!(
                    "{}old_string found {} times (whitespace-normalized) at lines {}. Either:\n\
                     1. Provide more context to make it unique, or\n\
                     2. Set replace_all: true to replace all occurrences",
                    label(index),
                    ranges.len(),
                    lines.join(", ")
                ));
                continue;
            }
            if ranges.len() > 1 {
                // replace_all with normalization not supported; fall through to
                // exact path which already failed, so refuse.
                let lines: Vec<String> = ranges
                    .iter()
                    .map(|(start, _)| {
                        (content[..*start].bytes().filter(|&b| b == b'\n').count() + 1)
                            .to_string()
                    })
                    .collect();
                failures.push(format!(
                    "{}old_string found {} times (whitespace-normalized) at lines {}. Normalized replacement only applies to a single match.",
                    label(index),
                    ranges.len(),
                    lines.join(", ")
                ));
                continue;
            }
            // Single normalized match: apply it.
            let (start, end) = ranges[0];
            let start_line = content[..start].bytes().filter(|&b| b == b'\n').count() + 1;
            content.replace_range(start..end, &edit.new_string);
            applied.push(AppliedEdit {
                occurrences: 1,
                start_line,
                whitespace_normalized: true,
            });
            continue;
        }
        let occurrences = exact_occurrences;
        if occurrences > 1 && !edit.replace_all {
            // Include candidate line numbers.
            let positions: Vec<usize> = content.match_indices(&edit.old_string).map(|(i, _)| i).collect();
            let lines: Vec<String> = positions
                .iter()
                .map(|pos| (content[..*pos].bytes().filter(|&b| b == b'\n').count() + 1).to_string())
                .collect();
            failures.push(format!(
                "{}old_string found {occurrences} times at lines {}. Either:\n\
                 1. Provide more context to make it unique, or\n\
                 2. Set replace_all: true to replace all occurrences",
                label(index),
                lines.join(", ")
            ));
            continue;
        }
        let start_line = find_line_number(&content, &edit.old_string);
        content = if edit.replace_all {
            content.replace(&edit.old_string, &edit.new_string)
        } else {
            content.replacen(&edit.old_string, &edit.new_string, 1)
        };
        applied.push(AppliedEdit {
            occurrences,
            start_line,
            whitespace_normalized: false,
        });
    }

    if failures.is_empty() {
        return Ok((content, applied));
    }
    if edits.len() == 1 {
        return Err(anyhow::anyhow!(failures.remove(0)));
    }
    Err(anyhow::anyhow!(
        "No changes written to {file_path}. {} of {} edits failed:\n{}\n\
         Edits apply in order, so later edits see the result of earlier ones.",
        failures.len(),
        edits.len(),
        failures
            .iter()
            .map(|failure| format!("  ✗ {failure}"))
            .collect::<Vec<_>>()
            .join("\n")
    ))
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &str {
        "edit"
    }

    fn description(&self) -> &str {
        "Edit a file by exact replacement. All edits apply or none do."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "required": ["file_path"],
            "properties": {
                "intent": super::intent_schema_property(),
                "file_path": {
                    "type": "string",
                    "description": "File path."
                },
                "edits": {
                    "type": "array",
                    "description": "Replacements applied in order. Each old_string must match exactly once unless replace_all is set.",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "required": ["old_string", "new_string"],
                        "properties": {
                            "old_string": {"type": "string", "description": "Exact text to replace."},
                            "new_string": {"type": "string", "description": "Replacement text."},
                            "replace_all": {"type": "boolean", "description": "Replace every match."}
                        }
                    }
                },
                "old_string": {
                    "type": "string",
                    "description": "Single-edit shorthand: exact text to replace. Omit when using edits."
                },
                "new_string": {
                    "type": "string",
                    "description": "Single-edit shorthand: replacement text."
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Single-edit shorthand: replace every match."
                }
            }
        })
    }

    async fn execute(&self, input: Value, ctx: ToolContext) -> Result<ToolOutput> {
        let params: EditInput = serde_json::from_value(input)?;
        let edits = params.operations()?;
        let path = ctx.resolve_path(Path::new(&params.file_path));

        if !path.exists() {
            return Err(anyhow::anyhow!("File not found: {}", params.file_path));
        }

        let _lock = super::file_lock::lock(&path).await;
        let previous = super::file_tracker::last_read(&ctx.session_id, &path);
        let content = tokio::fs::read_to_string(&path).await?;
        // The baseline is only refreshed on a SUCCESSFUL edit (via `record_write`
        // below). Refreshing it here would silently disarm the CAS on a failed
        // edit: the tool has the current bytes, but the model does not, and a
        // following `write` must still be refused for a file that moved under
        // this session.
        let (new_content, applied) = match apply_edits(&content, &edits, &params.file_path) {
            Ok(result) => result,
            Err(err) => {
                // Consistent CAS messaging: if the file moved under us since this
                // session last read it, report the same refusal shape as `write`.
                if let Some(prev) = previous.as_ref() {
                    let current_hash = super::file_tracker::content_hash(&content);
                    if prev.hash != current_hash {
                        let diff = generate_diff_summary(&prev.content, &content);
                        return Err(anyhow::anyhow!(
                            "edit refused: {} changed since you last read it (compare-and-swap).\n  your read hash: {}\n  on-disk hash:  {}\n  changes since your read:\n{}\nRe-read the file with the read tool, then retry the edit.",
                            params.file_path, prev.hash, current_hash, diff
                        ));
                    }
                }
                return Err(err);
            }
        };

        // Every edit was an `old_string == new_string` probe whose target text
        // is already on disk. Answer instead of erroring, and deliberately do
        // NOT write the file or refresh the CAS baseline: refreshing it would
        // silently disarm the compare-and-swap for a file the model has not
        // seen in its current state.
        if applied.is_empty() {
            return Ok(ToolOutput::new(format!(
                "Already applied: {} already contains the new_string (old_string == new_string); no change written.",
                params.file_path
            ))
            .with_title(params.file_path.clone()));
        }

        tokio::fs::write(&path, &new_content).await?;
        super::file_tracker::record_write(&ctx.session_id, path.clone(), &new_content);
        super::edit_journal::record(
            &ctx,
            path.clone(),
            Some(content.clone()),
            Some(new_content.clone()),
        )
        .await;
        super::edit_stats::record(&ctx, &content, &new_content, false).await;

        let intent = params
            .intent
            .clone()
            .filter(|value| !value.trim().is_empty());

        let mut body = if let [edit] = edits.as_slice() {
            let applied = &applied[0];
            let diff = generate_diff(&edit.old_string, &edit.new_string, applied.start_line);
            let end_line = applied.start_line + edit.new_string.lines().count().saturating_sub(1);
            Bus::global().publish(BusEvent::FileTouch(FileTouch {
                session_id: ctx.session_id.clone(),
                path: path.to_path_buf(),
                op: FileOp::Edit,
                intent,
                summary: Some(format!(
                    "edited lines {}-{} ({} occurrence{})",
                    applied.start_line,
                    end_line,
                    applied.occurrences,
                    if applied.occurrences == 1 { "" } else { "s" }
                )),
                detail: build_file_touch_preview(&diff),
            }));
            let context = extract_context(&new_content, applied.start_line, end_line, 3);
            format!(
                "Edited {}: replaced {} occurrence(s){}\n{}\n\nContext after edit (lines {}-{}):\n{}",
                params.file_path,
                applied.occurrences,
                if applied.whitespace_normalized {
                    " (applied with whitespace normalization)"
                } else {
                    ""
                },
                diff,
                context.0,
                context.1,
                context.2
            )
        } else {
            let diff = generate_diff_summary(&content, &new_content);
            let replaced: usize = applied.iter().map(|edit| edit.occurrences).sum();
            Bus::global().publish(BusEvent::FileTouch(FileTouch {
                session_id: ctx.session_id.clone(),
                path: path.to_path_buf(),
                op: FileOp::Edit,
                intent,
                summary: Some(format!(
                    "applied {} edits ({replaced} replacement{})",
                    edits.len(),
                    if replaced == 1 { "" } else { "s" }
                )),
                detail: build_file_touch_preview(&diff),
            }));
            let mut body = format!(
                "Edited {}: applied {} edits\n",
                params.file_path,
                edits.len()
            );
            for (index, edit) in applied.iter().enumerate() {
                body.push_str(&format!(
                    "  ✓ Edit {}: replaced {} occurrence{} at line {}\n",
                    index + 1,
                    edit.occurrences,
                    if edit.occurrences == 1 { "" } else { "s" },
                    edit.start_line
                ));
            }
            if !diff.is_empty() {
                body.push_str("\nDiff:\n");
                body.push_str(&diff);
            }
            body
        };
        super::config_edit_notice::append_config_edit_notice(
            &mut body,
            &path,
            &content,
            &new_content,
        );

        Ok(super::file_diff::attach_bounded(
            ToolOutput::new(body).with_title(params.file_path.clone()),
            super::file_diff::unified(&params.file_path, &params.file_path, &content, &new_content),
            FILE_DIFF_TEXT_MAX_LINES,
        ))
    }
}

/// Find the 1-based line number where a substring starts
fn find_line_number(content: &str, substring: &str) -> usize {
    if let Some(pos) = content.find(substring) {
        content[..pos].bytes().filter(|&byte| byte == b'\n').count() + 1
    } else {
        1
    }
}

/// Generate a compact diff: "42- old" / "42+ new"
fn generate_diff(old: &str, new: &str, start_line: usize) -> String {
    let diff = TextDiff::from_lines(old, new);
    let mut output = String::new();

    let mut old_line = start_line;
    let mut new_line = start_line;

    for change in diff.iter_all_changes() {
        let content = change.value().trim();
        let (prefix, line_num) = match change.tag() {
            ChangeTag::Delete => {
                let num = old_line;
                old_line += 1;
                if content.is_empty() {
                    continue;
                }
                ("-", num)
            }
            ChangeTag::Insert => {
                let num = new_line;
                new_line += 1;
                if content.is_empty() {
                    continue;
                }
                ("+", num)
            }
            ChangeTag::Equal => {
                old_line += 1;
                new_line += 1;
                continue;
            }
        };

        // Compact format: "42- content" (no spaces)
        output.push_str(&format!("{}{} {}\n", line_num, prefix, content));
    }

    if output.is_empty() {
        String::new()
    } else {
        output.trim_end().to_string()
    }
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

/// Extract lines around the edited region, returns (start_line, end_line, content)
fn extract_context(
    content: &str,
    edit_start: usize,
    edit_end: usize,
    padding: usize,
) -> (usize, usize, String) {
    let lines: Vec<&str> = content.lines().collect();
    let total_lines = lines.len();

    // Calculate range with padding (1-indexed to 0-indexed)
    let start = edit_start.saturating_sub(padding + 1);
    let end = (edit_end + padding).min(total_lines);

    let context_lines: Vec<String> = lines[start..end]
        .iter()
        .enumerate()
        .map(|(i, line)| format!("{:>4}│ {}", start + i + 1, line))
        .collect();

    (start + 1, end, context_lines.join("\n"))
}

fn flexible_match_hint(content: &str, old_string: &str, file_path: &str) -> String {
    let trimmed = old_string.trim();
    if !trimmed.is_empty() && trimmed != old_string && content.contains(trimmed) {
        return "old_string not found exactly, but found after trimming whitespace. \
                Use the exact string from the file, including leading/trailing whitespace."
            .to_string();
    }

    let old_lines: Vec<&str> = old_string.lines().collect();
    let content_lines: Vec<&str> = content.lines().collect();
    if !old_lines.is_empty() {
        for (i, window) in content_lines.windows(old_lines.len()).enumerate() {
            if window
                .iter()
                .zip(old_lines.iter())
                .all(|(a, b)| a.trim() == b.trim())
            {
                return format!(
                    "old_string not found exactly, but found with different indentation around line {}. \
                     Preserve the exact whitespace from the file.",
                    i + 1
                );
            }
        }
    }

    format!(
        "old_string not found in {file_path}. Use the read tool to see the current file contents."
    )
}

/// Generate a compact whole-file diff: "42- old" / "42+ new" (max 30 lines).
/// Shared with the `read` drift notice so there is one diff renderer.
pub(super) fn generate_diff_summary(old: &str, new: &str) -> String {
    const MAX_LINES: usize = 30;
    let diff = TextDiff::from_lines(old, new);
    let mut output = String::new();
    let mut lines_shown = 0;
    let mut old_line = 1usize;
    let mut new_line = 1usize;

    for change in diff.iter_all_changes() {
        let (prefix, number) = match change.tag() {
            ChangeTag::Equal => {
                old_line += 1;
                new_line += 1;
                continue;
            }
            ChangeTag::Delete => {
                old_line += 1;
                ("-", old_line - 1)
            }
            ChangeTag::Insert => {
                new_line += 1;
                ("+", new_line - 1)
            }
        };
        let content = change.value().trim();
        if content.is_empty() {
            continue;
        }
        if lines_shown >= MAX_LINES {
            output.push_str("...\n");
            break;
        }
        output.push_str(&format!("{number}{prefix} {content}\n"));
        lines_shown += 1;
    }

    output.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_alias_deserializes_as_file_path() {
        let params: EditInput = serde_json::from_value(serde_json::json!({
            "path": "a.txt",
            "old_string": "x",
            "new_string": "y"
        }))
        .expect("path alias must deserialize");
        assert_eq!(params.file_path, "a.txt");
    }

    #[test]
    fn test_generate_diff_single_line_change() {
        let old = "hello world";
        let new = "hello rust";
        let diff = generate_diff(old, new, 10);

        // Compact format: "10- content" / "10+ content"
        assert!(diff.contains("10- hello world"), "Should show deleted line");
        assert!(diff.contains("10+ hello rust"), "Should show added line");
    }

    #[test]
    fn test_generate_diff_multi_line() {
        let old = "line one\nline two\nline three";
        let new = "line one\nmodified two\nline three";
        let diff = generate_diff(old, new, 5);

        // Line 6 should be the changed line (5 + 1 for "line two")
        assert!(diff.contains("6- line two"), "Should show deleted line");
        assert!(diff.contains("6+ modified two"), "Should show added line");
        // Equal lines should not appear
        assert!(
            !diff.contains("line one"),
            "Should not show unchanged lines"
        );
        assert!(
            !diff.contains("line three"),
            "Should not show unchanged lines"
        );
    }

    #[test]
    fn test_generate_diff_addition_only() {
        let old = "first\nthird";
        let new = "first\nsecond\nthird";
        let diff = generate_diff(old, new, 1);

        assert!(diff.contains("+ second"), "Should show added line");
    }

    #[test]
    fn test_generate_diff_deletion_only() {
        let old = "first\nsecond\nthird";
        let new = "first\nthird";
        let diff = generate_diff(old, new, 1);

        assert!(diff.contains("- second"), "Should show deleted line");
    }

    #[test]
    fn test_generate_diff_no_changes() {
        let old = "same content";
        let new = "same content";
        let diff = generate_diff(old, new, 1);

        assert!(diff.is_empty(), "No changes should produce empty diff");
    }

    #[test]
    fn test_generate_diff_line_number_format() {
        let old = "old";
        let new = "new";
        let diff = generate_diff(old, new, 42);

        // Compact format: no padding
        assert!(
            diff.contains("42- old"),
            "Should have line number directly before minus"
        );
        assert!(
            diff.contains("42+ new"),
            "Should have line number directly before plus"
        );
    }

    fn op(old: &str, new: &str) -> EditOperation {
        EditOperation {
            old_string: old.into(),
            new_string: new.into(),
            replace_all: false,
        }
    }

    #[test]
    fn apply_edits_is_all_or_nothing() {
        let error = apply_edits(
            "alpha\nbeta\ngamma\n",
            &[op("alpha", "a"), op("missing", "x"), op("gamma", "g")],
            "f.rs",
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("No changes written to f.rs"), "{error}");
        assert!(error.contains("1 of 3 edits failed"), "{error}");
        assert!(error.contains("Edit 2: old_string not found"), "{error}");
    }

    #[test]
    fn apply_edits_applies_sequentially() {
        let (content, applied) = apply_edits(
            "alpha\nbeta\n",
            &[op("alpha", "temp"), op("temp", "done"), op("beta", "b")],
            "f.rs",
        )
        .unwrap();
        assert_eq!(content, "done\nb\n");
        assert_eq!(applied.len(), 3);
        assert_eq!(applied[2].start_line, 2);
    }

    #[test]
    fn apply_edits_rejects_ambiguous_match_without_replace_all() {
        assert!(apply_edits("x x", &[op("x", "y")], "f").is_err());
        let mut all = op("x", "y");
        all.replace_all = true;
        let (content, applied) = apply_edits("x x", &[all], "f").unwrap();
        assert_eq!(content, "y y");
        assert_eq!(applied[0].occurrences, 2);
    }

    #[test]
    fn input_accepts_single_or_array_but_not_both() {
        let parse = |value: Value| serde_json::from_value::<EditInput>(value).unwrap();
        assert_eq!(
            parse(json!({"file_path":"f","old_string":"a","new_string":"b"}))
                .operations()
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            parse(json!({"file_path":"f","edits":[{"old_string":"a","new_string":"b"},{"old_string":"c","new_string":"d"}]}))
                .operations()
                .unwrap()
                .len(),
            2
        );
        assert!(
            parse(json!({"file_path":"f","edits":[],"old_string":"a","new_string":"b"}))
                .operations()
                .is_err()
        );
        assert!(parse(json!({"file_path":"f"})).operations().is_err());
        assert!(
            parse(json!({"file_path":"f","old_string":"a"}))
                .operations()
                .is_err()
        );
    }

    #[test]
    fn edits_accepts_json_string_array() {
        // Measured failure in the 2026-11-30 tool-surface sample: models emit
        // `edits` as a JSON *string* and the call dies on a serde shape error.
        let params: EditInput = serde_json::from_value(json!({
            "file_path": "f",
            "edits": "[{\"old_string\":\"a\",\"new_string\":\"b\"},{\"old_string\":\"c\",\"new_string\":\"d\"}]"
        }))
        .expect("edits passed as a JSON string must deserialize");
        let ops = params.operations().expect("string edits must parse");
        assert_eq!(ops.len(), 2);
        assert_eq!(ops[0].old_string, "a");
        assert_eq!(ops[1].new_string, "d");
    }

    #[test]
    fn edits_accept_camel_case_aliases() {
        // Measured failure: 25 `missing field file_path` plus `oldString`-shaped
        // payloads, all of which are the same argument with a different case.
        let params: EditInput = serde_json::from_value(json!({
            "filePath": "f",
            "edits": [{"oldString": "a", "newString": "b", "replaceAll": true}]
        }))
        .expect("camelCase aliases must deserialize");
        assert_eq!(params.file_path, "f");
        let ops = params.operations().expect("alias edits must parse");
        assert_eq!(ops[0].old_string, "a");
        assert_eq!(ops[0].new_string, "b");
        assert!(ops[0].replace_all);
    }

    #[test]
    fn noop_edit_whose_target_is_absent_still_refuses() {
        // The refusal that has a real semantic reason must survive 1c.
        let err = apply_edits("alpha\n", &[op("zzz", "zzz")], "f")
            .err()
            .unwrap()
            .to_string();
        assert!(
            err.contains("must be different"),
            "absent no-op target must still be refused: {err}"
        );
    }

    #[tokio::test]
    async fn already_applied_noop_answers_without_refreshing_the_baseline() {
        use crate::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        std::fs::write(&file, "alpha\nbeta\n").unwrap();

        // Record a baseline (hash of alpha/beta).
        crate::tool::read::ReadTool::new()
            .execute(
                serde_json::json!({"file_path": "f.txt"}),
                cas_ctx("s-edit-noop", dir.path()),
            )
            .await
            .unwrap();

        // A sibling moves the file, then this session sends a no-op probe whose
        // target text is already present on disk.
        std::fs::write(&file, "alpha\ngamma\n").unwrap();
        let out = EditTool::new()
            .execute(
                serde_json::json!({
                    "file_path": "f.txt",
                    "old_string": "gamma",
                    "new_string": "gamma"
                }),
                cas_ctx("s-edit-noop", dir.path()),
            )
            .await
            .expect("an already-applied no-op must answer, not error");
        assert!(
            out.output.to_ascii_lowercase().contains("already applied"),
            "no-op must name the already-applied outcome: {}",
            out.output
        );

        // The no-op path must NOT have refreshed the CAS baseline: a following
        // write is still measured against the pre-move read, so it is refused.
        let err = crate::tool::write::WriteTool::new()
            .execute(
                serde_json::json!({"file_path": "f.txt", "content": "delta\n"}),
                cas_ctx("s-edit-noop", dir.path()),
            )
            .await
            .expect_err("write after an already-applied no-op must still be CAS-refused");
        assert!(
            err.to_string().contains("compare-and-swap"),
            "no-op must not disarm the CAS: {err}"
        );
        // And the no-op must not have rewritten the file.
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "alpha\ngamma\n");
    }

    #[tokio::test]
    async fn edit_bounds_the_file_diff_tail_but_keeps_full_metadata() {
        use crate::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("big.txt");
        let original: String = (1..=60).map(|n| format!("line {n}\n")).collect();
        std::fs::write(&file, &original).unwrap();

        let out = EditTool::new()
            .execute(
                serde_json::json!({
                    "file_path": "big.txt",
                    "old_string": "line",
                    "new_string": "row",
                    "replace_all": true
                }),
                cas_ctx("s-edit-bound", dir.path()),
            )
            .await
            .unwrap();

        // The appended unified diff is bounded, not dropped...
        assert!(
            out.output.contains("File diff:"),
            "the diff tail must still be present: {}",
            out.output
        );
        assert!(
            out.output
                .contains("diff omitted, ") && out.output.contains("lines total; the compact diff above is authoritative"),
            "an oversized diff must say it was bounded: {}",
            out.output
        );
        // ...to the first 40 lines: headers + @@ + 37 body lines.
        let fenced = out.output.split("```diff\n").nth(1).unwrap();
        let fenced = fenced.split("```").next().unwrap();
        let rendered: Vec<&str> = fenced.lines().collect();
        assert!(
            rendered.len() <= 41,
            "text diff must fit 40 lines plus the omission line: {} lines",
            rendered.len()
        );
        assert!(!fenced.contains("-line 45"), "bounded body: {fenced}");

        // The metadata copy stays complete: it is authoritative for history
        // re-serialization, so only the text is bounded.
        let metadata_diff = out.metadata.as_ref().unwrap()["diff"].as_str().unwrap();
        assert!(
            metadata_diff.contains("-line 60") && metadata_diff.contains("+row 60"),
            "metadata diff must stay whole: {metadata_diff}"
        );
        assert!(
            metadata_diff.lines().count() > 40,
            "the full diff is longer than the text cap"
        );
    }

    #[tokio::test]
    async fn edit_keeps_a_small_file_diff_whole() {
        use crate::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("small.txt");
        std::fs::write(&file, "alpha\nbeta\ngamma\n").unwrap();

        let out = EditTool::new()
            .execute(
                serde_json::json!({
                    "file_path": "small.txt",
                    "old_string": "beta",
                    "new_string": "delta"
                }),
                cas_ctx("s-edit-small", dir.path()),
            )
            .await
            .unwrap();

        assert!(
            out.output.contains("File diff:") && !out.output.contains("diff omitted"),
            "a small diff must be printed whole: {}",
            out.output
        );
    }

    #[test]
    fn test_find_line_number() {
        let content = "line 1\nline 2\nline 3\nline 4";

        assert_eq!(find_line_number(content, "line 1"), 1);
        assert_eq!(find_line_number(content, "line 2"), 2);
        assert_eq!(find_line_number(content, "ine 2"), 2);
        assert_eq!(find_line_number(content, "line 3"), 3);
        assert_eq!(find_line_number(content, "line 4"), 4);
        assert_eq!(find_line_number(content, "not found"), 1);
    }

    #[test]
    fn test_extract_context() {
        let content =
            "line 1\nline 2\nline 3\nline 4\nline 5\nline 6\nline 7\nline 8\nline 9\nline 10";

        // Edit at line 5, with 2 lines padding
        let (start, end, ctx) = extract_context(content, 5, 5, 2);

        assert_eq!(start, 3, "Should start at line 3 (5 - 2)");
        assert_eq!(end, 7, "Should end at line 7 (5 + 2)");
        assert!(ctx.contains("line 3"), "Should include line 3");
        assert!(ctx.contains("line 5"), "Should include edited line 5");
        assert!(ctx.contains("line 7"), "Should include line 7");
        assert!(!ctx.contains("line 2"), "Should not include line 2");
        assert!(!ctx.contains("line 8"), "Should not include line 8");
    }

    #[test]
    fn test_extract_context_at_start() {
        let content = "line 1\nline 2\nline 3\nline 4\nline 5";

        // Edit at line 1, with 2 lines padding - shouldn't go negative
        let (start, _end, ctx) = extract_context(content, 1, 1, 2);

        assert_eq!(start, 1, "Should start at line 1 (can't go before)");
        assert!(ctx.contains("line 1"), "Should include line 1");
        assert!(ctx.contains("line 3"), "Should include line 3");
    }

    #[test]
    fn test_extract_context_at_end() {
        let content = "line 1\nline 2\nline 3\nline 4\nline 5";

        // Edit at line 5, with 2 lines padding - shouldn't go past end
        let (_start, end, ctx) = extract_context(content, 5, 5, 2);

        assert_eq!(end, 5, "Should end at line 5 (can't go past)");
        assert!(ctx.contains("line 5"), "Should include line 5");
        assert!(ctx.contains("line 3"), "Should include line 3");
    }

    #[test]
    fn test_extract_context_range_past_end() {
        let content = "line 1\nline 2\nline 3\nline 4\nline 5";

        // Edit range extends past the end of the file.
        let (start, end, ctx) = extract_context(content, 4, 10, 1);

        assert_eq!(start, 3, "Should start at line 3 (4 - 1)");
        assert_eq!(end, 5, "Should clamp to last line");
        assert!(ctx.contains("line 3"), "Should include line 3");
        assert!(ctx.contains("line 5"), "Should include line 5");
    }

    fn cas_ctx(session: &str, dir: &std::path::Path) -> crate::tool::ToolContext {
        crate::tool::ToolContext {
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
    async fn failed_edit_leaves_the_write_cas_armed() {
        use crate::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f.txt");
        std::fs::write(&file, "alpha\n").unwrap();

        crate::tool::read::ReadTool::new()
            .execute(
                serde_json::json!({"file_path": "f.txt"}),
                cas_ctx("s-edit-cas", dir.path()),
            )
            .await
            .unwrap();

        // A sibling moves the file, then this session's edit misses its anchor.
        std::fs::write(&file, "beta\n").unwrap();
        let edit = EditTool::new()
            .execute(
                serde_json::json!({
                    "file_path": "f.txt",
                    "old_string": "alpha",
                    "new_string": "gamma"
                }),
                cas_ctx("s-edit-cas", dir.path()),
            )
            .await;
        assert!(edit.is_err(), "edit must fail: the anchor is gone");

        // The failed edit must NOT have refreshed the baseline: a following
        // write is still a compare-and-swap against the pre-move content, so it
        // must be refused rather than silently clobbering the sibling's change.
        let err = crate::tool::write::WriteTool::new()
            .execute(
                serde_json::json!({"file_path": "f.txt", "content": "delta\n"}),
                cas_ctx("s-edit-cas", dir.path()),
            )
            .await
            .expect_err("write after a failed edit on a moved file must be refused");
        assert!(
            err.to_string().contains("compare-and-swap"),
            "refusal must name the CAS: {err}"
        );
    }
}
