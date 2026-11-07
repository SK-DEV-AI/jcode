use crate::message::{ContentBlock, ToolCall};
use crate::terminal_println as println;
use crate::tool::ToolOutput;

pub(super) const MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY: usize = 32 * 1024;

/// `read` is an explicit request for file content: the agent asked for those
/// bytes, and a silent mid-file seam costs it a re-read it cannot see coming.
/// It keeps its own line/limit caps, so it gets a far larger ceiling than the
/// log-shaped tools the 32 KiB cap is aimed at.
const MAX_READ_OUTPUT_CHARS_FOR_HISTORY: usize = 256 * 1024;

fn max_chars_for_tool(tool_name: &str) -> usize {
    match tool_name {
        "read" => MAX_READ_OUTPUT_CHARS_FOR_HISTORY,
        _ => MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY,
    }
}

fn truncate_tool_output_head_tail(content: &str, max_chars: usize) -> (String, usize) {
    let original_chars = content.chars().count();
    if original_chars <= max_chars {
        return (content.to_string(), 0);
    }

    const MARKER: &str = "\n\n[... {} chars elided ...]\n\n";
    let marker_overhead = MARKER.len().saturating_sub(2) + 12; // rough room for number
    let budget = max_chars.saturating_sub(marker_overhead);
    let head_chars = (budget / 2).max(1);
    let tail_chars = budget.saturating_sub(head_chars).max(1);

    let head: String = content.chars().take(head_chars).collect();
    let tail: String = content
        .chars()
        .rev()
        .take(tail_chars)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let elided = original_chars.saturating_sub(head_chars + tail_chars);
    let marker = format!("\n\n[... {} chars elided ...]\n\n", elided);
    (format!("{}{}{}", head, marker, tail), elided)
}

pub(super) fn cap_tool_output_for_history(tool_name: &str, mut output: ToolOutput) -> ToolOutput {
    // Content-aware compression for log-shaped tool output (bash first).
    // Off by default (JCODE_TOOL_COMPRESS); byte-for-byte preservation of
    // surviving lines; long linear files pass through untouched. Runs before
    // the hard cap so compression can shrink the payload first.
    output.output = crate::compaction::maybe_compress_tool_output(tool_name, &output.output);

    let cap = max_chars_for_tool(tool_name);
    let original_chars = output.output.chars().count();
    if original_chars <= cap {
        return output;
    }

    let (kept, elided) = truncate_tool_output_head_tail(&output.output, cap);
    output.output = format!(
        "{}\n\n[Tool output truncated by jcode: tool `{}` produced {} chars; kept head+tail ({} chars total, {} chars elided at seam) to protect the remote protocol, session history, and prompt cache. Redirect large logs to a file and read targeted sections.]",
        kept, tool_name, original_chars, kept.chars().count(), elided,
    );
    output
}

pub(super) fn cap_sdk_tool_content_for_history(tool_name: &str, content: String) -> String {
    let content = crate::compaction::maybe_compress_tool_output(tool_name, &content);

    let cap = max_chars_for_tool(tool_name);
    let original_chars = content.chars().count();
    if original_chars <= cap {
        return content;
    }
    let (kept, elided) = truncate_tool_output_head_tail(&content, cap);
    format!(
        "{}\n\n[Tool output truncated by jcode: tool `{}` produced {} chars; kept head+tail ({} chars total, {} chars elided at seam) to protect the remote protocol, session history, and prompt cache. Redirect large logs to a file and read targeted sections.]",
        kept, tool_name, original_chars, kept.chars().count(), elided,
    )
}

/// Build rendered side-pane images from a tool output's attached images.
///
/// This mirrors how `render_messages_and_images` derives images from persisted
/// session history (source = ToolResult), so live-streamed images match what a
/// later History reload would produce. `tool_name` and `tool_input` provide the
/// label fallback (e.g. the `read` tool's `file_path`); `tool_call_id` anchors
/// the image to its tool message in the transcript.
pub(super) fn tool_output_side_pane_images(
    tool_call_id: &str,
    tool_name: &str,
    tool_input: &serde_json::Value,
    output: &ToolOutput,
) -> Vec<jcode_session_types::RenderedImage> {
    if output.images.is_empty() {
        return Vec::new();
    }
    let fallback_label = tool_input
        .get("file_path")
        .and_then(|value| value.as_str())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_string);
    output
        .images
        .iter()
        .map(|img| jcode_session_types::RenderedImage {
            history_message_index: None,
            media_type: img.media_type.clone(),
            data: img.data.clone(),
            label: img
                .label
                .as_ref()
                .map(|label| label.trim().to_string())
                .filter(|label| !label.is_empty())
                .or_else(|| fallback_label.clone()),
            source: jcode_session_types::RenderedImageSource::ToolResult {
                tool_name: tool_name.to_string(),
            },
            anchor: Some(jcode_session_types::RenderedImageAnchor::ToolCall {
                id: tool_call_id.to_string(),
            }),
        })
        .collect()
}

/// Metadata key a tool sets to load deferred tool definitions into context.
/// Value: array of registry tool names (e.g. `mcp__github__create_issue`).
pub(crate) const TOOL_REFERENCES_METADATA_KEY: &str = "tool_references";

/// Tool names a tool output asks to load via provider-native tool references.
pub(crate) fn tool_output_references(output: &ToolOutput) -> Vec<String> {
    output
        .metadata
        .as_ref()
        .and_then(|meta| meta.get(TOOL_REFERENCES_METADATA_KEY))
        .and_then(|refs| refs.as_array())
        .map(|refs| {
            refs.iter()
                .filter_map(|name| name.as_str())
                .filter(|name| !name.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

pub(super) fn tool_output_to_content_blocks(
    tool_use_id: String,
    output: ToolOutput,
) -> Vec<ContentBlock> {
    let references = tool_output_references(&output);
    let mut blocks = vec![ContentBlock::ToolResult {
        tool_use_id: tool_use_id.clone(),
        content: output.output,
        is_error: None,
    }];
    for img in output.images {
        blocks.push(ContentBlock::Image {
            media_type: img.media_type,
            data: img.data,
        });
        if let Some(label) = img.label.filter(|label| !label.trim().is_empty()) {
            blocks.push(ContentBlock::Text {
                text: format!(
                    "[Attached image associated with the preceding tool result: {}]",
                    label
                ),
                cache_control: None,
            });
        }
    }
    // References come last so image folding (which expects an image right
    // after its tool_result) is unaffected. Providers without native deferred
    // loading ignore them; the result text still names the tools.
    blocks.extend(
        references
            .into_iter()
            .map(|tool_name| ContentBlock::ToolReference {
                tool_use_id: tool_use_id.clone(),
                tool_name,
            }),
    );
    blocks
}

pub(super) fn print_tool_summary(tool: &ToolCall) {
    match tool.name.as_str() {
        "bash" => {
            if let Some(cmd) = tool.input.get("command").and_then(|v| v.as_str()) {
                let short = if cmd.len() > 60 {
                    format!("{}...", crate::util::truncate_str(cmd, 60))
                } else {
                    cmd.to_string()
                };
                println!("$ {}", short);
            }
        }
        "read" | "write" | "edit" => {
            if let Some(path) = tool.input.get("file_path").and_then(|v| v.as_str()) {
                println!("{}", path);
            }
        }
        "glob" | "grep" => {
            if let Some(pattern) = tool.input.get("pattern").and_then(|v| v.as_str()) {
                println!("'{}'", pattern);
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authoritative_diff_text_survives_history_conversion_and_serialization() {
        let text =
            "Edited f\n\nFile diff:\n```diff\n--- f\n+++ f\n@@ -39,1 +39,1 @@\n-old\n+new\n```\n";
        let blocks = tool_output_to_content_blocks(
            "edit-call".into(),
            cap_tool_output_for_history("edit", ToolOutput::new(text)),
        );
        let serialized = serde_json::to_string(&blocks).unwrap();
        let restored: Vec<ContentBlock> = serde_json::from_str(&serialized).unwrap();
        assert!(
            matches!(&restored[0], ContentBlock::ToolResult { content, tool_use_id, .. }
            if content == text && tool_use_id == "edit-call")
        );
    }

    #[test]
    fn cap_tool_output_leaves_small_output_unchanged() {
        let output = ToolOutput::new("short output");
        let capped = cap_tool_output_for_history("bash", output.clone());
        assert_eq!(capped.output, output.output);
    }

    #[test]
    fn cap_tool_output_leaves_exact_cap_unchanged() {
        let output = ToolOutput::new("x".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY));
        let capped = cap_tool_output_for_history("bash", output.clone());
        assert_eq!(capped.output, output.output);
    }

    #[test]
    fn cap_tool_output_adds_visible_head_tail_truncation_notice() {
        let content = format!(
            "{}{}{}",
            "HEAD".repeat(100),
            "M".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY),
            "TAIL".repeat(100)
        );
        let capped = cap_tool_output_for_history("bash", ToolOutput::new(content.clone()));
        assert!(capped.output.len() < content.len());
        assert!(capped.output.contains("Tool output truncated by jcode"));
        assert!(capped.output.contains("tool `bash` produced"));
        assert!(capped.output.contains("kept head+tail"));
        assert!(capped.output.contains("chars elided"));
        assert!(capped.output.contains("Redirect large logs to a file"));
        assert!(capped.output.starts_with("HEAD"));
        assert!(capped.output.contains("TAILTAIL"));
    }

    #[test]
    fn cap_sdk_tool_content_adds_same_notice() {
        let content = format!("A{}Z", "x".repeat(MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY + 100));
        let capped = cap_sdk_tool_content_for_history("custom", content);
        assert!(capped.contains("Tool output truncated by jcode"));
        assert!(capped.contains("tool `custom` produced"));
        assert!(capped.contains("kept head+tail"));
        assert!(capped.starts_with('A'));
        assert!(capped.contains('Z'));
    }
}

#[cfg(test)]
mod image_anchor_tests {
    use super::*;

    #[test]
    fn live_batch_images_anchor_to_parent_and_have_no_history_boundary() {
        let output = ToolOutput::new("batch results")
            .with_labeled_image("image/png", "one", "first.png")
            .with_labeled_image("image/png", "two", "second.png");
        let images =
            tool_output_side_pane_images("parent-batch", "batch", &serde_json::json!({}), &output);
        assert_eq!(images.len(), 2);
        for image in &images {
            assert_eq!(
                image.anchor,
                Some(jcode_session_types::RenderedImageAnchor::ToolCall {
                    id: "parent-batch".into()
                })
            );
            assert_eq!(image.history_message_index, None);
        }
        assert_eq!(images[0].data, "one");
        assert_eq!(images[1].data, "two");
        assert_eq!(images[0].label.as_deref(), Some("first.png"));
    }
}
