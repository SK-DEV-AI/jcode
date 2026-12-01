use super::*;
use crate::tool::{ToolContext, ToolExecutionMode};
use serde_json::json;

fn make_ctx(working_dir: std::path::PathBuf) -> ToolContext {
    ToolContext {
        session_id: "test-session".to_string(),
        message_id: "test-message".to_string(),
        tool_call_id: "test-call".to_string(),
        working_dir: Some(working_dir),
        stdin_request_tx: None,
        graceful_shutdown_signal: None,
        execution_mode: ToolExecutionMode::Direct,
    }
}

#[test]
fn path_alias_deserializes_as_file_path() {
    // Schema-misalignment guard (2026-10-16): models guess `path` from
    // pretraining priors; the alias keeps the call working either way.
    let params: ReadInput = serde_json::from_value(json!({
        "path": "src/lib.rs"
    }))
    .expect("path alias must deserialize");
    assert_eq!(params.file_path, "src/lib.rs");
}

#[test]
fn normalize_read_range_supports_start_and_end_lines() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 10,
        "end_line": 20
    }))
    .expect("deserialize params");

    let range = normalize_read_range(&params).expect("normalize range");
    assert_eq!(
        range,
        NormalizedReadRange {
            offset: 9,
            limit: 11,
            style: ReadRangeStyle::StartEnd,
        }
    );
}

#[test]
fn normalize_read_range_supports_start_line_and_limit() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 10,
        "limit": 20
    }))
    .expect("deserialize params");

    let range = normalize_read_range(&params).expect("start_line + limit should work");
    assert_eq!(
        range,
        NormalizedReadRange {
            offset: 9,
            limit: 20,
            style: ReadRangeStyle::StartEnd,
        }
    );
}

#[test]
fn normalize_read_range_prefers_end_line_over_limit() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 10,
        "end_line": 20,
        "limit": 999
    }))
    .expect("deserialize params");

    let range = normalize_read_range(&params).expect("end_line should take precedence");
    assert_eq!(
        range,
        NormalizedReadRange {
            offset: 9,
            limit: 11,
            style: ReadRangeStyle::StartEnd,
        }
    );
}

#[test]
fn normalize_read_range_rejects_start_line_and_offset() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 10,
        "offset": 20
    }))
    .expect("deserialize params");

    let err = normalize_read_range(&params).expect_err("mixed range styles should fail");
    assert!(
        err.to_string().contains("Use either start_line/end_line")
            || err.to_string().contains("not both"),
        "unexpected error: {err}"
    );
}

#[test]
fn normalize_read_range_accepts_matching_start_line_and_offset() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 10,
        "offset": 9,
        "limit": 20
    }))
    .expect("deserialize params");

    let range = normalize_read_range(&params).expect("matching range styles should work");
    assert_eq!(
        range,
        NormalizedReadRange {
            offset: 9,
            limit: 20,
            style: ReadRangeStyle::StartEnd,
        }
    );
}

#[test]
fn normalize_read_range_accepts_end_line_with_zero_offset() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "end_line": 20,
        "offset": 0
    }))
    .expect("deserialize params");

    let range = normalize_read_range(&params).expect("redundant zero offset should work");
    assert_eq!(
        range,
        NormalizedReadRange {
            offset: 0,
            limit: 20,
            style: ReadRangeStyle::StartEnd,
        }
    );
}

#[test]
fn normalize_read_range_rejects_invalid_end_before_start() {
    let params: ReadInput = serde_json::from_value(json!({
        "file_path": "src/lib.rs",
        "start_line": 20,
        "end_line": 10
    }))
    .expect("deserialize params");

    let err = normalize_read_range(&params).expect_err("invalid range should fail");
    assert!(
        err.to_string()
            .contains("greater than or equal to start_line"),
        "unexpected error: {err}"
    );
}

#[test]
fn read_tool_schema_avoids_openai_incompatible_combinators() {
    let schema = ReadTool::new().parameters_schema();

    assert_eq!(schema.get("type"), Some(&json!("object")));
    assert!(schema.get("allOf").is_none());
    assert!(schema.get("not").is_none());
}

#[test]
fn read_tool_schema_advertises_only_canonical_public_fields() {
    let schema = ReadTool::new().parameters_schema();
    let properties = schema["properties"]
        .as_object()
        .expect("read schema properties should be an object");

    assert!(properties.contains_key("file_path"));
    assert!(properties.contains_key("start_line"));
    assert!(properties.contains_key("limit"));
    assert!(!properties.contains_key("end_line"));
    assert!(!properties.contains_key("offset"));
}

#[test]
fn read_tool_description_advertises_supported_file_types() {
    let tool = ReadTool::new();
    let description = tool.description().to_lowercase();
    assert!(description.contains("text"), "description={description}");
    assert!(description.contains("image"), "description={description}");
    assert!(description.contains("pdf"), "description={description}");

    let schema = tool.parameters_schema();
    let file_path_description = schema["properties"]["file_path"]["description"]
        .as_str()
        .expect("file_path should have a description");
    assert_eq!(file_path_description, "Path to a file.");
}

#[tokio::test]
async fn read_tool_supports_start_line_and_end_line() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "one\ntwo\nthree\nfour\nfive\n").expect("write sample file");

    let tool = ReadTool::new();
    let output = tool
        .execute(
            json!({
                "file_path": "sample.txt",
                "start_line": 2,
                "end_line": 4
            }),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(
        output.output.contains("2\ttwo"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("3\tthree"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("4\tfour"),
        "output={:?}",
        output.output
    );
    assert!(
        !output.output.contains("1\tone"),
        "output={:?}",
        output.output
    );
    assert!(
        !output.output.contains("5\tfive"),
        "output={:?}",
        output.output
    );
}

#[tokio::test]
async fn read_tool_continuation_hint_matches_start_line_style() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "one\ntwo\nthree\nfour\nfive\n").expect("write sample file");

    let tool = ReadTool::new();
    let output = tool
        .execute(
            json!({
                "file_path": "sample.txt",
                "start_line": 2,
                "end_line": 3
            }),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(
        output.output.contains("use start_line=4 to continue"),
        "output={:?}",
        output.output
    );
}

#[tokio::test]
async fn read_tool_supports_start_line_with_limit() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "one\ntwo\nthree\nfour\nfive\n").expect("write sample file");

    let tool = ReadTool::new();
    let output = tool
        .execute(
            json!({
                "file_path": "sample.txt",
                "start_line": 2,
                "limit": 2
            }),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(
        output.output.contains("2\ttwo"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("3\tthree"),
        "output={:?}",
        output.output
    );
    assert!(
        !output.output.contains("4\tfour"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("use start_line=4 to continue"),
        "output={:?}",
        output.output
    );
}

#[tokio::test]
async fn read_tool_prefers_end_line_over_limit() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("sample.txt");
    std::fs::write(&path, "one\ntwo\nthree\nfour\nfive\n").expect("write sample file");

    let tool = ReadTool::new();
    let output = tool
        .execute(
            json!({
                "file_path": "sample.txt",
                "start_line": 2,
                "end_line": 3,
                "limit": 50
            }),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(
        output.output.contains("2\ttwo"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("3\tthree"),
        "output={:?}",
        output.output
    );
    assert!(
        !output.output.contains("4\tfour"),
        "output={:?}",
        output.output
    );
    assert!(
        output.output.contains("use start_line=4 to continue"),
        "output={:?}",
        output.output
    );
}

#[tokio::test]
async fn read_reports_drift_when_the_file_changed_since_the_last_read() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("drift.txt");
    std::fs::write(&path, "alpha\nbeta\n").expect("write sample file");

    let tool = ReadTool::new();
    tool.execute(
        json!({"file_path": "drift.txt"}),
        make_ctx(temp.path().to_path_buf()),
    )
    .await
    .expect("first read");

    // A sibling (or the user) moves the file.
    std::fs::write(&path, "alpha\ngamma\n").expect("sibling change");

    let output = tool
        .execute(
            json!({"file_path": "drift.txt"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("second read must still succeed");

    assert!(
        output
            .output
            .starts_with("changed on disk since your last read"),
        "drift notice must lead the output: {}",
        output.output
    );
    assert!(
        output.output.contains("1 hunk"),
        "drift notice must count hunks: {}",
        output.output
    );
    assert!(
        output.output.contains("2- beta") && output.output.contains("2+ gamma"),
        "drift notice must reuse the compact diff: {}",
        output.output
    );
    // Additive only: the file is still served.
    assert!(
        output.output.contains("2\tgamma"),
        "read must still return the current bytes: {}",
        output.output
    );
}

#[tokio::test]
async fn read_drift_notice_counts_separate_hunks() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("hunks.txt");
    let original: String = (1..=20).map(|n| format!("line {n}\n")).collect();
    std::fs::write(&path, &original).expect("write sample file");

    let tool = ReadTool::new();
    tool.execute(
        json!({"file_path": "hunks.txt"}),
        make_ctx(temp.path().to_path_buf()),
    )
    .await
    .expect("first read");

    let moved = original
        .replace("line 1\n", "first changed\n")
        .replace("line 20\n", "last changed\n");
    std::fs::write(&path, moved).expect("sibling change");

    let output = tool
        .execute(
            json!({"file_path": "hunks.txt"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("second read must still succeed");

    assert!(
        output.output.contains("2 hunk"),
        "two distant changes are two hunks: {}",
        output.output
    );
}

#[tokio::test]
async fn read_has_no_drift_notice_when_the_file_did_not_move() {
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("stable.txt");
    std::fs::write(&path, "one\ntwo\n").expect("write sample file");

    let tool = ReadTool::new();
    tool.execute(
        json!({"file_path": "stable.txt"}),
        make_ctx(temp.path().to_path_buf()),
    )
    .await
    .expect("first read");
    let output = tool
        .execute(
            json!({"file_path": "stable.txt"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("second read");

    assert!(
        !output.output.contains("changed on disk"),
        "an unmoved file must produce no drift notice: {}",
        output.output
    );
    assert!(
        output.output.starts_with("    1\tone"),
        "output shape must be unchanged when there is no drift: {}",
        output.output
    );
}

fn tiny_bmp_bytes() -> Vec<u8> {
    // 2x2 24-bit BMP, rows padded to 4 bytes.
    let row: [u8; 8] = [0, 0, 255, 0, 255, 0, 0, 0];
    let pixels: Vec<u8> = row.iter().chain(row.iter()).copied().collect();
    let mut out = Vec::new();
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(54 + pixels.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&2i32.to_le_bytes());
    out.extend_from_slice(&2i32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixels.len() as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&pixels);
    out
}

/// #1712: reading a BMP must attach a PNG, never `image/bmp`, which every
/// provider rejects and which used to brick the session.
#[tokio::test]
async fn read_tool_converts_bmp_to_png_image_block() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(temp.path().join("pic.bmp"), tiny_bmp_bytes()).expect("write bmp");

    let output = ReadTool::new()
        .execute(
            json!({"file_path": "pic.bmp"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert_eq!(output.images.len(), 1, "output={:?}", output.output);
    assert_eq!(output.images[0].media_type, "image/png");
    let bytes = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        &output.images[0].data,
    )
    .expect("valid base64");
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(
        output.output.contains("Converted from BMP"),
        "{}",
        output.output
    );
}

/// Garbage behind an image extension produces text only, with a reason.
#[tokio::test]
async fn read_tool_refuses_undecodable_image_without_image_block() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(temp.path().join("fake.png"), b"not really a png").expect("write");

    let output = ReadTool::new()
        .execute(
            json!({"file_path": "fake.png"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(output.images.is_empty());
    assert!(
        output.output.contains("Not sent to the model"),
        "{}",
        output.output
    );
}

#[tokio::test]
async fn read_map_outline_lists_directory_symbols_and_is_stable() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(temp.path().join("src")).expect("mkdir");
    std::fs::write(
        temp.path().join("src/lib.rs"),
        "pub struct Engine {}\n\npub fn run() {}\n",
    )
    .expect("write rust file");
    std::fs::write(temp.path().join("README.md"), "# docs\n").expect("write markdown");

    let tool = ReadTool::new();
    let first = tool
        .execute(
            json!({"file_path": ".", "mode": "outline"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("outline execution should succeed");
    let second = tool
        .execute(
            json!({"file_path": ".", "mode": "outline"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("outline execution should succeed");

    assert_eq!(
        first.output, second.output,
        "an unchanged tree must outline byte-identically"
    );
    assert!(first.output.contains("src/lib.rs"), "{}", first.output);
    assert!(first.output.contains("README.md"), "{}", first.output);
    assert!(first.output.contains("struct Engine:1"), "{}", first.output);
    assert!(first.output.contains("fn run:3"), "{}", first.output);
    assert!(
        !first.output.contains("pub struct Engine {}"),
        "outline must never carry file bodies: {}",
        first.output
    );
}

#[tokio::test]
async fn read_map_outline_respects_the_character_cap() {
    let temp = tempfile::tempdir().expect("tempdir");
    for i in 0..40 {
        std::fs::write(
            temp.path().join(format!("f{i:02}.rs")),
            "pub fn alpha() {}\npub fn beta() {}\n",
        )
        .expect("write rust file");
    }

    let output = ReadTool::new()
        .execute(
            json!({"file_path": ".", "mode": "outline", "max_chars": 300}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("outline execution should succeed");

    assert!(
        output.output.contains("character cap 300 reached"),
        "cap must be announced: {}",
        output.output
    );
    assert!(
        output.output.chars().count() <= 300 + 200,
        "cap must bound the outline ({} chars)",
        output.output.chars().count()
    );
    assert!(
        !output.output.contains("f39.rs"),
        "the cap must stop the listing: {}",
        output.output
    );
}

#[tokio::test]
async fn read_map_outline_unknown_path_errors_cleanly() {
    let temp = tempfile::tempdir().expect("tempdir");
    let err = ReadTool::new()
        .execute(
            json!({"file_path": "missing-dir", "mode": "outline"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect_err("a missing path must error");
    assert!(
        err.to_string().contains("File not found: missing-dir"),
        "{err}"
    );
}

#[tokio::test]
async fn read_map_outline_does_not_replace_the_default_read() {
    let temp = tempfile::tempdir().expect("tempdir");
    std::fs::write(temp.path().join("sample.txt"), "one\ntwo\n").expect("write sample file");

    let output = ReadTool::new()
        .execute(
            json!({"file_path": "sample.txt"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("read execution should succeed");

    assert!(output.output.contains("1\tone"), "{}", output.output);
    assert!(
        !output.output.contains("(2 lines)") && !output.output.contains("symbols only"),
        "a plain read must stay a plain read: {}",
        output.output
    );
}

#[tokio::test]
async fn read_map_outline_does_not_record_a_read_baseline() {
    // An outline is navigation, not bytes. Recording it would make a later
    // `write` compare-and-swap against content the model never saw.
    let temp = tempfile::tempdir().expect("tempdir");
    let path = temp.path().join("lib.rs");
    std::fs::write(&path, "pub fn run() {}\n").expect("write rust file");

    ReadTool::new()
        .execute(
            json!({"file_path": "lib.rs", "mode": "outline"}),
            make_ctx(temp.path().to_path_buf()),
        )
        .await
        .expect("outline execution should succeed");

    assert!(
        crate::tool::file_tracker::last_read("test-session", &path).is_none(),
        "outline must not seed the compare-and-swap baseline"
    );
}
