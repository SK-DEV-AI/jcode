use super::*;
use crate::tui::ui::viewport::{take_prefix_to_width, take_suffix_to_width};

#[test]
fn test_render_rounded_box_sides_aligned() {
    let content = vec![
        Line::from("short"),
        Line::from("a longer line of text here"),
        Line::from("mid"),
    ];
    let style = Style::default();
    let lines = render_rounded_box("title", content, 40, style);
    assert!(lines.len() >= 5);
    let top_width = lines[0].width();
    let bottom_width = lines[lines.len() - 1].width();
    assert_eq!(
        top_width, bottom_width,
        "top and bottom borders must be same width: top={}, bottom={}",
        top_width, bottom_width
    );
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(
            line.width(),
            top_width,
            "line {} has width {} but expected {} (content: {:?})",
            i,
            line.width(),
            top_width,
            line.spans
                .iter()
                .map(|s| s.content.as_ref())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn test_render_rounded_box_emoji_title_aligned() {
    let content = vec![
        Line::from("memory content line one"),
        Line::from("memory content line two"),
    ];
    let style = Style::default();
    let lines = render_rounded_box("🧠 recalled 2 memories", content, 50, style);
    assert!(lines.len() >= 4);
    let top_width = lines[0].width();
    let bottom_width = lines[lines.len() - 1].width();
    assert_eq!(
        top_width, bottom_width,
        "emoji title: top={}, bottom={}",
        top_width, bottom_width
    );
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(
            line.width(),
            top_width,
            "emoji title: line {} width {} != expected {}",
            i,
            line.width(),
            top_width
        );
    }
}

#[test]
fn test_render_rounded_box_long_title_keeps_body_width_in_sync() {
    let content = vec![Line::from("tiny")];
    let style = Style::default();
    let lines = render_rounded_box("✓ bg bash completed · 6150794bik", content, 24, style);

    assert!(lines.len() >= 3);
    let top_width = lines[0].width();
    assert_eq!(top_width, 24, "box should respect max width");
    for (i, line) in lines.iter().enumerate() {
        assert_eq!(
            line.width(),
            top_width,
            "long title: line {} width {} != expected {}",
            i,
            line.width(),
            top_width
        );
    }
}

#[test]
fn test_render_direct_message_as_compact_agent_row() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("DM from fox", "Can you take parser tests?");

    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered, vec!["🦊 Can you take parser tests?"]);
    assert!(
        rendered
            .iter()
            .all(|line| !line.contains('│') && !line.contains('✉')),
        "direct messages should render without rails or type icons: {:?}",
        rendered
    );
}

#[test]
fn test_render_swarm_message_matches_exact_compact_snapshot() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("Task · sheep", "Implement compaction asymptotic fixes");

    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(
        rendered,
        vec!["🐑 Implement compaction asymptotic fixes".to_string()]
    );
}

#[test]
fn test_render_swarm_await_as_compact_rail_free_summary() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("🐝 Swarm await", "✓ 2/2");

    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered, vec!["🐝 ✓ 2/2"]);
    assert!(rendered.iter().all(|line| !line.contains('│')));
}

#[test]
fn test_render_swarm_await_wake_message_as_compact_rail_free_summary() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::background_task(
        "🐝 **Swarm await finished**\n\nAll members done. All 1 members are done: sabertooth\n\nMember statuses:\n  ✓ sabertooth (completed)\n\nCompletion reports:\n\n--- sabertooth (completed) ---\nAwait UI demo complete."
            .to_string(),
    );

    let lines = render_background_task_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered, vec!["🐝 ✓ 1/1"]);
    assert!(rendered.iter().all(|line| !line.contains('│')));
    assert!(!rendered.join("\n").contains("sabertooth"));
}

#[test]
fn test_render_swarm_message_trims_extra_newlines() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("Broadcast · coordinator", "\n\nPlan updated\n\n");

    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered, vec!["💫 📣 Plan updated"]);
    assert!(rendered.iter().all(|line| !line.contains('│')));
}

#[test]
fn test_render_channel_and_shared_context_as_compact_agent_rows() {
    crate::tui::markdown::set_center_code_blocks(false);

    let channel = DisplayMessage::swarm("#dev · fox", "Can someone review this?");
    let context = DisplayMessage::swarm("Shared context · fox", "branch = feature/auth");

    let channel_lines = render_swarm_message(&channel, 80, crate::config::DiffDisplayMode::Off)
        .iter()
        .map(extract_line_text)
        .collect::<Vec<_>>();
    let context_lines = render_swarm_message(&context, 80, crate::config::DiffDisplayMode::Off)
        .iter()
        .map(extract_line_text)
        .collect::<Vec<_>>();

    assert_eq!(channel_lines, vec!["🦊 #dev · Can someone review this?"]);
    assert_eq!(context_lines, vec!["🦊 🧠 branch · feature/auth"]);
}

#[test]
fn test_render_file_activity_as_collapsible_compact_row() {
    crate::tui::markdown::set_center_code_blocks(false);
    let content = jcode_tui_messages::encode_collapsible_swarm_content(
        "src/auth.rs · modified",
        "```text\n-old\n+new\n```",
    );
    let msg = DisplayMessage::swarm("File activity · fox", content);

    let rendered = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off)
        .iter()
        .map(extract_line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["🦊 ✎ src/auth.rs · modified  ▸ diff"]);
    assert!(rendered.iter().all(|line| !line.contains('│')));
}

#[test]
fn test_render_file_conflict_places_warning_before_agent() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("File conflict · fox", "src/auth.rs · concurrent edits");

    let rendered = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off)
        .iter()
        .map(extract_line_text)
        .collect::<Vec<_>>();

    assert_eq!(rendered, vec!["⚠ 🦊 src/auth.rs · concurrent edits"]);
}

#[test]
fn test_render_swarm_message_uses_agent_emoji_for_assignments() {
    crate::tui::markdown::set_center_code_blocks(false);
    let msg = DisplayMessage::swarm("Task · sheep", "Implement compaction asymptotic fixes");

    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered, vec!["🐑 Implement compaction asymptotic fixes"]);
}

#[test]
fn test_render_swarm_message_centered_mode_left_aligns_with_shared_padding() {
    let saved = crate::tui::markdown::center_code_blocks();
    crate::tui::markdown::set_center_code_blocks(true);

    let msg = DisplayMessage::swarm("Plan · sheep", "4 items · v1");
    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert_eq!(rendered.len(), 1, "expected one compact plan row");

    let header_pad = rendered[0].chars().take_while(|c| *c == ' ').count();
    assert!(
        header_pad > 0,
        "centered swarm header should be padded: {rendered:?}"
    );
    assert_eq!(rendered[0].trim_start(), "🐝 Plan · 4 items · v1");
    assert!(!rendered[0].contains('│'));
    for line in &lines {
        assert_eq!(
            line.alignment,
            Some(ratatui::layout::Alignment::Left),
            "centered swarm lines should be left-aligned after padding"
        );
    }

    crate::tui::markdown::set_center_code_blocks(saved);
}

#[test]
fn test_render_swarm_message_centered_mode_keeps_task_icon_and_padding() {
    let saved = crate::tui::markdown::center_code_blocks();
    crate::tui::markdown::set_center_code_blocks(true);

    let msg = DisplayMessage::swarm("Task · sheep", "Implement compaction asymptotic fixes");
    let lines = render_swarm_message(&msg, 80, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert!(
        rendered[0].starts_with(' '),
        "centered task header should be padded: {rendered:?}"
    );
    assert_eq!(
        rendered[0].trim_start(),
        "🐑 Implement compaction asymptotic fixes"
    );

    crate::tui::markdown::set_center_code_blocks(saved);
}

#[test]
fn test_render_swarm_message_centered_mode_keeps_file_activity_preview_centered_when_diff_wraps() {
    let saved = crate::tui::markdown::center_code_blocks();
    crate::tui::markdown::set_center_code_blocks(true);

    let msg = DisplayMessage::swarm(
        "File activity · rose",
        "`…/jcode/src/server/comm_sync.rs`

Modified via apply_patch

```text
331-             persist_swarm_state_for(&swarm_id, swarm_state.clone()).await;
331+             persist_swarm_state_for(&swarm_id, swarm_state).await;
```",
    );

    let lines = render_swarm_message(&msg, 120, crate::config::DiffDisplayMode::Off);
    let collapsed: Vec<String> = lines.iter().map(extract_line_text).collect();
    assert_eq!(
        collapsed.len(),
        1,
        "plain multi-line swarm content must render as one row by default: {collapsed:?}"
    );
    assert!(
        !collapsed[0].contains("persist_swarm_state_for"),
        "collapsed row must not dump the diff: {collapsed:?}"
    );

    let expanded_content = jcode_tui_messages::toggle_collapsible_swarm_content(
        &jcode_tui_messages::collapse_long_swarm_content(&msg.content),
    )
    .expect("toggle");
    let msg = DisplayMessage::swarm("File activity · rose", expanded_content);
    let lines = render_swarm_message(&msg, 120, crate::config::DiffDisplayMode::Off);
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();
    let first_pad = rendered[0].chars().take_while(|c| *c == ' ').count();
    assert!(
        first_pad >= 8,
        "centered file activity notification should preserve a visible left gutter: {rendered:?}"
    );
    assert!(
        rendered
            .iter()
            .all(|line| line.is_empty() || line.starts_with(&" ".repeat(first_pad))),
        "wrapped file activity preview should keep one shared left pad: {rendered:?}"
    );
    assert!(
        rendered
            .iter()
            .any(|line| line.contains("persist_swarm_state_for")),
        "expected diff preview to remain visible after wrapping: {rendered:?}"
    );

    crate::tui::markdown::set_center_code_blocks(saved);
}

#[test]
fn test_truncate_line_to_width_uses_display_width() {
    let line = Line::from(Span::raw("🧠 hello world"));
    let truncated = truncate_line_to_width(&line, 8);
    let w = truncated.width();
    assert!(w <= 8, "truncated line display width {} should be <= 8", w);
}

#[test]
fn test_render_memory_tiles_uses_variable_box_widths() {
    let mut tiles = group_into_tiles(vec![
        (
            "preference".to_string(),
            "The user wants the mobile experience to be beautiful, animated, and performant."
                .to_string(),
        ),
        (
            "preference".to_string(),
            "User wants a release cut after testing is complete.".to_string(),
        ),
        ("fact".to_string(), "Jeremy".to_string()),
    ]);
    let border_style = Style::default();
    let text_style = Style::default();

    let preference = tiles.remove(0);
    let fact = tiles.remove(0);

    let preference_plan = choose_memory_tile_span(&preference, 20, 2, 2, border_style, text_style)
        .expect("preference span plan");
    let fact_plan =
        choose_memory_tile_span(&fact, 20, 2, 2, border_style, text_style).expect("fact span plan");
    let preference_width = preference_plan.0.width;
    let fact_width = fact_plan.0.width;
    let narrow_preference = plan_memory_tile(&preference, 20, border_style, text_style)
        .expect("narrow preference plan");
    let chosen_preference = preference_plan.0;

    assert!(
        chosen_preference.height <= narrow_preference.height,
        "expected chosen preference width to be at least as space-efficient as the minimum width: chosen_width={}, chosen_height={}, narrow_height={}",
        preference_width,
        chosen_preference.height,
        narrow_preference.height
    );
    assert!(
        preference_width >= fact_width,
        "expected long preference content to not choose a narrower box than fact: pref={}, fact={}",
        preference_width,
        fact_width
    );
}

#[test]
fn test_render_memory_tiles_allows_boxes_below_other_boxes() {
    let tiles = group_into_tiles(vec![
        (
            "preference".to_string(),
            "The mobile experience should be beautiful, animated, and performant.".to_string(),
        ),
        (
            "preference".to_string(),
            "User prefers quick verification that jcode is up-to-date.".to_string(),
        ),
        ("fact".to_string(), "Jeremy".to_string()),
        (
            "entity".to_string(),
            "Star is a named source providing product strategy input.".to_string(),
        ),
        (
            "correction".to_string(),
            "Assistant incorrectly said it had no memory hits despite existing memories."
                .to_string(),
        ),
    ]);

    let lines = render_memory_tiles(
        &tiles,
        120,
        Style::default(),
        Style::default(),
        Some(Line::from("🧠 recalled 5 memories")),
    );
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    let correction_idx = rendered
        .iter()
        .position(|line| line.contains(" correction "))
        .expect("correction box present");

    assert!(
        correction_idx > 0,
        "expected correction box to render below first row: {:?}",
        rendered
    );
    assert!(
        rendered
            .iter()
            .skip(1)
            .any(|line| line.contains(" correction ")),
        "expected at least one box to appear on a later visual row: {:?}",
        rendered
    );
}

#[test]
fn test_render_memory_tiles_uses_full_row_width_for_stable_alignment() {
    let tiles = group_into_tiles(vec![
            (
                "fact".to_string(),
                "home.html has a new \"Final Oral Test\" link under Scripts · Memorization"
                    .to_string(),
            ),
            (
                "preference".to_string(),
                "User wants unprofessional demo/chat messages removed or replaced with professional wording for demos."
                    .to_string(),
            ),
            ("entity".to_string(), "User account name is `jeremy`.".to_string()),
            ("note".to_string(), "The number 42".to_string()),
        ]);

    let lines = render_memory_tiles(
        &tiles,
        96,
        Style::default(),
        Style::default(),
        Some(Line::from("🧠 recalled 4 memories")),
    );
    let rendered: Vec<String> = lines.iter().skip(1).map(extract_line_text).collect();

    assert!(
        rendered
            .iter()
            .all(|line| unicode_width::UnicodeWidthStr::width(line.as_str()) == 96),
        "expected each rendered memory row to fill full layout width for stable centering: {:?}",
        rendered
    );
}

#[test]
fn test_parse_memory_display_entries_extracts_updated_at_metadata() {
    let ts = (chrono::Utc::now() - chrono::Duration::hours(2)).to_rfc3339();
    let content = format!(
        "# Memory\n\n## Facts\n1. The build is green\n<!-- updated_at: {} -->\n",
        ts
    );

    let entries = parse_memory_display_entries(&content);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].0, "Facts");
    assert_eq!(entries[0].1.content, "The build is green");
    assert!(entries[0].1.updated_at.is_some());
}

#[test]
fn test_render_memory_tiles_shows_updated_age_line() {
    let tiles = group_into_tiles(vec![(
        "fact".to_string(),
        MemoryTileItem {
            content: "The build is green".to_string(),
            updated_at: Some(chrono::Utc::now() - chrono::Duration::hours(2)),
        },
    )]);

    let lines = render_memory_tiles(
        &tiles,
        60,
        Style::default(),
        Style::default(),
        Some(Line::from("🧠 recalled 1 memory")),
    );
    let rendered: Vec<String> = lines.iter().map(extract_line_text).collect();

    assert!(rendered.iter().any(|line| line.contains("updated 2h ago")));
}

#[test]
fn test_render_memory_tiles_do_not_use_background_tint() {
    let tiles = group_into_tiles(vec![(
        "fact".to_string(),
        MemoryTileItem {
            content: "The build is green".to_string(),
            updated_at: Some(chrono::Utc::now() - chrono::Duration::hours(2)),
        },
    )]);

    let lines = render_memory_tiles(
        &tiles,
        60,
        Style::default(),
        Style::default(),
        Some(Line::from("🧠 recalled 1 memory")),
    );

    assert!(
        lines
            .iter()
            .skip(1)
            .flat_map(|line| line.spans.iter())
            .all(|span| span.style.bg.is_none())
    );
}

#[test]
fn test_plan_memory_tile_wraps_long_updated_age_line() {
    let tiles = group_into_tiles(vec![(
        "fact".to_string(),
        MemoryTileItem {
            content: "The build is green".to_string(),
            updated_at: Some(chrono::Utc::now() - chrono::Duration::days(400)),
        },
    )]);

    let plan = plan_memory_tile(&tiles[0], 20, Style::default(), Style::default())
        .expect("memory tile plan");

    assert!(
        plan.lines.iter().all(|line| line.width() == 20),
        "expected wrapped updated-at lines to preserve tile width: {:?}",
        plan.lines.iter().map(extract_line_text).collect::<Vec<_>>()
    );
}

#[test]
fn test_plan_memory_tile_truncates_long_category_title() {
    let tiles = group_into_tiles(vec![(
        "this category title is unexpectedly very long".to_string(),
        "The build is green".to_string(),
    )]);

    let plan = plan_memory_tile(&tiles[0], 20, Style::default(), Style::default())
        .expect("memory tile plan");

    assert!(
        plan.lines.iter().all(|line| line.width() == 20),
        "expected long category titles to be truncated to tile width: {:?}",
        plan.lines.iter().map(extract_line_text).collect::<Vec<_>>()
    );
}

/// Light-theme adaptation: rendering a full frame and adapting it for a light
/// background must leave every non-Reset foreground readable against its
/// (possibly Reset = white) background. This exercises the same buffer-level
/// hook `ui::draw` applies, but with an explicit mode so it cannot race other
/// tests through the process-global theme mode.
#[test]
fn test_light_theme_adapted_frame_has_readable_contrast() {
    fn channel_lum(c: ratatui::style::Color) -> Option<f32> {
        let (r, g, b) = match c {
            ratatui::style::Color::Rgb(r, g, b) => (r, g, b),
            ratatui::style::Color::Indexed(n) => crate::tui::color_support::indexed_to_rgb(n),
            _ => return None,
        };
        // Perceived luminance approximation.
        Some((0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0)
    }

    let messages = vec![
        DisplayMessage {
            role: "user".into(),
            content: "hello there".into(),
            tool_calls: vec![],
            duration_secs: None,
            title: None,
            tool_data: None,
        },
        DisplayMessage {
            role: "assistant".into(),
            content: "hi! *bold* and `code`".into(),
            tool_calls: vec![],
            duration_secs: None,
            title: None,
            tool_data: None,
        },
    ];
    let state = TestState {
        display_messages: messages,
        input: "next question".into(),
        ..Default::default()
    };

    let backend = ratatui::backend::TestBackend::new(80, 24);
    let mut terminal = ratatui::Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| {
            crate::tui::ui::draw(frame, &state);
            jcode_tui_style::theme_mode::adapt_buffer(
                frame.buffer_mut(),
                jcode_tui_style::ThemeMode::Light,
            );
        })
        .expect("draw");

    let buffer = terminal.backend().buffer();
    let mut checked = 0usize;
    for cell in buffer.content.iter() {
        if cell.symbol().trim().is_empty() {
            continue;
        }
        let Some(fg_lum) = channel_lum(cell.fg) else {
            continue;
        };
        // Reset bg on a light terminal is near-white (lum ~1.0).
        let bg_lum = channel_lum(cell.bg).unwrap_or(1.0);
        assert!(
            (fg_lum - bg_lum).abs() > 0.2,
            "unreadable cell {:?} fg={:?} bg={:?} (fg_lum={fg_lum:.2} bg_lum={bg_lum:.2})",
            cell.symbol(),
            cell.fg,
            cell.bg,
        );
        checked += 1;
    }
    assert!(
        checked > 20,
        "expected to verify a meaningful number of glyph cells, got {checked}"
    );
}

/// End-to-end proof that `[display.colors]` reaches a real rendered frame.
///
/// The unit tests in `jcode-tui-style` cover the substitution in isolation, but
/// the thing a user actually cares about is whether configuring a color changes
/// what the TUI paints. This renders a real frame through `ui::draw`, so it also
/// guards the hook's presence and its ordering relative to the light/dark pass.
#[test]
fn test_configured_palette_recolors_a_real_rendered_frame() {
    fn render() -> ratatui::buffer::Buffer {
        let messages = vec![
            DisplayMessage {
                role: "user".into(),
                content: "hello there".into(),
                tool_calls: vec![],
                duration_secs: None,
                title: None,
                tool_data: None,
            },
            DisplayMessage {
                role: "assistant".into(),
                content: "hi! *bold* and `code`".into(),
                tool_calls: vec![],
                duration_secs: None,
                title: None,
                tool_data: None,
            },
        ];
        let state = TestState {
            display_messages: messages,
            input: "next question".into(),
            ..Default::default()
        };
        let backend = ratatui::backend::TestBackend::new(80, 24);
        let mut terminal = ratatui::Terminal::new(backend).expect("test terminal");
        terminal
            .draw(|frame| crate::tui::ui::draw(frame, &state))
            .expect("draw");
        terminal.backend().buffer().clone()
    }

    // The palette is process-global, so always restore it, even on failure.
    struct Restore;
    impl Drop for Restore {
        fn drop(&mut self) {
            jcode_tui_style::set_palette(jcode_tui_style::Palette::default());
        }
    }
    let _restore = Restore;

    jcode_tui_style::set_palette(jcode_tui_style::Palette::default());
    let baseline = render();

    // Recolor the user role to a color nothing in the default palette is near.
    let mut palette = jcode_tui_style::Palette::default();
    palette.set(jcode_tui_style::Role::User, (250, 40, 200));
    jcode_tui_style::set_palette(palette);
    let configured = render();

    assert_ne!(
        baseline
            .content
            .iter()
            .map(|cell| cell.fg)
            .collect::<Vec<_>>(),
        configured
            .content
            .iter()
            .map(|cell| cell.fg)
            .collect::<Vec<_>>(),
        "configuring a color role should change the rendered frame"
    );

    // Text content must be untouched: this is a recolor, not a relayout.
    let text_of = |buffer: &ratatui::buffer::Buffer| {
        buffer
            .content
            .iter()
            .map(|cell| cell.symbol().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        text_of(&baseline),
        text_of(&configured),
        "recoloring must not change any rendered text"
    );

    // And the default palette must render identically to no palette at all,
    // which is what keeps existing users' terminals looking the same.
    jcode_tui_style::set_palette(jcode_tui_style::Palette::default());
    assert_eq!(
        baseline,
        render(),
        "the default palette must be a no-op on the rendered frame"
    );
}

/// Repro for the user-reported "everything renders on one long horizontal
/// line and gets clipped" bug (screenshot 2026-10-27, 203x45 terminal).
///
/// The transcript contained a bullet whose lazy continuation paragraph was
/// ~290 columns wide while the pane is 203. Every prepared line must fit the
/// pane width.
#[test]
fn repro_long_markdown_continuation_stays_within_pane_width() {
    let _lock = viewport_snapshot_test_lock();
    let long = "Code anchors for the harness agent: tools.rs:5 MAX_TOOL_OUTPUT_CHARS_FOR_HISTORY = 512*1024, compaction.rs:1065, turn_execution.rs:1599 TurnTokenUsage, kv_cache_monitor.rs, plus proxy handler.go/usage.go/accounts.go changes (account name + credit in [USAGE], per-model counters, quota-aware Acquire).";
    let body_text = format!(
        "Done. Hand-off kit at ~/session-root/work/cc2-cost/:\n\n- Calibration honesty: model vs ledger scale 1.00 (5.1 h) / 0.96 (17 h).\n\n  {long}\n\n- Real prompt distribution (median 88.9k, p90 182k, max 386k) replayed through caps: 80k = -27%, 60k = -36%.\n"
    );
    let state = TestState {
        display_messages: vec![DisplayMessage::assistant(body_text)],
        messages_version: 1,
        ..Default::default()
    };
    for width in [80u16, 120, 203] {
        let body = prepare::prepare_body(&state, width, false);
        let widest = body.wrapped_lines.iter().map(|l| l.width()).max().unwrap_or(0);
        eprintln!("width={width} widest={widest}");
        assert!(
            widest <= width as usize,
            "prepared line {widest} columns wide exceeds pane width {width}"
        );
    }
}

/// The user-reported "text renders cut off at the right edge, only
/// horizontally" bug (screenshot 2026-10-27, 203x45 terminal).
///
/// `Paragraph` does not wrap: a prepared row wider than the transcript draw
/// area is clipped mid-word with no ellipsis, which is exactly what the
/// screenshot showed. `draw_messages` asserts that invariant in test builds, so
/// this test exists to feed the renderer every content shape that can widen a
/// row (long prose, an unbreakable token, CJK with no spaces, emoji, a markdown
/// table, a wide code block, tool output, and a long single-line notice) at
/// several widths, centered and not.
#[test]
fn transcript_rows_never_exceed_the_draw_width_for_any_content_shape() {
    let _lock = viewport_snapshot_test_lock();
    let prose = "The compressor keeps the last summary and replays the tail. ".repeat(6);
    let unbreakable = "https://example.invalid/".to_string()
        + &"abcdefghij_".repeat(20)
        + "?q="
        + &"0123456789".repeat(12);
    let cjk = "这是一段没有空格的中文文本用来验证换行是否按显示宽度而不是按字符数量计算".repeat(4);
    let emoji = "🧠🚀🛠️ ".repeat(40);
    let table = "| col | metric | note |\n|---|---|---|\n| beam | 7/9 pass | summarise, extract, format all pass |\n| laguna | 118B MoE | 8B active, 256K context, agentic coding |\n";
    let code = format!("```rust\nfn wide() {{ let s = \"{}\"; }}\n```", "x".repeat(240));
    let assistant = format!(
        "# Report\n\n{prose}\n\n- bullet with a long tail: {unbreakable}\n\n{cjk}\n\n{emoji}\n\n{table}\n\n{code}\n\nClosing paragraph {prose}\n"
    );
    let tool = DisplayMessage::tool(
        format!("{unbreakable}\n{}", "0123456789 ".repeat(40)),
        crate::message::ToolCall {
            id: "wide-tool-output".into(),
            name: "bash".into(),
            input: serde_json::json!({"command": "ls"}),
            intent: Some("list".into()),
            thought_signature: None,
        },
    );

    for width in [80u16, 120, 203] {
        for centered_mode in [false, true] {
            let state = TestState {
                display_messages: vec![
                    DisplayMessage::user(unbreakable.clone()),
                    DisplayMessage::assistant(assistant.clone()),
                    tool.clone(),
                    DisplayMessage::system(format!("status update {emoji}{cjk}")),
                ],
                messages_version: u64::from(width) * 7 + u64::from(centered_mode),
                centered_mode,
                suppress_info_widgets: true,
                ..Default::default()
            };
            clear_test_render_state_for_tests();
            let mut terminal =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, 45))
                    .expect("terminal");
            // `draw_messages` asserts every visible row fits the draw width in
            // test builds; a clip shows up here as a panic naming the row.
            terminal
                .draw(|frame| draw(frame, &state))
                .unwrap_or_else(|err| {
                    panic!("width={width} centered={centered_mode}: draw failed: {err}")
                });
        }
    }
}

/// The live daemon logged 886 `[tui/transcript-width]` mismatches on 2026-10-29,
/// with a prepared row as wide as 181 columns drawn into an 82-column transcript
/// (delta 99). Static analysis refuted every in-frame geometry branch, so the
/// remaining suspect is cross-frame state: a prepared frame (or the scrollbar
/// hysteresis that picks the prepare width) carried over a terminal resize.
///
/// `draw_messages` asserts in test builds that every visible row fits the draw
/// width, so a stale frame served after a resize panics right here. Each case
/// draws the SAME state twice through one terminal whose size changes between
/// the frames, which is the only shape the single-geometry invariant test above
/// cannot reach.
#[test]
fn transcript_rows_fit_after_a_terminal_resize_between_frames() {
    let _lock = viewport_snapshot_test_lock();
    let prose = "The compressor keeps the last summary and replays the tail. ".repeat(6);
    let unbreakable = "https://example.invalid/".to_string()
        + &"abcdefghij_".repeat(20)
        + "?q="
        + &"0123456789".repeat(12);
    // The two shapes named in the live log: a padded "Health" row (181 wide) and
    // a masked swarm/footer line (202 wide) rendered into a 201-column area.
    let health_table = "| component | status | notes |\n|---|---|---|\n| Health | ok | padded wide table row that the log showed at 181 columns wide |\n";
    let swarm_line = format!("[ok] {}", "swarm lane progress row ".repeat(10));
    let tool = DisplayMessage::tool(
        format!("{health_table}\n{unbreakable}\n{}", "0123456789 ".repeat(40)),
        crate::message::ToolCall {
            id: "resize-width-tool-output".into(),
            name: "bash".into(),
            input: serde_json::json!({"command": "ls"}),
            intent: Some("list".into()),
            thought_signature: None,
        },
    );

    for (first, second) in [(203u16, 82u16), (82, 203), (120, 82), (203, 100)] {
        for centered_mode in [false, true] {
            let state = TestState {
                display_messages: vec![
                    DisplayMessage::user(unbreakable.clone()),
                    DisplayMessage::assistant(format!(
                        "# Report\n\n{prose}\n\n- bullet: {unbreakable}\n\n{health_table}\n\n{swarm_line}\n\n{prose}"
                    )),
                    tool.clone(),
                    DisplayMessage::system(swarm_line.clone()),
                ],
                messages_version: 7,
                centered_mode,
                suppress_info_widgets: true,
                ..Default::default()
            };
            clear_test_render_state_for_tests();
            let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(first, 45))
                .expect("terminal");
            terminal
                .draw(|frame| draw(frame, &state))
                .unwrap_or_else(|err| {
                    panic!("first frame {first}x45 centered={centered_mode}: draw failed: {err}")
                });
            terminal.backend_mut().resize(second, 45);
            terminal.autoresize().expect("autoresize after resize");
            terminal
                .draw(|frame| draw(frame, &state))
                .unwrap_or_else(|err| {
                    panic!(
                        "after resize {first}->{second} centered={centered_mode}: draw failed: {err}"
                    )
                });
        }
    }
}

/// The sticky "previous prompt" preview slices a prompt into a head and a tail.
/// It used to slice by char count, so a CJK prompt (two columns per char)
/// produced a line roughly twice the pane width, which `Paragraph` clipped at
/// the right edge with no ellipsis.
#[test]
fn prompt_preview_slices_measure_display_columns_not_chars() {
    let cjk = "这是一段没有空格的中文文本用来验证换行是否按显示宽度而不是按字符数量计算";
    let head = take_prefix_to_width(cjk, 10);
    assert!(head.chars().count() <= 5, "head={head:?}");
    assert!(unicode_width::UnicodeWidthStr::width(head.as_str()) <= 10);

    let tail = take_suffix_to_width(cjk, 10);
    assert!(tail.chars().count() <= 5, "tail={tail:?}");
    assert!(unicode_width::UnicodeWidthStr::width(tail.as_str()) <= 10);
    assert!(cjk.ends_with(&tail), "tail must be a real suffix: {tail:?}");

    let emoji = "🧠🚀🛠️🚀🧠🚀";
    assert!(unicode_width::UnicodeWidthStr::width(take_prefix_to_width(emoji, 3).as_str()) <= 3);
    assert!(unicode_width::UnicodeWidthStr::width(take_suffix_to_width(emoji, 3).as_str()) <= 3);

    // ASCII still behaves like a plain char slice.
    assert_eq!(take_prefix_to_width("abcdef", 3), "abc");
    assert_eq!(take_suffix_to_width("abcdef", 3), "def");
    // Zero-width chars never consume budget and never straddle the limit.
    assert_eq!(take_prefix_to_width("a\u{200b}b", 2), "a\u{200b}b");
}
