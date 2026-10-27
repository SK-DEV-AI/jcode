use super::*;

#[test]
fn info_shaped_multiline_system_notice_keeps_every_source_line() {
    let content = "Version: 0.99.385-dev\nSession: foo (12345678)\nDuration: 5m (3 turns)\nTokens: up100 down200\nTerminal: 80x24\nCWD: /tmp\nFeatures: memory=on, swarm=off";
    let msg = DisplayMessage::system(content);
    // title is None by default for system messages, matching the /info builder.
    assert!(msg.title.is_none());
    let source_lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    for width in [80_u16, 203] {
        let lines = crate::tui::ui::render_system_message(&msg, width, crate::config::DiffDisplayMode::Off);
        assert!(!lines.is_empty(), "empty render at width {width}");
        for line in &lines {
            assert!(
                line.width() <= width as usize,
                "row overflowed at width {width}: {:?}",
                line
            );
        }
        assert!(
            lines.len() >= source_lines.len(),
            "/info collapsed/truncated at width {width}: got {} rows, want >= {}",
            lines.len(),
            source_lines.len()
        );
        let rendered: String = lines
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !rendered.contains('…'),
            "ellipsis dropped content at width {width}:\n{rendered}"
        );
        for src in &source_lines {
            let key = src.split_whitespace().next().unwrap_or(src.trim());
            assert!(
                rendered.contains(key),
                "dropped content {key:?} at width {width}:\n{rendered}"
            );
        }
    }
}

#[test]
fn single_line_notice_stays_one_row() {
    let msg = DisplayMessage::system("An ordinary status notice that should never wrap even in a narrow terminal.");
    for width in [10_u16, 30, 80] {
        let lines = crate::tui::ui::render_system_message(&msg, width, crate::config::DiffDisplayMode::Off);
        assert_eq!(lines.len(), 1, "expected one row at width {width}");
        assert!(lines[0].width() <= width as usize);
    }
}
