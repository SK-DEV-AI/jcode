use super::*;

#[test]
fn compaction_running_tool_status_is_reassuring_at_80_cols() {
    let _lock = viewport_snapshot_test_lock();
    let state = TestState {
        status: ProcessingStatus::RunningTool("Compacting context".to_string()),
        ..Default::default()
    };
    let backend = ratatui::backend::TestBackend::new(80, 1);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    terminal
        .draw(|frame| crate::tui::ui::input_ui::draw_status(frame, &state, frame.area(), 0))
        .unwrap();
    let text = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect::<String>();
    assert!(
        text.contains("Compacting context"),
        "compaction status missing at 80 cols: {text:?}"
    );
    assert!(
        text.contains("session continues after"),
        "reassuring continuation text missing (old code renders a bare spinner): {text:?}"
    );
}

#[test]
fn compaction_progress_notice_is_honest_at_80_cols() {
    let notice = "Compacting context — summarizing older messages; session continues after (7s)".to_string();

    let state = TestState {
        status_notice: Some(notice.clone()),
        ..Default::default()
    };
    let backend = ratatui::backend::TestBackend::new(80, 1);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();
    terminal
        .draw(|frame| {
            crate::tui::ui::input_ui::draw_notification(frame, &state, frame.area())
        })
        .unwrap();
    let text: String = terminal
        .backend()
        .buffer()
        .content
        .iter()
        .map(|c| c.symbol())
        .collect();
    assert!(
        text.contains("Compacting context"),
        "notice not visible at 80 cols: {text:?}"
    );
    assert!(
        text.contains("session continues after"),
        "continuation text clipped at 80 cols: {text:?}"
    );
}
