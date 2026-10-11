/// T-N1 clearing-coupled bank warning: gate tests.
///
/// Design (see REPORT.md): the warning fires once per turn when the
/// clearing journal records "tool-result clearing" entries totalling at
/// least [`App::CLEARING_BANK_WARN_MIN_CHARS`] cleared chars since the turn
/// started (the O1 200-char floor is per-result noise, never warn-worthy).
/// Covered turns stay silent; so do turns below threshold.
///
/// Lock discipline: tests hold `lock_test_env` (env-var + journal
/// serialization, never nested inside another hold) exactly like the
/// neighboring suite tests, so no new lock-ordering is introduced. Each
/// test clears the process-global journal before and after itself; the
/// opt-out test additionally restores the env var + config cache.
/// Below threshold: a single small clear must not warn.
#[test]
fn clearing_bank_warning_stays_silent_below_threshold() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 500ch 1c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_none(),
        "500 cleared chars is below the warn threshold: no warning owed"
    );
    assert!(
        !app.display_messages()
            .iter()
            .any(|m| m.content.contains("offloaded this turn")),
        "transcript must stay clean below threshold"
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Above threshold: summed clears across results trip the warning once.
#[test]
fn clearing_bank_warning_fires_once_above_threshold() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 3000ch 2c -> offload");
    crate::cache_invalidation::record("tool-result clearing", "bash/t2 3000ch 2c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_some(),
        "6000 cleared chars must trip the warning"
    );
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1, "exactly one warning card, got: {warned:?}");
    let body = &warned[0].content;
    assert!(body.contains("6,000"), "warn names the cleared volume, got: {body}");
    assert!(
        body.contains("Largest single result: read/t1 (3,000 chars)"),
        "warn names the top contributor (tie at 3000+3000: earliest wins), got: {body}"
    );
    assert!(
        body.contains("/memory") || body.contains("remember"),
        "warn tells the user what to do, got: {body}"
    );
    // Second check in the same turn must not duplicate the card.
    crate::cache_invalidation::record("tool-result clearing", "read/t3 9000ch 5c -> offload");
    app.check_clearing_bank_warning(since);
    let warned_again: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(
        warned_again.len(),
        1,
        "one warning per turn even as clearing continues"
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Memory-unexposed wording: sessions without the memory feature get the
/// durable-notes form, never a `remember` instruction they cannot follow.
#[test]
fn clearing_bank_warning_stays_tool_neutral_without_memory() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.memory_enabled = false;
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 9000ch 5c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_some(),
        "warning must still fire without the memory tool"
    );
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1);
    let body = &warned[0].content;
    assert!(
        !body.contains("remember"),
        "tool-neutral form must not name remember, got: {body}"
    );
    assert!(
        body.contains("durable notes"),
        "tool-neutral form names durable notes, got: {body}"
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Non-clearing journal entries must not count: config reloads and hook
/// rewrites share the journal but clear nothing.
#[test]
fn clearing_bank_warning_ignores_non_clearing_journal_entries() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("config reload", "theme changed 99999ch");
    crate::cache_invalidation::record("pre_request hook", "rewrote 88888ch");
    crate::cache_invalidation::record("tool-result clearing", "read/t1 500ch 1c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_none(),
        "only tool-result clearing entries count toward the threshold"
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Opt-out: `JCODE_CLEARING_BANK_WARNING=0` disables the surface silently.
#[test]
fn clearing_bank_warning_env_opt_out_disables_surface() {
    let _guard = crate::storage::lock_test_env();
    let prev = std::env::var_os("JCODE_CLEARING_BANK_WARNING");
    crate::env::set_var("JCODE_CLEARING_BANK_WARNING", "0");
    crate::config::Config::invalidate_cache();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 9000ch 5c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_none(),
        "opt-out must suppress the warning"
    );
    assert!(
        !app.display_messages()
            .iter()
            .any(|m| m.content.contains("offloaded this turn")),
        "opt-out leaves the transcript clean"
    );
    crate::cache_invalidation::clear_for_tests();
    match prev {
        Some(value) => crate::env::set_var("JCODE_CLEARING_BANK_WARNING", value),
        None => crate::env::remove_var("JCODE_CLEARING_BANK_WARNING"),
    }
    crate::config::Config::invalidate_cache();
}

/// New turn re-arms: clearing the per-turn state lets the next heavy-clear
/// turn warn again.
#[test]
fn clearing_bank_warning_rearms_next_turn() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    crate::cache_invalidation::clear_for_tests();
    let first = std::time::Instant::now();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 9000ch 5c -> offload");
    app.check_clearing_bank_warning(first);
    assert!(app.clearing_bank_warn_state.is_some());
    // Next turn: fresh `since`, fresh state. Same tool/id both turns: the
    // card now names the top contributor, so only identical contributors
    // produce the identical adjacent cards that coalesce with `[×N]`.
    app.clearing_bank_warn_state = None;
    crate::cache_invalidation::clear_for_tests();
    let second = std::time::Instant::now();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 9000ch 5c -> offload");
    app.check_clearing_bank_warning(second);
    assert!(
        app.clearing_bank_warn_state.is_some(),
        "a new turn with fresh heavy clearing must warn again"
    );
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1, "one card per heavy turn, got: {warned:?}");
    assert!(
        warned[0].content.ends_with("[×2]"),
        "the second heavy turn re-warns; identical adjacent system cards coalesce, got: {}",
        warned[0].content
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Parser vs the real agent.rs shapes: every journaled branch (offload,
/// floor-kept, stub) parses; tools/ids containing `ch` never match; a
/// detail with no figure parses to silence.
#[test]
fn clearing_bank_warning_parser_matches_real_clearing_shapes() {
    let _guard = crate::storage::lock_test_env();
    // Exact strings from agent.rs apply_tool_result_clearing record sites.
    let cases = [
        ("read/call_old 5000ch 3c -> offload", Some(5000)),
        ("read/call_old 5000ch 3c -> kept-original (floor)", Some(5000)),
        ("read/call_old 5000ch -> stub", Some(5000)),
        // Tool/id containing `ch` must not match: only a token whose whole
        // head is digits counts.
        ("fetch/archive-ch 500ch 1c -> offload", Some(500)),
        ("unknown/tool_use_abc123 7500ch 4c -> offload", Some(7500)),
        // No figure at all: silence, never warn-wild.
        ("tool-result clearing took effect", None),
        ("read/call_old chars cleared", None),
    ];
    for (detail, expected) in cases {
        assert_eq!(
            App::cleared_chars_in_detail(detail),
            expected,
            "parser must match the real journal shape, got detail: {detail}"
        );
    }
}

/// Threshold constant pins the design value: 5000 chars ≈ one large result.
#[test]
fn clearing_bank_warn_threshold_is_five_thousand_chars() {
    assert_eq!(
        App::CLEARING_BANK_WARN_MIN_CHARS,
        5_000,
        "threshold is a design constant: change it deliberately, with the REPORT updated"
    );
}

/// Attribution picks the max: the card names the tool/id with the most
/// cleared chars, not the first or the last.
#[test]
fn clearing_bank_warning_attribution_names_largest_contributor() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 2000ch 1c -> offload");
    crate::cache_invalidation::record("tool-result clearing", "bash/t2 6000ch 3c -> offload");
    crate::cache_invalidation::record("tool-result clearing", "fetch/t3 1500ch 1c -> offload");
    app.check_clearing_bank_warning(since);
    assert!(app.clearing_bank_warn_state.is_some());
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1);
    let body = &warned[0].content;
    assert!(body.contains("9,500"), "total still names the summed volume, got: {body}");
    assert!(
        body.contains("Largest single result: bash/t2 (6,000 chars)"),
        "attribution names the max entry, got: {body}"
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Ties break deterministically: the earliest journal entry wins (strict `>`
/// on an oldest-first scan), so a fixed journal order always names the same
/// contributor.
#[test]
fn clearing_bank_warning_attribution_tiebreak_is_earliest() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/t1 4000ch 2c -> offload");
    crate::cache_invalidation::record("tool-result clearing", "bash/t2 4000ch 2c -> offload");
    app.check_clearing_bank_warning(since);
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1);
    assert!(
        warned[0]
            .content
            .contains("Largest single result: read/t1 (4,000 chars)"),
        "tie must resolve to the earliest entry, got: {}",
        warned[0].content
    );
    crate::cache_invalidation::clear_for_tests();
}

/// Single entry: a lone heavy clear attributes to itself.
#[test]
fn clearing_bank_warning_attribution_single_entry() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "read/call_old 7500ch 4c -> offload");
    app.check_clearing_bank_warning(since);
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1);
    assert!(
        warned[0]
            .content
            .contains("Largest single result: read/call_old (7,500 chars)"),
        "single entry attributes to itself, got: {}",
        warned[0].content
    );
    crate::cache_invalidation::clear_for_tests();
}

/// No-attribution-available shape stays silent-compatible: the contributor
/// parser returns `None`, and the check still counts the figure toward the
/// total (pre-attribution sum-over-figures behavior) while emitting the
/// exact unattributed card text.
#[test]
fn clearing_bank_warning_parser_shapes_for_attribution() {
    let _guard = crate::storage::lock_test_env();
    let cases = [
        (
            "read/call_old 5000ch 3c -> offload",
            Some(("read/call_old", 5000)),
        ),
        (
            "fetch/archive-ch 5000ch 1c -> offload",
            Some(("fetch/archive-ch", 5000)),
        ),
        ("read/call_old 5000ch -> stub", Some(("read/call_old", 5000))),
        // Bare figure, no tool/id: figure parses, contributor does not.
        ("5000ch -> offload", None),
        // No figure at all: silent on both.
        ("tool-result clearing took effect", None),
        ("read/call_old chars cleared", None),
    ];
    for (detail, expected) in cases {
        assert_eq!(
            App::cleared_contributor_in_detail(detail),
            expected,
            "contributor parser must agree with the figure parser, got detail: {detail}"
        );
    }
}

/// End-to-end fallback: entries whose detail carries a figure but no
/// tool/id still trip the warning at the same threshold, and the card is
/// byte-identical to the pre-attribution text (no dangling sentence).
#[test]
fn clearing_bank_warning_attribution_absent_shape_uses_plain_card() {
    let _guard = crate::storage::lock_test_env();
    let mut app = create_test_app();
    app.clearing_bank_warn_state = None;
    let since = std::time::Instant::now();
    crate::cache_invalidation::clear_for_tests();
    crate::cache_invalidation::record("tool-result clearing", "7500ch -> offload");
    app.check_clearing_bank_warning(since);
    assert!(
        app.clearing_bank_warn_state.is_some(),
        "figure-only entries still count toward the threshold"
    );
    let warned: Vec<_> = app
        .display_messages()
        .iter()
        .filter(|m| m.content.contains("offloaded this turn"))
        .collect();
    assert_eq!(warned.len(), 1);
    let body = &warned[0].content;
    assert!(
        !body.contains("Largest single result"),
        "no contributor available means no attribution sentence, got: {body}"
    );
    assert!(
        body.contains("may be lost. Bank anything")
            || body.contains("may be lost. Copy anything"),
        "fallback card is the exact pre-attribution wording, got: {body}"
    );
    crate::cache_invalidation::clear_for_tests();
}
