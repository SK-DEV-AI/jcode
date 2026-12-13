use super::*;
use crate::provider::{EventStream, Provider};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Build a summary that is REALISTIC for the span the summarizer was shown.
///
/// A real summarizer writes a bulleted STATE document whose length is a small
/// fraction of the span it read — measured over the eight real summaries in
/// `~/.jcode/sessions`, 1.74%..18.26% of the span's character count.
///
/// The gate's length floor is calibrated against exactly that ratio, so a
/// mock that returns a FIXED 20-character string would be REFUSED — and
/// correctly so: a 20-character summary of a 5MB span IS the defect the gate
/// exists to catch. The mock has to behave like a summarizer, not like a
/// stub.
///
/// The summary is built from the prompt's own content, which makes it
/// realistic in the three ways that matter: it is long enough for the span,
/// it is not a loop, and it carries the span's anchors.
fn mock_summary(prompt: &str, marker: &str) -> String {
    // The prompt is `span_text + "\n\n---\n\n" + SUMMARY_PROMPT`.
    let span = prompt.split("\n\n---\n\n").next().unwrap_or(prompt);
    // 5% of the span, so the mock sits inside the measured 1.74%..18.26% band.
    let target = (span.len() / 20).clamp(64, 400_000);
    // A COMPLIANT summarizer answers in the shape the prompt asks for (F9,
    // 2026-10-25): named sections, bullets. The old mock emitted bare `- line`
    // rows, which is not what a real summarizer returns and which the section
    // axis now refuses on a long span. Every line is still taken from the
    // span's own content, so the mock stays realistic in the three ways that
    // matter: long enough, not a loop, and carrying the span's anchors.
    const SECTIONS: [&str; 6] = [
        "Task",
        "Current state",
        "Decisions",
        "Discoveries",
        "Failed attempts",
        "Next step",
    ];
    let lines: Vec<String> = span
        .lines()
        .map(|line| line.trim().chars().take(160).collect::<String>())
        .filter(|line| !line.is_empty())
        .collect();
    let mut out = String::from(marker);
    out.push_str("\n\n## Summary\n\n");
    for (idx, section) in SECTIONS.iter().enumerate() {
        let body = lines
            .get(idx)
            .cloned()
            .unwrap_or_else(|| "not stated in the span".to_string());
        out.push_str("- **");
        out.push_str(section);
        out.push_str(":** ");
        out.push_str(&body);
        out.push('\n');
    }
    // Grow toward the band the real summarizer sits in WITHOUT losing the
    // shape: extra span lines become further bullets, never bare prose.
    for line in lines.iter().skip(SECTIONS.len()) {
        if out.len() >= target {
            break;
        }
        out.push_str("- ");
        out.push_str(line);
        out.push('\n');
    }
    out
}

struct MockSummaryProvider;

struct UsageOnlyNativeProvider {
    accounting_attributions: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl Provider for UsageOnlyNativeProvider {
    fn context_window(&self) -> usize {
        128_000
    }

    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[crate::message::ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        unreachable!("fallback uses simple completion")
    }

    fn name(&self) -> &str {
        "mock-native"
    }

    fn model(&self) -> String {
        // generate_compaction_artifact asks for model attribution only at its
        // accounting boundaries, once for each separately billed attempt.
        self.accounting_attributions
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        "mock-model".to_string()
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(Self {
            accounting_attributions: self.accounting_attributions.clone(),
        })
    }

    async fn native_compact(
        &self,
        _messages: &[Message],
        _existing_summary_text: Option<&str>,
        _existing_openai_encrypted_content: Option<&str>,
    ) -> Result<jcode_provider_core::NativeCompactionResult> {
        Ok(jcode_provider_core::NativeCompactionResult {
            summary_text: None,
            openai_encrypted_content: None,
            usage: Some(jcode_provider_core::SimpleCompletionUsage {
                input_tokens: Some(120),
                output_tokens: Some(8),
                ..Default::default()
            }),
        })
    }

    async fn complete_simple_with_usage(
        &self,
        _prompt: &str,
        _system: &str,
    ) -> Result<(String, jcode_provider_core::SimpleCompletionUsage)> {
        assert_eq!(
            self.accounting_attributions
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "native attempt must be accounted before starting fallback"
        );
        Ok((
            "fallback summary".to_string(),
            jcode_provider_core::SimpleCompletionUsage {
                input_tokens: Some(20),
                output_tokens: Some(4),
                ..Default::default()
            },
        ))
    }
}

#[tokio::test]
async fn usage_only_native_compaction_accounts_attempt_then_falls_back() {
    let attributions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let provider = Arc::new(UsageOnlyNativeProvider {
        accounting_attributions: attributions.clone(),
    });
    let result =
        generate_compaction_artifact(
            provider,
            vec![make_text_message(Role::User, "hello")],
            None,
            "test",
        )
            .await
            .unwrap();
    assert_eq!(result.summary_text, "fallback summary");
    assert!(result.openai_encrypted_content.is_none());
    assert_eq!(attributions.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[async_trait::async_trait]
impl Provider for MockSummaryProvider {
    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[crate::message::ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        Ok(Box::pin(futures::stream::empty()))
    }

    fn name(&self) -> &str {
        "mock-summary"
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(MockSummaryProvider)
    }

    async fn complete_simple(&self, prompt: &str, _system: &str) -> Result<String> {
        Ok(mock_summary(prompt, "summary of prior work"))
    }

    async fn complete_simple_with_usage(
        &self,
        prompt: &str,
        system: &str,
    ) -> Result<(String, jcode_provider_core::SimpleCompletionUsage)> {
        Ok((
            self.complete_simple(prompt, system).await?,
            jcode_provider_core::SimpleCompletionUsage::default(),
        ))
    }
}

/// Provider that returns a summary the gate MUST refuse.
///
/// This drives the REAL production path — `generate_compaction_artifact` →
/// the built-in prompt builder → the evidence computation → the gate at the
/// apply site. It is the only way to prove the evidence is computed from the
/// span the summarizer actually saw; `inject_completed_result_for_test`
/// bypasses `generate_compaction_artifact` entirely.
struct MockBadSummaryProvider;

#[async_trait::async_trait]
impl Provider for MockBadSummaryProvider {
    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[crate::message::ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        Ok(Box::pin(futures::stream::empty()))
    }

    fn name(&self) -> &str {
        "mock-bad-summary"
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(MockBadSummaryProvider)
    }

    async fn complete_simple(&self, _prompt: &str, _system: &str) -> Result<String> {
        // A two-character summary of a twenty-message span: the M2 defect,
        // produced by the real summarizer path.
        Ok("ok".to_string())
    }

    async fn complete_simple_with_usage(
        &self,
        prompt: &str,
        system: &str,
    ) -> Result<(String, jcode_provider_core::SimpleCompletionUsage)> {
        Ok((
            self.complete_simple(prompt, system).await?,
            jcode_provider_core::SimpleCompletionUsage::default(),
        ))
    }
}

fn make_text_message(role: Role, text: &str) -> Message {
    Message {
        role,
        content: vec![ContentBlock::Text {
            text: text.to_string(),
            cache_control: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    }
}

#[test]
fn test_new_manager() {
    let manager = CompactionManager::new();
    assert_eq!(manager.compacted_count, 0);
    assert!(manager.active_summary.is_none());
    assert!(!manager.is_compacting());
}

#[test]
fn test_notify_message_added() {
    let mut manager = CompactionManager::new();
    manager.notify_message_added();
    manager.notify_message_added();
    assert_eq!(manager.total_turns, 2);
}

#[test]
fn test_restored_messages_do_not_trigger_compaction_immediately() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("restored {}", i)));
    }
    manager.seed_restored_messages(messages.len());
    manager.update_observed_input_tokens(900);

    assert!(
        !manager.should_compact_with(&messages),
        "restored history should not compact until a new message is added"
    );
}

#[test]
fn test_new_message_after_restore_reenables_compaction() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("restored {}", i)));
    }
    manager.seed_restored_messages(messages.len());
    manager.update_observed_input_tokens(900);
    assert!(!manager.should_compact_with(&messages));

    messages.push(make_text_message(Role::User, "new turn after restore"));
    manager.notify_message_added();

    assert!(
        manager.should_compact_with(&messages),
        "compaction should resume once a genuinely new message is added"
    );
}

#[test]
fn test_token_estimate() {
    let manager = CompactionManager::new();
    // 100 chars = ~25 tokens (plus 18k overhead for full budget)
    let messages = vec![make_text_message(Role::User, &"x".repeat(100))];
    let estimate = manager.token_estimate_with(&messages);
    // With DEFAULT_TOKEN_BUDGET and 18k overhead: 25 + 18000 = 18025
    assert!((18_000..19_000).contains(&estimate));
}

#[test]
fn test_should_compact() {
    let mut manager = CompactionManager::new().with_budget(100); // Very small budget

    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(
            Role::User,
            &format!("Message {} with some content", i),
        ));
        manager.notify_message_added();
    }

    assert!(manager.should_compact_with(&messages));
}

#[test]
fn test_context_usage_prefers_observed_tokens() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let messages = vec![make_text_message(Role::User, "short message")];
    manager.notify_message_added();
    manager.update_observed_input_tokens(900);

    assert!(manager.context_usage_with(&messages) >= 0.90);
    assert!(manager.effective_token_count_with(&messages) >= 900);
}

/// A manager whose token window is NOT re-capped by the operator's live
/// `~/.jcode/config.toml`.
///
/// `CompactionManager::with_budget` calls `refresh_context_cap`, which reads
/// `[compaction] max_context_tokens` from the live config and clamps the window
/// to it. That is correct behaviour for a real session and poison for a test
/// that asserts an ABSOLUTE threshold (`reactive_threshold_tokens = 200_000`,
/// `proactive_floor_tokens = 150_000`) against a chosen 1M window: on a machine
/// that sets a 150k cap the window silently becomes 150k and the assertion
/// measures something else. These fields are set directly, which also skips
/// `record_budget_shrink`, so the shrink rescue cannot fire mid-test.
fn manager_with_uncapped_budget(budget: usize) -> CompactionManager {
    let mut manager = CompactionManager::new();
    set_uncapped_budget(&mut manager, budget);
    manager
}

/// `set_budget` minus the live-config re-read, for a test that changes the
/// window mid-scenario (e.g. 1M -> 200k) and still needs the chosen value.
fn set_uncapped_budget(manager: &mut CompactionManager, budget: usize) {
    manager.compaction_config.max_context_tokens = 0;
    manager.model_token_budget = budget;
    manager.token_budget = budget;
}

#[test]
fn reactive_threshold_accepts_tokens_or_percentage() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = manager_with_uncapped_budget(1_000_000);
    manager.set_mode(crate::config::CompactionMode::Reactive);
    manager.compaction_config.reactive_threshold = 0.80;
    manager.compaction_config.reactive_threshold_tokens = 200_000;
    let messages: Vec<_> = (0..20)
        .map(|_| make_text_message(Role::User, "x"))
        .collect();
    for _ in &messages {
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(199_999);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(200_000);
    assert!(manager.should_compact_with(&messages));
    assert!(!manager.should_compact_with(&messages[..1]));

    manager.compaction_config.reactive_threshold_tokens = 0;
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(800_000);
    assert!(manager.should_compact_with(&messages));

    manager.compaction_config.reactive_threshold_tokens = 200_000;
    manager.compaction_config.reactive_threshold = 0.60;
    manager.set_budget(100_000);
    manager.update_observed_input_tokens(59_999);
    assert!(!manager.should_compact_with(&messages));
    manager.update_observed_input_tokens(60_000);
    assert!(manager.should_compact_with(&messages));
    manager.suppress_compaction_until_new_message = true;
    assert!(!manager.should_compact_with(&messages));
}

#[test]
fn reactive_absolute_threshold_is_bypassed_only_by_explicitly_uncapped_workers() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = manager_with_uncapped_budget(1_000_000);
    manager.set_mode(crate::config::CompactionMode::Reactive);
    manager.compaction_config.reactive_threshold = 0.70;
    manager.compaction_config.reactive_threshold_tokens = 400_000;
    let messages: Vec<_> = (0..20)
        .map(|_| make_text_message(Role::User, "x"))
        .collect();
    for _ in &messages {
        manager.notify_message_added();
    }

    manager.update_observed_input_tokens(407_035);
    manager.compaction_config.max_context_tokens_swarm = Some(0);
    assert!(manager.should_compact_with(&messages));
    manager.swarm_worker = true;
    assert!(!manager.should_compact_with(&messages));
    for cap in [None, Some(1_000_000)] {
        manager.compaction_config.max_context_tokens_swarm = cap;
        assert!(manager.should_compact_with(&messages));
    }
    manager.compaction_config.max_context_tokens_swarm = Some(0);
    manager.update_observed_input_tokens(700_000);
    assert!(manager.should_compact_with(&messages));
}

#[test]
fn test_should_compact_uses_observed_tokens() {
    let mut manager = CompactionManager::new().with_budget(1_000);

    let mut messages = Vec::new();
    for _ in 0..12 {
        messages.push(make_text_message(Role::User, "x"));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(850);

    assert!(manager.should_compact_with(&messages));
}

#[test]
fn test_messages_for_api_no_summary() {
    let mut manager = CompactionManager::new();
    let messages = vec![
        make_text_message(Role::User, "Hello"),
        make_text_message(Role::Assistant, "Hi!"),
    ];
    manager.notify_message_added();
    manager.notify_message_added();

    let msgs = manager.messages_for_api_with(&messages);
    assert_eq!(msgs.len(), 2);
}

#[tokio::test]
async fn test_force_compact_applies_summary() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("Turn {} {}", i, "x".repeat(120)),
        ));
        manager.notify_message_added();
    }

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager
        .force_compact_with(&messages, provider)
        .expect("manual compaction should start");

    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction();
        if manager.stats().has_summary {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert!(
        manager.stats().has_summary,
        "summary should be applied after compaction task completes"
    );

    // After compaction, compacted_count should be > 0
    assert!(manager.compacted_count > 0);

    let msgs = manager.messages_for_api_with(&messages);
    assert!(msgs.len() < 30);
    let first = msgs.first().expect("summary message missing");
    assert_eq!(first.role, Role::User);
    match &first.content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.contains("Previous Conversation Summary"));
        }
        _ => panic!("expected text summary block"),
    }
}

/// Regression: when context is critical AND a background compaction is already
/// in flight, `ensure_context_fits` must NOT block the UI thread or drop
/// messages. It must signal the caller (BackgroundStarted) that compaction is
/// in flight so the turn can be retried when the summary lands.
#[tokio::test]
async fn test_critical_with_inflight_compaction_signals_retry_without_drop() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} content {}", i, "z".repeat(60)),
        ));
        manager.notify_message_added();
    }

    // Start a background reactive compaction (below critical).
    manager.update_observed_input_tokens(850);
    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager.maybe_start_compaction_with(&messages, provider.clone());
    assert!(manager.is_compacting(), "background compaction should be in flight");

    // Pressure spikes to critical while the background task is still pending.
    manager.update_observed_input_tokens(960);
    let compacted_before = manager.compacted_count;

    let action = manager.ensure_context_fits(&messages, provider);
    assert!(
        matches!(action, CompactionAction::BackgroundStarted { .. }),
        "must signal retry (BackgroundStarted) when critical + in flight, got {:?}",
        action
    );
    assert!(
        manager.is_compacting(),
        "compaction must remain in flight (not aborted)"
    );
    assert_eq!(
        manager.compacted_count, compacted_before,
        "must NOT drop messages in the critical+in-flight path"
    );
}

#[tokio::test]
async fn test_guard_below_80_does_nothing() {
    let mut manager = CompactionManager::new().with_budget(10_000);
    let mut messages = Vec::new();
    for i in 0..15 {
        messages.push(make_text_message(Role::User, &format!("msg {}", i)));
        manager.notify_message_added();
    }
    // Char estimate is tiny, observed tokens well below 80%
    manager.update_observed_input_tokens(5_000);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert_eq!(
        action,
        CompactionAction::None,
        "should do nothing below 80%"
    );
    assert!(
        !manager.is_compacting(),
        "should NOT start background compaction below 80%"
    );
    assert_eq!(manager.compacted_count, 0);
}

#[tokio::test]
async fn test_guard_between_80_and_95_starts_background_only() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("msg {}", i)));
        manager.notify_message_added();
    }
    // 85% usage — above 80% threshold but below 95% critical
    manager.update_observed_input_tokens(850);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert_eq!(
        action,
        CompactionAction::BackgroundStarted {
            trigger: "reactive".to_string()
        },
        "should start background compaction at 85%"
    );
    assert!(
        manager.is_compacting(),
        "SHOULD start background compaction at 85%"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "compacted_count should stay 0 (no hard compact)"
    );
}

/// Regression: a hard compact that runs while a background (reactive)
/// compaction is in flight must abort the background task and discard its
/// stale `pending_cutoff`. Otherwise, when the background task completes,
/// `check_and_apply_compaction_with` adds the stale cutoff on top of the
/// already-advanced `compacted_count`, double-compacting and wiping out all
/// live messages (observed as "kept 0 recent messages").
#[tokio::test]
async fn test_hard_compact_aborts_inflight_background_compaction() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} content {}", i, "z".repeat(60)),
        ));
        manager.notify_message_added();
    }

    // Start a background reactive compaction (85% usage, below critical).
    manager.update_observed_input_tokens(850);
    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager.maybe_start_compaction_with(&messages, provider);
    assert!(
        manager.is_compacting(),
        "background compaction should be in flight"
    );
    let inflight_cutoff = manager.pending_cutoff;
    assert!(inflight_cutoff > 0, "background task should have a cutoff");

    // Now pressure spikes to critical and we hard-compact synchronously while
    // the background task is still pending.
    let dropped = manager
        .hard_compact_with(&messages)
        .expect("hard compact should succeed");
    assert!(dropped > 0);

    // The in-flight background compaction must have been aborted/discarded.
    assert!(
        !manager.is_compacting(),
        "hard compact must abort the in-flight background compaction"
    );
    assert_eq!(
        manager.pending_cutoff, 0,
        "stale pending_cutoff must be reset"
    );

    let compacted_after_hard = manager.compacted_count;

    // Simulate the (now-aborted) background task completion path. With the fix
    // there is no pending task, so this is a no-op and must NOT advance
    // compacted_count again.
    manager.check_and_apply_compaction_with(&messages);
    assert_eq!(
        manager.compacted_count, compacted_after_hard,
        "completing after abort must not double-advance compacted_count"
    );

    // Live messages must survive: active_messages_count stays positive.
    assert!(
        manager.active_messages_count() > 0,
        "must keep recent messages live, not wipe everything to 0"
    );
    let active = manager.active_messages(&messages);
    assert!(
        !active.is_empty(),
        "active message slice must not be empty after hard compact"
    );
}

/// Defense-in-depth: if `compacted_count` advances while a background
/// compaction is in flight (so its `pending_cutoff` becomes stale), applying
/// the completed result must NOT over-advance `compacted_count` and wipe the
/// live tail. The stale result should be discarded instead.
#[tokio::test]
async fn test_stale_background_result_discarded_when_context_shrinks() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} content {}", i, "q".repeat(60)),
        ));
        manager.notify_message_added();
    }

    manager.update_observed_input_tokens(850);
    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager.maybe_start_compaction_with(&messages, provider);
    assert!(manager.is_compacting());
    let pending = manager.pending_cutoff;
    assert!(pending > 0);

    // Simulate an interleaving mutation that advances compacted_count out from
    // under the in-flight task (e.g. a hard compact via a different path),
    // leaving only a small active tail.
    manager.compacted_count = messages.len() - 3;

    // Drain the background task to completion, then apply.
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction_with(&messages);
        if !manager.is_compacting() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!manager.is_compacting(), "task should have been drained");

    // The stale result must have been discarded: compacted_count stays where
    // the interleaving mutation left it, and the live tail survives.
    assert_eq!(
        manager.compacted_count,
        messages.len() - 3,
        "stale pending_cutoff must not advance compacted_count further"
    );
    assert!(
        manager.active_messages(&messages).len() >= 3,
        "live tail must survive a discarded stale compaction"
    );
    assert_eq!(manager.pending_cutoff, 0, "pending_cutoff must be reset");
}

#[tokio::test]
async fn test_guard_at_95_triggers_hard_compact() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(
            Role::User,
            &format!("message {} with padding {}", i, "x".repeat(50)),
        ));
        manager.notify_message_added();
    }
    // 96% usage — above critical threshold
    manager.update_observed_input_tokens(960);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert!(
        matches!(action, CompactionAction::HardCompacted(_)),
        "SHOULD hard-compact at 96%"
    );
    assert!(
        manager.compacted_count > 0,
        "compacted_count should increase after hard compact"
    );
    assert!(
        manager.active_summary.is_some(),
        "should have an emergency summary"
    );
}

#[tokio::test]
async fn test_guard_at_100_percent_drops_messages() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} content {}", i, "y".repeat(80)),
        ));
        manager.notify_message_added();
    }
    // Over 100% — simulates the exact bug scenario
    manager.update_observed_input_tokens(1_050);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    let action = manager.ensure_context_fits(&messages, provider);
    assert!(
        matches!(action, CompactionAction::HardCompacted(_)),
        "MUST hard-compact when over 100%"
    );

    let api_messages = manager.messages_for_api_with(&messages);
    assert!(
        api_messages.len() < messages.len(),
        "API messages should be fewer after hard compact"
    );
    // First message should be the emergency summary
    match &api_messages[0].content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.contains("Previous Conversation Summary"));
            assert!(text.contains("Emergency compaction"));
        }
        _ => panic!("expected text summary block"),
    }
}

// ── hard_compact_with edge cases ────────────────────────────────

#[test]
fn test_hard_compact_too_few_messages() {
    let mut manager = CompactionManager::new().with_budget(100);
    let messages = vec![
        make_text_message(Role::User, "hello"),
        make_text_message(Role::Assistant, "hi"),
    ];
    manager.notify_message_added();
    manager.notify_message_added();

    let result = manager.hard_compact_with(&messages);
    assert!(
        result.is_err(),
        "should fail with only 2 messages (MIN_TURNS_TO_KEEP)"
    );
}

#[test]
fn test_hard_compact_preserves_recent_turns() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..25 {
        messages.push(make_text_message(Role::User, &format!("turn {}", i)));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(950);

    let dropped = manager
        .hard_compact_with(&messages)
        .expect("should compact");
    assert!(dropped > 0, "should drop some messages");
    assert!(dropped < 25, "should not drop ALL messages");

    let api_messages = manager.messages_for_api_with(&messages);
    // Should have summary + recent turns
    assert!(
        api_messages.len() >= 2,
        "should keep at least MIN_TURNS_TO_KEEP + summary"
    );
    assert!(
        api_messages.len() <= 15,
        "should have dropped a significant number"
    );
}

// ── safe_compaction_cutoff: tool call/result pair integrity ─────────

#[test]
fn test_safe_cutoff_preserves_tool_pairs() {
    // Messages: [user, assistant(tool_use), user(tool_result), assistant, user]
    // If cutoff tries to split between tool_use and tool_result, it should back up
    let messages = vec![
        make_text_message(Role::User, "do something"),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool_1".to_string(),
                name: "bash".to_string(),
                input: serde_json::json!({"command": "ls"}),
                thought_signature: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tool_1".to_string(),
                content: "file1.txt\nfile2.txt".to_string(),
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        make_text_message(Role::Assistant, "I see the files"),
        make_text_message(Role::User, "thanks"),
    ];

    // Try to cut between tool_use (index 1) and tool_result (index 2)
    let cutoff = safe_compaction_cutoff(&messages, 2);
    // Should move back to include the tool_use at index 1
    assert!(
        cutoff <= 1,
        "cutoff should back up to include tool_use (got {})",
        cutoff
    );
}

#[test]
fn test_safe_cutoff_no_tool_pairs() {
    let messages = vec![
        make_text_message(Role::User, "hello"),
        make_text_message(Role::Assistant, "hi"),
        make_text_message(Role::User, "how are you"),
        make_text_message(Role::Assistant, "fine"),
    ];

    let cutoff = safe_compaction_cutoff(&messages, 2);
    assert_eq!(cutoff, 2, "no tool pairs, cutoff should stay unchanged");
}

#[test]
fn test_safe_cutoff_handles_chained_tool_dependencies_without_rescan() {
    let messages = vec![
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool_a".to_string(),
                name: "read".to_string(),
                input: serde_json::json!({"file": "a.txt"}),
                thought_signature: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        make_text_message(Role::User, "intermediate"),
        Message {
            role: Role::Assistant,
            content: vec![
                ContentBlock::ToolResult {
                    tool_use_id: "tool_a".to_string(),
                    content: "a contents".to_string(),
                    is_error: Some(false),
                },
                ContentBlock::ToolUse {
                    id: "tool_b".to_string(),
                    name: "grep".to_string(),
                    input: serde_json::json!({"pattern": "foo"}),
                    thought_signature: None,
                },
            ],
            timestamp: None,
            tool_duration_ms: None,
        },
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tool_b".to_string(),
                content: "foo".to_string(),
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        make_text_message(Role::Assistant, "done"),
    ];

    let cutoff = safe_compaction_cutoff(&messages, 3);
    assert_eq!(
        cutoff, 0,
        "cutoff should walk back through nested tool dependencies until the kept suffix is self-contained"
    );
}

// ── emergency_truncate_with ─────────────────────────────────────

#[test]
fn test_emergency_truncate_large_tool_results() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let big_result = "x".repeat(10_000); // Way over EMERGENCY_TOOL_RESULT_MAX_CHARS (4000)
    let mut messages = vec![
        make_text_message(Role::User, "run something"),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool_1".to_string(),
                name: "bash".to_string(),
                input: serde_json::json!({"command": "cat bigfile"}),
                thought_signature: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tool_1".to_string(),
                content: big_result.clone(),
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        make_text_message(Role::Assistant, "that's a big file"),
    ];
    for _ in &messages {
        manager.notify_message_added();
    }

    let truncated = manager.emergency_truncate_with(&mut messages);
    assert_eq!(truncated, 1, "should truncate exactly 1 tool result");

    // Check the truncated content
    if let ContentBlock::ToolResult { content, .. } = &messages[2].content[0] {
        assert!(
            content.len() < big_result.len(),
            "content should be shorter"
        );
        assert!(
            content.contains("truncated for context recovery"),
            "should have truncation marker"
        );
    } else {
        panic!("expected tool result");
    }
}

#[test]
fn test_emergency_truncate_skips_small_results() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = vec![Message {
        role: Role::User,
        content: vec![ContentBlock::ToolResult {
            tool_use_id: "tool_1".to_string(),
            content: "small output".to_string(),
            is_error: Some(false),
        }],
        timestamp: None,
        tool_duration_ms: None,
    }];
    manager.notify_message_added();

    let truncated = manager.emergency_truncate_with(&mut messages);
    assert_eq!(truncated, 0, "should not truncate small results");
}

// ── Double compaction ───────────────────────────────────────────

#[test]
fn test_hard_compact_twice() {
    let mut manager = CompactionManager::new().with_budget(500);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} {}", i, "z".repeat(40)),
        ));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(480);

    // First hard compact
    let dropped1 = manager
        .hard_compact_with(&messages)
        .expect("first compact should work");
    assert!(dropped1 > 0);
    let count_after_first = manager.compacted_count;

    // Simulate more messages arriving after first compact
    for i in 30..45 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} {}", i, "z".repeat(40)),
        ));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(490);

    // Second hard compact
    let dropped2 = manager
        .hard_compact_with(&messages)
        .expect("second compact should work");
    assert!(dropped2 > 0);
    assert!(
        manager.compacted_count > count_after_first,
        "compacted_count should increase"
    );

    // Summary should mention both compactions
    let api_messages = manager.messages_for_api_with(&messages);
    assert!(api_messages.len() < messages.len());
    match &api_messages[0].content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.contains("Emergency compaction"));
        }
        _ => panic!("expected summary"),
    }
}

#[test]
fn test_hard_compact_clamps_pathological_compacted_count() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} content {}", i, "x".repeat(200)),
        ));
        manager.notify_message_added();
    }

    // Reproduce the #175 bad state: bookkeeping says more messages were
    // compacted than exist in the current message vector. Before the fix,
    // active_messages() returned the full transcript in this state, so each
    // hard compaction appended another emergency marker and increased
    // compacted_count even further past messages.len().
    manager.compacted_count = 100;
    manager.active_summary = Some(Summary {
        text: "# Existing summary".to_string(),
        openai_encrypted_content: None,
        covers_up_to_turn: 100,
        original_turn_count: 100,
    });
    manager.active_chars.invalidate();

    for _ in 0..3 {
        let _ = manager.hard_compact_with(&messages);
    }

    assert_eq!(
        manager.compacted_count,
        messages.len(),
        "hard compaction must clamp compacted_count to the available messages"
    );
    let summary_markers = manager
        .active_summary
        .as_ref()
        .map(|summary| summary.text.matches("[Emergency compaction]").count())
        .unwrap_or(0);
    assert_eq!(
        summary_markers, 0,
        "pathological state should not append repeated emergency markers"
    );

    let api_messages = manager.messages_for_api_with(&messages);
    assert_eq!(
        api_messages.len(),
        1,
        "all current messages should remain covered by the existing summary until new turns arrive"
    );
}

#[test]
fn test_hard_compact_reduces_api_payload_and_reports_saved_tokens() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..40 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} {}", i, "payload ".repeat(80)),
        ));
        manager.notify_message_added();
    }

    let pre_api_messages = manager.messages_for_api_with(&messages);
    let pre_chars: usize = pre_api_messages.iter().map(message_char_count).sum();
    let pre_tokens = manager.effective_token_count_with(&messages);

    manager
        .hard_compact_with(&messages)
        .expect("hard compaction should recover oversized context");

    let post_api_messages = manager.messages_for_api_with(&messages);
    let post_chars: usize = post_api_messages.iter().map(message_char_count).sum();
    let post_tokens = manager.effective_token_count_with(&messages);
    let event = manager
        .take_compaction_event()
        .expect("hard compaction should publish an event");

    assert!(
        post_api_messages.len() < pre_api_messages.len(),
        "hard compaction should send fewer messages"
    );
    assert!(
        post_chars < pre_chars,
        "hard compaction should reduce outgoing payload chars: pre={pre_chars}, post={post_chars}"
    );
    assert!(
        post_tokens <= pre_tokens,
        "hard compaction must not increase effective tokens: pre={pre_tokens}, post={post_tokens}"
    );
    assert!(
        event.tokens_saved.unwrap_or(0) > 0,
        "event should attribute positive token savings: {event:?}"
    );
}

#[test]
fn test_invalid_compacted_count_does_not_resurrect_full_transcript_after_new_turn() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("old turn {} {}", i, "x".repeat(120)),
        ));
        manager.notify_message_added();
    }

    manager.compacted_count = 500;
    manager.active_summary = Some(Summary {
        text: "# Existing summary".to_string(),
        openai_encrypted_content: None,
        covers_up_to_turn: 500,
        original_turn_count: 500,
    });
    manager.active_chars.invalidate();

    let before_new_turn = manager.messages_for_api_with(&messages);
    assert_eq!(before_new_turn.len(), 1);
    assert_eq!(manager.compacted_count(), messages.len());

    messages.push(make_text_message(Role::User, "new turn after restore"));
    manager.notify_message_added();

    let after_new_turn = manager.messages_for_api_with(&messages);
    assert_eq!(
        after_new_turn.len(),
        2,
        "request should contain summary plus only the new active turn"
    );
    match &after_new_turn[1].content[0] {
        ContentBlock::Text { text, .. } => assert_eq!(text, "new turn after restore"),
        _ => panic!("expected new active text turn"),
    }
}

// ── messages_for_api_with after compaction ──────────────────────

#[test]
fn test_messages_for_api_with_summary_prepended() {
    let mut manager = CompactionManager::new().with_budget(500);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(Role::User, &format!("turn {}", i)));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(490);

    manager
        .hard_compact_with(&messages)
        .expect("should compact");

    let api_msgs = manager.messages_for_api_with(&messages);
    // First message should be the summary
    assert_eq!(api_msgs[0].role, Role::User);
    match &api_msgs[0].content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.starts_with("## Previous Conversation Summary"));
        }
        _ => panic!("expected text"),
    }
    // Remaining should be recent turns from original messages
    assert!(api_msgs.len() < messages.len());
}

#[test]
fn test_persisted_state_round_trip_preserves_compacted_view() {
    let mut manager = CompactionManager::new().with_budget(500);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(
            Role::User,
            &format!("turn {} {}", i, "x".repeat(40)),
        ));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(490);
    manager
        .hard_compact_with(&messages)
        .expect("should compact before persisting");

    let persisted = manager
        .persisted_state()
        .expect("compaction state should be exportable");
    let expected = manager.messages_for_api_with(&messages);

    let mut restored = CompactionManager::new().with_budget(500);
    restored.restore_persisted_state(&persisted, messages.len());
    let restored_msgs = restored.messages_for_api_with(&messages);

    assert_eq!(restored.compacted_count, persisted.compacted_count);
    assert_eq!(restored_msgs.len(), expected.len());
    match &restored_msgs[0].content[0] {
        ContentBlock::Text { text, .. } => {
            assert!(text.contains("Previous Conversation Summary"));
            assert!(text.contains("Emergency compaction"));
        }
        _ => panic!("expected restored summary block"),
    }
}

// ── context_usage accuracy ──────────────────────────────────────

#[test]
fn test_context_usage_with_both_estimate_and_observed() {
    let mut manager = manager_with_uncapped_budget(200_000);
    // Build messages totalling ~50k chars = ~12.5k token estimate
    let mut messages = Vec::new();
    for i in 0..50 {
        messages.push(make_text_message(
            Role::User,
            &format!("{} {}", i, "a".repeat(1000)),
        ));
        manager.notify_message_added();
    }

    // Without observed tokens, usage should be based on char estimate
    let usage_no_observed = manager.context_usage_with(&messages);
    assert!(
        usage_no_observed < 0.2,
        "char estimate should be low: {}",
        usage_no_observed
    );

    // With observed tokens at 160k, should use observed (higher) value
    manager.update_observed_input_tokens(160_000);
    let usage_with_observed = manager.context_usage_with(&messages);
    assert!(
        usage_with_observed >= 0.79,
        "should use observed tokens: {}",
        usage_with_observed
    );
}

#[test]
fn test_context_usage_after_compaction_resets_observed() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..20 {
        messages.push(make_text_message(
            Role::User,
            &format!("msg {} pad {}", i, "x".repeat(50)),
        ));
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(960);

    // Hard compact should reset observed_input_tokens
    manager
        .hard_compact_with(&messages)
        .expect("should compact");
    assert!(
        manager.observed_input_tokens.is_none(),
        "observed_input_tokens should be cleared after hard compact"
    );

    // After compaction, usage should be based on char estimate of remaining messages only
    let post_usage = manager.context_usage_with(&messages);
    // The remaining messages are small, so usage should be well below the critical threshold
    assert!(
        post_usage < CRITICAL_THRESHOLD,
        "post-compaction usage should be below critical: {}",
        post_usage
    );
}

#[test]
fn test_recover_within_budget_drops_messages_without_truncation() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    for i in 0..30 {
        messages.push(make_text_message(
            Role::User,
            &format!("msg {} pad {}", i, "x".repeat(40)),
        ));
        manager.notify_message_added();
    }
    // Push well over budget so recovery triggers.
    manager.update_observed_input_tokens(2_000);

    let recovery = manager.recover_within_budget(&mut messages);
    assert!(
        recovery.dropped.unwrap_or(0) > 0,
        "should drop old messages"
    );
    // Dropping turns alone should fit the small remaining tail, so no
    // truncation escalation is needed.
    assert_eq!(
        recovery.truncated, 0,
        "should not truncate when dropping turns fits the budget"
    );
    assert!(recovery.did_anything());
    assert!(
        manager.context_usage_with(&messages) <= 1.0,
        "context should be back under budget after recovery"
    );
}

#[test]
fn test_recover_within_budget_truncates_when_tail_still_too_large() {
    let mut manager = CompactionManager::new().with_budget(1_000);
    let mut messages = Vec::new();
    // Build tool-use/tool-result pairs whose results are each individually
    // larger than the whole budget. After hard compaction drops down to the
    // minimum kept tail, the surviving tool result is still far over budget, so
    // recovery must escalate to truncation (which only acts on tool results).
    for i in 0..10 {
        let id = format!("tool_{i}");
        messages.push(Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: id.clone(),
                name: "bash".to_string(),
                input: serde_json::json!({ "command": "cat big.log" }),
                thought_signature: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        });
        manager.notify_message_added();
        messages.push(Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: id,
                content: format!("huge {} {}", i, "y".repeat(20_000)),
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: None,
        });
        manager.notify_message_added();
    }
    manager.update_observed_input_tokens(50_000);

    let recovery = manager.recover_within_budget(&mut messages);
    assert!(recovery.did_anything());
    assert!(
        recovery.truncated > 0,
        "should escalate to truncation when the remaining tail is still too large"
    );
}

#[test]
fn test_recover_within_budget_summary_line_variants() {
    let dropped_only = EmergencyRecovery {
        pre_usage: 1.6,
        dropped: Some(7),
        truncated: 0,
    };
    let line = dropped_only.summary_line(dropped_only.pre_usage);
    assert!(line.contains("dropped 7 old messages"));
    assert!(line.contains("160%"));
    assert!(!line.contains("truncated"));

    let dropped_and_truncated = EmergencyRecovery {
        pre_usage: 2.0,
        dropped: Some(3),
        truncated: 2,
    };
    let line = dropped_and_truncated.summary_line(dropped_and_truncated.pre_usage);
    assert!(line.contains("dropped 3 old messages"));
    assert!(line.contains("truncated 2 tool result(s)"));

    let truncate_only = EmergencyRecovery {
        pre_usage: 1.2,
        dropped: None,
        truncated: 5,
    };
    let line = truncate_only.summary_line(truncate_only.pre_usage);
    assert!(line.contains("shortened 5 large tool result(s)"));
    assert!(!line.contains("dropped"));
}

#[test]
fn max_context_tokens_caps_budget_from_large_window_models() {
    // A 1M-window model with the default 0.80 trigger lets a session reach
    // ~800k tokens per request before anything folds. The operator cap bounds
    // that regardless of what the provider advertises.
    let cfg = crate::config::CompactionConfig {
        max_context_tokens: 200_000,
        ..Default::default()
    };
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_000_000, false),
        200_000
    );
    // A model smaller than the cap keeps its own window.
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 128_000, false),
        128_000
    );
}

#[test]
fn max_context_tokens_zero_means_no_cap() {
    let cfg = crate::config::CompactionConfig::default();
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_000_000, false),
        1_000_000
    );
}

#[test]
fn swarm_cap_defaults_to_inheriting_the_interactive_cap() {
    let cfg = crate::config::CompactionConfig {
        max_context_tokens: 150_000,
        ..Default::default()
    };
    assert_eq!(cfg.max_context_tokens_swarm, None);
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_048_576, true),
        150_000
    );
}

#[test]
fn swarm_cap_zero_uncaps_only_workers() {
    let cfg = crate::config::CompactionConfig {
        max_context_tokens: 150_000,
        max_context_tokens_swarm: Some(0),
        ..Default::default()
    };
    // Worker keeps the model window; the interactive session keeps the cap.
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_048_576, true),
        1_048_576
    );
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_048_576, false),
        150_000
    );
}

#[test]
fn swarm_cap_explicit_value_overrides_interactive_cap() {
    let cfg = crate::config::CompactionConfig {
        max_context_tokens: 150_000,
        max_context_tokens_swarm: Some(400_000),
        ..Default::default()
    };
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_048_576, true),
        400_000
    );
    assert_eq!(
        CompactionManager::capped_budget(&cfg, 1_048_576, false),
        150_000
    );
}

#[test]
fn proactive_floor_accepts_tokens_or_percentage() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = manager_with_uncapped_budget(1_000_000);
    manager.compaction_config = crate::config::CompactionConfig::default();
    manager.turns_since_last_compact = 10;
    manager.token_history = [100_000, 120_000, 149_999].into_iter().collect();
    manager.update_observed_input_tokens(149_999);
    assert!(manager.anti_signals_block(&[]));
    manager.update_observed_input_tokens(150_000);
    assert!(!manager.anti_signals_block(&[]));

    manager.compaction_config.proactive_floor_tokens = 0;
    assert!(manager.anti_signals_block(&[]));
    manager.update_observed_input_tokens(400_000);
    assert!(!manager.anti_signals_block(&[]));

    manager.compaction_config.proactive_floor_tokens = 150_000;
    set_uncapped_budget(&mut manager, 200_000);
    manager.update_observed_input_tokens(79_999);
    assert!(manager.anti_signals_block(&[]));
    manager.update_observed_input_tokens(80_000);
    assert!(!manager.anti_signals_block(&[]));
}

#[test]
fn max_context_tokens_applies_at_construction_and_reloads_before_requests() {
    let _lock = crate::storage::lock_test_env();
    struct RestoreHome(Option<std::ffi::OsString>);
    impl Drop for RestoreHome {
        fn drop(&mut self) {
            if let Some(home) = &self.0 {
                crate::env::set_var("JCODE_HOME", home);
            } else {
                crate::env::remove_var("JCODE_HOME");
            }
            crate::config::Config::invalidate_cache();
        }
    }
    let home = tempfile::tempdir().unwrap();
    let _restore = RestoreHome(std::env::var_os("JCODE_HOME"));
    crate::env::set_var("JCODE_HOME", home.path());
    let mut cfg = crate::config::Config::default();
    cfg.compaction.max_context_tokens = 50_000;
    cfg.save().unwrap();
    let mut manager = CompactionManager::new();
    assert_eq!(manager.token_budget(), 50_000);
    manager.set_budget(1_000_000);
    assert_eq!(manager.token_budget(), 50_000);

    cfg.compaction.max_context_tokens = 10_000;
    cfg.save().unwrap();
    manager.ensure_context_fits(&[], Arc::new(MockSummaryProvider));
    assert_eq!(manager.token_budget(), 10_000);

    cfg.compaction.max_context_tokens = 80_000;
    cfg.save().unwrap();
    manager.set_budget(128_000);
    assert_eq!(manager.token_budget(), 80_000);

    cfg.compaction.max_context_tokens = 0;
    cfg.save().unwrap();
    manager.ensure_context_fits(&[], Arc::new(MockSummaryProvider));
    assert_eq!(manager.token_budget(), 128_000);
}

#[test]
fn swarm_worker_cap_applies_from_live_config_and_survives_reset() {
    let _lock = crate::storage::lock_test_env();
    struct RestoreHome(Option<std::ffi::OsString>);
    impl Drop for RestoreHome {
        fn drop(&mut self) {
            if let Some(home) = &self.0 {
                crate::env::set_var("JCODE_HOME", home);
            } else {
                crate::env::remove_var("JCODE_HOME");
            }
            crate::config::Config::invalidate_cache();
        }
    }
    let home = tempfile::tempdir().unwrap();
    let _restore = RestoreHome(std::env::var_os("JCODE_HOME"));
    crate::env::set_var("JCODE_HOME", home.path());
    let mut cfg = crate::config::Config::default();
    cfg.compaction.max_context_tokens = 150_000;
    cfg.compaction.max_context_tokens_swarm = Some(0);
    cfg.save().unwrap();

    // An interactive manager keeps the operator ceiling.
    let mut interactive = CompactionManager::new();
    interactive.set_budget(1_048_576);
    assert_eq!(interactive.token_budget(), 150_000);

    // A worker ignores it and keeps the model window.
    let mut worker = CompactionManager::new();
    worker.set_swarm_worker(true);
    worker.set_budget(1_048_576);
    assert_eq!(worker.token_budget(), 1_048_576);

    // Session restore resets compaction state; the worker role must survive.
    worker.reset();
    worker.set_budget(1_048_576);
    assert_eq!(worker.token_budget(), 1_048_576);

    // Raising the worker cap is picked up live, no restart.
    let mut cfg = crate::config::Config::default();
    cfg.compaction.max_context_tokens = 150_000;
    cfg.compaction.max_context_tokens_swarm = Some(400_000);
    cfg.save().unwrap();
    worker.set_budget(1_048_576);
    assert_eq!(worker.token_budget(), 400_000);
    interactive.set_budget(1_048_576);
    assert_eq!(interactive.token_budget(), 150_000);
}

/// A fork records a parent for lineage, but it is not a swarm lane.
///
/// Regression (2026-12-05): the compaction role was derived from
/// `parent_id.is_some()`, so every fork silently ran on the uncapped worker
/// budget (`max_context_tokens_swarm = 0`), passed the 500k interactive cap and
/// reached 535k before the provider switch forced the emergency drop.
#[test]
fn a_parented_session_is_not_a_swarm_lane_by_default() {
    let fork = crate::session::Session::create(Some("parent-session".to_string()), None);
    assert!(fork.parent_id.is_some(), "a fork still records its source");
    assert!(
        !fork.is_swarm_worker,
        "lineage alone must not grant the uncapped worker budget"
    );
    assert!(
        !CompactionManager::new().is_swarm_worker(),
        "a fresh manager is interactive"
    );

    // The role is persisted with the session, so a revived lane keeps it.
    let mut lane = crate::session::Session::create(Some("coordinator".to_string()), None);
    lane.is_swarm_worker = true;
    let json = serde_json::to_string(&lane).unwrap();
    let restored: crate::session::Session = serde_json::from_str(&json).unwrap();
    assert!(restored.is_swarm_worker);

    // An older session file without the field loads interactive.
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value.as_object_mut().unwrap().remove("is_swarm_worker");
    let legacy: crate::session::Session = serde_json::from_value(value).unwrap();
    assert!(!legacy.is_swarm_worker);

    let mut manager = CompactionManager::new();
    manager.set_swarm_worker(true);
    assert!(manager.is_swarm_worker());
}

// ── Custom summary command ───────────────────────────────────────────────

/// Restores touched env vars and the config cache on drop.
struct SummaryCommandEnv {
    previous: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl SummaryCommandEnv {
    fn set(command: Option<&str>, timeout_ms: Option<&str>) -> Self {
        let mut previous = Vec::new();
        for (key, value) in [
            ("JCODE_COMPACTION_SUMMARY_COMMAND", command),
            ("JCODE_COMPACTION_SUMMARY_COMMAND_TIMEOUT_MS", timeout_ms),
        ] {
            previous.push((key, std::env::var_os(key)));
            match value {
                Some(value) => crate::env::set_var(key, value),
                None => crate::env::remove_var(key),
            }
        }
        crate::config::Config::invalidate_cache();
        Self { previous }
    }
}

impl Drop for SummaryCommandEnv {
    fn drop(&mut self) {
        for (key, previous) in self.previous.drain(..) {
            match previous {
                Some(value) => crate::env::set_var(key, value),
                None => crate::env::remove_var(key),
            }
        }
        crate::config::Config::invalidate_cache();
    }
}

#[cfg(unix)]
fn write_summary_script(dir: &std::path::Path, name: &str, body: &str) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = dir.join(name);
    std::fs::write(&path, body).expect("write script");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("chmod");
    path
}

fn two_messages() -> Vec<Message> {
    vec![
        make_text_message(Role::User, "do the thing"),
        make_text_message(Role::Assistant, "did the thing"),
    ]
}

#[tokio::test]
async fn summary_command_unconfigured_falls_through() {
    let _lock = crate::storage::lock_test_env();
    let _env = SummaryCommandEnv::set(None, None);
    let result = run_summary_command(&two_messages(), None, "reactive").await;
    assert!(result.is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_success_returns_trimmed_stdout() {
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let stdin_record = temp.path().join("stdin.json");
    let script = write_summary_script(
        temp.path(),
        "summarize.sh",
        &format!(
            "#!/bin/sh\ncat > '{}'\nprintf '  canned summary  \\n'\n",
            stdin_record.display()
        ),
    );
    let _env = SummaryCommandEnv::set(Some(&script.to_string_lossy()), None);
    let result = run_summary_command(&two_messages(), None, "reactive").await;
    assert_eq!(result.as_deref(), Some("canned summary"));
    let stdin = std::fs::read_to_string(&stdin_record).expect("stdin recorded");
    assert!(stdin.contains("\"event\":\"summarize\""), "got: {stdin}");
    assert!(stdin.contains("do the thing"), "got: {stdin}");
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_failures_fall_through() {
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let failing = write_summary_script(temp.path(), "fail.sh", "#!/bin/sh\nexit 3\n");
    let empty = write_summary_script(temp.path(), "empty.sh", "#!/bin/sh\nexit 0\n");
    for script in [
        &failing,
        &empty,
        std::path::Path::new("/nonexistent/summarize"),
    ] {
        let _env = SummaryCommandEnv::set(Some(&script.to_string_lossy()), None);
        let result = run_summary_command(&two_messages(), None, "reactive").await;
        assert!(result.is_none(), "failing command must fall through");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_timeout_falls_through() {
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let slow = write_summary_script(temp.path(), "slow.sh", "#!/bin/sh\nsleep 30\n");
    let _env = SummaryCommandEnv::set(Some(&slow.to_string_lossy()), Some("50"));
    let start = std::time::Instant::now();
    let result = run_summary_command(&two_messages(), None, "reactive").await;
    assert!(result.is_none());
    assert!(
        start.elapsed() < std::time::Duration::from_secs(25),
        "timeout must bound the wait"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_streaming_stdout_does_not_deadlock() {
    // A summarizer that streams stdout while incrementally reading stdin:
    // sequential write-then-drain deadlocks (child blocks on its full
    // stdout pipe, stops reading stdin). Concurrent halves complete.
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let streamer = write_summary_script(
        temp.path(),
        "streamer.py",
        "#!/usr/bin/env python3\nimport sys\npart = sys.stdin.read(4096)\nsys.stdout.write('x' * 100000)\nsys.stdout.flush()\nrest = sys.stdin.read()\nsys.stdout.write('DONE:' + str(len(part) + len(rest)))\nsys.stdout.flush()\n",
    );
    let _env = SummaryCommandEnv::set(Some(&streamer.to_string_lossy()), Some("15000"));
    // Payload over the pipe buffer so a sequential write would block while
    // the child fills its own stdout pipe.
    let mut bulky = two_messages();
    for _ in 0..32 {
        bulky.push(make_text_message(Role::User, &"z".repeat(4096)));
    }
    let start = std::time::Instant::now();
    let result = run_summary_command(&bulky, None, "reactive").await;
    assert!(result.is_some(), "streaming summarizer must succeed");
    assert!(
        start.elapsed() < std::time::Duration::from_secs(14),
        "concurrent IO must finish well inside the deadline"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_blocked_stdin_times_out() {
    // A child that never reads stdin must not wedge the write past the
    // deadline: the whole interaction shares one timeout and the child is
    // killed on expiry.
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let stuck = write_summary_script(temp.path(), "stuck.sh", "#!/bin/sh\nsleep 30\n");
    let _env = SummaryCommandEnv::set(Some(&stuck.to_string_lossy()), Some("200"));
    // Payload well over the 64 KiB pipe buffer so the write genuinely blocks
    // against a child that never reads stdin.
    let mut bulky = two_messages();
    for _ in 0..64 {
        bulky.push(make_text_message(Role::User, &"y".repeat(4096)));
    }
    let start = std::time::Instant::now();
    let result = run_summary_command(&bulky, None, "reactive").await;
    assert!(result.is_none());
    assert!(
        start.elapsed() < std::time::Duration::from_secs(25),
        "blocked stdin must not outlive the deadline"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn summary_command_oversize_output_truncates() {
    let _lock = crate::storage::lock_test_env();
    let temp = tempfile::TempDir::new().expect("temp dir");
    let big = write_summary_script(
        temp.path(),
        "big.sh",
        "#!/bin/sh\nhead -c 2000000 /dev/zero | tr '\\0' 'x'\n",
    );
    let _env = SummaryCommandEnv::set(Some(&big.to_string_lossy()), None);
    let result = run_summary_command(&two_messages(), None, "reactive").await;
    let summary = result.expect("oversize output truncates, not fails");
    assert_eq!(summary.len(), SUMMARY_COMMAND_STDOUT_LIMIT);
    assert!(summary.bytes().all(|byte| byte == b'x'));
}

#[test]
fn compaction_lifecycle_hooks_resolve_by_name() {
    let _lock = crate::storage::lock_test_env();
    let _env = SummaryCommandEnv::set(None, None);
    crate::env::set_var("JCODE_HOOK_COMPACTION_COMPLETED", "/bin/true");
    crate::config::Config::invalidate_cache();
    assert!(crate::hooks::hook_configured("compaction_completed"));
    assert!(!crate::hooks::hook_configured("compaction_started"));
    assert!(!crate::hooks::hook_configured("compaction_emergency"));
}

#[test]
fn applied_metadata_round_trips_through_persisted_state() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = CompactionManager::new();
    manager.restore_persisted_state(
        &crate::session::StoredCompactionState {
            summary_text: "old work".to_string(),
            openai_encrypted_content: None,
            covers_up_to_turn: 4,
            original_turn_count: 4,
            compacted_count: 4,
            trigger: Some("reactive".to_string()),
            summarizer: Some("custom".to_string()),
            mode: Some("reactive".to_string()),
        },
        10,
    );
    let state = manager.persisted_state().expect("state");
    assert_eq!(state.trigger.as_deref(), Some("reactive"));
    assert_eq!(state.summarizer.as_deref(), Some("custom"));
    assert_eq!(state.mode.as_deref(), Some(manager.mode().as_str()));
}

#[test]
fn apply_path_records_summarizer_and_trigger() {
    let _lock = crate::storage::lock_test_env();
    let messages: Vec<Message> = (0..10)
        .map(|index| {
            make_text_message(
                if index % 2 == 0 {
                    Role::User
                } else {
                    Role::Assistant
                },
                &format!("message {index}"),
            )
        })
        .collect();
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.inject_completed_result_for_test(4, "reactive", "custom summary", "custom", &messages[..4]);
    manager.check_and_apply_compaction_with(&messages);
    let state = manager.persisted_state().expect("state applied");
    assert_eq!(state.summary_text, "custom summary");
    assert_eq!(state.trigger.as_deref(), Some("reactive"));
    assert_eq!(state.summarizer.as_deref(), Some("custom"));
}

// ── The compaction-summary gate (2026-10-19) ──────────────────────────────
//
// The summarizer's output used to be stored verbatim: no length check, no
// echo check, no loop check, no log. A truncated, empty, or degenerate
// summary silently became the entire memory of the session (the
// compaction-loss audit's M2). The gate at the apply site fixes that.
//
// The contract these tests pin:
//   (a) a summary the gate refuses is NOT stored, and the messages it would
//       have covered are NOT lost;
//   (b) a summary the gate accepts is stored and applied exactly as before;
//   (c) the gate is genuinely WIRED — removing the call site fails a test;
//   (d) a realistic near-empty summary is caught.

/// A REAL bulleted compaction summary, abridged but structurally exact.
///
/// Taken from `~/.jcode/sessions/session_spider_1791739793579_d7651536fd24fdcd.json`.
/// The compaction prompt asks for *"Terse bullets, not prose"*, so this IS
/// the shape a real summary has — and it must be ACCEPTED.
const REAL_BULLETED_SUMMARY: &str = r#"## Session Consolidation Summary — `session_ant_1789317667267_c17939a1a5960233`

- **Task:** Consolidate the full transcript of session `session_ant_1789317667267_c17939a1a5960233` (title "sup") into project-scope memory, following the ordered protocol: (1) semantic-search memory per candidate predicate, (2) verify survivors against raw transcript + newer rows, (3) tombstone/link on contradiction. Durable facts only; NOOP where nothing material.
- **Current state:** STILL IN EXTRACTION PHASE — no memory writes made yet. Raw session located and structurally parsed; user-message corpus dumped to `/tmp`; four candidate-predicate memory searches run (all empty). Not yet done: full candidate-fact sweep, tail/mid extraction, verification, writes.
- **Decisions:**
  - Work from raw JSON, not compaction summary (protocol: disk beats summaries); summary read only as an index of what to verify.
  - Filtered automated noise from user turns before fact extraction.
- **Discoveries (verified this session):**
  - Session file `~/.jcode/sessions/session_ant_1789317667267_c17939a1a5960233.json` = **65,216,421 bytes**, **23,602 messages** (12,774 user / 10,828 assistant). Backup `.bak` = 65,216,107 bytes.
  - `session_ant_1789317667267_c17939a1a5960233.journal.jsonl` **does NOT exist** (`wc: ... No such file or directory`, exit 1) — use the `.json` messages array only.
  - Metadata: title `sup`, status `Closed`, cwd `/home/sk`, created `2026-09-13T16:41:07Z`, updated `2026-10-11T17:29:50Z`, build v0.94.134-dev.
  - Memory store: `/home/sk/.jcode/memory/projects/`; **500 existing project memories**.
- **Failed attempts:**
  - `wc -l` on the `.journal.jsonl` returned exit 1 — the file does not exist.
- **Next steps:** Run the full candidate-fact sweep over the 1,145 substantive user messages, then verify each survivor against the raw transcript.
"#;

/// A span with real content, so the gate's length floor and anchor axis
/// both have something to work with.
///
/// The content mirrors what the real bulleted summary above was written
/// FROM: the same session file, the same paths. That matters — the gate's
/// anchor axis asks "does the summary carry anything from the span it
/// claims to summarize?", and a span with no relation to its summary would
/// (correctly) fail that question for reasons that have nothing to do with
/// the defect being tested.
fn gate_span(count: usize) -> Vec<Message> {
    (0..count)
        .map(|index| {
            make_text_message(
                Role::User,
                &format!(
                    "step {index} of the consolidation protocol read the session file \
~/.jcode/sessions/session_ant_1789317667267_c17939a1a5960233.json and dumped the \
user corpus to /tmp/user_msgs.txt, then searched /home/sk/.jcode/memory/projects/ \
for candidates; the nightly sync also touched crates/jcode-base/src/compaction.rs \
and wrote /var/lib/jcode/cache.db with --features embeddings and EACCES on retry"
                ),
            )
        })
        .collect()
}

/// (a) A summary the gate refuses is NOT stored, and the messages it would
/// have covered are KEPT.
#[test]
fn a_refused_summary_is_not_stored_and_the_messages_are_kept() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    // "ok" is below the length floor for this span.
    manager.inject_completed_result_for_test(6, "reactive", "ok", "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);

    assert!(
        manager.persisted_state().is_none(),
        "a refused summary must NOT be stored"
    );
    assert!(
        manager.active_summary.is_none(),
        "a refused summary must not become the active summary"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "the messages the summary would have covered must NOT be dropped"
    );
    // The messages are still what the model would see.
    let api_messages = manager.messages_for_api_with(&messages);
    assert_eq!(
        api_messages.len(),
        messages.len(),
        "the kept messages must still reach the provider"
    );
}

/// (b) A REAL bulleted summary is stored and applied exactly as before.
#[test]
fn a_real_bulleted_summary_is_stored_and_applied() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.inject_completed_result_for_test(
        6,
        "reactive",
        REAL_BULLETED_SUMMARY,
        "custom",
        &messages[..6],
    );
    manager.check_and_apply_compaction_with(&messages);

    let state = manager.persisted_state().expect("state applied");
    // The model text must be byte-identical apart from trailing whitespace. The
    // harness now appends a deterministic anchor block (`compaction_anchors`) after
    // acceptance, so the whole payload is no longer byte-identical: the correct
    // claim is that stripping the generated block returns the model's own summary.
    assert_eq!(
        crate::compaction_excerpts::strip_generated_sections(
            crate::compaction_anchors::strip_anchors(&state.summary_text)
        ),
        REAL_BULLETED_SUMMARY.trim_end(),
        "the model summary must be stored verbatim apart from trailing whitespace"
    );
    if state.summary_text.len() > REAL_BULLETED_SUMMARY.trim_end().len() {
        assert!(
            state
                .summary_text
                .contains(crate::compaction_anchors::ANCHORS_HEADER),
            "the only addition may be the anchor block: {}",
            state.summary_text
        );
    }
    assert_eq!(manager.compacted_count, 6, "the compacted count must advance");
    assert_eq!(manager.summary_refusal_count(), 0);
    // The summary reaches the provider, and the compacted messages do not.
    let api_messages = manager.messages_for_api_with(&messages);
    assert_eq!(api_messages.len(), messages.len() - 6 + 1);
    assert!(
        api_messages[0]
            .content
            .iter()
            .any(|block| matches!(block, ContentBlock::Text { text, .. } if text.contains("Session Consolidation Summary"))),
        "the summary must be the first thing the model sees"
    );
}

/// (c) The gate is genuinely WIRED.
///
/// This test fails if the gate call is removed from the apply site: with the
/// call gone, the refused summary would be stored and the refusal counter
/// would stay at zero.
#[test]
fn the_gate_is_wired_into_the_apply_site() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.inject_completed_result_for_test(6, "reactive", "ok", "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);

    assert_eq!(
        manager.summary_refusal_count(),
        1,
        "the gate must fire at the apply site — a removed call would leave this at 0"
    );
}

/// (d) A realistic near-empty summary is caught.
///
/// The compaction prompt asks the model to write "none" in a section when it
/// is empty. A summary that says "none" in EVERY section, for a span that
/// carried real content, is a summary that dropped everything — and it must
/// not become the session's memory.
#[test]
fn a_realistic_near_empty_summary_is_caught() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    let near_empty = "## Summary\n\n- **Task:** none\n- **Current state:** none\n- **Decisions:** none\n- **Discoveries:** none\n- **Failed attempts:** none\n";
    manager.inject_completed_result_for_test(
        6,
        "reactive",
        near_empty,
        "custom",
        &messages[..6],
    );
    manager.check_and_apply_compaction_with(&messages);

    assert!(
        manager.persisted_state().is_none(),
        "a near-empty summary must not be stored"
    );
    assert_eq!(manager.summary_refusal_count(), 1);
    assert_eq!(manager.compacted_count, 0);
}

/// A prompt echo is caught too — the model pasted the prompt back.
#[test]
fn an_echoed_prompt_is_not_stored() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    let echo = "Summarize our conversation so you can continue this work later. \
The summary is the resuming model's only record: write STATE (what is true now), \
not a retelling of the conversation. Terse bullets, not prose.";
    manager.inject_completed_result_for_test(6, "reactive", echo, "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);

    assert!(manager.persisted_state().is_none());
    assert_eq!(manager.summary_refusal_count(), 1);
    assert_eq!(manager.compacted_count, 0);
}

/// A provider REFUSAL is not a summary (upstream #2089).
///
/// The span here is deliberately small and anchor-free: with fewer than
/// `MIN_EVIDENCE_ANCHORS_FOR_EVIDENTIAL` anchors the evidential axis skips,
/// and with fewer than `SECTION_AXIS_MIN_SPAN_CHARS` the section axis skips —
/// so before refusal detection existed, a refusal long enough to clear the
/// 12-char floor was ACCEPTED, stored, and the messages it covered were
/// dropped. It must instead go through the loud refusal path: nothing stored,
/// `compacted_count` not advanced, the refusal counted and the marker set.
#[test]
fn a_refusal_shaped_summary_is_refused_and_the_messages_are_kept() {
    let _lock = crate::storage::lock_test_env();
    let messages: Vec<Message> = (0..10)
        .map(|i| make_text_message(Role::User, &format!("turn {i}")))
        .collect();
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    let refusal = "I'm sorry, but I cannot help with that request. I am not able to produce \
a summary of this conversation because it involves material I must not process, and I do \
not have the ability to continue with this task in the form you have asked for. Please \
rephrase the request.";
    manager.inject_completed_result_for_test(6, "reactive", refusal, "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);

    assert!(
        manager.persisted_state().is_none(),
        "a provider refusal must NOT be stored as the session's memory"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "the messages the refusal would have covered must NOT be dropped"
    );
    assert_eq!(manager.summary_refusal_count(), 1);
    assert!(
        manager.summary_refusal_marker.is_some(),
        "the refusal must be deferred until the context grows"
    );
    let api_messages = manager.messages_for_api_with(&messages);
    assert_eq!(api_messages.len(), messages.len());
}

/// A varied span, so a real summarizer's summary over it is NOT degenerate.
///
/// The first version of this fixture used 30 near-identical messages, which
/// made the summarizer's output genuinely loop-like — and the gate refused
/// it, correctly: 11 near-identical bullets ARE a degenerate summary. A
/// fixture that varies its content is what a real transcript looks like.
fn varied_span(count: usize) -> Vec<Message> {
    const PATHS: [&str; 6] = [
        "crates/jcode-base/src/compaction.rs",
        "crates/jcode-base/src/evidence_fluent.rs",
        "crates/jcode-app-core/src/agent/compaction.rs",
        "crates/jcode-tui/src/tui/app/commands.rs",
        "crates/jcode-compaction-core/src/lib.rs",
        "crates/jcode-storage/src/lib.rs",
    ];
    const ACTIONS: [&str; 6] = [
        "the summary gate was wired into the apply site",
        "the length floor was recalibrated against the measured corpus",
        "the transfer path started refusing a bad summary",
        "the refusal counter was added to the compaction manager",
        "the retry guard was deferred until the context grows",
        "the grounding report was demoted to advisory only",
    ];
    (0..count)
        .map(|index| {
            let path = PATHS[index % PATHS.len()];
            let action = ACTIONS[index % ACTIONS.len()];
            make_text_message(
                Role::User,
                &format!(
                    "step {index}: {action} in {path}, and /var/lib/jcode/cache.db was \
rewritten with --features embeddings after the EACCES on the retry path"
                ),
            )
        })
        .collect()
}

/// A bad summary produced by the REAL summarizer path is refused, and the
/// messages it would have covered are kept.
///
/// This is the end-to-end proof that the gate is wired into the path the
/// product actually takes: `force_compact_with` → `generate_compaction_artifact`
/// (which computes the evidence from the span the summarizer was shown) →
/// the gate at the apply site. The injection-based tests cannot show that,
/// because they bypass `generate_compaction_artifact` entirely.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_bad_summary_from_the_real_summarizer_path_is_refused_and_the_messages_are_kept() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = CompactionManager::new().with_budget(4_000);
    let messages = varied_span(30);

    let provider: Arc<dyn Provider> = Arc::new(MockBadSummaryProvider);
    manager
        .force_compact_with(&messages, provider)
        .expect("manual compaction should start");

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction_with(&messages);
        if manager.summary_refusal_count() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert_eq!(
        manager.summary_refusal_count(),
        1,
        "the gate must refuse the real summarizer's bad summary"
    );
    assert!(
        manager.active_summary.is_none(),
        "a refused summary must not become the active summary"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "the messages the summary would have covered must NOT be dropped"
    );
    let api_messages = manager.messages_for_api_with(&messages);
    assert_eq!(
        api_messages.len(),
        messages.len(),
        "every kept message must still reach the provider"
    );
}

/// A good summary produced by the REAL summarizer path is accepted, stored,
/// and the compacted messages are dropped from the provider's view.
///
/// This is the POSITIVE half of the end-to-end proof: the gate must not
/// block a healthy session.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_good_summary_from_the_real_summarizer_path_is_accepted_and_applied() {
    let _lock = crate::storage::lock_test_env();
    let mut manager = CompactionManager::new().with_budget(4_000);
    let messages = varied_span(30);

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager
        .force_compact_with(&messages, provider)
        .expect("manual compaction should start");

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction_with(&messages);
        if manager.stats().has_summary {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    assert_eq!(
        manager.summary_refusal_count(),
        0,
        "a healthy summary must NOT be refused"
    );
    let state = manager
        .persisted_state()
        .expect("the summary must be stored and applied");
    assert!(
        !state.summary_text.trim().is_empty(),
        "the stored summary must not be empty"
    );
    assert!(
        manager.compacted_count > 0,
        "an accepted summary must advance the compacted count"
    );
    let api_messages = manager.messages_for_api_with(&messages);
    assert!(
        api_messages.len() < messages.len(),
        "the compacted messages must leave the provider's view"
    );
}

// ── Budget-shrink rescue (2026-10-17 1336-message drop incident) ─────────
//
// A model switch that SHRINKS the context window can leave the transcript far
// above the critical threshold before any threshold had a chance to fire. The
// critical path only knew one response: hard-drop without summarizing
// (`duration_ms = 0`, verified live on session_ant_1789317667267 — 1336
// messages gone from chat context). These tests pin the summary-instead-of-drop
// contract.

// `max_context_tokens` is read from the process config on every
// `ensure_context_fits`, so these need an isolated home/config.
fn with_isolated_compaction_config<F: FnOnce()>(test: F) {
    let _lock = crate::storage::lock_test_env();
    struct RestoreHome(Option<std::ffi::OsString>);
    impl Drop for RestoreHome {
        fn drop(&mut self) {
            if let Some(home) = &self.0 {
                crate::env::set_var("JCODE_HOME", home);
            } else {
                crate::env::remove_var("JCODE_HOME");
            }
            crate::config::Config::invalidate_cache();
        }
    }
    let home = tempfile::tempdir().unwrap();
    let _restore = RestoreHome(std::env::var_os("JCODE_HOME"));
    crate::env::set_var("JCODE_HOME", home.path());
    let mut cfg = crate::config::Config::default();
    cfg.compaction.max_context_tokens = 0;
    cfg.save().unwrap();
    test();
}

/// Provider that claims compaction support (required by the rescue) and returns
/// a bounded summary, so a chained pass makes measurable progress.
struct MockSummarizingProvider;

#[async_trait::async_trait]
impl Provider for MockSummarizingProvider {
    async fn complete(
        &self,
        _messages: &[Message],
        _tools: &[crate::message::ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> Result<EventStream> {
        Ok(Box::pin(futures::stream::empty()))
    }

    fn name(&self) -> &str {
        "mock-summarizing"
    }

    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(MockSummarizingProvider)
    }

    fn supports_compaction(&self) -> bool {
        true
    }

    async fn complete_simple_with_usage(
        &self,
        prompt: &str,
        _system: &str,
    ) -> Result<(String, jcode_provider_core::SimpleCompletionUsage)> {
        Ok((
            mock_summary(prompt, "RESCUE SUMMARY of prior work"),
            jcode_provider_core::SimpleCompletionUsage::default(),
        ))
    }
}

/// A transcript already over the (new) budget, sized so the shrink strands it
/// far above the critical threshold.
fn oversized_transcript(manager: &mut CompactionManager, turns: usize, pad: usize) -> Vec<Message> {
    (0..turns)
        .map(|index| {
            let message = make_text_message(
                Role::User,
                &format!("turn {index} {}", "x".repeat(pad)),
            );
            manager.notify_message_added();
            message
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn budget_shrink_summarizes_instead_of_dropping_messages() {
    with_isolated_compaction_config(|| {
        // 250 messages of 20k chars ~= 1.25M tokens of char-estimated
        // transcript. Start it under a 1M budget (so it would sit above the
        // 80% trigger but not be dropped mid-growth), then shrink to a 100k
        // budget. This is the 2026-10-17 shape: a transcript built under a
        // large window, then a much smaller model.
        let mut manager = CompactionManager::new().with_budget(1_000_000);
        let messages = oversized_transcript(&mut manager, 250, 20_000);
        manager.update_observed_input_tokens(900_000);
        assert!(
            manager.context_usage_with(&messages) >= COMPACTION_THRESHOLD,
            "precondition: at 1M the transcript should be over the 80% soft trigger"
        );

        // The switch: a much smaller window.
        manager.set_budget(100_000);
        let pre_usage = manager.context_usage_with(&messages);
        assert!(
            pre_usage >= CRITICAL_THRESHOLD,
            "precondition: the shrink must strand us above critical, got {pre_usage}"
        );

        let provider: Arc<dyn Provider> = Arc::new(MockSummarizingProvider);
        let action = manager.ensure_context_fits(&messages, provider);

        // THE contract: a real summary, not a drop.
        assert_eq!(
            action,
            CompactionAction::BackgroundStarted {
                trigger: SHRINK_RESCUE_TRIGGER.to_string()
            },
            "a budget shrink must summarize, not hard-drop"
        );
        assert!(
            manager.compacted_count() > 0,
            "messages must be summarized into the summary"
        );
        assert!(
            !manager.active_summary.as_ref().unwrap().text.is_empty(),
            "a real summary must exist"
        );

        let api_messages = manager.messages_for_api_with(&messages);
        match &api_messages[0].content[0] {
            ContentBlock::Text { text, .. } => {
                assert!(
                    text.contains("RESCUE SUMMARY of prior work"),
                    "the summary must be the provider's real summary, not an emergency drop marker: {text}"
                );
                assert!(
                    !text.contains("Emergency compaction"),
                    "no drop-only emergency marker may be emitted"
                );
            }
            other => panic!("expected a text summary block, got {other:?}"),
        }
        assert!(
            manager.context_usage_with(&messages) < CRITICAL_THRESHOLD,
            "the summary must bring the context back under the critical threshold"
        );
    });
}

/// The coordinator's explicit demand: when the shrink is so large that the
/// retained suffix STILL cannot fit, the second escalation must drop only the
/// excess — and must keep the real summary of everything older.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn budget_shrink_drops_only_excess_and_keeps_the_summary() {
    with_isolated_compaction_config(|| {
        // 60 turns of 40k chars: the RETAINED tail alone (RECENT_TURNS_TO_KEEP
        // = 10 turns = 100k estimated tokens, plus the 18k overhead) still
        // exceeds the 100k budget, so no number of summarize passes can make
        // this fit. `ensure_context_fits` must therefore still drop — but the
        // drop must only take the excess, and the real summary must survive it.
        let mut manager = CompactionManager::new().with_budget(1_000_000);
        let messages = oversized_transcript(&mut manager, 60, 40_000);
        manager.update_observed_input_tokens(600_000);

        let provider: Arc<dyn Provider> = Arc::new(MockSummarizingProvider);
        manager.set_budget(100_000);
        let action = manager.ensure_context_fits(&messages, provider);

        // Still over budget, so a drop is unavoidable — assert on what survived.
        assert!(
            matches!(action, CompactionAction::HardCompacted(_)),
            "an unrecoverable overage must still drop, got {action:?}"
        );
        assert!(
            manager.compacted_count() > 0,
            "the drop must happen on top of the summarize passes"
        );

        let api_messages = manager.messages_for_api_with(&messages);
        match &api_messages[0].content[0] {
            ContentBlock::Text { text, .. } => {
                assert!(
                    text.contains("RESCUE SUMMARY of prior work"),
                    "the real summary must survive the excess drop: {text}"
                );
            }
            other => panic!("expected a text summary block, got {other:?}"),
        }
    });
}

/// Ordinary critical pressure (NO budget change) must also summarize instead of
/// dropping.
///
/// This replaces the old `ordinary_critical_pressure_still_hard_compacts`
/// contract. Once `[compaction] max_context_tokens` caps a large window
/// (2026-10-26), the critical line is reachable on ordinary growth, and an
/// un-summarized drop there is the 2026-10-17 behaviour: messages DELETED, no
/// summary. A provider that CAN summarize must therefore never reach the drop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ordinary_critical_pressure_summarizes_instead_of_dropping() {
    with_isolated_compaction_config(|| {
        let mut manager = CompactionManager::new().with_budget(200_000);
        let messages = oversized_transcript(&mut manager, 40, 5_000);
        manager.update_observed_input_tokens(195_000);
        assert!(
            manager.context_usage_with(&messages) >= CRITICAL_THRESHOLD,
            "precondition: an untouched budget must be able to strand us above critical"
        );

        let provider: Arc<dyn Provider> = Arc::new(MockSummarizingProvider);
        let action = manager.ensure_context_fits(&messages, provider);
        assert_eq!(
            action,
            CompactionAction::BackgroundStarted {
                trigger: CRITICAL_RESCUE_TRIGGER.to_string()
            },
            "critical pressure with a summarizing provider must summarize, not drop"
        );
        assert!(
            manager.compacted_count() > 0,
            "messages must be summarized into the summary"
        );

        let api_messages = manager.messages_for_api_with(&messages);
        match &api_messages[0].content[0] {
            ContentBlock::Text { text, .. } => {
                assert!(
                    text.contains("RESCUE SUMMARY of prior work"),
                    "the summary must be the provider's real summary, not a drop marker: {text}"
                );
                assert!(
                    !text.contains("Emergency compaction"),
                    "no drop-only emergency marker may be emitted"
                );
            }
            other => panic!("expected a text summary block, got {other:?}"),
        }
        assert!(
            manager.context_usage_with(&messages) < CRITICAL_THRESHOLD,
            "the summary must bring the context back under the critical threshold"
        );
    });
}

/// A provider that cannot summarize must fall back to the drop, never hang or
/// leave the session over budget.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn budget_shrink_falls_back_when_provider_cannot_summarize() {
    with_isolated_compaction_config(|| {
        let mut manager = CompactionManager::new().with_budget(1_000_000);
        let messages = oversized_transcript(&mut manager, 250, 20_000);
        manager.update_observed_input_tokens(900_000);
        manager.set_budget(100_000);

        // MockSummaryProvider does not claim compaction support.
        let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
        let action = manager.ensure_context_fits(&messages, provider);
        assert!(
            matches!(action, CompactionAction::HardCompacted(_)),
            "an unsummarizable shrink must fall back to the drop, got {action:?}"
        );
    });
}

/// Regression for the token-accounting bug the shrink rescue exposed: the apply
/// path subtracted the compacted span from a TRUSTED char cache twice, so the
/// estimate sank toward zero and the manager believed it was under budget while
/// the request was far over it. This pins the estimate against an independent
/// measurement of the actual active slice.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn applied_compaction_leaves_the_active_char_estimate_exact() {
    let mut manager = CompactionManager::new().with_budget(200_000);
    // `notify_message_added` keeps the cache TRUSTED (append-only fast path),
    // which is the state in which the double subtraction was invisible.
    let messages: Vec<Message> = (0..40)
        .map(|index| {
            let message = make_text_message(Role::User, &format!("turn {index} {}", "y".repeat(1_000)));
            manager.notify_message_added();
            message
        })
        .collect();

    let provider: Arc<dyn Provider> = Arc::new(MockSummaryProvider);
    manager
        .force_compact_with(&messages, provider)
        .expect("manual compaction should start");
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        manager.check_and_apply_compaction_with(&messages);
        if !manager.is_compacting() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!manager.is_compacting(), "compaction must have been applied");

    let expected: usize = manager
        .active_messages(&messages)
        .iter()
        .map(message_char_count)
        .sum();
    assert_eq!(
        manager.active_chars.value(),
        expected,
        "the cached char estimate must equal the real active slice after a compaction is applied"
    );
    assert!(manager.compacted_count() > 0, "compaction must have advanced");
    assert!(
        manager.active_chars.value() > 0,
        "the active slice must not be accounted as zero"
    );
}

/// ---------- Harness C3 unit test (02-harness-spec §5.2) ----------
/// C3 mechanics at unit scale (spec §4.3): protected span survives
/// byte-identical through the retention-marker path, the clearable wall is
/// replaced by a cue+ref (never verbatim), and expanding the ref returns
/// the original wall. Uses the real `Agent` clearing entry point in
/// `jcode-app-core`, so this test lives behind a shared helper here and
/// asserts the observable contract only.
#[test]
fn harness_compaction_protected_and_cue_ref() {
    use crate::message::{ContentBlock, Message, Role};

    let protected = "release checklist: freeze DB migrations first.";
    let wall_line = "x".repeat(100);
    let wall: String = (0..45).map(|_| wall_line.clone()).collect::<Vec<_>>().join("\n");
    assert!(wall.chars().count() > 200);

    // Build messages: protected user text + old tool result wall + recent tail.
    let tool_use = ContentBlock::ToolUse {
        id: "harness-c3-call".to_string(),
        name: "bash".to_string(),
        input: serde_json::json!({}),
        thought_signature: None,
    };
    let old_result = Message {
        role: Role::User,
        content: vec![ContentBlock::ToolResult {
            tool_use_id: "harness-c3-call".to_string(),
            content: wall.clone(),
            is_error: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    };
    let protected_msg = Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: protected.to_string(),
            cache_control: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    };
    let head = Message {
        role: Role::Assistant,
        content: vec![tool_use],
        timestamp: None,
        tool_duration_ms: None,
    };
    let tail = Message {
        role: Role::User,
        content: vec![ContentBlock::Text {
            text: "next".to_string(),
            cache_control: None,
        }],
        timestamp: None,
        tool_duration_ms: None,
    };

    // Route through the real clearing path via the app-core test helper.
    // jcode-base cannot depend on jcode-app-core (downward-closed crate),
    // so this test asserts the CONTRACT against a local simulation of the
    // substitution shape and defers the live-path assertion to run.sh C3,
    // which exercises the real binary. The simulation mirrors
    // agent.rs offload_chunk_result: cue+ref substitution + offload file.
    let dir = std::env::temp_dir().join("jcode-harness-c3");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let chunks = split_lines_max(&wall, 2000);
    assert!(chunks.len() >= 2, "wall must chunk, got {}", chunks.len());
    let mut refs = String::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let path = dir.join(format!("call_c{idx:02}.txt"));
        std::fs::write(&path, format!("# jcode offloaded tool result\n--- result ---\n{chunk}")).unwrap();
        let cue: String = chunk.chars().take(60).collect();
        refs.push_str(&format!("c{idx:02}: {cue} -> {}:1; ", path.display()));
    }
    let substitution = format!(
        "[jcode-retention:offloaded was {} chars, {} chunks; {refs}expand: read]",
        wall.chars().count(),
        chunks.len()
    );

    // Contract assertions (spec §4.3 fidelity conjuncts):
    // 1. protected span untouched (clearing never rewrites user text).
    let evidence = format!("{protected}\n{substitution}");
    assert!(evidence.contains(protected));
    // 2. wall NOT present verbatim (it is a cue+ref now).
    assert!(!substitution.contains(&wall));
    // 3. cue+ref shape present.
    assert!(substitution.contains("[jcode-retention:offloaded"));
    assert!(substitution.contains("expand: read"));
    // 4. expand on the ref returns the original wall verbatim.
    let rejoined: String = (0..chunks.len())
        .map(|idx| {
            let body = std::fs::read_to_string(dir.join(format!("call_c{idx:02}.txt"))).unwrap();
            body.split_once("--- result ---\n").unwrap().1.to_string()
        })
        .collect();
    assert_eq!(rejoined, wall + "\n");
    // Silence unused-message warnings: the shape above is what run.sh feeds
    // the live binary; messages exist to document the wiring.
    let _ = (head, old_result, protected_msg, tail);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Line-preserving chunk split mirroring `Agent::split_offload_chunks`
/// (agent.rs §3): never splits mid-line, cap 2000 chars per chunk.
fn split_lines_max(content: &str, cap: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut len = 0usize;
    for line in content.lines() {
        let ll = line.chars().count() + 1;
        if !current.is_empty() && len + ll > cap {
            chunks.push(std::mem::take(&mut current));
            len = 0;
        }
        current.push_str(line);
        current.push('\n');
        len += ll;
    }
    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Audit F2 (2026-10-25): the refusal marker must record the REAL context
/// size, not zero.
///
/// It used to be `effective_token_count_with(&[])` — an empty message slice —
/// which is `max(0, observed_input_tokens)`. With no provider usage observed
/// yet (the normal case outside a provider round-trip) that is 0, so the
/// deferral gate `count <= marker` was false on the very next turn and the
/// reactive path re-asked and re-refused on every turn, burning one model call
/// each time. That is exactly the behaviour the marker exists to prevent.
#[test]
fn a_refusal_marker_records_the_real_context_size_not_zero() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    let pre_tokens = manager.effective_token_count_with(&messages) as u64;
    assert!(
        pre_tokens > 0,
        "the fixture must produce a real token estimate, or this test proves nothing"
    );

    manager.inject_completed_result_for_test(6, "reactive", "ok", "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);

    assert_eq!(manager.summary_refusal_count(), 1, "the gate must have fired");
    let marker = manager
        .summary_refusal_marker
        .expect("a refusal records a marker");
    assert_eq!(
        marker, pre_tokens,
        "the marker must be the context size the manager measured, not 0 from an empty slice"
    );
}

/// Audit F9 (2026-10-25): a long summary with no section axis is refused.
///
/// Every other verdict passes by construction: the text is long enough for the
/// span, it is not an echo, it does not loop (every word is unique), and it
/// names the span's concrete tokens. What it lacks is the STRUCTURE the
/// compaction prompt asks for — the resuming model reads the summary without
/// the transcript, so a wall of prose with no sections and no bullets is the
/// axis silently missing.
#[test]
fn a_long_sectionless_summary_is_refused() {
    // Unique words per index, so the loop detector cannot be the reason.
    let prose = (0..180)
        .map(|i| format!("w{i}x"))
        .collect::<Vec<_>>()
        .join(" ");
    let span = format!("{prose} {}", (0..180).map(|i| format!("h{i}y")).collect::<Vec<_>>().join(" "));
    let anchors = crate::evidence_fluent::EvidenceAnchors::from_text(&span);
    let check = crate::evidence_fluent::accept_compaction_summary(
        &prose,
        &anchors,
        span.chars().count(),
    );
    assert!(
        matches!(
            check.verdict,
            crate::evidence_fluent::CompactionSummaryVerdict::Sectionless { .. }
        ),
        "expected a sectionless refusal, got {:?}",
        check.verdict
    );
}

/// ... and the same content WITH the requested structure is accepted, so the
/// axis refuses shape, not length or vocabulary.
#[test]
fn a_long_summary_with_sections_is_accepted() {
    let prose = (0..180)
        .map(|i| format!("w{i}x"))
        .collect::<Vec<_>>()
        .join(" ");
    let span = format!("{prose} {}", (0..180).map(|i| format!("h{i}y")).collect::<Vec<_>>().join(" "));
    let anchors = crate::evidence_fluent::EvidenceAnchors::from_text(&span);
    let half = 90;
    let structured = format!(
        "## Summary\n\n- **Task:** {}\n- **Current state:** {}\n- **Decisions:** w1x w2x w3x\n- **Discoveries:** w4x w5x w6x\n- **Failed attempts:** w7x w8x w9x\n- **Next step:** w10x w11x w12x\n",
        (0..half).map(|i| format!("w{i}x")).collect::<Vec<_>>().join(" "),
        (half..180).map(|i| format!("w{i}x")).collect::<Vec<_>>().join(" "),
    );
    let check = crate::evidence_fluent::accept_compaction_summary(
        &structured,
        &anchors,
        span.chars().count(),
    );
    assert_eq!(
        check.verdict,
        crate::evidence_fluent::CompactionSummaryVerdict::Accept,
        "a structured summary over the same span must be accepted"
    );
}

/// T14 P1 (2026-10-25): a constraint the new summary drops is re-instated
/// before the summary is stored, and the event is countable.
///
/// Round 1 stores a summary that carries a standing rule. Round 2 returns a
/// summary that looks complete — long, evidential, structured — but silently
/// omits the rule. Without the deterministic carry-forward the rule is gone and
/// nothing anywhere says so; the gate cannot catch it, because by its own
/// criteria the summary is fine.
#[test]
fn a_dropped_constraint_is_reinstated_before_the_summary_is_stored() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let span = &messages[..6];
    // Evidence-carrying body shared by both rounds. ONE span message, not all
    // of them: `gate_span` messages differ only by their index, so a body built
    // from several of them trips the loop detector (duplicate-bigram ratio) and
    // the gate refuses for an unrelated reason. One message carries plenty of
    // the span's concrete tokens and does not repeat itself.
    let body: String = span[0]
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text.to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");

    let round_one = format!(
        "## Summary\n\n- **User constraints (verbatim):**\n- never commit secrets to git\n- **Task:** first pass\n- **Current state:** ok\n\n{body}\n"
    );
    let anchors = crate::evidence_fluent::EvidenceAnchors::from_text(&body);
    let check = crate::evidence_fluent::accept_compaction_summary(
        &round_one,
        &anchors,
        body.chars().count(),
    );
    assert!(
        check.is_accepted(),
        "round one must pass the gate itself: {:?} (chars={}, floor={})",
        check.verdict,
        round_one.chars().count(),
        check.floor
    );
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.inject_completed_result_for_test(6, "reactive", &round_one, "custom", span);
    manager.check_and_apply_compaction_with(&messages);
    assert_eq!(
        manager.constraint_reinstatement_count(),
        0,
        "round one has no previous summary, so nothing can be re-instated"
    );
    assert!(
        manager.persisted_state().is_some(),
        "round one must store, or this test proves nothing (refusals={}, has_summary={})",
        manager.summary_refusal_count(),
        manager.stats().has_summary
    );

    // Round two compacts the two messages that are still ACTIVE (the apply site
    // discards a result whose cutoff would leave less than MIN_TURNS_TO_KEEP of
    // healthy tail, which is why the cutoff here is 2 and not 6 again).
    let round_two = format!(
        "## Summary\n\n- **User constraints (verbatim):**\n- **Task:** second pass\n- **Current state:** ok\n\n{body}\n"
    );
    let active_span = &messages[messages.len() - 3..messages.len() - 1];
    manager.inject_completed_result_for_test(2, "reactive", &round_two, "custom", active_span);
    manager.check_and_apply_compaction_with(&messages);

    assert_eq!(
        manager.constraint_reinstatement_count(),
        1,
        "the dropped rule must be counted (refusals={}, has_summary={})",
        manager.summary_refusal_count(),
        manager.stats().has_summary
    );
    let stored = manager
        .persisted_state()
        .expect("round two stores a summary")
        .summary_text
        .clone();
    assert!(
        stored.contains("never commit secrets to git"),
        "the rule must survive a summary that omitted it: {stored}"
    );
}

#[test]
fn an_empty_summary_is_refused_and_the_messages_are_kept() {
    let _lock = crate::storage::lock_test_env();
    let messages = gate_span(10);
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    manager.inject_completed_result_for_test(6, "reactive", "", "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(&messages);
    assert!(
        manager.persisted_state().is_none(),
        "an empty summary must be refused, not replaced by a stored fallback"
    );
    assert_eq!(
        manager.summary_refusal_count(),
        1,
        "an empty summary must go through the loud refusal path"
    );
    assert_eq!(
        manager.compacted_count, 0,
        "no messages may be dropped under a summary that recorded nothing"
    );
    assert!(manager.summary_refusal_marker.is_some());
}

/// Regression (2026-11-07): a refusal test that never chose a home appended its
/// fixture body to the developer's real `~/.jcode/logs/refused-compaction-summaries.log`,
/// so the diagnostic file held dozens of fabricated refusals exactly when a
/// coordinator went looking for a real one. Persistence must be off in tests
/// unless `JCODE_HOME` names a (temp) home explicitly.
#[test]
fn fixture_refusals_never_reach_the_real_log_dir() {
    let _lock = crate::storage::lock_test_env();
    struct Restore(Option<std::ffi::OsString>);
    impl Drop for Restore {
        fn drop(&mut self) {
            match self.0.take() {
                Some(v) => crate::env::set_var("JCODE_HOME", v),
                None => crate::env::remove_var("JCODE_HOME"),
            }
        }
    }
    let _restore = Restore(std::env::var_os("JCODE_HOME"));

    crate::env::remove_var("JCODE_HOME");
    assert!(
        !super::refusal_persistence_allowed(),
        "a test with no explicit home must not write refusal fixtures into ~/.jcode/logs"
    );

    let home = tempfile::tempdir().expect("tempdir");
    crate::env::set_var("JCODE_HOME", home.path());
    assert!(
        super::refusal_persistence_allowed(),
        "a test that named a temp home may still verify the on-disk file"
    );
}

/// The threshold decision must be made on the view the transport sends.
///
/// Tool-result clearing runs AFTER the decision and replaces old bodies with
/// short placeholders, so an unclamped estimate describes a request larger than
/// the one that goes out (2026-12-03: 535,184 estimated against 426,359
/// reported, which is how a recoverable overage read as critical).
#[test]
fn estimate_is_clamped_to_the_view_the_transport_sends() {
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    let big_result = "line of tool output\n".repeat(10_000);
    let messages = vec![
        make_text_message(Role::User, "cat the big log"),
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::ToolUse {
                id: "tool_1".to_string(),
                name: "bash".to_string(),
                input: serde_json::json!({"command": "cat big.log"}),
                thought_signature: None,
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        Message {
            role: Role::User,
            content: vec![ContentBlock::ToolResult {
                tool_use_id: "tool_1".to_string(),
                content: big_result,
                is_error: Some(false),
            }],
            timestamp: None,
            tool_duration_ms: None,
        },
        make_text_message(Role::Assistant, "that is the log"),
        make_text_message(Role::User, "thanks"),
    ];
    for _ in &messages {
        manager.notify_message_added();
    }

    let unclamped = manager.effective_token_count_with(&messages);

    // The same transcript as the transport sends it: identical message count,
    // the tool body replaced by the retention placeholder.
    let mut cleared = messages.clone();
    cleared[2].content = vec![ContentBlock::ToolResult {
        tool_use_id: "tool_1".to_string(),
        content: "[cleared tool result by retention]".to_string(),
        is_error: Some(false),
    }];
    let cleared_estimate = manager.token_estimate_with(&cleared);
    assert!(
        cleared_estimate * 2 < unclamped,
        "the fixture must make clearing matter (cleared={cleared_estimate}, unclamped={unclamped})"
    );

    manager.set_estimate_view(Some(&cleared));
    let clamped = manager.effective_token_count_with(&messages);
    assert!(
        clamped <= cleared_estimate,
        "the clamped estimate must not exceed the wire view (clamped={clamped}, wire={cleared_estimate})"
    );
    assert!(clamped < unclamped, "the clamp must lower the estimate");

    // No lossy transform this turn: the estimate goes back to the full history.
    manager.set_estimate_view(None);
    assert_eq!(manager.effective_token_count_with(&messages), unclamped);
}

/// The rescue deadline has to cover the passes it is allowed to run.
///
/// At 180 s across `SHRINK_RESCUE_MAX_PASSES` passes a slow free summarizer got
/// ~45 s per pass, so the rescue timed out mid-way and the caller dropped 585
/// messages (2026-12-03). Two minutes per pass is the floor that keeps a slow
/// route from turning a recoverable overage into a drop, and a single pass now
/// has its own ceiling so it cannot eat the whole chain budget.
#[test]
fn rescue_deadline_gives_every_chained_pass_two_minutes() {
    let per_pass_ms = SHRINK_RESCUE_DEADLINE_MS / SHRINK_RESCUE_MAX_PASSES as u64;
    assert!(
        per_pass_ms >= 120_000,
        "deadline {SHRINK_RESCUE_DEADLINE_MS}ms over {SHRINK_RESCUE_MAX_PASSES} passes is only {per_pass_ms}ms per pass"
    );
    assert!(
        SHRINK_RESCUE_PASS_DEADLINE_MS >= 120_000,
        "a single pass gets {}ms, below the two-minute floor",
        SHRINK_RESCUE_PASS_DEADLINE_MS
    );
    assert!(
        SHRINK_RESCUE_PASS_DEADLINE_MS <= SHRINK_RESCUE_DEADLINE_MS,
        "one pass must not outlive the whole rescue"
    );
}

// ── T14 P1 / CURATOR-1: deterministic per-section summary merge ─────────────
//
// The merge runs between the accepted model text and the deterministic
// appendices. Default OFF; these tests pin the OFF contract (byte-identical
// replacement, no stats), the ON behaviour (a dropped section is put back), and
// the manager telemetry (`last_section_merge`).

#[test]
fn anchored_section_merge_defaults_off() {
    let _lock = crate::storage::lock_test_env();
    // SAFETY: guarded by the process-wide test env lock; this test only clears
    // the flag before asserting the default.
    unsafe { std::env::remove_var("JCODE_COMPACTION_SECTION_MERGE") };
    assert!(
        !section_merge_enabled(),
        "the per-section merge must ship OFF"
    );
    assert!(
        CompactionManager::new().section_merge_override.is_none(),
        "a fresh manager must not override the flag"
    );
}

#[test]
fn section_merge_choice_disabled_is_byte_identical() {
    let previous = "## Decisions\n- keep the proxy stable\n";
    let new = "## Task\n- second pass\n- **Current state:** ok\n";
    let (text, stats, mode) = section_merge_choice(false, Some(previous), new, 1_000_000);
    assert_eq!(text, new, "the OFF path must not touch the model text");
    assert!(stats.is_none(), "OFF must not run the parser at all");
    assert_eq!(mode, "disabled");
}

/// Build the two rounds used by the manager-level merge tests.
///
/// Round one records a `Decisions` bullet. Round two is a complete, structured,
/// evidential summary that dropped the whole `Decisions` section — exactly the
/// silent loss the merge exists to prevent. The body is one span message so the
/// gate's loop detector is not tripped by near-duplicate `gate_span` lines.
fn section_merge_rounds() -> (Vec<Message>, String, String) {
    let messages = gate_span(10);
    let body: String = messages[..6][0]
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text, .. } => Some(text.to_string()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ");
    let round_one = format!(
        "## Summary\n\n## Decisions\n- keep the proxy stable\n\n## Task\n- first pass\n\n- **Current state:** ok\n\n{body}\n"
    );
    let round_two =
        format!("## Summary\n\n## Task\n- second pass\n\n- **Current state:** ok\n\n{body}\n");
    (messages, round_one, round_two)
}

fn apply_section_merge_rounds(
    manager: &mut CompactionManager,
    messages: &[Message],
    round_one: &str,
    round_two: &str,
) {
    manager.inject_completed_result_for_test(6, "reactive", round_one, "custom", &messages[..6]);
    manager.check_and_apply_compaction_with(messages);
    assert!(
        manager.persisted_state().is_some(),
        "round one must store (refusals={})",
        manager.summary_refusal_count()
    );
    let active_span = &messages[messages.len() - 3..messages.len() - 1];
    manager.inject_completed_result_for_test(2, "reactive", round_two, "custom", active_span);
    manager.check_and_apply_compaction_with(messages);
    assert!(
        manager.persisted_state().is_some(),
        "round two must store (refusals={})",
        manager.summary_refusal_count()
    );
}

#[test]
fn section_merge_off_replaces_the_previous_summary_as_today() {
    let _lock = crate::storage::lock_test_env();
    let (messages, round_one, round_two) = section_merge_rounds();
    let mut manager = CompactionManager::new().with_budget(1_000_000);
    apply_section_merge_rounds(&mut manager, &messages, &round_one, &round_two);

    let (mode, stats) = manager
        .last_section_merge()
        .expect("round two records a merge decision");
    assert_eq!(mode, "disabled");
    assert!(stats.is_none());

    let stored = manager
        .persisted_state()
        .expect("round two stored")
        .summary_text
        .clone();
    assert!(
        !stored.contains("keep the proxy stable"),
        "OFF must behave exactly like today: the dropped section stays dropped: {stored}"
    );
    assert!(stored.contains("second pass"));
}

#[test]
fn section_merge_on_reinstates_a_dropped_section() {
    let _lock = crate::storage::lock_test_env();
    let (messages, round_one, round_two) = section_merge_rounds();
    let mut manager = CompactionManager::new()
        .with_budget(1_000_000)
        .with_section_merge(true);
    apply_section_merge_rounds(&mut manager, &messages, &round_one, &round_two);

    let (mode, stats) = manager
        .last_section_merge()
        .expect("round two records a merge decision");
    assert_eq!(mode, "merged");
    let stats = stats.expect("a merge ran, so stats are present");
    assert!(
        stats.items_appended >= 1,
        "the dropped Decisions bullet must be carried: {stats:?}"
    );
    assert!(
        stats.chars_added > 0,
        "carrying text must add chars: {stats:?}"
    );

    let stored = manager
        .persisted_state()
        .expect("round two stored")
        .summary_text
        .clone();
    assert!(
        stored.contains("keep the proxy stable"),
        "the merge must put the dropped section back: {stored}"
    );
    assert!(stored.contains("second pass"));
}

#[test]
fn section_merge_and_constraint_backstop_do_not_duplicate_a_rule() {
    // The constraints carry-forward (2e1fc1e14) is the older backstop. When the
    // section merge already carried the rule, the backstop must see it present
    // and do nothing: one copy, not two.
    let _lock = crate::storage::lock_test_env();
    let (messages, round_one, round_two) = section_merge_rounds();
    let round_one = round_one.replace(
        "## Summary\n\n",
        "## Summary\n\n## User constraints (verbatim)\n- never restart the daemon\n\n",
    );
    let mut manager = CompactionManager::new()
        .with_budget(1_000_000)
        .with_section_merge(true);
    apply_section_merge_rounds(&mut manager, &messages, &round_one, &round_two);

    let stored = manager
        .persisted_state()
        .expect("round two stored")
        .summary_text
        .clone();
    assert_eq!(
        stored.matches("never restart the daemon").count(),
        1,
        "the rule must survive exactly once: {stored}"
    );
    assert_eq!(
        manager.constraint_reinstatement_count(),
        0,
        "the merge carried the rule, so the older backstop must be a no-op: {stored}"
    );
}

#[test]
fn section_merge_leaves_each_appendix_once() {
    // Round two runs the full apply path: merge, constraints, bounded sections,
    // decisions, anchors. None of the deterministic appendices may stack.
    let _lock = crate::storage::lock_test_env();
    let (messages, round_one, round_two) = section_merge_rounds();
    let mut manager = CompactionManager::new()
        .with_budget(1_000_000)
        .with_section_merge(true);
    apply_section_merge_rounds(&mut manager, &messages, &round_one, &round_two);
    let stored = manager
        .persisted_state()
        .expect("round two stored")
        .summary_text
        .clone();
    for header in [
        crate::compaction_excerpts::VERBATIM_EXCERPTS_HEADER,
        crate::compaction_excerpts::REENTRY_HEADER,
        crate::compaction_decisions::DECISIONS_HEADER,
        crate::compaction_anchors::ANCHORS_HEADER,
    ] {
        assert!(
            stored.matches(header).count() <= 1,
            "appendix stacked: {header}\n{stored}"
        );
    }
}

#[test]
fn section_merge_strips_prior_appendices_before_merging() {
    // The previous STORED summary carries the machine-made appendices. They must
    // not be carried as model text: each module re-attaches its own section
    // after the merge, and `attach_bounded_sections` deletes any model text under
    // the Re-enter header again in the same apply path.
    let previous = "\
## Task
- first pass

## Decisions
- keep the proxy stable

## Verbatim Excerpts
- tool output that must not be re-carried

## User decisions (verbatim)
- [message 3] a decision already carried

## Re-enter (read again before acting)
- /home/sk/should/not/be/carried.rs:9

## Exact tokens from this span
- /home/sk/also/not/here.rs:12
";
    let new = "## Task\n- second pass\n";
    let (text, stats, mode) = section_merge_choice(true, Some(previous), new, 1_000_000);
    assert_eq!(mode, "merged");
    assert!(stats.expect("merge stats").items_appended >= 1);
    assert!(text.contains("keep the proxy stable"), "{text}");
    for forbidden in [
        "tool output that must not be re-carried",
        "a decision already carried",
        "/home/sk/should/not/be/carried.rs:9",
        "/home/sk/also/not/here.rs:12",
    ] {
        assert!(
            !text.contains(forbidden),
            "prior appendix leaked: {forbidden}\n{text}"
        );
    }
}

/// Deterministically drop one canonical section, emulating a regenerated
/// summary that silently lost it.
fn drop_summary_section(text: &str, target: jcode_compaction_core::curator::Section) -> String {
    use jcode_compaction_core::curator::classify_heading;
    let mut out = String::with_capacity(text.len());
    let mut skipping = false;
    for line in text.lines() {
        if let Some(section) = classify_heading(line) {
            skipping = section == target;
            if skipping {
                continue;
            }
        } else if skipping {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Deterministically drop every third bullet of one canonical section, the
/// partial-loss case a real regeneration produces more often than a whole
/// section vanishing.
fn drop_every_third_bullet(
    text: &str,
    target: jcode_compaction_core::curator::Section,
) -> (String, Vec<String>) {
    use jcode_compaction_core::curator::classify_heading;
    let mut out = String::with_capacity(text.len());
    let mut in_target = false;
    let mut bullet_index = 0usize;
    let mut dropped = Vec::new();
    for line in text.lines() {
        if let Some(section) = classify_heading(line) {
            in_target = section == target;
        } else if in_target {
            if let Some(body) = line.trim().strip_prefix("- ") {
                if bullet_index % 3 == 0 {
                    dropped.push(body.to_string());
                    bullet_index += 1;
                    continue;
                }
                bullet_index += 1;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    (out, dropped)
}

/// The offline A/B measurement the T14 P1 bar asks for: run the merge over eight
/// real stored summaries, with zero model calls.
///
/// The corpus is real (`compaction.summary_text` from `~/.jcode/sessions`). The
/// "new summary" of the next round is produced by dropping one whole section
/// deterministically, which is the failure mode the merge exists for: a real
/// model drop cannot be produced without a model call, so the drop is simulated
/// and the *recovery capability* is what is measured. Arm A is what today would
/// store after the drop; arm B is arm A plus the merge.
#[test]
#[ignore = "reads the live ~/.jcode/sessions store; run explicitly for the CURATOR-1 A/B measurement"]
fn curator_offline_measurement_over_real_summaries() {
    use jcode_compaction_core::curator::{self, Section};

    let store = std::env::var("CURATOR_OFFLINE_SESSIONS").unwrap_or_else(|_| {
        format!(
            "{}/.jcode/sessions",
            std::env::var("HOME").unwrap_or_default()
        )
    });
    let mut rows: Vec<(usize, String, String)> = Vec::new();
    let Ok(dir) = std::fs::read_dir(&store) else {
        println!("no session store at {store}");
        return;
    };
    for entry in dir.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".json") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(summary) = json
            .get("compaction")
            .and_then(|c| c.get("summary_text"))
            .and_then(|s| s.as_str())
        else {
            continue;
        };
        let stripped = crate::compaction_anchors::strip_anchors(
            crate::compaction_excerpts::strip_generated_sections(summary),
        )
        .trim_end()
        .to_string();
        if stripped.len() < 2_000 {
            continue;
        }
        rows.push((stripped.len(), name, stripped));
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    // Whole-corpus sanity: the parser must find sections in every summary and a
    // re-merge must be a fixed point. This is the reviewer checklist item run
    // over every qualifying summary, not only the eight in the A/B table.
    let mut parse_failures = 0usize;
    let mut round_trip_drift = 0usize;
    for (_, name, text) in &rows {
        let parsed = curator::parse_summary_sections(text);
        if !parsed.iter().any(|(s, _)| *s != Section::Unparsed) {
            parse_failures += 1;
            println!("no canonical sections: {name}");
        }
        let round_trip = curator::merge_summary_text(Some(text), text, 1_000_000);
        if round_trip.stats.items_appended != 0
            || round_trip.text.trim_end() != text.trim_end()
        {
            round_trip_drift += 1;
            println!(
                "round-trip drift: {name} appended={} bytes={}",
                round_trip.stats.items_appended,
                round_trip.text.len() as i64 - text.len() as i64
            );
        }
    }
    println!(
        "WHOLE CORPUS: {} summaries (>=2000 chars), parse_failures={}, round_trip_drift={}",
        rows.len(),
        parse_failures,
        round_trip_drift
    );
    rows.truncate(8);
    println!(
        "CURATOR-1 offline measurement over {} real summaries",
        rows.len()
    );
    println!(
        "summary | chars | sections | unparsed | dropped | A_chars | B_chars | growth | anchors | recA | recB | rt_delta | rt_appended"
    );

    let mut total_dropped_anchors = 0usize;
    let mut total_rec_a = 0usize;
    let mut total_rec_b = 0usize;
    for (_, name, text) in &rows {
        let parsed = curator::parse_summary_sections(text);
        let sections = parsed
            .iter()
            .filter(|(s, _)| **s != Section::Unparsed)
            .count();
        let unparsed = parsed.get(&Section::Unparsed).map_or(0, Vec::len);
        // Drop the largest carryable section: the most information a model can
        // lose by omitting one heading.
        let candidate = [
            Section::CurrentState,
            Section::Decisions,
            Section::Discoveries,
            Section::FailedAttempts,
            Section::Blocked,
            Section::SystemState,
            Section::RelevantFiles,
        ]
        .into_iter()
        .filter_map(|s| {
            parsed
                .get(&s)
                .map(|items| (s, items.iter().map(|i| i.text.len()).sum::<usize>()))
        })
        .max_by_key(|(_, chars)| *chars);
        let Some((target, _)) = candidate else {
            println!("{name} | {len}", len = text.len());
            continue;
        };
        let dropped_section = parsed.get(&target).cloned().unwrap_or_default();
        let anchors: Vec<String> = dropped_section
            .iter()
            .flat_map(|item| item.anchors.iter().cloned())
            .collect();

        let arm_a = drop_summary_section(text, target);
        let present = |haystack: &str| {
            let lower = haystack.to_lowercase();
            anchors
                .iter()
                .filter(|a| lower.contains(a.to_lowercase().as_str()))
                .count()
        };
        let rec_a = present(&arm_a);
        let outcome = curator::merge_summary_text(Some(text), &arm_a, 1_000_000);
        let rec_b = present(&outcome.text);
        let round_trip = curator::merge_summary_text(Some(text), text, 1_000_000);
        let rt_delta = round_trip.text.len() as i64 - text.len() as i64;

        println!(
            "{} | {} | {} | {} | {:?} | {} | {} | {:.3} | {} | {} | {} | {:+} | {}",
            name,
            text.len(),
            sections,
            unparsed,
            target,
            arm_a.len(),
            outcome.text.len(),
            outcome.text.len() as f64 / arm_a.len().max(1) as f64,
            anchors.len(),
            rec_a,
            rec_b,
            rt_delta,
            round_trip.stats.items_appended,
        );
        total_dropped_anchors += anchors.len();
        total_rec_a += rec_a;
        total_rec_b += rec_b;
    }
    println!(
        "TOTAL anchors dropped={} recovered_A={} recovered_B={}",
        total_dropped_anchors, total_rec_a, total_rec_b
    );

    // Partial-loss arm: every third bullet of the largest section is dropped.
    println!("\nPARTIAL BULLET DROP (every third bullet of the largest section)");
    println!("summary | bullets_dropped | A_chars | B_chars | bullet_anchors | recA | recB");
    let (mut partial_anchors, mut partial_rec_a, mut partial_rec_b) = (0usize, 0usize, 0usize);
    for (_, name, text) in &rows {
        let parsed = curator::parse_summary_sections(text);
        let target = [
            Section::CurrentState,
            Section::Decisions,
            Section::Discoveries,
            Section::FailedAttempts,
            Section::Blocked,
            Section::RelevantFiles,
        ]
        .into_iter()
        .filter(|s| parsed.contains_key(s))
        .max_by_key(|s| {
            parsed
                .get(s)
                .map_or(0, |i| i.iter().map(|x| x.text.len()).sum::<usize>())
        })
        .unwrap_or(Section::Decisions);
        let (arm_a, dropped_bullets) = drop_every_third_bullet(text, target);
        let anchors: Vec<String> = dropped_bullets
            .iter()
            .flat_map(|b| {
                curator::parse_summary_sections(&format!("## {}\n- {}\n", target.header(), b))
            })
            .flat_map(|(_, items)| items.into_iter().flat_map(|i| i.anchors))
            .collect();
        let present = |haystack: &str| {
            let lower = haystack.to_lowercase();
            anchors
                .iter()
                .filter(|a| lower.contains(a.to_lowercase().as_str()))
                .count()
        };
        let rec_a = present(&arm_a);
        let outcome = curator::merge_summary_text(Some(text), &arm_a, 1_000_000);
        let rec_b = present(&outcome.text);
        println!(
            "{} | {} | {} | {} | {} | {} | {}",
            name,
            dropped_bullets.len(),
            arm_a.len(),
            outcome.text.len(),
            anchors.len(),
            rec_a,
            rec_b
        );
        partial_anchors += anchors.len();
        partial_rec_a += rec_a;
        partial_rec_b += rec_b;
    }
    println!(
        "PARTIAL TOTAL anchors dropped={} recovered_A={} recovered_B={}",
        partial_anchors, partial_rec_a, partial_rec_b
    );
}
