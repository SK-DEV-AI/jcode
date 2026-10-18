//! A6-14 part 2: staged automatic-failover route exactly-once pins.
//!
//! Audit finding: the merge-08 countdown failover stages
//! `pending_automatic_failover_route` + `pending_fallback_resend` for remote
//! sessions with no proof the staged route sends exactly once across
//! local/remote handoffs (double-send or drop, silent in logs).
//!
//! Verified on the merge-09 tip: every staged-route handoff already consumes
//! with `take()` — dispatch (`remote.rs`), ack (`server_events.rs`), resend
//! (`remote.rs` followups), offer accept (`model_context.rs`) — so there is
//! no code change for this lane to make (those files belong to other lanes).
//! These tests pin the discipline: stage once, dispatch-take empties the
//! slot, success-ack consumes the route while preserving the payload, a
//! duplicate server ack (resume re-send) neither re-stages nor drops, and the
//! followup dispatcher resends exactly once.

use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

/// Local dual-method mock: same model behind a broken API key and a working
/// OAuth login, recording the applied route. Mirrors the shared lane
/// fixture; defined here so this lane owns its proof end to end.
#[derive(Clone)]
struct LocalDualMethodMockProvider {
    api_method: Arc<StdMutex<String>>,
    applied: Arc<StdMutex<Option<String>>>,
}

#[async_trait::async_trait]
impl crate::provider::Provider for LocalDualMethodMockProvider {
    async fn complete(
        &self,
        _messages: &[crate::message::Message],
        _tools: &[crate::message::ToolDefinition],
        _system: &str,
        _resume_session_id: Option<&str>,
    ) -> anyhow::Result<crate::provider::EventStream> {
        unimplemented!("LocalDualMethodMockProvider")
    }

    fn name(&self) -> &str {
        "Claude"
    }

    fn model(&self) -> String {
        "claude-sonnet-4".to_string()
    }

    fn active_resolved_credential(&self) -> Option<jcode_provider_core::ResolvedCredential> {
        jcode_provider_core::AuthRoute::parse(&self.api_method.lock().unwrap())
            .map(|route| route.resolved_credential())
    }

    fn model_routes(&self) -> Vec<crate::provider::ModelRoute> {
        vec![
            crate::provider::ModelRoute {
                model: "claude-sonnet-4".to_string(),
                provider: "Anthropic".to_string(),
                api_method: "claude-api".to_string(),
                available: true,
                detail: String::new(),
                usage: None,
                cheapness: None,
            },
            crate::provider::ModelRoute {
                model: "claude-sonnet-4".to_string(),
                provider: "Anthropic".to_string(),
                api_method: "claude-oauth".to_string(),
                available: true,
                detail: String::new(),
                usage: None,
                cheapness: None,
            },
        ]
    }

    fn set_route_selection(&self, selection: &crate::provider::RouteSelection) -> anyhow::Result<()> {
        *self.applied.lock().unwrap() = Some(selection.api_method.clone());
        *self.api_method.lock().unwrap() = selection.api_method.clone();
        Ok(())
    }

    fn fork(&self) -> Arc<dyn crate::provider::Provider> {
        Arc::new(self.clone())
    }
}

fn with_temp_jcode_home<T>(f: impl FnOnce() -> T) -> T {
    let _env_guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    let saved_env = ["JCODE_HOME"].map(|key| (key, std::env::var_os(key)));

    crate::env::set_var("JCODE_HOME", temp.path());
    crate::auth::claude::set_active_account_override(None);
    crate::auth::codex::set_active_account_override(None);
    crate::auth::AuthStatus::invalidate_cache();
    crate::config::invalidate_config_cache();

    let result = f();

    for (key, value) in saved_env {
        if let Some(value) = value {
            crate::env::set_var(key, value);
        } else {
            crate::env::remove_var(key);
        }
    }
    crate::auth::claude::set_active_account_override(None);
    crate::auth::codex::set_active_account_override(None);
    crate::auth::AuthStatus::invalidate_cache();
    crate::config::invalidate_config_cache();
    result
}

fn write_test_config(contents: &str) {
    let path = crate::config::Config::path().expect("config path");
    std::fs::create_dir_all(path.parent().expect("config dir")).expect("config dir");
    std::fs::write(path, contents).expect("write config");
    crate::config::invalidate_config_cache();
}

/// Remote app with a countdown-failover prompt armed (mirrors the shared
/// `remote_exact_failover_fixture`: Anthropic fails, exact OpenAI target).
fn automatic_failover_fixture()
-> (crate::tui::app::App, crate::tui::backend::RemoteConnection) {
    let mut app = crate::tui::app::tests::create_test_app();
    app.is_remote = true;
    app.remote_provider_name = Some("Anthropic".into());
    app.remote_provider_model = Some("claude-sonnet-4".into());
    app.session.route_api_method = Some("claude-oauth@claude-otter".into());
    app.remote_resolved_credential = Some(jcode_provider_core::ResolvedCredential::Oauth);
    let mut target = crate::provider::ModelRoute {
        model: "gpt-5.4".to_string(),
        provider: "OpenAI".to_string(),
        api_method: "openai-oauth".to_string(),
        available: true,
        detail: String::new(),
        usage: None,
        cheapness: None,
    };
    target.api_method = "openai-oauth@openai-fox".into();
    app.remote_model_options = vec![target];
    app.rate_limit_pending_message = Some(crate::tui::app::PendingRemoteMessage {
        content: "hi".into(),
        images: vec![],
        is_system: false,
        system_reminder: None,
        auto_retry: false,
        retry_attempts: 0,
        retry_at: None,
    });
    app.last_submitted_input = Some("hi".into());
    let mut remote = crate::tui::backend::RemoteConnection::dummy();
    let prompt = jcode_provider_core::ProviderFailoverPrompt {
        from_provider: "claude".into(),
        from_label: "Anthropic".into(),
        to_provider: "openai".into(),
        to_label: "OpenAI fox".into(),
        target_route: Some("openai-oauth@openai-fox:gpt-5.4".into()),
        reason: "OAuth usage exhausted".into(),
        estimated_input_chars: 400,
        estimated_input_tokens: 100,
    };
    app.handle_server_event(
        crate::protocol::ServerEvent::Error {
            id: 21,
            message: prompt.to_error_message(),
            retry_after_secs: None,
        },
        &mut remote,
    );
    assert!(
        app.pending_provider_failover.is_some(),
        "failover prompt must arm the countdown"
    );
    (app, remote)
}

#[test]
fn staged_automatic_route_sends_exactly_once_across_duplicate_acks() {
    with_temp_jcode_home(|| {
        write_test_config("[provider]\ncross_provider_failover = \"countdown\"\n");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let _guard = rt.enter();
        let (mut app, mut remote) = automatic_failover_fixture();
        remote.mark_history_loaded();

        // Countdown expiry stages the exact route + payload under single
        // ownership (mirrors maybe_progress_provider_failover_countdown).
        app.pending_provider_failover.as_mut().unwrap().deadline =
            Instant::now() - Duration::from_secs(1);
        app.maybe_progress_provider_failover_countdown();
        assert!(app.pending_provider_failover.is_none());
        let staged = app
            .pending_automatic_failover_route
            .take()
            .expect("countdown stages the exact route");
        assert_eq!(
            staged.routed_model_spec(),
            "openai-oauth@openai-fox:gpt-5.4"
        );
        // A second take is empty: the dispatcher cannot send the route twice.
        assert!(
            app.pending_automatic_failover_route.take().is_none(),
            "staged route must be take-consumed at dispatch"
        );
        assert_eq!(
            app.pending_fallback_resend
                .as_ref()
                .expect("payload staged")
                .content,
            "hi"
        );

        // Dispatcher success arm (mirrors remote.rs): re-stage in-flight with
        // the server request id.
        app.pending_automatic_failover_route = Some(staged);
        app.pending_automatic_failover_request_id = Some(22);
        app.remote_model_switch_in_flight = true;

        let ack = || crate::protocol::ServerEvent::ModelChanged {
            id: 22,
            model: "gpt-5.4".to_string(),
            provider_name: Some("OpenAI".to_string()),
            error: None,
            provider_oauth_email: None,
            resolved_credential: None,
            reasoning_effort: None,
            context_window: None,
            provider_oauth_account_label: None,
        };
        let switch_announces = |app: &crate::tui::app::App| {
            app.display_messages()
                .iter()
                .filter(|message| message.content.contains("Switched to model"))
                .count()
        };

        // First ack: route consumed, payload preserved for the single resend.
        app.handle_server_event(ack(), &mut remote);
        assert!(!app.remote_model_switch_in_flight);
        assert!(app.pending_automatic_failover_route.is_none());
        assert!(app.pending_automatic_failover_request_id.is_none());
        assert_eq!(
            app.pending_fallback_resend
                .as_ref()
                .expect("payload survives the ack")
                .content,
            "hi"
        );
        assert_eq!(
            app.session.route_api_method.as_deref(),
            Some("openai-oauth@openai-fox")
        );
        assert_eq!(switch_announces(&app), 1);

        // Duplicate ack (the server re-sends ModelChanged on resume): must
        // neither re-stage, duplicate, nor drop.
        app.handle_server_event(ack(), &mut remote);
        assert!(app.pending_automatic_failover_route.is_none());
        assert_eq!(
            app.pending_fallback_resend
                .as_ref()
                .expect("duplicate ack must not drop the payload")
                .content,
            "hi"
        );
        assert_eq!(
            switch_announces(&app),
            1,
            "duplicate ack must not re-announce the switch"
        );

        // The followup dispatcher resends exactly once (take at resend).
        rt.block_on(crate::tui::app::remote::process_remote_followups(
            &mut app,
            &mut remote,
        ));
        assert!(app.pending_fallback_resend.is_none());
        assert!(app.is_processing, "resend should start a new turn");
        assert!(matches!(
            app.status,
            crate::tui::app::ProcessingStatus::Sending
        ));
        assert_eq!(
            app.rate_limit_pending_message
                .as_ref()
                .expect("resend repopulates the retry slot")
                .content,
            "hi"
        );
    })
}

#[test]
fn local_fallback_offer_accept_switches_and_resends_exactly_once() {
    // Local counterpart of the remote proof above: the armed offer is
    // take-consumed, so accepting twice cannot switch or queue twice, and
    // the local path never stages a remote payload.
    with_temp_jcode_home(|| {
        let applied = Arc::new(StdMutex::new(None));
        let provider: Arc<dyn crate::provider::Provider> =
            Arc::new(LocalDualMethodMockProvider {
                api_method: Arc::new(StdMutex::new("claude-api".to_string())),
                applied: applied.clone(),
            });
        let rt = tokio::runtime::Runtime::new().unwrap();
        let registry = rt.block_on(crate::tool::Registry::new(provider.clone()));
        let mut app = crate::tui::app::App::new_for_test_harness(provider, registry);
        app.queue_mode = false;
        app.session.route_api_method = Some("claude-api".to_string());
        assert!(!app.is_remote);

        app.handle_turn_error(
            "Anthropic API error (401 Unauthorized): invalid x-api-key",
        );
        assert!(
            app.pending_fallback_offer.is_some(),
            "auth error must arm the local fallback offer"
        );

        assert!(
            app.apply_pending_fallback_offer(),
            "first accept consumes the offer"
        );
        assert!(app.pending_fallback_offer.is_none());
        assert!(app.pending_turn, "accept queues exactly one local resend");
        assert!(app.pending_fallback_resend.is_none());
        assert_eq!(applied.lock().unwrap().as_deref(), Some("claude-oauth"));

        assert!(
            !app.apply_pending_fallback_offer(),
            "second accept must be a no-op: the offer is take-consumed"
        );
        let resends = app
            .display_messages()
            .iter()
            .filter(|message| message.content.contains("resending (was"))
            .count();
        assert_eq!(resends, 1, "exactly one resend must be queued");
    })
}
