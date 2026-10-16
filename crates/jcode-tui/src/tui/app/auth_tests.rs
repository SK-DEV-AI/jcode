use super::{
    App, antigravity_input_requires_state_validation, save_tui_openai_compatible_api_base,
    save_tui_openai_compatible_key,
};

fn with_temp_jcode_home<T>(f: impl FnOnce() -> T) -> T {
    let _env_guard = crate::storage::lock_test_env();
    let temp = tempfile::tempdir().expect("tempdir");
    let saved_env = [
        "JCODE_HOME",
        "JCODE_OPENAI_COMPAT_API_BASE",
        "JCODE_OPENAI_COMPAT_API_KEY_NAME",
        "JCODE_OPENAI_COMPAT_ENV_FILE",
        "JCODE_OPENAI_COMPAT_SETUP_URL",
        "JCODE_OPENAI_COMPAT_DEFAULT_MODEL",
        "JCODE_OPENAI_COMPAT_LOCAL_ENABLED",
        "OPENAI_COMPAT_API_KEY",
    ]
    .map(|key| (key, std::env::var_os(key)));

    crate::env::set_var("JCODE_HOME", temp.path());
    for (key, _) in saved_env.iter().skip(1) {
        crate::env::remove_var(key);
    }

    let result = f();

    for (key, value) in saved_env {
        if let Some(value) = value {
            crate::env::set_var(key, value);
        } else {
            crate::env::remove_var(key);
        }
    }
    result
}

#[test]
fn antigravity_auto_callback_code_skips_manual_callback_parser() {
    assert!(!antigravity_input_requires_state_validation(
        "raw_authorization_code",
        Some("expected_state")
    ));
}

#[test]
fn antigravity_manual_callback_url_keeps_state_validation() {
    assert!(antigravity_input_requires_state_validation(
        "http://127.0.0.1:51121/oauth-callback?code=abc&state=expected_state",
        Some("expected_state")
    ));
}

#[test]
fn oauth_preflight_mentions_browser_fallback_and_doctor() {
    let message = App::record_oauth_preflight("openai", false, Some("localhost:1455"), Some(true));
    assert!(message.contains("could not open a browser"));
    assert!(message.contains("auth doctor openai"));
}

#[test]
fn oauth_preflight_mentions_manual_safe_callback_mode() {
    let message = App::record_oauth_preflight(
        "gemini",
        true,
        Some("http://127.0.0.1:0/oauth2callback"),
        Some(false),
    );
    assert!(message.contains("manual-safe paste completion"));
    assert!(message.contains("oauth2callback"));
}

#[test]
fn tui_openai_compatible_api_base_accepts_localhost_override() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        let resolved = save_tui_openai_compatible_api_base("http://localhost:11434/v1")?;
        assert_eq!(resolved.api_base, "http://localhost:11434/v1");
        assert!(!resolved.requires_api_key);
        Ok(())
    })
}

#[test]
fn tui_openai_compatible_api_base_keeps_jcode_docs_and_remote_endpoint() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        let resolved = save_tui_openai_compatible_api_base("https://api.deepseek.com/")?;
        assert_eq!(resolved.api_base, "https://api.deepseek.com");
        assert!(resolved.requires_api_key);
        assert!(resolved.setup_url.contains("github.com/1jehuang/jcode"));
        assert!(!resolved.setup_url.contains("opencode.ai"));
        Ok(())
    })
}

#[test]
fn tui_openai_compatible_key_save_persists_key_for_current_session() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        let resolved = save_tui_openai_compatible_api_base("https://api.example.com/v1")?;
        let resolved = save_tui_openai_compatible_key(
            crate::provider_catalog::OPENAI_COMPAT_PROFILE,
            " sk-test-tui-login ",
        )
        .map(|_| resolved)?;

        assert!(
            crate::provider_catalog::openai_compatible_profile_is_configured(
                crate::provider_catalog::OPENAI_COMPAT_PROFILE,
            )
        );
        assert_eq!(
            crate::provider_catalog::load_api_key_from_env_or_config(
                &resolved.api_key_env,
                &resolved.env_file,
            )
            .as_deref(),
            Some("sk-test-tui-login")
        );
        assert!(
            std::env::var_os(&resolved.api_key_env).is_none(),
            "saving must not poison the process env (issue #1386)"
        );
        Ok(())
    })
}

#[test]
fn tui_api_key_logout_clears_saved_key_and_process_env() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        let resolved = save_tui_openai_compatible_api_base("https://api.example.com/v1")?;
        let resolved = save_tui_openai_compatible_key(
            crate::provider_catalog::OPENAI_COMPAT_PROFILE,
            " sk-test-tui-login ",
        )
        .map(|_| resolved)?;

        // Saving is file-only (#1386), so the key is readable from the env file
        // and never copied into the process environment.
        assert_eq!(
            crate::provider_catalog::load_api_key_from_env_or_config(
                &resolved.api_key_env,
                &resolved.env_file,
            )
            .as_deref(),
            Some("sk-test-tui-login")
        );
        assert!(std::env::var_os(&resolved.api_key_env).is_none());

        App::clear_api_key_login(&resolved.api_key_env, &resolved.env_file)?;

        assert!(std::env::var_os(&resolved.api_key_env).is_none());
        assert!(
            crate::provider_catalog::load_api_key_from_env_or_config(
                &resolved.api_key_env,
                &resolved.env_file,
            )
            .is_none()
        );
        Ok(())
    })
}

#[test]
fn tui_jcode_subscription_logout_clears_credentials_and_preserves_api_base() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        // File-only seed: the mirror refuses secret-shaped names since the
        // E-P1-3 guard, so the test seeds the key the same way production
        // does (save_named_api_key).
        crate::provider_catalog::save_named_api_key(
            crate::subscription_catalog::JCODE_ENV_FILE,
            crate::subscription_catalog::JCODE_API_KEY_ENV,
            "test-jcode-key",
        )?;
        crate::provider_catalog::save_env_value_to_env_file(
            crate::subscription_catalog::JCODE_API_BASE_ENV,
            crate::subscription_catalog::JCODE_ENV_FILE,
            Some("https://subscription.example/v1"),
        )?;
        crate::provider_catalog::save_env_value_to_env_file(
            crate::subscription_catalog::JCODE_ACCOUNT_ID_ENV,
            crate::subscription_catalog::JCODE_ENV_FILE,
            Some("acct_test"),
        )?;
        crate::provider_catalog::save_env_value_to_env_file(
            crate::subscription_catalog::JCODE_ACCOUNT_EMAIL_ENV,
            crate::subscription_catalog::JCODE_ENV_FILE,
            Some("user@example.com"),
        )?;

        crate::subscription_catalog::clear_account_credentials()?;

        assert!(std::env::var_os(crate::subscription_catalog::JCODE_API_KEY_ENV).is_none());
        assert_eq!(
            std::env::var(crate::subscription_catalog::JCODE_API_BASE_ENV).as_deref(),
            Ok("https://subscription.example/v1")
        );
        assert!(std::env::var_os(crate::subscription_catalog::JCODE_ACCOUNT_ID_ENV).is_none());
        assert!(std::env::var_os(crate::subscription_catalog::JCODE_ACCOUNT_EMAIL_ENV).is_none());
        assert!(crate::subscription_catalog::configured_api_key().is_none());
        for env_key in [
            crate::subscription_catalog::JCODE_ACCOUNT_ID_ENV,
            crate::subscription_catalog::JCODE_ACCOUNT_EMAIL_ENV,
        ] {
            assert!(
                crate::provider_catalog::load_env_value_from_env_or_config(
                    env_key,
                    crate::subscription_catalog::JCODE_ENV_FILE,
                )
                .is_none()
            );
        }
        assert_eq!(
            crate::subscription_catalog::configured_api_base().as_deref(),
            Some("https://subscription.example/v1")
        );
        Ok(())
    })
}

#[test]
fn tui_openai_compatible_local_key_save_allows_empty_key() -> anyhow::Result<()> {
    with_temp_jcode_home(|| {
        // The empty-key clear is file-only and deliberately leaves the
        // process env untouched, so drop any inherited live
        // JCODE_OPENAI_COMPAT_LOCAL_ENABLED (a plain non-secret flag the
        // mirror keeps in the process env) before asserting the
        // file-backed configured state.
        crate::env::remove_var(crate::provider_catalog::OPENAI_COMPAT_LOCAL_ENABLED_ENV);
        let resolved = save_tui_openai_compatible_key(crate::provider_catalog::OLLAMA_PROFILE, "")?;
        assert_eq!(resolved.api_base, "http://localhost:11434/v1");
        assert!(
            crate::provider_catalog::openai_compatible_profile_is_configured(
                crate::provider_catalog::OLLAMA_PROFILE
            )
        );
        assert!(
            crate::provider_catalog::load_api_key_from_env_or_config(
                &resolved.api_key_env,
                &resolved.env_file,
            )
            .is_none()
        );
        assert!(
            std::env::var_os(&resolved.api_key_env).is_none(),
            "clearing must remove the live process env var, not just the file line"
        );
        Ok(())
    })
}

#[test]
fn tui_openai_compatible_local_empty_key_clears_stale_saved_key() -> anyhow::Result<()> {
    // E-P1-3 follow-up: the requires_api_key=false empty-key branch used to
    // clear via the process-env mirror, which now refuses secret-shaped names
    // at runtime. It routes through clear_named_api_key (file-only) instead.
    with_temp_jcode_home(|| {
        // Same inherited-env hygiene as the empty-key test above: the clear
        // is file-only, so a live JCODE_OPENAI_COMPAT_LOCAL_ENABLED from an
        // earlier save in this process would shadow the file read.
        crate::env::remove_var(crate::provider_catalog::OPENAI_COMPAT_LOCAL_ENABLED_ENV);
        // Seed a stale key plus a live process-env shadow, as if a previous
        // save predated the file-only switch.
        let seeded =
            save_tui_openai_compatible_key(crate::provider_catalog::OLLAMA_PROFILE, " stale-key ")?;
        crate::env::set_var(&seeded.api_key_env, "stale-key");

        let resolved = save_tui_openai_compatible_key(crate::provider_catalog::OLLAMA_PROFILE, "")?;
        assert_eq!(resolved.api_key_env, seeded.api_key_env);
        assert_eq!(resolved.env_file, seeded.env_file);
        assert!(
            crate::provider_catalog::load_api_key_from_env_or_config(
                &resolved.api_key_env,
                &resolved.env_file,
            )
            .is_none(),
            "stale file line must be gone after the empty-key clear"
        );
        assert!(
            std::env::var_os(&resolved.api_key_env).is_none(),
            "stale process-env shadow must be gone after the empty-key clear"
        );
        Ok(())
    })
}

#[test]
fn switch_saved_oauth_account_refuses_known_rejected_refresh_token() {
    // A6-14: switching to a saved account whose refresh token the provider
    // already rejected must refuse with re-login guidance instead of
    // toast-then-fail. Without the guard this test sees "Switched to".
    with_temp_jcode_home(|| {
        let refresh = "rejected-refresh-token-a614";
        let mut seed = crate::auth::claude::JcodeAuthFile::default();
        seed.anthropic_accounts = vec![crate::auth::claude::AnthropicAccount {
            label: "stale".to_string(),
            access: "dead-access".to_string(),
            refresh: refresh.to_string(),
            expires: 0,
            email: None,
            subscription_type: None,
            scopes: vec![],
        }];
        crate::auth::claude::save_auth_file(&seed).expect("seed stale account");
        crate::auth::refresh_state::record_permanent_rejection("claude", refresh, "invalid_grant")
            .expect("record rejection");

        // Clear any override leaked by an earlier test in this process so
        // the post-switch absence pins this switch (set_active_account
        // installs the override when it runs).
        crate::auth::claude::set_active_account_override(None);
        let mut app = crate::tui::app::tests::create_test_app();
        app.switch_saved_oauth_account("claude", "stale");

        let warned = app.display_messages().iter().any(|message| {
            message.content.contains("stale") && message.content.contains("/login")
        });
        assert!(
            warned,
            "rejected account must refuse with re-login guidance: {:?}",
            app.display_messages()
                .iter()
                .map(|message| message.content.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            !app.display_messages().iter().any(|message| {
                message.content.contains("Switched to")
            }),
            "rejected account must not toast a successful switch"
        );
        // The refusal returns before persisting: `set_active_account`
        // never runs, so no runtime override is installed. (The file's
        // stored active label is backfilled to the first account by the
        // loader's relabel pass, unrelated to the switch path.)
        assert!(crate::auth::claude::get_active_account_override().is_none());
    })
}

#[test]
fn switch_saved_oauth_account_allows_healthy_account() {
    // Companion pin: an account whose token was never rejected is NOT
    // refused by the A6-14 guard (it proceeds to route selection, which may
    // still fail downstream for unrelated reasons).
    with_temp_jcode_home(|| {
        let mut seed = crate::auth::claude::JcodeAuthFile::default();
        seed.anthropic_accounts = vec![crate::auth::claude::AnthropicAccount {
            label: "fresh".to_string(),
            access: "live-access".to_string(),
            refresh: "healthy-refresh-token-a614".to_string(),
            expires: 0,
            email: None,
            subscription_type: None,
            scopes: vec![],
        }];
        crate::auth::claude::save_auth_file(&seed).expect("seed healthy account");

        let mut app = crate::tui::app::tests::create_test_app();
        app.switch_saved_oauth_account("claude", "fresh");

        assert!(
            !app.display_messages().iter().any(|message| {
                message.content.contains("Cannot switch to")
            }),
            "healthy account must not hit the rejected guard: {:?}",
            app.display_messages()
                .iter()
                .map(|message| message.content.clone())
                .collect::<Vec<_>>()
        );
    })
}

#[test]
fn switch_saved_oauth_account_defers_under_live_turn() {
    // A7-13: switching accounts mid-turn must not swap the provider under the
    // live stream (`finalize_model_switch` clears session ids). The switch is
    // refused with a retry-after-turn notice; no "Switched to" toast fires and
    // the active account override is untouched.
    with_temp_jcode_home(|| {
        let mut seed = crate::auth::claude::JcodeAuthFile::default();
        seed.anthropic_accounts = vec![crate::auth::claude::AnthropicAccount {
            label: "busy".to_string(),
            access: "live-access".to_string(),
            refresh: "healthy-refresh-token-a713".to_string(),
            expires: 0,
            email: None,
            subscription_type: None,
            scopes: vec![],
        }];
        crate::auth::claude::save_auth_file(&seed).expect("seed busy account");
        crate::auth::claude::set_active_account_override(None);

        let mut app = crate::tui::app::tests::create_test_app();
        app.is_processing = true;
        app.switch_saved_oauth_account("claude", "busy");

        assert!(
            app.display_messages().iter().any(|message| {
                message.content.contains("deferred")
                    && message.content.contains("turn is in progress")
            }),
            "mid-turn switch must defer with a retry notice: {:?}",
            app.display_messages()
                .iter()
                .map(|message| message.content.clone())
                .collect::<Vec<_>>()
        );
        assert!(
            !app.display_messages()
                .iter()
                .any(|message| { message.content.contains("Switched to") }),
            "mid-turn switch must not toast a successful switch"
        );
        assert!(crate::auth::claude::get_active_account_override().is_none());
    })
}
