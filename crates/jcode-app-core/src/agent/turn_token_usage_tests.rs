use super::*;
use crate::session::StoredTokenUsage;

fn assistant_message(
    id: &str,
    input_tokens: u64,
    output_tokens: u64,
    prompt_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
) -> crate::session::StoredMessage {
    crate::session::StoredMessage {
        id: id.to_string(),
        role: Role::Assistant,
        content: Vec::new(),
        display_role: None,
        timestamp: None,
        tool_duration_ms: None,
        token_usage: Some(StoredTokenUsage {
            prompt_tokens,
            input_tokens,
            output_tokens,
            cache_read_input_tokens,
            cache_creation_input_tokens,
        }),
    }
}

#[test]
fn sums_assistant_usage_only_from_the_turn_start() {
    let messages = vec![
        assistant_message("before", 100, 20, Some(100), Some(30), Some(4)),
        crate::session::StoredMessage {
            id: "user".to_string(),
            role: Role::User,
            content: Vec::new(),
            display_role: None,
            timestamp: None,
            tool_duration_ms: None,
            token_usage: None,
        },
        assistant_message("first", 10, 2, Some(12), Some(3), None),
        assistant_message("second", 20, 4, Some(25), Some(5), Some(7)),
    ];

    let usage = turn_token_usage_after(&messages, 1).expect("turn usage");
    assert_eq!(usage.prompt_tokens, Some(37));
    assert_eq!(usage.input_tokens, 30);
    assert_eq!(usage.output_tokens, 6);
    assert_eq!(usage.cache_read_input_tokens, Some(8));
    assert_eq!(usage.cache_creation_input_tokens, Some(7));
}

#[test]
fn returns_none_without_assistant_usage() {
    let messages = vec![crate::session::StoredMessage {
        id: "user".to_string(),
        role: Role::User,
        content: Vec::new(),
        display_role: None,
        timestamp: None,
        tool_duration_ms: None,
        token_usage: None,
    }];

    assert_eq!(turn_token_usage_after(&messages, 0), None);
}

#[cfg(unix)]
#[tokio::test]
async fn a64_capture_variant_fires_turn_hooks_with_run_source() {
    // A6-4 variant parity: capture fired NEITHER turn_start nor turn_end
    // while plain + streaming fired both. Capture must now fire the same
    // pair with SOURCE=run. Uses script hooks writing markers (same pattern
    // as the A6-2 agent_tests) plus a stub provider that ends the turn
    // immediately (empty assistant text, no tools).
    use std::os::unix::fs::PermissionsExt;
    let _guard = crate::storage::lock_test_env();
    let prev_home = std::env::var_os("JCODE_HOME");
    let prev_start = std::env::var_os("JCODE_HOOK_TURN_START");
    let prev_end = std::env::var_os("JCODE_HOOK_TURN_END");
    let temp_home = tempfile::TempDir::new().expect("temp home");
    let start_marker = temp_home.path().join("turn-start.src");
    let end_marker = temp_home.path().join("turn-end.status");
    let start_script = temp_home.path().join("start.sh");
    let end_script = temp_home.path().join("end.sh");
    std::fs::write(
        &start_script,
        format!(
            "#!/bin/sh\necho \"$JCODE_HOOK_SOURCE\" > '{}'\n",
            start_marker.display()
        ),
    )
    .expect("write start hook");
    std::fs::write(
        &end_script,
        format!(
            "#!/bin/sh\necho \"$JCODE_HOOK_STATUS\" > '{}'\n",
            end_marker.display()
        ),
    )
    .expect("write end hook");
    for script in [&start_script, &end_script] {
        std::fs::set_permissions(script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod hook");
    }
    crate::env::set_var("JCODE_HOME", temp_home.path());
    crate::env::set_var("JCODE_HOOK_TURN_START", start_script.to_str().unwrap());
    crate::env::set_var("JCODE_HOOK_TURN_END", end_script.to_str().unwrap());
    crate::config::Config::invalidate_cache();

    struct EmptyTurnProvider;
    #[async_trait::async_trait]
    impl crate::provider::Provider for EmptyTurnProvider {
        async fn complete(
            &self,
            _messages: &[crate::message::Message],
            _tools: &[crate::message::ToolDefinition],
            _system: &str,
            _resume_session_id: Option<&str>,
        ) -> anyhow::Result<crate::provider::EventStream> {
            let (tx, rx) = tokio::sync::mpsc::channel::<
                anyhow::Result<crate::message::StreamEvent>,
            >(8);
            let _ = tx
                .send(Ok(crate::message::StreamEvent::TextDelta(String::new())))
                .await;
            let _ = tx
                .send(Ok(crate::message::StreamEvent::MessageEnd {
                    stop_reason: Some("end_turn".to_string()),
                }))
                .await;
            Ok(Box::pin(tokio_stream::wrappers::ReceiverStream::new(rx)))
        }
        fn name(&self) -> &str {
            "empty-turn-test"
        }
        fn model(&self) -> String {
            "empty-turn-test-model".to_string()
        }
        fn fork(&self) -> std::sync::Arc<dyn crate::provider::Provider> {
            std::sync::Arc::new(EmptyTurnProvider)
        }
    }

    let provider: std::sync::Arc<dyn crate::provider::Provider> =
        std::sync::Arc::new(EmptyTurnProvider);
    let mut agent = crate::agent::Agent::new(provider, crate::tool::Registry::empty());
    let _ = agent.run_once_capture("parity probe").await;
    for _ in 0..100 {
        if start_marker.exists() && end_marker.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let source = std::fs::read_to_string(&start_marker).expect("capture must fire turn_start");
    assert_eq!(source.trim(), "run", "capture turn_start SOURCE must be run");
    let status = std::fs::read_to_string(&end_marker).expect("capture must fire turn_end");
    assert_eq!(status.trim(), "ok", "capture turn_end STATUS must be ok");

    match prev_home {
        Some(value) => crate::env::set_var("JCODE_HOME", value),
        None => crate::env::remove_var("JCODE_HOME"),
    }
    match prev_start {
        Some(value) => crate::env::set_var("JCODE_HOOK_TURN_START", value),
        None => crate::env::remove_var("JCODE_HOOK_TURN_START"),
    }
    match prev_end {
        Some(value) => crate::env::set_var("JCODE_HOOK_TURN_END", value),
        None => crate::env::remove_var("JCODE_HOOK_TURN_END"),
    }
    crate::config::Config::invalidate_cache();
}
