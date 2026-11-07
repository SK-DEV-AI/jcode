use super::*;
use async_trait::async_trait;

#[derive(Clone)]
struct EffortProvider {
    effort: Option<String>,
}

#[async_trait]
impl Provider for EffortProvider {
    async fn complete(
        &self,
        _: &[Message],
        _: &[ToolDefinition],
        _: &str,
        _: Option<&str>,
    ) -> Result<crate::provider::EventStream> {
        anyhow::bail!("not used")
    }
    fn name(&self) -> &str {
        "test"
    }
    fn model(&self) -> String {
        "test-model".into()
    }
    fn reasoning_effort(&self) -> Option<String> {
        self.effort.clone()
    }
    fn fork(&self) -> Arc<dyn Provider> {
        Arc::new(self.clone())
    }
}

async fn last_user_text(effort: Option<&str>, message: &str) -> String {
    let provider: Arc<dyn Provider> = Arc::new(EffortProvider {
        effort: effort.map(str::to_string),
    });
    let registry = Registry::new(provider.clone()).await;
    let mut agent = Agent::new(provider, registry);
    agent
        .append_user_context_message(message, Vec::new())
        .expect("append user message");
    agent
        .messages()
        .iter()
        .rev()
        .find(|m| m.role == Role::User)
        .and_then(|m| {
            m.content.iter().find_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(text.clone()),
                _ => None,
            })
        })
        .expect("user text")
}

#[tokio::test]
async fn swarm_effort_appends_reminder_to_user_message() {
    let _home = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let text = last_user_text(Some("swarm"), "fix the parser").await;
    assert_eq!(
        text,
        "fix the parser\n\nUse swarms to get things done in parallel."
    );
}

#[tokio::test]
async fn non_swarm_effort_leaves_user_message_unchanged() {
    let _home = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    for effort in [None, Some("high"), Some("swarm-deep")] {
        assert_eq!(
            last_user_text(effort, "fix the parser").await,
            "fix the parser"
        );
    }
}

#[tokio::test]
async fn swarm_effort_does_not_touch_system_prompt() {
    let _home = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let provider: Arc<dyn Provider> = Arc::new(EffortProvider {
        effort: Some("swarm".into()),
    });
    let registry = Registry::new(provider.clone()).await;
    let agent = Agent::new(provider, registry);
    let split = agent.build_system_prompt_split(None);
    let full = format!("{}{}", split.static_part, split.dynamic_part);
    assert!(!full.contains("Use swarms to get things done in parallel."));
    assert!(!full.contains("# Swarm Effort"));
    assert!(!full.contains("Deep Task Graph"));
}

#[test]
fn swarm_prompt_opt_in_slot_delivers_protocol_only_when_flagged() {
    let _guard = crate::storage::lock_test_env();
    let prev_home = std::env::var_os("JCODE_HOME");
    let temp = tempfile::TempDir::new().unwrap();
    crate::env::set_var("JCODE_HOME", temp.path());
    std::fs::create_dir_all(temp.path()).unwrap();
    std::fs::write(temp.path().join("swarm-prompt.md"), "UNIQUE_SWARM_PROTOCOL_MARKER_XYZ").unwrap();

    let project_dir = tempfile::TempDir::new().unwrap();

    // Non-worker session: protocol must NOT be in the system prompt or info.
    let frozen_off = crate::prompt::PromptFileSnapshot::capture(Some(project_dir.path()));
    let (split_off, info_off) = crate::prompt::build_system_prompt_split_with_frozen_files(
        None,
        &[],
        false,
        None,
        Some(project_dir.path()),
        (None, crate::prompt::ContextInfo::default()),
        &frozen_off,
    );
    assert!(
        !split_off.static_part.contains("UNIQUE_SWARM_PROTOCOL_MARKER_XYZ"),
        "non-worker session must not pay for the swarm protocol in the prefix"
    );
    assert_eq!(info_off.swarm_prompt_chars, 0);

    // Worker session (opt-in): protocol delivered natively in the system prompt.
    let frozen_on =
        crate::prompt::PromptFileSnapshot::capture_with_swarm_prompt(Some(project_dir.path()), true);
    let (split_on, info_on) = crate::prompt::build_system_prompt_split_with_frozen_files(
        None,
        &[],
        false,
        None,
        Some(project_dir.path()),
        (None, crate::prompt::ContextInfo::default()),
        &frozen_on,
    );
    assert!(
        split_on.static_part.contains("UNIQUE_SWARM_PROTOCOL_MARKER_XYZ"),
        "opt-in worker slot must deliver the protocol natively"
    );
    assert!(info_on.swarm_prompt_chars > 0);
}

#[tokio::test]
async fn run_once_path_also_appends_reminder() {
    let _home = crate::auth::test_sandbox::AuthTestSandbox::new().unwrap();
    let provider: Arc<dyn Provider> = Arc::new(EffortProvider {
        effort: Some("swarm".into()),
    });
    let registry = Registry::new(provider.clone()).await;
    let mut agent = Agent::new(provider, registry);
    // The provider errors on complete; we only care about the stored message.
    let _ = agent.run_once_capture("ship it").await;
    let text = agent
        .messages()
        .iter()
        .filter(|m| m.role == Role::User)
        .flat_map(|m| m.content.iter())
        .find_map(|block| match block {
            ContentBlock::Text { text, .. } if text.starts_with("ship it") => Some(text.clone()),
            _ => None,
        })
        .expect("user text");
    assert_eq!(
        text,
        "ship it\n\nUse swarms to get things done in parallel."
    );
}
