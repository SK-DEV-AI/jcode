use super::Agent;
use crate::logging;
use crate::message::{Message, ToolDefinition};

impl Agent {
    pub(crate) fn runtime_skills_snapshot(&self) -> serde_json::Value {
        let registry = self.current_skills_snapshot();
        let mut loaded = registry.list();
        loaded.sort_by(|a, b| a.name.cmp(&b.name));
        let skills: Vec<_> = loaded
            .iter()
            .map(|skill| {
                serde_json::json!({
                    "name": skill.name, "description": skill.description,
                    "path": skill.path, "allowed_tools": skill.allowed_tools,
                })
            })
            .collect();
        let endorsed: Vec<_> = crate::skill::endorsed_skills().iter().map(|skill| serde_json::json!({
            "name": skill.name, "description": skill.description, "category": skill.category,
            "source": skill.source, "install": skill.install, "installed": registry.contains(skill.name),
        })).collect();
        serde_json::json!({"skills": skills, "endorsed": endorsed, "active_skill": self.active_skill})
    }

    pub(crate) fn runtime_agent_model_overrides(&self) -> serde_json::Value {
        serde_json::json!(self.session.agent_model_overrides)
    }

    pub(crate) async fn runtime_context_snapshot(&self) -> serde_json::Value {
        let mut context = self.debug_context().await;
        context["messages"] = serde_json::json!(self.session.visible_conversation_messages());
        context["context_window"] = serde_json::json!(self.provider_context_window());
        context
    }

    /// Explicitly prepare/freeze the same tool surface used by provider turns.
    /// Unlike `debug_context`, this may update the tool cache. It never calls a provider.
    pub async fn prepare_debug_context(&mut self) -> serde_json::Value {
        let prepared_tools = self.tool_definitions().await;
        let mut context = self.debug_context().await;
        context["prepared_tools"] = serde_json::json!(prepared_tools);
        context
    }

    /// Inspect the next request's static context without inference, prewarming,
    /// or locking a new tool snapshot. Pending memory is deliberately not consumed.
    pub async fn debug_context(&self) -> serde_json::Value {
        let prompt = self.build_system_prompt_split(None);
        let current_tools = self.tool_definitions_for_debug().await;
        let effective_tools = self.locked_tools.as_ref().unwrap_or(&current_tools);
        let locked_tool_names = self.locked_tools.as_ref().map(|tools| {
            tools
                .iter()
                .map(|tool| tool.name.as_str())
                .collect::<Vec<_>>()
        });
        serde_json::json!({
            "session_id": self.session.id,
            "working_dir": self.session.working_dir,
            "mode": if self.is_desktop_selfdev() { "desktop" }
                else if self.session.is_canary { "cli" } else { "regular" },
            "is_canary": self.session.is_canary,
            "system_prompt": {
                "static": prompt.static_part,
                "dynamic": prompt.dynamic_part,
                "pending_memory_included": false,
            },
            "tools_locked": self.locked_tools.is_some(),
            "locked_tool_names": locked_tool_names,
            "effective_tools": effective_tools,
            "current_tools": current_tools,
        })
    }

    pub(super) fn log_prompt_prefix_accounting(
        &self,
        split: &crate::prompt::SplitSystemPrompt,
        tools: &[ToolDefinition],
    ) {
        let system_tokens = split.estimated_tokens();
        let tool_tokens = ToolDefinition::aggregate_prompt_token_estimate(tools);
        let prefix_tokens = system_tokens + tool_tokens;
        logging::info(&format!(
            "Prompt prefix estimate: total={} tokens (system={} tools={})",
            prefix_tokens, system_tokens, tool_tokens
        ));
    }

    pub(super) fn build_memory_prompt_nonblocking_shared(
        &self,
        messages: std::sync::Arc<[Message]>,
        _memory_event_tx: Option<crate::memory::MemoryEventSink>,
    ) -> Option<crate::memory::PendingMemory> {
        if !self.memory_enabled {
            return None;
        }

        let session_id = &self.session.id;

        let fresh_user_turn = crate::message::ends_with_fresh_user_turn(&messages);
        let pending = if fresh_user_turn {
            crate::memory::take_pending_memory_for_project(
                session_id,
                self.session.working_dir.as_deref(),
            )
        } else {
            None
        };

        // Use the persistent memory-agent pipeline as the single source of truth.
        // Running both this and the legacy MemoryManager background retrieval path
        // can prepare overlapping pending prompts for the same turn, which makes
        // memory injection feel overly aggressive.
        // Relevance results are consumed only at the start of a fresh user turn.
        // Enqueuing again after every tool result runs the local embedding model
        // for each provider continuation without creating an additional injection
        // opportunity. One update per user turn keeps memory current while avoiding
        // redundant 512-token inference during tool-heavy agent loops.
        if fresh_user_turn {
            crate::memory_agent::update_context_sync_with_dir(
                session_id,
                messages,
                self.session.working_dir.clone(),
            );
        }

        pending
    }

    /// Attach the fork's per-turn context-pressure notice to the UNCACHED
    /// system block.
    ///
    /// The notice rides in `dynamic_part`, which every provider sends as a
    /// separate, uncached block placed AFTER the cached static block. A
    /// pressure notice therefore never invalidates the cached prompt prefix:
    /// the static block's cache breakpoint is upstream of it and the dynamic
    /// block carries no cache control of its own.
    ///
    /// Only the context-pressure notice uses this path. Upstream's per-turn
    /// mission/swarm reminders ride the transcript tail instead (see
    /// `append_turn_system_reminder`), so the two never duplicate each other.
    fn append_current_turn_system_reminder(&self, split: &mut crate::prompt::SplitSystemPrompt) {
        let Some(reminder) = self
            .current_turn_system_reminder
            .as_ref()
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
        else {
            return;
        };

        if !split.dynamic_part.is_empty() {
            split.dynamic_part.push_str("\n\n");
        }
        split.dynamic_part.push_str("# System Reminder\n\n");
        split.dynamic_part.push_str(reminder);
    }

    fn append_plan_reinjection(&self, split: &mut crate::prompt::SplitSystemPrompt) {
        if !plan_reinject_enabled() {
            return;
        }
        let Some(block) = render_live_plan_block(&self.session.id) else {
            return;
        };
        if !split.dynamic_part.is_empty() {
            split.dynamic_part.push_str("\n\n");
        }
        split.dynamic_part.push_str(&block);
        crate::logging::info(&format!(
            "Plan re-injection: {} chars (~{} tokens)",
            block.len(),
            crate::util::estimate_tokens(&block)
        ));
    }

    /// Build split system prompt for better caching
    /// Returns static (cacheable) and dynamic (not cached) parts separately
    pub(super) fn build_system_prompt_split(
        &self,
        memory_prompt: Option<&str>,
    ) -> crate::prompt::SplitSystemPrompt {
        if let Some(ref override_prompt) = self.session.system_prompt {
            return crate::prompt::SplitSystemPrompt {
                static_part: override_prompt.clone(),
                dynamic_part: String::new(),
            };
        }

        // The active skill prompt is announced once in the transcript when the
        // skill is activated (see `announce_active_skill`). Keeping it out of
        // the system prompt means switching skills never invalidates the cache.
        let skill_prompt: Option<String> = None;

        // Frozen per session so skill installs never rewrite the cached
        // system prefix. Later installs are announced in the transcript.
        let available_skills = &self.prompt_skills_snapshot;

        let working_dir = self
            .session
            .working_dir
            .as_ref()
            .map(std::path::PathBuf::from);

        let (mut split, _context_info) =
            crate::prompt::build_system_prompt_split_with_frozen_files(
                skill_prompt.as_deref(),
                available_skills,
                self.session.is_canary,
                memory_prompt,
                working_dir.as_deref(),
                self.agents_md_snapshot.clone(),
                &self.prompt_files_snapshot,
            );

        // R5 stable-vs-situational split: the always-on profile leg docks at
        // the END of the static part (after the skills list, S6 in R2's
        // map). End-of-static is the cache-optimal slot: everything above
        // keeps its prefix on profile edits, and profile edits are rare vs
        // per-turn episodic volatility. The session-override early return
        // above keeps overrides absolute (no profile appended), matching
        // existing memory behavior. Fail-open: any load error yields no
        // block, never a broken prompt.
        //
        // The block is the session's frozen snapshot, not a live graph read:
        // a cross-process writer must never rewrite a live session's cached
        // prefix. In-process writes journal a documented invalidation, and the
        // snapshot re-reads itself then, so the miss has a named cause.
        if let Some(profile) = self.prompt_profile_block() {
            split.static_part.push_str("\n\n");
            split.static_part.push_str(&profile);
        }

        self.append_current_turn_system_reminder(&mut split);

        self.append_plan_reinjection(&mut split);

        split
    }

    /// Non-blocking memory prompt - takes pending result and spawns check for next turn
    #[cfg(test)]
    pub(super) fn build_memory_prompt_nonblocking(
        &self,
        messages: &[Message],
        _memory_event_tx: Option<crate::memory::MemoryEventSink>,
    ) -> Option<crate::memory::PendingMemory> {
        self.build_memory_prompt_nonblocking_shared(messages.to_vec().into(), _memory_event_tx)
    }
}

/// Default OFF: flip with `JCODE_PLAN_REINJECT=1` (or true/yes/on).
pub fn plan_reinject_enabled() -> bool {
    match std::env::var("JCODE_PLAN_REINJECT") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

/// Render the live plan/todo for one session as a capped text block.
/// Returns `None` when there is nothing to inject.
pub fn render_live_plan_block(session_id: &str) -> Option<String> {
    let todos = crate::todo::load_todos(session_id).unwrap_or_default();
    let plan = crate::todo::load_plan(session_id).unwrap_or_default();

    let has_intent = plan
        .user_intention
        .as_ref()
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false);
    let has_understanding = plan.understands_user_intent.is_some();
    if todos.is_empty() && !has_intent && !has_understanding {
        return None;
    }

    const CAP_CHARS: usize = 2000; // ~500 tokens at 4 chars/token
    let mut lines: Vec<String> = Vec::new();
    lines.push("# Live Plan (re-injected each turn)".to_string());
    if has_intent {
        lines.push(format!(
            "Intent: {}",
            plan.user_intention.as_deref().unwrap().trim()
        ));
    }
    if let Some(u) = plan.understands_user_intent {
        lines.push(format!("Understanding: {}", u.as_str()));
    }
    if !todos.is_empty() {
        lines.push("Todos:".to_string());
        for todo in &todos {
            let group = todo
                .group
                .as_deref()
                .map(|g| format!(" [{}]", g))
                .unwrap_or_default();
            lines.push(format!("- [{}] {}{}", todo.status, todo.content, group));
        }
    }

    let mut block = lines.join("\n");
    if block.len() > CAP_CHARS {
        let marker = "\n... (truncated to ~500 tokens)";
        let keep = CAP_CHARS.saturating_sub(marker.len());
        let mut truncated: String = block.chars().take(keep).collect();
        if let Some(idx) = truncated.rfind('\n') {
            truncated.truncate(idx);
        }
        truncated.push_str(marker);
        block = truncated;
    }
    Some(block)
}

#[cfg(test)]
mod plan_reinject_tests {
    use super::*;

    fn with_temp_home() -> (tempfile::TempDir, Option<std::ffi::OsString>) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let prev = std::env::var_os("JCODE_HOME");
        crate::env::set_var("JCODE_HOME", dir.path());
        (dir, prev)
    }

    fn restore_home(prev: Option<std::ffi::OsString>) {
        match prev {
            Some(v) => crate::env::set_var("JCODE_HOME", v),
            None => crate::env::remove_var("JCODE_HOME"),
        }
    }

    #[test]
    fn renders_none_when_empty() {
        let (dir, prev) = with_temp_home();
        let _guard = crate::storage::lock_test_env();
        assert!(render_live_plan_block("empty-session").is_none());
        drop(dir);
        restore_home(prev);
    }

    #[test]
    fn renders_and_stays_under_cap() {
        let (dir, prev) = with_temp_home();
        let _guard = crate::storage::lock_test_env();
        let session = "measure-session";
        let plan = crate::todo::TodoPlan {
            user_intention: Some("do the thing".to_string()),
            understands_user_intent: Some(crate::todo::IntentUnderstanding::Clear),
            ..Default::default()
        };
        crate::todo::save_plan(session, &plan).expect("save plan");
        let todos = vec![crate::todo::TodoItem {
            content: "task one".to_string(),
            status: "in_progress".to_string(),
            priority: "high".to_string(),
            id: "t1".to_string(),
            ..Default::default()
        }];
        crate::todo::save_todos(session, &todos).expect("save todos");

        let block = render_live_plan_block(session).expect("block");
        let tokens = crate::util::estimate_tokens(&block);
        println!("MEASURED_PLAN_REINJECT_CHARS={} TOKENS={}", block.len(), tokens);
        assert!(tokens <= 500, "got {} tokens", tokens);
        assert!(block.contains("Live Plan"));
        assert!(block.contains("task one"));

        drop(dir);
        restore_home(prev);
    }

    #[test]
    fn caps_large_plan() {
        let (dir, prev) = with_temp_home();
        let _guard = crate::storage::lock_test_env();
        let session = "big-session";
        let todos: Vec<crate::todo::TodoItem> = (0..200)
            .map(|i| crate::todo::TodoItem {
                content: format!("a fairly long todo item number {} with extra context", i),
                status: "pending".to_string(),
                priority: "high".to_string(),
                id: format!("t{}", i),
                ..Default::default()
            })
            .collect();
        crate::todo::save_todos(session, &todos).expect("save todos");
        let block = render_live_plan_block(session).expect("block");
        let tokens = crate::util::estimate_tokens(&block);
        println!("MEASURED_PLAN_REINJECT_BIG_CHARS={} TOKENS={}", block.len(), tokens);
        assert!(tokens <= 500, "got {} tokens", tokens);
        assert!(block.contains("truncated"));

        drop(dir);
        restore_home(prev);
    }
}
