use crate::id::{extract_session_name, new_id, new_memorable_session_id_avoiding};
use crate::message::{ContentBlock, Message, Role};
pub use crate::storage::{
    SessionCounts, SessionPresence, active_session_ids, find_active_session_id_by_pid,
    mark_streaming, session_counts, session_presence, streaming_session_ids, unmark_streaming,
    user_session_counts, user_session_presence,
};
use crate::storage::{active_pids_dir, register_active_pid, unregister_active_pid};

/// RAII guard that marks a session as actively streaming for its lifetime.
///
/// Wraps the on-disk streaming marker from `jcode-storage` (cleared on every
/// exit path so presence UIs never show a phantom streaming session) and
/// additionally holds a macOS power assertion so the system does not
/// idle-sleep in the middle of a streaming model response.
pub struct StreamingGuard {
    _marker: crate::storage::StreamingGuard,
    #[allow(dead_code)]
    sleep_assertion: crate::platform::PowerAssertion,
}

impl StreamingGuard {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            _marker: crate::storage::StreamingGuard::new(session_id),
            sleep_assertion: crate::platform::PowerAssertion::prevent_user_idle_system_sleep(
                "Jcode streaming model response",
            ),
        }
    }
}
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

mod agent_models;
mod crash;
pub use agent_models::AgentModelOverrides;
mod journal;
mod load_telemetry;
mod maintenance;
mod memory_profile;
mod model;
mod parallel_messages;
mod persistence;
// The journal guard in `session.rs` (`discard_replayed_journal`) backs the
// journal up before truncating it, and reuses this helper so there is ONE
// backup-naming convention (and one retention/prune path) rather than two.
pub(super) use persistence::pre_wipe_backup_path_for_journal;
pub mod prewarm;
mod render;
mod storage_paths;
pub use crash::{
    CrashedSessionsInfo, MarkerEvidence, detect_crashed_sessions, find_recent_crashed_sessions,
    find_session_by_name_or_id, positive_streaming_marker, recover_crashed_sessions,
    recover_crashed_sessions_by_ids,
};
pub use jcode_session_types::{
    EnvSnapshot, GitState, SessionImproveMode, SessionStatus, StoredCompactionState,
    StoredDisplayRole, StoredMemoryInjection, StoredMessage, StoredTokenUsage,
};
use journal::{PersistVectorMode, SessionJournalMeta, SessionPersistState};
pub use maintenance::prune_old_session_backups;
pub use persistence::LoadPurpose;
pub use memory_profile::SessionMemoryProfileSnapshot;
use memory_profile::{
    ContentBlockMemoryStats, SessionMemoryProfileCache, summarize_blocks, summarize_message_content,
};
use model::SESSION_CONTEXT_PREFIX;
pub use model::{StoredReplayEvent, StoredReplayEventKind};
pub use render::{
    RenderedCompactedHistoryInfo, RenderedImage, RenderedImageAnchor, RenderedImageSource,
    RenderedMessage, has_rendered_images, is_attached_image_label_text, render_images,
    render_messages, render_messages_and_images, render_messages_and_images_with_compacted_history,
    summarize_tool_calls,
};
pub use storage_paths::session_journal_path_from_snapshot;
#[cfg(test)]
pub(crate) use storage_paths::session_path_in_dir;
use storage_paths::{estimate_json_bytes, persist_vector_mode_label};
pub use storage_paths::{session_exists, session_journal_path, session_path};
pub use {jcode_session_types::prompt_title, persistence::drain_saves_for_shutdown};

fn stored_messages_to_messages(messages: &[StoredMessage]) -> Vec<Message> {
    messages.iter().map(StoredMessage::to_message).collect()
}

fn message_has_tool_image(content: &[ContentBlock]) -> bool {
    content
        .iter()
        .any(|block| matches!(block, ContentBlock::Image { .. }))
        && content
            .iter()
            .any(|block| matches!(block, ContentBlock::ToolResult { .. }))
}

fn is_internal_system_reminder_message(message: &StoredMessage) -> bool {
    message
        .content
        .iter()
        .find_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.trim_start()),
            _ => None,
        })
        .is_some_and(|text| text.starts_with("<system-reminder>"))
}

fn is_visible_conversation_message(message: &StoredMessage) -> bool {
    message.display_role.is_none()
        && !is_internal_system_reminder_message(message)
        && !is_scheduled_task_message(message)
}

/// Recognize scheduler prompts persisted before they received an explicit
/// system display role. This keeps old sessions from treating them as user
/// prompts after resume.
pub fn is_scheduled_task_message(message: &StoredMessage) -> bool {
    message.role == Role::User
        && message.content.iter().any(|block| {
            matches!(block, ContentBlock::Text { text, .. } if text.trim_start().starts_with("[Scheduled task]\n"))
        })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Session {
    pub id: String,
    pub parent_id: Option<String>,
    /// True only for a session spawned as a swarm lane (a worker), never for a
    /// user fork/copy, a review session or a transfer.
    ///
    /// `parent_id` cannot carry this meaning: every fork, review spawn and
    /// transfer records a parent, so deriving worker status from it silently
    /// gave every fork the uncapped `max_context_tokens_swarm = 0` budget
    /// (2026-12-05: a fork ran past the 500k cap and took the emergency drop).
    #[serde(default)]
    pub is_swarm_worker: bool,
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_title: Option<String>,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
    #[serde(deserialize_with = "parallel_messages::deserialize")]
    pub messages: Vec<StoredMessage>,
    /// Full assembled system prompt replacement, including an intentionally empty prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    /// Durable logical input turn identity for per-route usage deduplication.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_usage_turn_id: Option<String>,
    /// Persisted compacted-view state so reload/resume can continue using the
    /// active summary + recent tail instead of re-sending the full transcript.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compaction: Option<StoredCompactionState>,
    /// Provider-specific session ID (e.g., Claude Code CLI session for resume)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_session_id: Option<String>,
    /// Stable provider/profile key for session-source filtering (e.g. "openai",
    /// "opencode", "opencode-go").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_key: Option<String>,
    /// Model identifier for this session (e.g., "gpt-5.2-codex")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// API method/runtime route used to select this model (e.g. "openrouter",
    /// "openai-compatible:nvidia-nim", "openai-api").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub route_api_method: Option<String>,
    /// Provider reasoning/thinking effort for this session (e.g., OpenAI low|medium|high|xhigh).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional fixed model to use for subagents launched from this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_model: Option<String>,
    /// Session worker routing. Missing keys follow saved global defaults.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub agent_model_overrides: AgentModelOverrides,
    /// Last requested `/improve` mode for this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub improve_mode: Option<SessionImproveMode>,
    /// Whether automatic end-of-turn review is enabled for this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autoreview_enabled: Option<bool>,
    /// Whether automatic end-of-turn judging is enabled for this session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub autojudge_enabled: Option<bool>,
    /// Whether this session is a canary session (testing new builds)
    #[serde(default)]
    pub is_canary: bool,
    /// Build hash this session is testing (if canary)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub testing_build: Option<String>,
    /// Working directory (for self-dev detection)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    /// Memorable short name (e.g., "fox", "oak")
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_name: Option<String>,
    /// Hook event that spawned this session, if any (e.g. "session_end").
    /// Set when JCODE_HOOK_EVENT is present at creation: hook runs are
    /// automation, and the picker shows them under workers with a badge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_trigger: Option<String>,
    /// Session exit status - why it ended (if not active)
    #[serde(default)]
    pub status: SessionStatus,
    /// PID of the process that last owned this session (for crash detection)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_pid: Option<u32>,
    /// Last time the session was marked active
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_active_at: Option<DateTime<Utc>>,
    /// Whether this is a debug/test session (created via debug socket)
    #[serde(default)]
    pub is_debug: bool,
    /// Whether this session has been saved/bookmarked by the user
    #[serde(default)]
    pub saved: bool,
    /// Optional user-provided label for saved sessions
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub save_label: Option<String>,
    /// Environment snapshots for post-mortem debugging
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub env_snapshots: Vec<EnvSnapshot>,
    /// Memory injection events (for replay visualization)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub memory_injections: Vec<StoredMemoryInjection>,
    /// Non-conversation UI/state events persisted for higher-fidelity replay.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replay_events: Vec<StoredReplayEvent>,
    /// Migration epoch of the machine move that delivered this copy
    /// (`jcode cloud move` / `return`). Zero for sessions that never moved.
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub migration_epoch: u64,
    #[serde(skip)]
    persist_state: SessionPersistState,
    #[serde(skip)]
    provider_messages_cache: Vec<Message>,
    #[serde(skip)]
    provider_message_prefix_hashes_cache: Vec<u64>,
    #[serde(skip)]
    provider_messages_cache_len: usize,
    #[serde(skip)]
    provider_messages_cache_mode: PersistVectorMode,
    #[serde(skip)]
    memory_profile_cache: SessionMemoryProfileCache,
    #[serde(skip)]
    memory_profile_dirty: bool,
}

#[derive(Debug, Deserialize)]
struct SessionStartupStub {
    id: String,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    custom_title: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    #[serde(default)]
    compaction: Option<StoredCompactionState>,
    #[serde(default)]
    provider_session_id: Option<String>,
    #[serde(default)]
    provider_key: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    route_api_method: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    subagent_model: Option<String>,
    #[serde(default)]
    agent_model_overrides: AgentModelOverrides,
    #[serde(default)]
    improve_mode: Option<SessionImproveMode>,
    #[serde(default)]
    autoreview_enabled: Option<bool>,
    #[serde(default)]
    autojudge_enabled: Option<bool>,
    #[serde(default)]
    is_canary: bool,
    #[serde(default)]
    testing_build: Option<String>,
    #[serde(default)]
    working_dir: Option<String>,
    #[serde(default)]
    short_name: Option<String>,
    #[serde(default)]
    status: SessionStatus,
    #[serde(default)]
    last_pid: Option<u32>,
    #[serde(default)]
    last_active_at: Option<DateTime<Utc>>,
    #[serde(default)]
    is_debug: bool,
    #[serde(default)]
    saved: bool,
    #[serde(default)]
    save_label: Option<String>,
    #[serde(default)]
    migration_epoch: u64,
}

const MAX_SESSION_JOURNAL_BYTES: u64 = 512 * 1024;

/// Max number of environment snapshots to retain per session
const MAX_ENV_SNAPSHOTS: usize = 8;

fn current_working_dir_string() -> Option<String> {
    std::env::current_dir()
        .ok()
        .map(|p| p.to_string_lossy().to_string())
}

fn env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .map(|v| {
            let trimmed = v.trim();
            !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false")
        })
        .unwrap_or(false)
}

fn default_is_test_session() -> bool {
    env_flag_enabled("JCODE_TEST_SESSION")
}

fn is_zero_u64(value: &u64) -> bool {
    *value == 0
}

pub fn derive_session_provider_key(provider_name: &str) -> Option<String> {
    let normalized_name = provider_name.trim().to_ascii_lowercase();
    if normalized_name == "jcode" {
        return Some("jcode".to_string());
    }

    if let Ok(runtime_provider) = std::env::var("JCODE_RUNTIME_PROVIDER") {
        let runtime_provider = runtime_provider.trim().to_ascii_lowercase();
        if !runtime_provider.is_empty() && runtime_provider != "openai-compatible" {
            return Some(runtime_provider);
        }
    }

    if let Ok(namespace) = std::env::var("JCODE_OPENROUTER_CACHE_NAMESPACE") {
        let namespace = namespace.trim().to_ascii_lowercase();
        if !namespace.is_empty() {
            return Some(namespace);
        }
    }

    if let Ok(active) = std::env::var("JCODE_ACTIVE_PROVIDER") {
        let active = active.trim().to_ascii_lowercase();
        if !active.is_empty() {
            return Some(active);
        }
    }

    let fallback = match normalized_name.as_str() {
        "anthropic" | "claude" | "claude cli" => "claude",
        "openai" => "openai",
        "github copilot" | "copilot" => "copilot",
        "openrouter" => "openrouter",
        "cursor" => "cursor",
        "gemini" => "gemini",
        "antigravity" => "antigravity",
        "" => return None,
        other => other,
    };

    Some(fallback.to_string())
}

impl Session {
    fn session_from_startup_stub(stub: SessionStartupStub) -> Self {
        let mut session = Self::create_with_id(stub.id, stub.parent_id, stub.title);
        session.custom_title = stub.custom_title;
        session.system_prompt = stub.system_prompt;
        session.created_at = stub.created_at;
        session.updated_at = stub.updated_at;
        session.compaction = stub.compaction;
        session.provider_session_id = stub.provider_session_id;
        session.provider_key = stub.provider_key;
        session.model = stub.model;
        session.route_api_method = stub.route_api_method;
        session.reasoning_effort = stub.reasoning_effort;
        session.subagent_model = stub.subagent_model;
        session.agent_model_overrides = stub.agent_model_overrides;
        session.improve_mode = stub.improve_mode;
        session.autoreview_enabled = stub.autoreview_enabled;
        session.autojudge_enabled = stub.autojudge_enabled;
        session.is_canary = stub.is_canary;
        session.testing_build = stub.testing_build;
        session.working_dir = stub.working_dir;
        session.short_name = stub.short_name;
        session.status = stub.status;
        session.last_pid = stub.last_pid;
        session.last_active_at = stub.last_active_at;
        session.is_debug = stub.is_debug;
        session.saved = stub.saved;
        session.save_label = stub.save_label;
        session.migration_epoch = stub.migration_epoch;
        session.messages.clear();
        session.env_snapshots.clear();
        session.memory_injections.clear();
        session.replay_events.clear();
        session.rebuild_memory_profile_cache();
        session.reset_persist_state(true);
        session.persist_state.transcript_stripped = true;
        session
    }

    fn session_from_remote_startup_snapshot(snapshot: RemoteStartupSessionSnapshot) -> Self {
        let mut session = Self::create_with_id(snapshot.id, snapshot.parent_id, snapshot.title);
        session.custom_title = snapshot.custom_title;
        session.system_prompt = snapshot.system_prompt;
        session.created_at = snapshot.created_at;
        session.updated_at = snapshot.updated_at;
        session.messages = snapshot.messages;
        session.compaction = snapshot.compaction;
        session.provider_session_id = snapshot.provider_session_id;
        session.provider_key = snapshot.provider_key;
        session.model = snapshot.model;
        session.route_api_method = snapshot.route_api_method;
        session.reasoning_effort = snapshot.reasoning_effort;
        session.subagent_model = snapshot.subagent_model;
        session.agent_model_overrides = snapshot.agent_model_overrides;
        session.improve_mode = snapshot.improve_mode;
        session.autoreview_enabled = snapshot.autoreview_enabled;
        session.autojudge_enabled = snapshot.autojudge_enabled;
        session.is_canary = snapshot.is_canary;
        session.testing_build = snapshot.testing_build;
        session.working_dir = snapshot.working_dir;
        session.short_name = snapshot.short_name;
        session.status = snapshot.status;
        session.last_pid = snapshot.last_pid;
        session.last_active_at = snapshot.last_active_at;
        session.is_debug = snapshot.is_debug;
        session.saved = snapshot.saved;
        session.save_label = snapshot.save_label;
        session.replay_events.clear();
        session.env_snapshots.clear();
        session.memory_injections.clear();
        session.mark_memory_profile_dirty();
        session.reset_persist_state(true);
        session.reset_provider_messages_cache();
        session
    }

    pub fn debug_memory_profile(&self) -> serde_json::Value {
        let message_stats =
            summarize_message_content(self.messages.iter().map(|message| &message.content));

        let session_message_json_bytes: usize = self.messages.iter().map(estimate_json_bytes).sum();
        let provider_cache_stats = summarize_message_content(
            self.provider_messages_cache
                .iter()
                .map(|message| &message.content),
        );
        let provider_messages_cache_json_bytes: usize = self
            .provider_messages_cache
            .iter()
            .map(estimate_json_bytes)
            .sum();
        let env_snapshots_json_bytes: usize =
            self.env_snapshots.iter().map(estimate_json_bytes).sum();
        let memory_injections_json_bytes: usize =
            self.memory_injections.iter().map(estimate_json_bytes).sum();
        let replay_events_json_bytes: usize =
            self.replay_events.iter().map(estimate_json_bytes).sum();
        let compaction_json_bytes = self
            .compaction
            .as_ref()
            .map(estimate_json_bytes)
            .unwrap_or(0);
        let compaction_summary_bytes = self
            .compaction
            .as_ref()
            .map(|c| c.summary_text.len())
            .unwrap_or(0);
        let compaction_encrypted_bytes = self
            .compaction
            .as_ref()
            .and_then(|c| c.openai_encrypted_content.as_ref())
            .map(|text| text.len())
            .unwrap_or(0);

        serde_json::json!({
            "session_id": self.id,
            "messages": {
                "count": self.messages.len(),
                "json_bytes": session_message_json_bytes,
                "memory": message_stats.to_json(),
            },
            "compaction": {
                "present": self.compaction.is_some(),
                "covers_up_to_turn": self
                    .compaction
                    .as_ref()
                    .map(|c| c.covers_up_to_turn)
                    .unwrap_or(0),
                "original_turn_count": self
                    .compaction
                    .as_ref()
                    .map(|c| c.original_turn_count)
                    .unwrap_or(0),
                "compacted_count": self
                    .compaction
                    .as_ref()
                    .map(|c| c.compacted_count)
                    .unwrap_or(0),
                "json_bytes": compaction_json_bytes,
                "summary_text_bytes": compaction_summary_bytes,
                "encrypted_content_bytes": compaction_encrypted_bytes,
            },
            "env_snapshots": {
                "count": self.env_snapshots.len(),
                "json_bytes": env_snapshots_json_bytes,
            },
            "memory_injections": {
                "count": self.memory_injections.len(),
                "json_bytes": memory_injections_json_bytes,
            },
            "replay_events": {
                "count": self.replay_events.len(),
                "json_bytes": replay_events_json_bytes,
            },
            "provider_messages_cache": {
                "count": self.provider_messages_cache.len(),
                "source_len": self.provider_messages_cache_len,
                "mode": persist_vector_mode_label(self.provider_messages_cache_mode),
                "json_bytes": provider_messages_cache_json_bytes,
                "memory": provider_cache_stats.to_json(),
            },
            "totals": {
                "payload_text_bytes": message_stats.payload_text_bytes(),
                "json_bytes": session_message_json_bytes
                    + provider_messages_cache_json_bytes
                    + env_snapshots_json_bytes
                    + memory_injections_json_bytes
                    + replay_events_json_bytes
                    + compaction_json_bytes,
                "canonical_transcript_json_bytes": session_message_json_bytes,
                "provider_cache_json_bytes": provider_messages_cache_json_bytes,
                "canonical_tool_result_bytes": message_stats.tool_result_bytes,
                "provider_cache_tool_result_bytes": provider_cache_stats.tool_result_bytes,
                "canonical_large_blob_bytes": message_stats.large_block_bytes,
                "provider_cache_large_blob_bytes": provider_cache_stats.large_block_bytes,
            }
        })
    }

    fn journal_meta(&self) -> SessionJournalMeta {
        SessionJournalMeta {
            parent_id: self.parent_id.clone(),
            title: self.title.clone(),
            custom_title: self.custom_title.clone(),
            system_prompt: self.system_prompt.clone(),
            updated_at: self.updated_at,
            compaction: self.compaction.clone(),
            compaction_unchanged: false,
            provider_session_id: self.provider_session_id.clone(),
            model_usage_turn_id: self.model_usage_turn_id.clone(),
            provider_key: self.provider_key.clone(),
            model: self.model.clone(),
            reasoning_effort: self.reasoning_effort.clone(),
            subagent_model: self.subagent_model.clone(),
            agent_model_overrides: self.agent_model_overrides.clone(),
            improve_mode: self.improve_mode,
            autoreview_enabled: self.autoreview_enabled,
            autojudge_enabled: self.autojudge_enabled,
            is_canary: self.is_canary,
            testing_build: self.testing_build.clone(),
            working_dir: self.working_dir.clone(),
            short_name: self.short_name.clone(),
            status: self.status.clone(),
            last_pid: self.last_pid,
            last_active_at: self.last_active_at,
            is_debug: self.is_debug,
            saved: self.saved,
            save_label: self.save_label.clone(),
        }
    }

    fn reset_persist_state(&mut self, snapshot_exists: bool) {
        self.persist_state = SessionPersistState {
            snapshot_exists,
            messages_len: self.messages.len(),
            env_snapshots_len: self.env_snapshots.len(),
            memory_injections_len: self.memory_injections.len(),
            replay_events_len: self.replay_events.len(),
            messages_mode: PersistVectorMode::Clean,
            env_snapshots_mode: PersistVectorMode::Clean,
            memory_injections_mode: PersistVectorMode::Clean,
            replay_events_mode: PersistVectorMode::Clean,
            last_meta: Some(self.journal_meta()),
            transcript_stripped: self.persist_state.transcript_stripped,
        };
    }

    fn reset_provider_messages_cache(&mut self) {
        self.provider_messages_cache.clear();
        self.provider_message_prefix_hashes_cache.clear();
        self.provider_messages_cache_len = 0;
        self.provider_messages_cache_mode = PersistVectorMode::Full;
        self.memory_profile_cache.provider_cache_count = 0;
        self.memory_profile_cache.provider_cache_json_bytes = 0;
        self.memory_profile_cache.provider_cache_stats = ContentBlockMemoryStats::default();
    }

    /// Drop the derived provider-facing transcript once the current request has
    /// copied the messages it needs. The canonical [`StoredMessage`] history is
    /// still retained, so this cache can be rebuilt on the next provider call.
    ///
    /// Long-running server sessions otherwise keep two fully owned transcript
    /// copies while waiting on the network. Tool results and reasoning payloads
    /// can make that duplicate tens of MiB per active session.
    pub fn release_provider_messages_cache(&mut self) {
        self.provider_messages_cache = Vec::new();
        self.provider_message_prefix_hashes_cache = Vec::new();
        self.provider_messages_cache_len = 0;
        self.provider_messages_cache_mode = PersistVectorMode::Full;
        self.memory_profile_cache.provider_cache_count = 0;
        self.memory_profile_cache.provider_cache_json_bytes = 0;
        self.memory_profile_cache.provider_cache_stats = ContentBlockMemoryStats::default();
    }

    fn push_provider_message_cache_entry(&mut self, message: Message) {
        let message_hash = crate::message::stable_message_hash(&message);
        let prefix_hash = self
            .provider_message_prefix_hashes_cache
            .last()
            .copied()
            .map(|prev| crate::message::extend_stable_hash(prev, message_hash))
            .unwrap_or(message_hash);
        self.memory_profile_cache.provider_cache_count += 1;
        self.memory_profile_cache.provider_cache_json_bytes += estimate_json_bytes(&message);
        self.memory_profile_cache
            .provider_cache_stats
            .merge_from(&summarize_blocks(&message.content));
        self.provider_messages_cache.push(message);
        self.provider_message_prefix_hashes_cache.push(prefix_hash);
    }

    fn mark_memory_profile_dirty(&mut self) {
        self.memory_profile_dirty = true;
    }

    fn rebuild_memory_profile_cache(&mut self) {
        let message_stats =
            summarize_message_content(self.messages.iter().map(|message| &message.content));
        let provider_cache_stats = summarize_message_content(
            self.provider_messages_cache
                .iter()
                .map(|message| &message.content),
        );

        self.memory_profile_cache = SessionMemoryProfileCache {
            messages_count: self.messages.len(),
            messages_json_bytes: self.messages.iter().map(estimate_json_bytes).sum(),
            message_stats,
            env_snapshots_count: self.env_snapshots.len(),
            env_snapshots_json_bytes: self.env_snapshots.iter().map(estimate_json_bytes).sum(),
            memory_injections_count: self.memory_injections.len(),
            memory_injections_json_bytes: self
                .memory_injections
                .iter()
                .map(estimate_json_bytes)
                .sum(),
            replay_events_count: self.replay_events.len(),
            replay_events_json_bytes: self.replay_events.iter().map(estimate_json_bytes).sum(),
            provider_cache_count: self.provider_messages_cache.len(),
            provider_cache_json_bytes: self
                .provider_messages_cache
                .iter()
                .map(estimate_json_bytes)
                .sum(),
            provider_cache_stats,
        };
        self.memory_profile_dirty = false;
    }

    fn ensure_memory_profile_cache(&mut self) {
        if self.memory_profile_dirty {
            self.rebuild_memory_profile_cache();
        }
    }

    pub fn memory_profile_snapshot(&mut self) -> SessionMemoryProfileSnapshot {
        self.ensure_memory_profile_cache();
        let compaction_json_bytes = self
            .compaction
            .as_ref()
            .map(estimate_json_bytes)
            .unwrap_or(0);

        SessionMemoryProfileSnapshot {
            message_count: self.memory_profile_cache.messages_count,
            provider_cache_message_count: self.memory_profile_cache.provider_cache_count,
            env_snapshot_count: self.memory_profile_cache.env_snapshots_count,
            memory_injection_count: self.memory_profile_cache.memory_injections_count,
            replay_event_count: self.memory_profile_cache.replay_events_count,
            payload_text_bytes: self.memory_profile_cache.message_stats.payload_text_bytes(),
            total_json_bytes: self.memory_profile_cache.messages_json_bytes
                + self.memory_profile_cache.provider_cache_json_bytes
                + self.memory_profile_cache.env_snapshots_json_bytes
                + self.memory_profile_cache.memory_injections_json_bytes
                + self.memory_profile_cache.replay_events_json_bytes
                + compaction_json_bytes,
            provider_cache_json_bytes: self.memory_profile_cache.provider_cache_json_bytes,
            canonical_tool_result_bytes: self.memory_profile_cache.message_stats.tool_result_bytes,
            provider_cache_tool_result_bytes: self
                .memory_profile_cache
                .provider_cache_stats
                .tool_result_bytes,
            canonical_large_blob_bytes: self.memory_profile_cache.message_stats.large_block_bytes,
            provider_cache_large_blob_bytes: self
                .memory_profile_cache
                .provider_cache_stats
                .large_block_bytes,
        }
    }

    fn mark_messages_append_dirty(&mut self) {
        if self.persist_state.messages_mode != PersistVectorMode::Full {
            self.persist_state.messages_mode = PersistVectorMode::Append;
        }
        if self.provider_messages_cache_mode != PersistVectorMode::Full {
            self.provider_messages_cache_mode = PersistVectorMode::Append;
        }
    }

    fn mark_messages_full_dirty(&mut self) {
        self.persist_state.messages_mode = PersistVectorMode::Full;
        self.provider_messages_cache_mode = PersistVectorMode::Full;
    }

    fn mark_env_snapshots_append_dirty(&mut self) {
        if self.persist_state.env_snapshots_mode != PersistVectorMode::Full {
            self.persist_state.env_snapshots_mode = PersistVectorMode::Append;
        }
    }

    fn mark_memory_injections_append_dirty(&mut self) {
        if self.persist_state.memory_injections_mode != PersistVectorMode::Full {
            self.persist_state.memory_injections_mode = PersistVectorMode::Append;
        }
    }

    fn mark_replay_events_append_dirty(&mut self) {
        if self.persist_state.replay_events_mode != PersistVectorMode::Full {
            self.persist_state.replay_events_mode = PersistVectorMode::Append;
        }
    }

    fn apply_journal_meta(&mut self, meta: SessionJournalMeta) {
        self.parent_id = meta.parent_id;
        self.title = meta.title;
        self.custom_title = meta.custom_title;
        self.system_prompt = meta.system_prompt;
        self.updated_at = meta.updated_at;
        if !meta.compaction_unchanged {
            self.compaction = meta.compaction;
        }
        self.provider_session_id = meta.provider_session_id;
        self.model_usage_turn_id = meta.model_usage_turn_id;
        self.provider_key = meta.provider_key;
        self.model = meta.model;
        self.reasoning_effort = meta.reasoning_effort;
        self.subagent_model = meta.subagent_model;
        self.agent_model_overrides = meta.agent_model_overrides;
        self.improve_mode = meta.improve_mode;
        self.autoreview_enabled = meta.autoreview_enabled;
        self.autojudge_enabled = meta.autojudge_enabled;
        self.is_canary = meta.is_canary;
        self.testing_build = meta.testing_build;
        self.working_dir = meta.working_dir;
        self.short_name = meta.short_name;
        self.status = meta.status;
        self.last_pid = meta.last_pid;
        self.last_active_at = meta.last_active_at;
        self.is_debug = meta.is_debug;
        self.saved = meta.saved;
        self.save_label = meta.save_label;
        self.mark_memory_profile_dirty();
    }

    pub fn create_with_id(
        session_id: String,
        parent_id: Option<String>,
        title: Option<String>,
    ) -> Self {
        let now = Utc::now();
        let is_debug = default_is_test_session();
        // Try to extract short name from ID if it's a memorable ID
        let short_name = extract_session_name(&session_id).map(|s| s.to_string());
        let mut session = Self {
            id: session_id,
            parent_id,
            is_swarm_worker: false,
            title,
            custom_title: None,
            created_at: now,
            updated_at: now,
            messages: Vec::new(),
            system_prompt: None,
            model_usage_turn_id: None,
            compaction: None,
            provider_session_id: None,
            provider_key: None,
            model: None,
            route_api_method: None,
            reasoning_effort: None,
            subagent_model: None,
            agent_model_overrides: AgentModelOverrides::new(),
            improve_mode: None,
            autoreview_enabled: None,
            autojudge_enabled: None,
            is_canary: false,
            testing_build: None,
            working_dir: current_working_dir_string(),
            short_name,
            hook_trigger: std::env::var("JCODE_HOOK_EVENT")
                .ok()
                .filter(|v| !v.is_empty()),
            status: SessionStatus::Active,
            last_pid: Some(std::process::id()),
            last_active_at: Some(now),
            is_debug,
            saved: false,
            save_label: None,
            env_snapshots: Vec::new(),
            memory_injections: Vec::new(),
            replay_events: Vec::new(),
            migration_epoch: 0,
            persist_state: SessionPersistState::default(),
            provider_messages_cache: Vec::new(),
            provider_message_prefix_hashes_cache: Vec::new(),
            provider_messages_cache_len: 0,
            provider_messages_cache_mode: PersistVectorMode::Full,
            memory_profile_cache: SessionMemoryProfileCache::default(),
            memory_profile_dirty: false,
        };
        session.reset_persist_state(false);
        session
    }

    pub fn create(parent_id: Option<String>, title: Option<String>) -> Self {
        let now = Utc::now();
        // Keep memorable identities distinct across all currently active
        // sessions. This naturally covers swarm members and survives a server
        // reload because active PID markers retain their encoded short names.
        let used_names = active_session_ids()
            .into_iter()
            .filter_map(|session_id| extract_session_name(&session_id).map(str::to_string))
            .collect::<HashSet<_>>();
        let (id, short_name) = new_memorable_session_id_avoiding(&used_names);
        let is_debug = default_is_test_session();
        let mut session = Self {
            id,
            parent_id,
            is_swarm_worker: false,
            title,
            custom_title: None,
            created_at: now,
            updated_at: now,
            messages: Vec::new(),
            system_prompt: None,
            model_usage_turn_id: None,
            compaction: None,
            provider_session_id: None,
            provider_key: None,
            model: None,
            route_api_method: None,
            reasoning_effort: None,
            subagent_model: None,
            agent_model_overrides: AgentModelOverrides::new(),
            improve_mode: None,
            autoreview_enabled: None,
            autojudge_enabled: None,
            is_canary: false,
            testing_build: None,
            working_dir: current_working_dir_string(),
            short_name: Some(short_name),
            hook_trigger: std::env::var("JCODE_HOOK_EVENT")
                .ok()
                .filter(|v| !v.is_empty()),
            status: SessionStatus::Active,
            last_pid: Some(std::process::id()),
            last_active_at: Some(now),
            is_debug,
            saved: false,
            save_label: None,
            env_snapshots: Vec::new(),
            memory_injections: Vec::new(),
            replay_events: Vec::new(),
            migration_epoch: 0,
            persist_state: SessionPersistState::default(),
            provider_messages_cache: Vec::new(),
            provider_message_prefix_hashes_cache: Vec::new(),
            provider_messages_cache_len: 0,
            provider_messages_cache_mode: PersistVectorMode::Full,
            memory_profile_cache: SessionMemoryProfileCache::default(),
            memory_profile_dirty: false,
        };
        session.reset_persist_state(false);
        session
    }

    /// Mark this session as a debug/test session
    pub fn set_debug(&mut self, is_debug: bool) {
        self.is_debug = is_debug;
        // Debug status can change after activation (e.g. debug-socket created
        // sessions); keep presence UIs in sync when we are the active owner.
        if self.status == SessionStatus::Active {
            self.sync_internal_presence_flag();
        }
    }

    /// Save/bookmark this session with an optional label.
    ///
    /// A label is the name the user chose for the session, so it also becomes
    /// the session's display title everywhere sessions are listed.
    pub fn mark_saved(&mut self, label: Option<String>) {
        self.saved = true;
        let label = label.and_then(|label| {
            let label = label.trim();
            (!label.is_empty()).then(|| label.to_string())
        });
        if let Some(label) = label {
            self.custom_title = Some(label.clone());
            self.save_label = Some(label);
            self.updated_at = Utc::now();
        }
    }

    /// Remove the saved/bookmark status
    pub fn unmark_saved(&mut self) {
        self.saved = false;
        self.save_label = None;
    }

    /// Set or clear the user-provided display title.
    ///
    /// This intentionally does not change the immutable session id, memorable
    /// short name, generated title, provider session id, or saved/bookmark label.
    pub fn rename_title(&mut self, title: Option<String>) {
        self.custom_title = title.and_then(|title| {
            let title = title.trim();
            (!title.is_empty()).then(|| title.to_string())
        });
        self.updated_at = Utc::now();
    }

    /// Get the title users should see for this session: custom rename first,
    /// then the generated/imported title, if one exists.
    pub fn display_title(&self) -> Option<&str> {
        fn non_empty_trimmed(title: Option<&str>) -> Option<&str> {
            title.map(str::trim).filter(|title| !title.is_empty())
        }

        non_empty_trimmed(self.custom_title.as_deref())
            .or_else(|| {
                // Bookmarks labelled before labels doubled as titles.
                self.saved
                    .then(|| non_empty_trimmed(self.save_label.as_deref()))
                    .flatten()
            })
            .or_else(|| non_empty_trimmed(self.title.as_deref()))
    }

    /// Get a visible label for title-oriented surfaces, falling back to the
    /// memorable session name when there is no generated or custom title.
    pub fn display_title_or_name(&self) -> &str {
        self.display_title().unwrap_or_else(|| self.display_name())
    }

    /// Record an environment snapshot for post-mortem debugging
    pub fn record_env_snapshot(&mut self, snapshot: EnvSnapshot) {
        self.memory_profile_cache.env_snapshots_count += 1;
        self.memory_profile_cache.env_snapshots_json_bytes += estimate_json_bytes(&snapshot);
        self.env_snapshots.push(snapshot);
        // Trimming here would force a full snapshot rewrite (seconds on large
        // transcripts) on every resume. Append instead and trim only when a
        // checkpoint rewrites the snapshot anyway (see `trim_env_snapshots`).
        self.mark_env_snapshots_append_dirty();
    }

    /// Drop all but the newest `MAX_ENV_SNAPSHOTS`. Only call right before a
    /// full snapshot write, because it shrinks an append-tracked vector.
    pub(crate) fn trim_env_snapshots(&mut self) {
        if self.env_snapshots.len() > MAX_ENV_SNAPSHOTS {
            let excess = self.env_snapshots.len() - MAX_ENV_SNAPSHOTS;
            self.env_snapshots.drain(0..excess);
            self.mark_memory_profile_dirty();
        }
    }

    pub fn has_session_context_message(&self) -> bool {
        self.messages.iter().any(|message| {
            message.content.iter().any(|block| match block {
                ContentBlock::Text { text, .. } => text.starts_with(SESSION_CONTEXT_PREFIX),
                _ => false,
            })
        })
    }

    /// Persist an immutable session-context snapshot as the first provider-visible
    /// transcript item for new sessions. Existing non-empty sessions are left
    /// untouched so their historical context is never rewritten with newer state.
    pub fn ensure_initial_session_context_message(&mut self) -> bool {
        if !self.messages.is_empty() || self.has_session_context_message() {
            return false;
        }

        // Preserve an explicitly bound session directory. Shared-server clients
        // provide their cwd before this message is created, and replacing it with
        // the daemon process cwd would leak the directory that launched the server.
        if self.working_dir.is_none() {
            self.working_dir = current_working_dir_string();
        }

        let context =
            crate::prompt::build_session_context(self.working_dir.as_deref().map(Path::new));
        let wrapped = format!("<system-reminder>\n{}\n</system-reminder>", context.trim());
        self.add_message_with_display_role(
            Role::User,
            vec![ContentBlock::Text {
                text: wrapped,
                cache_control: None,
            }],
            Some(StoredDisplayRole::System),
        );
        true
    }

    /// Refresh the initial immutable session-context message if the session has
    /// not started a real conversation yet. This covers remote/client-server
    /// startup where the server creates an Agent before the subscribing client
    /// sends the terminal working directory that tools will use.
    pub fn refresh_initial_session_context_message(&mut self) -> bool {
        if self.messages.iter().any(is_visible_conversation_message) {
            return false;
        }

        let Some(message) = self.messages.iter_mut().find(|message| {
            message.content.iter().any(|block| match block {
                ContentBlock::Text { text, .. } => text.starts_with(SESSION_CONTEXT_PREFIX),
                _ => false,
            })
        }) else {
            return false;
        };

        let context =
            crate::prompt::build_session_context(self.working_dir.as_deref().map(Path::new));
        let wrapped = format!("<system-reminder>\n{}\n</system-reminder>", context.trim());
        for block in &mut message.content {
            if let ContentBlock::Text { text, .. } = block
                && text.starts_with(SESSION_CONTEXT_PREFIX)
            {
                if *text == wrapped {
                    return false;
                }
                *text = wrapped;
                self.mark_memory_profile_dirty();
                self.mark_messages_full_dirty();
                return true;
            }
        }

        false
    }

    /// Get the display name for this session (short memorable name if available)
    pub fn display_name(&self) -> &str {
        self.short_name
            .as_deref()
            .or_else(|| extract_session_name(&self.id))
            .unwrap_or(&self.id)
    }

    /// Append a model-visible notice telling the agent this session is a fork
    /// of `parent_session_id`'s conversation.
    ///
    /// Forking happens when the user splits a window mid-conversation (often
    /// while the parent agent is still streaming) and points the new window at
    /// a clone of the transcript. Without this notice the forked agent assumes
    /// it owns the in-flight request, duplicating the parent's work. The
    /// notice is wrapped in `<system-reminder>` so it stays out of the visible
    /// transcript while still reaching the model on the next turn.
    pub fn append_fork_notice(&mut self, parent_session_id: &str, parent_display_name: &str) {
        let text = format!(
            "<system-reminder>\nThis session was forked (split) from session {parent} ({parent_id}) by the user. \
The full conversation above is inherited from that session, but the original agent in {parent} \
is still active and will continue handling whatever request or work was in progress there. \
Do NOT continue or duplicate that in-flight work here. Treat the next user message as a fresh \
request in this new forked session, using the inherited conversation only as context.\n</system-reminder>",
            parent = parent_display_name,
            parent_id = parent_session_id,
        );
        self.add_message_with_display_role(
            Role::User,
            vec![ContentBlock::Text {
                text,
                cache_control: None,
            }],
            Some(StoredDisplayRole::System),
        );
    }

    /// Mark this session as a canary tester
    pub fn set_canary(&mut self, build_hash: &str) {
        self.is_canary = true;
        self.testing_build = Some(build_hash.to_string());
    }

    /// Clear canary status
    pub fn clear_canary(&mut self) {
        self.is_canary = false;
        self.testing_build = None;
    }

    /// Set the session status
    pub fn set_status(&mut self, status: SessionStatus) {
        self.status = status;
    }

    /// Mark session as closed normally
    pub fn mark_closed(&mut self) {
        self.status = SessionStatus::Closed;
        unregister_active_pid(&self.id);
    }

    /// Mark session as crashed
    pub fn mark_crashed(&mut self, message: Option<String>) {
        self.status = SessionStatus::Crashed { message };
        unregister_active_pid(&self.id);
    }

    /// Mark session as having an error
    pub fn mark_error(&mut self, message: String) {
        self.status = SessionStatus::Error { message };
    }

    /// Why this in-memory copy may not run turns or persist on this machine
    /// because the session migrated (see `jcode_storage::session_lease`).
    pub fn migration_lease_block(&self) -> Option<crate::storage::SessionLeaseBlock> {
        crate::storage::session_lease_block(&self.id, self.migration_epoch)
    }

    /// Mark session as active (e.g., when resuming)
    pub fn mark_active(&mut self) {
        self.mark_active_unregistered();
        self.register_presence_markers();
    }

    /// Mark active in memory only, without writing presence markers.
    ///
    /// Reload reconnects build a provisional session that is replaced by the
    /// resumed one almost immediately. Writing and then deleting its
    /// `active_pids`/`internal_pids` markers costs filesystem work on every
    /// reconnect of a storm, so callers defer that to
    /// [`Self::register_presence_markers`] once the session is committed.
    pub fn mark_active_unregistered(&mut self) {
        self.status = SessionStatus::Active;
        self.last_pid = Some(std::process::id());
        self.last_active_at = Some(Utc::now());
    }

    /// Write this session's on-disk presence markers for its owning PID.
    pub fn register_presence_markers(&self) {
        let pid = self.last_pid.unwrap_or_else(std::process::id);
        register_active_pid(&self.id, pid);
        self.sync_internal_presence_flag();
    }

    /// Mark session as active for a specific PID
    pub fn mark_active_with_pid(&mut self, pid: u32) {
        self.status = SessionStatus::Active;
        self.last_pid = Some(pid);
        self.last_active_at = Some(Utc::now());
        register_active_pid(&self.id, pid);
        self.sync_internal_presence_flag();
    }

    /// Keep the on-disk internal-session flag in sync with this session's
    /// role. Debug/test sessions and spawned children (swarm workers,
    /// subagents) are internal: they stay tracked for lifecycle purposes but
    /// are hidden from user-facing presence UIs like the menu bar (issue
    /// #508).
    fn sync_internal_presence_flag(&self) {
        let internal = self.is_debug || self.parent_id.is_some();
        crate::storage::set_session_internal(&self.id, internal);
    }

    /// Detect if an active session likely crashed (process no longer running)
    /// Returns true if status was updated.
    ///
    /// A dead PID alone does NOT mean crash: quitting the terminal kills
    /// the client without any shutdown signal, so every normally-quit
    /// session would mislabel as Crashed on next load (2026-10-13: rat
    /// showed the crash banner on every quit despite clean saves). The
    /// discriminator is the journal: unsaved journal bytes at load mean
    /// the process died mid-turn (real crash); a drained journal with a
    /// clean snapshot means it quit between turns (mark Closed).
    pub fn detect_crash(&mut self) -> bool {
        if self.status != SessionStatus::Active {
            return false;
        }

        if let Some(pid) = self.last_pid {
            if !crash::is_pid_running(pid) {
                if Self::journal_has_unsaved_entries(&self.id) {
                    self.mark_crashed(Some(format!(
                        "Process {} exited unexpectedly (no shutdown signal captured)",
                        pid
                    )));
                } else {
                    // Clean quit between turns: journal drained, snapshot
                    // saved. Closed, not crashed.
                    self.mark_closed();
                }
                return true;
            }
        } else {
            // No PID info (older sessions): fall back to age heuristic
            let age = Utc::now().signed_duration_since(self.updated_at);
            if age.num_seconds() > 120 {
                self.mark_crashed(Some(
                    "Stale active session (possible abrupt termination)".to_string(),
                ));
                return true;
            }
        }

        false
    }

    /// True when the session journal holds entries not yet folded into the
    /// snapshot — i.e. the process died with work in flight. L-P2-1: size
    /// alone has two holes. (a) Pre-flush kill: a kill landing between the
    /// last checkpoint (journal deleted) and the next journal append loads
    /// as Closed though the process died mid-turn. (b) Stale journal: a
    /// journal left over from an EARLIER crash, replayed-but-never-
    /// checkpointed, makes the next clean quit load as Crashed on stale
    /// bytes. So: journal bytes count as work-in-flight only when the
    /// journal is NEWER than the snapshot (mtime comparison, std only).
    /// Does the journal carry a MESSAGE that the snapshot does not already have?
///
/// Returns `None` when the answer cannot be determined (unreadable files,
/// malformed lines) so the caller can fall back to its fail-noisy default.
///
/// A META-ONLY journal entry (title/status/compaction churn, no
/// `append_messages`) is NOT message work — it is covered by the metadata
/// journal path, and treating it as work-in-flight is what made every
/// prewarmed or searched session look crashed.
pub(crate) fn journal_carries_messages_absent_from_snapshot(
    journal_path: &Path,
    snapshot_path: &Path,
) -> Option<bool> {
    let snapshot_body = std::fs::read_to_string(snapshot_path).ok()?;
    let snapshot: serde_json::Value = serde_json::from_str(&snapshot_body).ok()?;
    let mut snapshot_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    if let Some(messages) = snapshot.get("messages").and_then(|m| m.as_array()) {
        for message in messages {
            if let Some(id) = message.get("id").and_then(|id| id.as_str()) {
                snapshot_ids.insert(id.to_string());
            }
        }
    }

    let journal_body = std::fs::read_to_string(journal_path).ok()?;
    for line in journal_body.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(entry) = serde_json::from_str::<serde_json::Value>(line) else {
            // Not JSON at all: we cannot prove it is inert, so fail noisy.
            return Some(true);
        };
        if entry.get("meta").is_none() {
            // A JSON object with NO `meta` key is not a journal entry — a real
            // `SessionJournalEntry` always serialises `meta` (it is not an
            // `Option`). So this is opaque bytes we cannot interpret. Fail
            // NOISY: a crash label needs positive evidence, and opaque bytes
            // are not evidence of a clean quit.
            return Some(true);
        }
        let Some(append_messages) = entry.get("append_messages").and_then(|m| m.as_array())
        else {
            // A REAL entry with no `append_messages`: metadata-only churn
            // (title/status/compaction), which the metadata journal path
            // covers. It is NOT message work — this is the case an `Inspect`
            // load leaves behind, and treating it as work-in-flight is what
            // made every prewarmed or searched session look crashed.
            continue;
        };
        for message in append_messages {
            let Some(id) = message.get("id").and_then(|id| id.as_str()) else {
                // A message with no id cannot be matched against the snapshot.
                // Treat the journal as carrying work we cannot prove is
                // already durable — fail noisy, so a real crash is not closed.
                return Some(true);
            };
            if !snapshot_ids.contains(id) {
                return Some(true);
            }
        }
    }
    Some(false)
}

/// How many messages do the journal's entries contribute?
///
/// Returns `None` when the journal cannot be read or parsed — the caller
/// then treats the journal as potentially holding work (fail noisy) rather
/// than deleting it.
///
/// This is the count used by the `checkpoint_snapshot` guard: the snapshot
/// about to be written must not be SHORTER than the journal it replaces, or
/// deleting the journal destroys the only copy of the difference.
pub(crate) fn journal_entry_message_count(journal_path: &Path) -> Option<usize> {
    let body = std::fs::read_to_string(journal_path).ok()?;
    let mut count = 0usize;
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let entry: serde_json::Value = serde_json::from_str(line).ok()?;
        if let Some(messages) = entry.get("append_messages").and_then(|m| m.as_array()) {
            count += messages.len();
        }
    }
    Some(count)
}

/// A missing/unreadable journal, or a journal older than the snapshot
/// it was already folded into, counts as no evidence (fail toward
/// Closed: a crash label needs positive evidence, not absence of data).
///
/// Does the journal hold work that is NOT already in the snapshot?
///
/// The original implementation compared MTIMES: `journal_mtime >
/// snapshot_mtime`. That was a proxy for "the journal is newer, so it holds
/// something the snapshot does not".
///
/// **That proxy broke when `LoadPurpose::Inspect` landed (`ec0ddf52b`).**
/// `Inspect` never truncates the journal, so a read-only load (prewarm, a
/// search, the session picker) leaves a journal on disk that is NEWER than
/// the snapshot — and the mtime test then says "unsaved work". The
/// consequence is not cosmetic: `detect_crash` stamps the session
/// `Crashed`, and `detect_crashed_sessions` (`crash.rs:262-263`) SAVES that
/// status. So every session that a prewarm or a search touched looked
/// crashed to the user, and the wrong status was persisted across the whole
/// store (`exec/session-file-audit/REPORT.md` §6 item #4).
///
/// The fix: compare CONTENT, not timestamps. A journal entry is "unsaved
/// work" only if it carries a message the snapshot does not already have.
/// A metadata-only journal entry (title/status/compaction churn) is not
/// message work and is covered by the metadata journal path.
///
/// If the journal cannot be read, fall back to the old fail-noisy answer
/// (`true`) so a clockless or unreadable filesystem never silently closes a
/// real crash.
fn journal_has_unsaved_entries(session_id: &str) -> bool {
        let Ok(journal_path) = session_journal_path(session_id) else {
            return false;
        };
        let Ok(journal_meta) = std::fs::metadata(&journal_path) else {
            return false;
        };
        if journal_meta.len() == 0 {
            return false;
        }
        let Ok(snapshot_path) = session_path(session_id) else {
            return true;
        };
        let Ok(snapshot_meta) = std::fs::metadata(&snapshot_path) else {
            return true;
        };

        // Fast path: a journal older than the snapshot cannot hold newer work.
        // The mtime test is still valid in THIS direction, and it is the
        // cheap case.
        match (journal_meta.modified(), snapshot_meta.modified()) {
            (Ok(journal_mtime), Ok(snapshot_mtime)) if journal_mtime <= snapshot_mtime => {
                return false;
            }
            _ => {}
        }

        // The journal is newer (or the mtimes are unreadable). Fall back to
        // CONTENT: does it carry a message id the snapshot does not have?
        match Session::journal_carries_messages_absent_from_snapshot(&journal_path, &snapshot_path) {
            Some(carries_new_messages) => carries_new_messages,
            // Unreadable: keep the old fail-noisy behavior so a clockless
            // filesystem never silently closes a real crash.
            None => true,
        }
    }

    /// L-P2-1(b) closer: after a fully-replayed clean load, the journal's
    /// bytes are already folded into this in-memory copy — leaving the file
    /// in place lets the NEXT clean quit misread them as work-in-flight.
    /// Truncate (not delete: keeps the path stable for concurrent appends)
    /// the journal once replay applied cleanly. Best-effort, std only.
    /// `pub(super)` for the `persistence` load path.
    ///
    /// CRITICAL (2026-10-19, session data loss, ~1,001 messages across 12
    /// sessions): this used to be a bare `fs::write(path, "")`. The caller had
    /// ALREADY run `reset_persist_state`, which stamps
    /// `persist_state.messages_len = self.messages.len()` — so every message
    /// that came out of the journal was marked ALREADY DURABLE. Truncating then
    /// left those messages existing only in RAM: the next save's delta is
    /// `self.messages[messages_len..]`, which is EMPTY, so nothing wrote them
    /// back to disk. The transcript was lost on the next crash/restart, with no
    /// error anywhere.
    ///
    /// The truncation itself was never the bug and is still correct for its
    /// purpose (L-P2-1(b): a clean replay must not leave a stale journal that a
    /// later clean quit misreads as work-in-flight). The bug was the ORDERING —
    /// discard without first arranging for the replayed messages to become
    /// durable.
    ///
    /// So this now does three things, in this order, before truncating:
    ///   1. `mark_messages_full_dirty()` — forces the next save to checkpoint a
    ///      COMPLETE snapshot instead of an empty delta. This is the fix.
    ///   2. Copy the journal to `.pre-wipe-<ts>.bak` — so the only copy of the
    ///      replayed bytes survives the truncate even if (1) somehow fails.
    ///   3. Log the discard with byte + entry counts — a silent truncate is what
    ///      made this a two-day diagnosis instead of a five-minute one.
    ///
    /// Ordering between (1) and (2) is deliberate: the backup is worthless if the
    /// durability flag is not set, and the flag is worthless if the process dies
    /// between flag and truncate. Doing both makes each failure mode recoverable
    /// by the other.
    ///
    /// Discard the replayed journal, having first made the replayed state
    /// durable.
    ///
    /// `replayed_messages` is how many MESSAGES the journal replay contributed.
    /// `replayed_side_vectors` is how many ENV SNAPSHOT / MEMORY INJECTION /
    /// REPLAY EVENT entries it contributed. Both matter, for different reasons:
    ///
    /// - messages: the message list is what the model sees, so losing it loses
    ///   the conversation. `mark_messages_full_dirty()` forces the next save to
    ///   checkpoint a COMPLETE snapshot instead of an empty delta.
    /// - side vectors: the journal is the ONLY copy of them until they are
    ///   snapshotted. `record_env_snapshot` (`session.rs:974-982`),
    ///   `record_memory_injection` (`:1906-1927`) and
    ///   `record_replay_display_message` / `record_swarm_status_event` /
    ///   `record_swarm_plan_event` (`:1960-2029`) all push into a side vector
    ///   and mark ONLY that vector append-dirty — so a journal carrying nothing
    ///   but side-vector entries yields `replayed_messages == 0` while still
    ///   holding real data. Truncating it with no dirty flag and no backup
    ///   destroys that data outright
    ///   (`exec/recovery-copy-loss/REPORT.md` §3 item #10).
    ///
    /// Zero for both means the journal was metadata-only, which the metadata
    /// journal path covers. It is not worth a `.bak` per resume.
    pub(super) fn discard_replayed_journal(
        &mut self,
        replayed_messages: usize,
        replayed_side_vectors: usize,
    ) {
        let Ok(journal_path) = session_journal_path(&self.id) else {
            return;
        };
        let bytes_before = std::fs::metadata(&journal_path).map(|m| m.len()).unwrap_or(0);
        if bytes_before == 0 {
            return;
        }
        let entries_before = std::fs::read_to_string(&journal_path)
            .map(|body| body.lines().filter(|line| !line.trim().is_empty()).count())
            .unwrap_or(0);

        // (1) Make the replayed state durable on the next save. This is the
        // actual fix: without it the next delta is empty and the replayed
        // content is never written back to the snapshot.
        //
        // The flag is set when EITHER messages or side vectors were replayed:
        // the side vectors are journalled independently of the message list, so
        // a journal holding only them is still the sole copy of real data.
        if replayed_messages > 0 || replayed_side_vectors > 0 {
            self.mark_messages_full_dirty();
        }

        // (2) Preserve the only remaining copy of the replayed bytes, but ONLY when
        // there were messages in it. A meta-only journal is regenerated from
        // `last_meta` on the next save, so backing it up on every clean load
        // would litter a `.bak` per session per resume for no recovery value —
        // and for a 10-hour session that is thousands of files.
        if replayed_messages > 0 || replayed_side_vectors > 0 {
            // The backup helper lives beside the other snapshot/journal guards
            // in the `persistence` sibling module.
            let backup_path = pre_wipe_backup_path_for_journal(
                &journal_path,
                Utc::now().timestamp_millis(),
            );
            match std::fs::copy(&journal_path, &backup_path) {
                Ok(_) => {}
                Err(error) => crate::logging::warn(&format!(
                    "failed to back up replayed journal for session {} to {} before discard: {error:#}",
                    self.id,
                    backup_path.display()
                )),
            }

            // (3) Say so, loudly, with the numbers needed to spot a regression.
            crate::logging::event_info(
                "SESSION_PERSISTENCE",
                vec![
                    ("phase", "replayed_journal_discarded".to_string()),
                    ("session_id", self.id.clone()),
                    ("journal_bytes", bytes_before.to_string()),
                    ("journal_entries", entries_before.to_string()),
                    ("replayed_messages", replayed_messages.to_string()),
                    ("replayed_side_vectors", replayed_side_vectors.to_string()),
                    ("messages_now_marked_full_dirty", "true".to_string()),
                    ("backup_path", backup_path.display().to_string()),
                ],
            );
        }

        if let Err(error) = std::fs::write(&journal_path, "") {
            crate::logging::warn(&format!(
                "failed to discard replayed journal for session {}: {error:#}",
                self.id
            ));
        }
    }

    /// Test probe for the L-P2-1 discriminant (keeps the real helper
    /// private; tests live in `session::crash`).
    #[cfg(test)]
    pub(super) fn journal_has_unsaved_entries_for_test(session_id: &str) -> bool {
        Self::journal_has_unsaved_entries(session_id)
    }

    /// Check if this session is working on the jcode repository
    pub fn is_self_dev(&self) -> bool {
        if let Some(ref dir) = self.working_dir {
            // Check if working dir contains jcode source
            let path = std::path::Path::new(dir);
            path.join("Cargo.toml").exists()
                && path.join("src/main.rs").exists()
                && std::fs::read_to_string(path.join("Cargo.toml"))
                    .map(|s| s.contains("name = \"jcode\""))
                    .unwrap_or(false)
        } else {
            false
        }
    }

    pub fn redacted_for_export(&self) -> Self {
        let mut redacted = self.clone();
        if let Some(title) = redacted.title.as_mut() {
            *title = crate::message::redact_secrets(title);
        }
        if let Some(title) = redacted.custom_title.as_mut() {
            *title = crate::message::redact_secrets(title);
        }
        if let Some(compaction) = redacted.compaction.as_mut() {
            compaction.summary_text = crate::message::redact_secrets(&compaction.summary_text);
        }
        for msg in &mut redacted.messages {
            for block in &mut msg.content {
                match block {
                    ContentBlock::Text { text, .. }
                    | ContentBlock::Reasoning { text }
                    | ContentBlock::ReasoningTrace { text } => {
                        *text = crate::message::redact_secrets(text);
                    }
                    ContentBlock::AnthropicThinking { thinking, .. } => {
                        *thinking = crate::message::redact_secrets(thinking);
                    }
                    ContentBlock::OpenAIReasoning { summary, .. } => {
                        for item in summary {
                            *item = crate::message::redact_secrets(item);
                        }
                    }
                    ContentBlock::ToolResult { content, .. } => {
                        *content = crate::message::redact_secrets(content);
                    }
                    ContentBlock::ToolUse { input, .. } => redact_json_value(input),
                    // Export copy only: the stored item stays verbatim for
                    // replay, but queries can carry pasted credentials.
                    ContentBlock::ProviderNative { item, .. } => redact_json_value(item),
                    ContentBlock::Image { .. } => {}
                    ContentBlock::OpenAICompaction { .. } | ContentBlock::ToolReference { .. } => {}
                }
            }
        }
        for event in &mut redacted.replay_events {
            match &mut event.kind {
                StoredReplayEventKind::DisplayMessage { title, content, .. } => {
                    if let Some(title) = title.as_mut() {
                        *title = crate::message::redact_secrets(title);
                    }
                    *content = crate::message::redact_secrets(content);
                }
                StoredReplayEventKind::SwarmStatus { members } => {
                    for member in members {
                        if let Some(detail) = member.detail.as_mut() {
                            *detail = crate::message::redact_secrets(detail);
                        }
                    }
                }
                StoredReplayEventKind::SwarmPlan { items, reason, .. } => {
                    if let Some(reason) = reason.as_mut() {
                        *reason = crate::message::redact_secrets(reason);
                    }
                    for item in items {
                        item.content = crate::message::redact_secrets(&item.content);
                    }
                }
            }
        }
        redacted
    }

    pub fn token_usage_totals(&self) -> crate::protocol::TokenUsageTotals {
        let mut totals = crate::protocol::TokenUsageTotals {
            cache_prompt_tokens: Some(0),
            ..Default::default()
        };
        for message in &self.messages {
            let Some(usage) = message.token_usage.as_ref() else {
                continue;
            };
            totals.messages_with_token_usage = totals.messages_with_token_usage.saturating_add(1);
            totals.input_tokens = totals.input_tokens.saturating_add(usage.input_tokens);
            totals.output_tokens = totals.output_tokens.saturating_add(usage.output_tokens);
            if usage.cache_read_input_tokens.is_some()
                || usage.cache_creation_input_tokens.is_some()
            {
                totals.cache_prompt_tokens = totals
                    .cache_prompt_tokens
                    .zip(usage.prompt_tokens)
                    .map(|(total, prompt)| total.saturating_add(prompt));
                totals.cache_reported_input_tokens = totals
                    .cache_reported_input_tokens
                    .saturating_add(usage.input_tokens);
            }
            totals.cache_read_input_tokens = totals
                .cache_read_input_tokens
                .saturating_add(usage.cache_read_input_tokens.unwrap_or(0));
            totals.cache_creation_input_tokens = totals
                .cache_creation_input_tokens
                .saturating_add(usage.cache_creation_input_tokens.unwrap_or(0));
        }
        totals
    }

    pub fn add_message(&mut self, role: Role, content: Vec<ContentBlock>) -> String {
        self.add_message_ext_with_display_role(role, content, None, None, None)
    }

    pub fn add_message_with_duration(
        &mut self,
        role: Role,
        content: Vec<ContentBlock>,
        tool_duration_ms: Option<u64>,
    ) -> String {
        self.add_message_ext_with_display_role(role, content, tool_duration_ms, None, None)
    }

    pub fn add_message_with_display_role(
        &mut self,
        role: Role,
        content: Vec<ContentBlock>,
        display_role: Option<StoredDisplayRole>,
    ) -> String {
        self.add_message_ext_with_display_role(role, content, None, None, display_role)
    }

    pub fn add_message_ext(
        &mut self,
        role: Role,
        content: Vec<ContentBlock>,
        tool_duration_ms: Option<u64>,
        token_usage: Option<StoredTokenUsage>,
    ) -> String {
        self.add_message_ext_with_display_role(role, content, tool_duration_ms, token_usage, None)
    }

    pub fn add_message_ext_with_display_role(
        &mut self,
        role: Role,
        content: Vec<ContentBlock>,
        tool_duration_ms: Option<u64>,
        token_usage: Option<StoredTokenUsage>,
        display_role: Option<StoredDisplayRole>,
    ) -> String {
        let id = new_id("message");
        self.append_stored_message(StoredMessage {
            id: id.clone(),
            role,
            content,
            display_role,
            timestamp: Some(Utc::now()),
            tool_duration_ms,
            token_usage,
        });
        id
    }

    pub fn append_stored_message(&mut self, message: StoredMessage) {
        self.memory_profile_cache.messages_count += 1;
        self.memory_profile_cache.messages_json_bytes += estimate_json_bytes(&message);
        self.memory_profile_cache
            .message_stats
            .merge_from(&summarize_blocks(&message.content));
        self.adopt_prompt_title(&message);
        let adds_tool_image = message_has_tool_image(&message.content);
        self.messages.push(message);
        self.mark_messages_append_dirty();
        if adds_tool_image {
            self.decay_old_tool_images();
        }
    }

    /// Replace inline screenshots from older tool results with short text
    /// markers once they exceed the tool image budget, so computer-use and
    /// browser sessions do not grow the transcript without bound (#1680). The
    /// newest screenshots keep their data and are still sent to the provider.
    /// Returns the number of images replaced.
    pub fn decay_old_tool_images(&mut self) -> usize {
        let mut contents: Vec<&mut Vec<ContentBlock>> =
            self.messages.iter_mut().map(|m| &mut m.content).collect();
        let stripped = jcode_compaction_core::decay_old_tool_images_in_contents(&mut contents);
        if stripped > 0 {
            self.mark_memory_profile_dirty();
            self.mark_messages_full_dirty();
        }
        stripped
    }

    /// Name an untitled session after its first real user prompt so lists show
    /// something recognizable instead of a generic placeholder. Renames,
    /// bookmark labels, and todo goals still take precedence at display time.
    fn adopt_prompt_title(&mut self, message: &StoredMessage) {
        if self.title.is_some()
            || message.role != Role::User
            || !is_visible_conversation_message(message)
        {
            return;
        }
        self.title = message.content.iter().find_map(|block| match block {
            ContentBlock::Text { text, .. } => prompt_title(text),
            _ => None,
        });
    }

    /// Give sessions recorded before prompt titles existed the same fallback.
    pub(crate) fn backfill_prompt_title(&mut self) {
        if self.title.is_some() {
            return;
        }
        let first_prompt = self
            .messages
            .iter()
            .find(|message| message.role == Role::User && is_visible_conversation_message(message))
            .cloned();
        if let Some(message) = first_prompt {
            self.adopt_prompt_title(&message);
        }
    }

    pub fn insert_message(&mut self, index: usize, message: StoredMessage) {
        self.messages.insert(index, message);
        self.mark_memory_profile_dirty();
        self.mark_messages_full_dirty();
    }

    pub fn replace_messages(&mut self, messages: Vec<StoredMessage>) {
        self.messages = messages;
        self.rebase_compaction_after_message_change();
        self.mark_memory_profile_dirty();
        self.mark_messages_full_dirty();
    }

    pub fn truncate_messages(&mut self, len: usize) {
        if len < self.messages.len() {
            self.messages.truncate(len);
            self.rebase_compaction_after_message_change();
            self.mark_memory_profile_dirty();
            self.mark_messages_full_dirty();
        }
    }

    /// Re-base the compaction state after the message vector changed shape.
    ///
    /// CRITICAL (2026-10-19, `exec/session-file-audit/REPORT.md` §3 + closure
    /// checklist #1): a truncation or replacement shrank `self.messages`
    /// WITHOUT re-basing `compaction.compacted_count` — the cumulative count of
    /// leading messages hidden from the provider. Two things then go wrong:
    ///
    /// 1. `compacted_count` can exceed the new length. `active_messages`
    ///    (`compaction.rs:780`) clamps the slice to the message list, so the
    ///    ACTIVE slice becomes EMPTY and the model receives only the summary.
    ///    The transcript on disk is byte-intact, so nothing looks broken — the
    ///    model has simply lost the thread, permanently, because a
    ///    summary-only session can never compact again.
    /// 2. The summary itself describes messages that no longer exist, so even a
    ///    re-based count would send a summary about deleted content.
    ///
    /// So: clamp `compacted_count` to the new length, and if the new length is
    /// BELOW `compacted_count` the summary no longer describes anything real —
    /// drop the compaction state entirely rather than keep a summary that
    /// summarises deleted messages.
    ///
    /// This covers all five production sites at once (`conversation_reset.rs:77`
    /// and `:96`, `tui/app/commands.rs:2089` and `:2008`,
    /// `crash_resume.rs:226`).
    fn rebase_compaction_after_message_change(&mut self) {
        let Some(compaction) = self.compaction.as_mut() else {
            return;
        };
        let new_len = self.messages.len();
        if new_len < compaction.compacted_count {
            // The summary covered messages that are no longer present. Keeping
            // it would send the model a summary of deleted content and leave
            // the active slice empty, so drop the whole compaction state.
            crate::logging::warn(&format!(
                "dropping compaction state for session {}: the transcript shrank to {new_len} \
messages while the summary covered {} — the summary described messages that no longer exist",
                self.id, compaction.compacted_count
            ));
            self.compaction = None;
            return;
        }
        // `compacted_count` is already <= new_len here, but clamp the advisory
        // fields too so they cannot describe a longer span than exists.
        compaction.covers_up_to_turn = compaction.covers_up_to_turn.min(new_len);
        compaction.original_turn_count = compaction.original_turn_count.min(new_len);
    }

    /// Drop oversized inline images from the stored transcript, oldest-first,
    /// until the total remaining base64 image payload fits within
    /// `target_total_chars`. Used to recover from provider HTTP 413
    /// "request too large" errors, which are driven by base64 image payload size
    /// rather than the token context window.
    ///
    /// Mutates and persists the authoritative transcript (replacing each dropped
    /// image with a short text marker) and invalidates the provider-message
    /// cache so the next API call reflects the reduced payload. Returns the
    /// number of images that were stripped.
    pub fn strip_oversized_images(&mut self, target_total_chars: usize) -> usize {
        let mut contents: Vec<&mut Vec<ContentBlock>> =
            self.messages.iter_mut().map(|m| &mut m.content).collect();
        let stripped = jcode_compaction_core::strip_large_images_in_contents(
            &mut contents,
            target_total_chars,
        );
        if stripped > 0 {
            self.mark_memory_profile_dirty();
            self.mark_messages_full_dirty();
        }
        stripped
    }

    pub fn visible_conversation_message_count(&self) -> usize {
        self.messages
            .iter()
            .filter(|message| is_visible_conversation_message(message))
            .count()
    }

    pub fn visible_conversation_messages(&self) -> Vec<&StoredMessage> {
        self.messages
            .iter()
            .filter(|message| is_visible_conversation_message(message))
            .collect()
    }

    pub fn stored_len_for_visible_conversation_message(
        &self,
        visible_index: usize,
    ) -> Option<usize> {
        if visible_index == 0 {
            return None;
        }

        let mut count = 0usize;
        for (stored_index, message) in self.messages.iter().enumerate() {
            if is_visible_conversation_message(message) {
                count += 1;
                if count == visible_index {
                    return Some(stored_index + 1);
                }
            }
        }
        None
    }

    /// Stored-message indices of the rewind targets shown in the TUI's
    /// numbered `/rewind` list, in display order.
    ///
    /// The TUI numbers user/assistant *transcript entries* (what the user
    /// actually sees), not raw stored messages. Stored tool-result messages
    /// and tool-call-only assistant messages render as tool cards or nothing,
    /// so counting raw stored messages diverges wildly from the on-screen
    /// numbering in tool-heavy sessions (issue #432). Deriving targets from
    /// the same rendering used for the transcript keeps `/rewind N` aligned
    /// with the numbers `/rewind` prints.
    ///
    /// A single stored message can produce multiple transcript entries (text
    /// split around a tool result); each entry keeps its own number and maps
    /// to the same stored index so numbering matches the visible list exactly.
    pub fn rewind_target_stored_indices(&self) -> Vec<usize> {
        render_messages(self)
            .into_iter()
            .filter(|message| matches!(message.role.as_str(), "user" | "assistant"))
            .filter_map(|message| message.stored_index)
            .collect()
    }

    /// Number of `/rewind` targets (see [`Self::rewind_target_stored_indices`]).
    pub fn rewind_target_count(&self) -> usize {
        self.rewind_target_stored_indices().len()
    }

    /// Record a memory injection event for replay visualization
    pub fn record_memory_injection(
        &mut self,
        summary: String,
        content: String,
        count: u32,
        age_ms: u64,
        memory_ids: Vec<String>,
    ) {
        let injection = StoredMemoryInjection {
            summary,
            content,
            count,
            memory_ids,
            age_ms: Some(age_ms),
            before_message: Some(self.messages.len()),
            timestamp: Utc::now(),
        };
        self.memory_profile_cache.memory_injections_count += 1;
        self.memory_profile_cache.memory_injections_json_bytes += estimate_json_bytes(&injection);
        self.memory_injections.push(injection);
        self.mark_memory_injections_append_dirty();
    }

    pub fn injected_memory_ids(&self) -> Vec<String> {
        let mut ids = HashSet::new();
        for injection in &self.memory_injections {
            ids.extend(injection.memory_ids.iter().cloned());
        }
        ids.into_iter().collect()
    }

    /// Per-id ages for A7-10 age-aware restore: elapsed since each
    /// injection's timestamp (Utc::now - timestamp). Callers migrate from
    /// `injected_memory_ids` + plain sync to this + aged sync so restarts
    /// preserve true injection ages instead of re-freshening all ids.
    pub fn injected_memory_ages(&self) -> Vec<(String, std::time::Duration)> {
        let now = chrono::Utc::now();
        let mut ages: std::collections::HashMap<String, std::time::Duration> =
            std::collections::HashMap::new();
        for injection in &self.memory_injections {
            let age = now
                .signed_duration_since(injection.timestamp)
                .to_std()
                .unwrap_or(std::time::Duration::ZERO);
            for id in &injection.memory_ids {
                ages
                    .entry(id.clone())
                    .and_modify(|e| *e = (*e).min(age))
                    .or_insert(age);
            }
        }
        ages.into_iter().collect()
    }

    pub fn record_replay_display_message(
        &mut self,
        role: impl Into<String>,
        title: Option<String>,
        content: impl Into<String>,
    ) {
        let event = StoredReplayEvent {
            timestamp: Utc::now(),
            kind: StoredReplayEventKind::DisplayMessage {
                role: role.into(),
                title,
                content: content.into(),
            },
        };
        self.memory_profile_cache.replay_events_count += 1;
        self.memory_profile_cache.replay_events_json_bytes += estimate_json_bytes(&event);
        self.replay_events.push(event);
        self.mark_replay_events_append_dirty();
    }

    pub fn record_swarm_status_event(&mut self, members: Vec<crate::protocol::SwarmMemberStatus>) {
        let kind = StoredReplayEventKind::SwarmStatus { members };
        if self
            .replay_events
            .last()
            .is_some_and(|last| last.kind == kind)
        {
            return;
        }
        let event = StoredReplayEvent {
            timestamp: Utc::now(),
            kind,
        };
        self.memory_profile_cache.replay_events_count += 1;
        self.memory_profile_cache.replay_events_json_bytes += estimate_json_bytes(&event);
        self.replay_events.push(event);
        self.mark_replay_events_append_dirty();
    }

    pub fn record_swarm_plan_event(
        &mut self,
        swarm_id: String,
        version: u64,
        items: Vec<crate::plan::PlanItem>,
        participants: Vec<String>,
        reason: Option<String>,
    ) {
        let kind = StoredReplayEventKind::SwarmPlan {
            swarm_id,
            version,
            items,
            participants,
            reason,
        };
        if self
            .replay_events
            .last()
            .is_some_and(|last| last.kind == kind)
        {
            return;
        }
        let event = StoredReplayEvent {
            timestamp: Utc::now(),
            kind,
        };
        self.memory_profile_cache.replay_events_count += 1;
        self.memory_profile_cache.replay_events_json_bytes += estimate_json_bytes(&event);
        self.replay_events.push(event);
        self.mark_replay_events_append_dirty();
    }

    pub fn provider_messages(&mut self) -> &[Message] {
        let needs_full_rebuild = self.provider_messages_cache_mode == PersistVectorMode::Full
            || self.provider_messages_cache_len > self.messages.len();

        if needs_full_rebuild {
            self.provider_messages_cache.clear();
            self.provider_message_prefix_hashes_cache.clear();
            self.provider_messages_cache.reserve(self.messages.len());
            self.provider_message_prefix_hashes_cache
                .reserve(self.messages.len());
            for index in 0..self.messages.len() {
                let message = self.messages[index].to_message();
                self.push_provider_message_cache_entry(message);
            }
            self.provider_messages_cache_len = self.messages.len();
            self.provider_messages_cache_mode = PersistVectorMode::Clean;
            return &self.provider_messages_cache;
        }

        if self.provider_messages_cache_mode == PersistVectorMode::Append
            && self.provider_messages_cache_len < self.messages.len()
        {
            let appended_len = self.messages.len() - self.provider_messages_cache_len;
            self.provider_messages_cache.reserve(appended_len);
            self.provider_message_prefix_hashes_cache
                .reserve(appended_len);
            for index in self.provider_messages_cache_len..self.messages.len() {
                let message = self.messages[index].to_message();
                self.push_provider_message_cache_entry(message);
            }
            self.provider_messages_cache_len = self.messages.len();
            self.provider_messages_cache_mode = PersistVectorMode::Clean;
        }

        &self.provider_messages_cache
    }

    pub fn provider_message_prefix_hashes(&mut self) -> &[u64] {
        let _ = self.provider_messages();
        &self.provider_message_prefix_hashes_cache
    }

    pub fn messages_for_provider_uncached(&self) -> Vec<Message> {
        stored_messages_to_messages(&self.messages)
    }

    pub fn messages_for_provider(&mut self) -> Vec<Message> {
        self.provider_messages().to_vec()
    }

    /// Drop heavyweight transcript vectors after remote startup has rendered the
    /// optimistic local history. The authoritative transcript comes from the
    /// server once the connection is established, so keeping another owned copy
    /// in the client only inflates memory during idle remote sessions.
    pub fn strip_transcript_for_remote_client(&mut self) {
        self.messages.clear();
        self.compaction = None;
        self.env_snapshots.clear();
        self.memory_injections.clear();
        self.replay_events.clear();
        self.rebuild_memory_profile_cache();
        self.reset_provider_messages_cache();
        self.reset_persist_state(true);
        self.persist_state.transcript_stripped = true;
    }

    /// Remove all ToolUse content blocks from a specific message.
    /// Used when tool calls are discarded (e.g. due to truncated output / max_tokens).
    pub fn remove_tool_use_blocks(&mut self, message_id: &str) {
        for msg in &mut self.messages {
            if msg.id == *message_id {
                msg.content
                    .retain(|block| !matches!(block, ContentBlock::ToolUse { .. }));
                self.mark_memory_profile_dirty();
                self.mark_messages_full_dirty();
                break;
            }
        }
    }
}

fn redact_json_value(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::String(s) => {
            *s = crate::message::redact_secrets(s);
        }
        serde_json::Value::Array(values) => {
            for entry in values {
                redact_json_value(entry);
            }
        }
        serde_json::Value::Object(map) => {
            for (key, entry) in map.iter_mut() {
                if is_sensitive_json_key(key) {
                    *entry = serde_json::Value::String("[REDACTED_SECRET]".to_string());
                } else {
                    redact_json_value(entry);
                }
            }
        }
        _ => {}
    }
}

fn is_sensitive_json_key(key: &str) -> bool {
    let normalized = key
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect::<String>();
    normalized.contains("apikey")
        || normalized.ends_with("token")
        || normalized.ends_with("secret")
        || normalized.contains("password")
        || matches!(
            normalized.as_str(),
            "authorization" | "cookie" | "setcookie" | "privatekey" | "clientsecret"
        )
}

#[derive(Debug, Deserialize)]
struct RemoteStartupSessionSnapshot {
    id: String,
    #[serde(default)]
    parent_id: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    custom_title: Option<String>,
    #[serde(default)]
    system_prompt: Option<String>,
    created_at: DateTime<Utc>,
    updated_at: DateTime<Utc>,
    #[serde(default, deserialize_with = "parallel_messages::deserialize")]
    messages: Vec<StoredMessage>,
    #[serde(default)]
    compaction: Option<StoredCompactionState>,
    #[serde(default)]
    provider_session_id: Option<String>,
    #[serde(default)]
    provider_key: Option<String>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    route_api_method: Option<String>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    subagent_model: Option<String>,
    #[serde(default)]
    agent_model_overrides: AgentModelOverrides,
    #[serde(default)]
    improve_mode: Option<SessionImproveMode>,
    #[serde(default)]
    autoreview_enabled: Option<bool>,
    #[serde(default)]
    autojudge_enabled: Option<bool>,
    #[serde(default)]
    is_canary: bool,
    #[serde(default)]
    testing_build: Option<String>,
    #[serde(default)]
    working_dir: Option<String>,
    #[serde(default)]
    short_name: Option<String>,
    #[serde(default)]
    status: SessionStatus,
    #[serde(default)]
    last_pid: Option<u32>,
    #[serde(default)]
    last_active_at: Option<DateTime<Utc>>,
    #[serde(default)]
    is_debug: bool,
    #[serde(default)]
    saved: bool,
    #[serde(default)]
    save_label: Option<String>,
}

#[cfg(test)]
#[path = "session_tests/mod.rs"]
mod tests;
