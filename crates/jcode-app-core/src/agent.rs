#![cfg_attr(test, allow(clippy::await_holding_lock))]

#[cfg(test)]
mod cache_monitor_tests;
mod compaction;
mod conversation_reset;
mod environment;
mod idle_hibernation;
mod inline_tail;
mod interrupts;
mod messages;
#[cfg(test)]
mod model_usage_tests;
mod pre_request;
mod prompting;
mod provider;
mod response_recovery;
mod status;
mod streaming;
#[cfg(test)]
mod swarm_reminder_tests;
mod tool_markup_recovery;
mod tools;
mod turn_execution;
mod turn_loops;
mod turn_streaming_mpsc;
mod utils;

use self::streaming::{send_stream_keepalive_mpsc, stream_keepalive_ticker};
use self::tools::{
    cap_sdk_tool_content_for_history, cap_tool_output_for_history, print_tool_summary,
    tool_output_side_pane_images, tool_output_to_content_blocks,
};
use self::utils::trace_enabled;
use crate::build;
use crate::bus::{Bus, BusEvent, SubagentStatus, ToolEvent, ToolStatus};
use crate::cache_tracker::CacheTracker;
use crate::compaction::CompactionEvent;
use crate::id;
use crate::logging;
use crate::message::{
    ContentBlock, Message, Role, StreamEvent, TOOL_OUTPUT_MISSING_TEXT, ToolCall, ToolDefinition,
};
use crate::protocol::{HistoryMessage, ServerEvent};
use crate::provider::{NativeToolResult, Provider, ProviderRuntimeState};
use crate::session::{GitState, Session, SessionStatus, StoredDisplayRole, StoredMessage};
use crate::skill::SkillRegistry;
use crate::tool::{Registry, ToolContext, ToolExecutionMode};
use anyhow::Result;
use futures::StreamExt;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock, Mutex as StdMutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

use interrupts::{NoToolCallOutcome, PostToolInterruptOutcome};
pub use jcode_agent_runtime::{
    BackgroundToolSignal, GracefulShutdownSignal, InterruptSignal, SoftInterruptMessage,
    SoftInterruptQueue, SoftInterruptSource, StreamError,
};

const JCODE_NATIVE_TOOLS: &[&str] = &["selfdev", "desktop_selfdev", "communicate"];
static RECOVERED_TEXT_WRAPPED_TOOL_CALLS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static JCODE_REPO_SOURCE_STATE: LazyLock<(Option<String>, Option<bool>)> = LazyLock::new(|| {
    crate::build::get_repo_dir()
        .map(|repo_dir| {
            (
                build::current_git_hash(&repo_dir).ok(),
                build::is_working_tree_dirty(&repo_dir).ok(),
            )
        })
        .unwrap_or((None, None))
});
static WORKING_GIT_STATE_CACHE: LazyLock<StdMutex<HashMap<PathBuf, Option<GitState>>>> =
    LazyLock::new(|| StdMutex::new(HashMap::new()));
const STREAM_KEEPALIVE_PONG_ID: u64 = 0;

fn stable_hash_str(value: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn stable_hash_json<T: serde::Serialize + ?Sized>(value: &T) -> u64 {
    let encoded = serde_json::to_string(value).unwrap_or_default();
    stable_hash_str(&encoded)
}

fn stable_json_len<T: serde::Serialize + ?Sized>(value: &T) -> usize {
    serde_json::to_string(value)
        .map(|encoded| encoded.len())
        .unwrap_or_default()
}

fn message_hashes(messages: &[Message]) -> Vec<u64> {
    // Hash the cache-relevant projection, not the raw Message. Raw hashing
    // keys off non-transmitted metadata (timestamp, tool_duration_ms,
    // ReasoningTrace blocks, cache_control markers), which triggers spurious
    // harness:_prefix_changed KV-cache miss reports when the same message is
    // re-serialized with backfilled metadata on the next turn.
    crate::message::cache_relevant_message_hashes(messages)
}

fn kv_cache_request_event(
    messages: &[Message],
    tools: &[ToolDefinition],
    system_static: &str,
    ephemeral_messages: &[Message],
) -> ServerEvent {
    // Provider-native deferred definitions are outside the cached prefix.
    // Late MCP discovery must not look like a harness-induced tools change
    // when the provider reports a cache miss for some unrelated reason.
    // Borrow definitions rather than cloning potentially large MCP schemas.
    let eager_tools: Vec<_> = tools.iter().filter(|tool| !tool.defer_loading).collect();
    let ephemeral_hash = if ephemeral_messages.is_empty() {
        None
    } else {
        Some(stable_hash_json(ephemeral_messages))
    };
    ServerEvent::KvCacheRequest {
        system_static_hash: stable_hash_str(system_static),
        tools_hash: stable_hash_json(&eager_tools),
        messages_hash: stable_hash_json(&crate::message::cache_relevant_messages(messages)),
        message_hashes: message_hashes(messages),
        message_count: messages.len(),
        tool_count: eager_tools.len(),
        system_static_chars: system_static.chars().count(),
        tools_json_chars: stable_json_len(&eager_tools),
        messages_json_chars: stable_json_len(messages),
        ephemeral_hash,
        ephemeral_chars: stable_json_len(ephemeral_messages),
        ephemeral_message_count: ephemeral_messages.len(),
    }
}

impl Agent {
    /// Provider identity used for cache retention lookups. Generic OpenAI is
    /// only refined when the credential mode is explicitly pinned.
    fn kv_cache_provider_identity(&self) -> String {
        let name = self.provider.name().to_string();
        if !name.eq_ignore_ascii_case("openai") {
            return name;
        }
        match self.provider.active_explicit_credential() {
            Some(jcode_provider_core::ResolvedCredential::ApiKey) => "openai-api".into(),
            Some(jcode_provider_core::ResolvedCredential::Oauth) => "openai-oauth".into(),
            None => name,
        }
    }

    /// OAuth account serving this request. Prompt caches are per account, so
    /// a failover between accounts must be attributed, not reported as an
    /// unexplained provider eviction.
    fn kv_cache_account_identity(&self) -> Option<String> {
        if self.provider.active_resolved_credential()
            != Some(jcode_provider_core::ResolvedCredential::Oauth)
        {
            return None;
        }
        // An unbound runtime authenticates with the globally active account.
        self.provider.oauth_account_label().or_else(|| {
            match jcode_provider_core::parse_provider_hint(self.provider.name()) {
                Some(jcode_provider_core::ActiveProvider::Claude) => {
                    crate::auth::claude::active_account_label()
                }
                Some(jcode_provider_core::ActiveProvider::OpenAI) => {
                    crate::auth::codex::active_account_label()
                }
                _ => None,
            }
        })
    }

    fn begin_kv_cache_monitor_request(&mut self, event: &ServerEvent, model: &str) {
        let ServerEvent::KvCacheRequest {
            system_static_hash,
            system_static_chars,
            tools_hash,
            messages_hash,
            message_hashes,
            message_count,
            tool_count,
            ..
        } = event
        else {
            return;
        };
        let provider = self.kv_cache_provider_identity();
        let route = crate::kv_cache_monitor::RequestRoute {
            cache_ttl_secs: crate::provider::cache_ttl_for_provider_model(&provider, Some(model)),
            ttl_is_estimate: crate::provider::cache_ttl_is_estimate(&provider),
            provider,
            model: model.to_string(),
            upstream_provider: self.last_upstream_provider.clone(),
            account: self.kv_cache_account_identity(),
        };
        let signature = crate::kv_cache_monitor::RequestSignature {
            system_static_hash: *system_static_hash,
            system_chars: *system_static_chars,
            tools_hash: *tools_hash,
            tool_count: *tool_count,
            messages_hash: *messages_hash,
            message_hashes: message_hashes.clone(),
            message_count: *message_count,
        };
        self.kv_cache_monitor.begin_request(route, signature);
    }

    /// Classify the completed request's usage. Returns the event to send when
    /// the request missed the KV cache.
    fn finish_kv_cache_monitor_request(
        &mut self,
        input: u64,
        cache_read: Option<u64>,
        cache_creation: Option<u64>,
    ) -> Option<ServerEvent> {
        let reusable = crate::compaction::reusable_cache_tokens_from_usage(
            self.provider.name(),
            input,
            cache_read,
            cache_creation,
        );
        let miss = self.kv_cache_monitor.finish_request(reusable, cache_read)?;
        let expected_refresh = matches!(
            miss.reason,
            crate::kv_cache_monitor::MissReason::Compaction
                | crate::kv_cache_monitor::MissReason::DailyRollover
        );
        let label = if expected_refresh {
            "KV_CACHE_REFRESH"
        } else {
            "KV_CACHE_MISS"
        };
        let diagnostic = format!(
            "{label} session={} reason={} harness_caused={} missed={} expected={} read={} documented={:?} detail={:?}",
            self.session.id,
            miss.reason.id(),
            miss.reason.harness_caused(),
            miss.missed_tokens,
            miss.expected_tokens,
            miss.read_tokens,
            miss.documented_cause,
            miss.detail,
        );
        if expected_refresh {
            logging::info(&diagnostic);
        } else {
            logging::warn(&diagnostic);
        }
        Some(ServerEvent::KvCacheMiss {
            reason: miss.reason.id().to_string(),
            harness_caused: miss.reason.harness_caused(),
            missed_tokens: miss.missed_tokens,
            expected_tokens: miss.expected_tokens,
            read_tokens: miss.read_tokens,
            message: miss.message(),
            documented_cause: miss.documented_cause,
        })
    }
}

fn log_agent_provider_stream_lifecycle(
    level: logging::LogLevel,
    agent: &Agent,
    phase: &str,
    api_start: Instant,
    fields: Vec<(&str, String)>,
) {
    let mut owned = vec![
        ("phase".to_string(), phase.to_string()),
        ("provider".to_string(), agent.provider.name().to_string()),
        ("model".to_string(), agent.provider.model()),
        ("session_id".to_string(), agent.session.id.clone()),
        (
            "provider_session_id".to_string(),
            agent
                .provider_session_id
                .clone()
                .unwrap_or_else(|| "none".to_string()),
        ),
        (
            "connection_type".to_string(),
            agent
                .last_connection_type
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
        ),
        (
            "elapsed_ms".to_string(),
            api_start.elapsed().as_millis().to_string(),
        ),
    ];
    owned.extend(
        fields
            .into_iter()
            .map(|(key, value)| (key.to_string(), value)),
    );
    logging::event(level, "AGENT_PROVIDER_STREAM_LIFECYCLE", owned);
}

/// Token usage from the last API request
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TokenUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_creation_input_tokens: Option<u64>,
}

#[derive(Debug, Clone)]
struct RewindUndoSnapshot {
    messages: Vec<StoredMessage>,
    provider_session_id: Option<String>,
    session_provider_session_id: Option<String>,
    visible_message_count: usize,
}

/// Frozen always-on memory profile text plus when it was captured.
/// `captured_at` is the boundary the invalidation journal is compared against
/// to decide whether this process documented a profile write since.
struct PromptProfileSnapshot {
    text: Option<String>,
    captured_at: Instant,
}

/// Process-wide pressure-notice fire count (T-N1 measurement half):
/// how many turns fired a context-pressure notice. Tells whether
/// notices are live guidance or dead text — the number the T-N1 gate
/// design needs before code. `Relaxed` (monotonic).
static PRESSURE_NOTICE_FIRED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Read the pressure-notice fire count (observability; T-N1 input).
pub fn pressure_notice_fired_count() -> u64 {
    PRESSURE_NOTICE_FIRED.load(std::sync::atomic::Ordering::Relaxed)
}

pub struct Agent {
    provider: Arc<dyn Provider>,
    registry: Registry,
    skills: Arc<SkillRegistry>,
    session: Session,
    active_skill: Option<String>,
    allowed_tools: Option<HashSet<String>>,
    disabled_tools: HashSet<String>,
    /// Generation-scoped ownership of this Agent's global tool-policy entry.
    _tool_policy_registration: crate::tool::SessionToolPolicyRegistration,
    /// MCP top-level definition exposure policy captured when the session starts.
    mcp_tools_mode: crate::config::McpToolsMode,
    /// Provider-specific session ID for conversation resume (e.g., Claude Code CLI session)
    provider_session_id: Option<String>,
    /// Last upstream provider (OpenRouter) observed for this session
    last_upstream_provider: Option<String>,
    /// Last observed transport/connection type for this session
    last_connection_type: Option<String>,
    /// Last provider-supplied human-readable transport detail for this session
    last_status_detail: Option<String>,
    /// Pending swarm alerts to inject into the next turn
    pending_alerts: Vec<String>,
    /// Transient reminder injected into provider requests for the current turn only.
    /// Not persisted to session history.
    pub(crate) current_turn_system_reminder: Option<String>,
    /// Highest context-pressure band already notified this session cycle (0 =
    /// none, 1 = advisory, 2 = urgent). Resets when usage drops back below
    /// the re-arm level (e.g. after compaction) so notices can fire again on
    /// regrowth. Backs the deterministic budget notices: the session model
    /// pages its own memory instead of needing a manager model.
    last_pressure_band: u8,
    /// Set when messages_for_provider fires a pressure notice this call, so
    /// the turn loop rebuilds the already-built prompt and the crossing turn
    /// carries the notice instead of arriving a turn late.
    pressure_notice_fired_this_turn: bool,
    /// Tool call ids observed in the current session transcript.
    tool_call_ids: HashSet<String>,
    /// Tool result ids observed in the current session transcript.
    tool_result_ids: HashSet<String>,
    /// Number of stored session messages already indexed for missing tool-output repair.
    tool_output_scan_index: usize,
    /// Soft interrupt queue: messages to inject at next safe point without cancelling
    /// Uses std::sync::Mutex so it can be accessed without async, even while agent is processing
    soft_interrupt_queue: SoftInterruptQueue,
    /// Signal from client to move the currently executing tool to background
    background_tool_signal: InterruptSignal,
    /// Signal to gracefully stop generation (checkpoint partial response and exit)
    graceful_shutdown: InterruptSignal,
    /// Client-side cache tracking for detecting append-only violations
    cache_tracker: CacheTracker,
    /// Classifies provider-reported KV cache misses for every client.
    kv_cache_monitor: crate::kv_cache_monitor::KvCacheMonitor,
    /// Last token usage from API request (for debug socket queries)
    last_usage: TokenUsage,
    /// Locked tool list: once the first API request is sent, freeze the tool list
    /// to avoid cache invalidation when MCP tools arrive asynchronously.
    /// Cleared on compaction/reset.
    locked_tools: Option<Vec<ToolDefinition>>,
    /// One-shot guard for the async MCP-registration race (#206).
    ///
    /// MCP servers connect on a background task and register `mcp__*` tools
    /// seconds after the session starts (we deliberately do NOT block the first
    /// turn on MCP connection, so the user can talk to the agent immediately).
    /// The first turn therefore locks a snapshot without MCP tools. We allow
    /// exactly one rebuild to pick them up — an intentional, one-time provider
    /// prompt-cache miss. Once that rebuild happens (or we confirm there are no
    /// MCP tools to wait for), this is set so the per-turn registry scan stops.
    /// Reset whenever the tool list is intentionally unlocked.
    mcp_late_register_resolved: bool,
    /// Before/after token counts from the last context-limit auto-recovery,
    /// consumed when the turn loop announces the compaction to clients.
    last_recovery_compaction: Option<(u64, u64, usize)>,
    /// Whether `locked_tools` was built for provider-native deferred MCP
    /// loading. A mid-session model/provider switch can change that
    /// capability; the snapshot must then be rebuilt, or the new provider
    /// would get a surface built for the other path (for example
    /// `mcp_search` without `mcp_call` or any MCP tools).
    locked_tools_native_deferred: bool,
    /// MCP tools already described to the model, either in the locked tool
    /// snapshot or by a late-tool transcript announcement.
    announced_mcp_tools: HashSet<String>,
    /// Transcript index already scanned for MCP tools described there.
    announced_mcp_scan_index: usize,
    /// AGENTS.md is session bootstrap input. Keep the captured text stable so
    /// tool writes do not mutate the provider's cacheable prefix mid-session.
    agents_md_snapshot: (Option<String>, crate::prompt::ContextInfo),
    /// Base system prompt, `prompt-overlay.md` and `preferred-tools.md` are
    /// session bootstrap input too (2026-10-29, SIDEQUEST item 9): they used to
    /// be re-read on every request, so editing one mid-session rewrote the
    /// cached static prefix and cost an undocumented `harness: system changed`
    /// miss. Captured at the same session boundaries as AGENTS.md; an edit
    /// takes effect on the next session, never inside a live one.
    prompt_files_snapshot: crate::prompt::PromptFileSnapshot,
    /// The "Available Skills" system-prompt section is session bootstrap input
    /// too. Installing a skill mid-session must not rewrite the cached system
    /// prefix (that forces a KV cache miss on everything after it), so the
    /// list is frozen here and later installs are announced in the transcript.
    prompt_skills_snapshot: Vec<crate::prompt::SkillInfo>,
    /// Always-on memory profile block (Preference + Correction rows docked at
    /// the end of the cached static prefix). Frozen per session: the profile is
    /// read live from the memory graph otherwise, so a writer in ANOTHER
    /// process (historian, sidecar extraction, another session, a swarm worker)
    /// rewrote the cached prefix mid-session with no journal entry here and
    /// surfaced as an unexplained `harness: system changed` miss. In-process
    /// profile writes already journal a documented invalidation; that journal
    /// is what re-reads this snapshot at the next request, so a documented
    /// cause explains the miss instead of an alarm.
    prompt_profile_snapshot: std::sync::Mutex<PromptProfileSnapshot>,
    /// Skill names already described to the model, either in the frozen
    /// system-prompt list or by a late-skill transcript announcement.
    announced_skills: HashSet<String>,
    /// Transcript index already scanned for late-skill announcements.
    announced_skills_scan_index: usize,
    /// Whether memory features are enabled for this session
    memory_enabled: bool,
    /// One-step undo snapshot captured before the most recent rewind.
    rewind_undo_snapshot: Option<RewindUndoSnapshot>,
    /// Channel for tools to request stdin input from the user
    stdin_request_tx: Option<tokio::sync::mpsc::UnboundedSender<crate::tool::StdinInputRequest>>,
    /// Canonical reducer-backed view of runtime provider/model selection.
    provider_runtime_state: ProviderRuntimeState,
    /// When true, this session is an inline swarm worker: stream a throttled
    /// output tail to the global bus so the coordinator's inline gallery can
    /// render a live viewport. Off for normal sessions to avoid bus traffic.
    inline_output_tap: bool,
    /// Rolling activity tail (text + tool markers) for the inline output tap.
    /// Persists across turns so the coordinator's viewport never blanks at
    /// turn boundaries or freezes during long tool calls.
    inline_tail: inline_tail::InlineTailBuffer,
    /// Prevent duplicate content uploads when shutdown/finalization is invoked
    /// more than once for the same in-memory agent.
    transcript_telemetry_sent: bool,
    /// A provisional Agent defers the process-level telemetry session until it
    /// commits. Reload reconnects replace it with the resumed session first, so
    /// it never begins or ends one (that was a phantom zero-turn session plus
    /// sync file I/O on every reconnect's accept path).
    telemetry_session_deferred: bool,
    /// One logical runtime session, independent of the process-global legacy
    /// telemetry slot and of any TUI clients viewing this agent.
    concurrency_session: Option<crate::telemetry::ConcurrencySession>,
}

impl Agent {
    fn refresh_agents_md_snapshot(&mut self) {
        let working_dir = self
            .session
            .working_dir
            .as_deref()
            .map(std::path::Path::new);
        self.agents_md_snapshot = crate::prompt::load_agents_md_files_from_dir(working_dir);
        self.prompt_files_snapshot = crate::prompt::PromptFileSnapshot::capture_with_swarm_prompt(
            working_dir,
            self.session.parent_id.is_some(),
        );
        self.refresh_prompt_skills_snapshot();
        self.refresh_prompt_profile_snapshot();
    }

    /// Read the always-on profile block straight from the memory graph.
    fn capture_prompt_profile(&self) -> Option<String> {
        if !self.memory_enabled {
            return None;
        }
        let manager = self
            .session
            .working_dir
            .as_deref()
            .map(|dir| crate::memory::MemoryManager::new().with_project_dir(std::path::Path::new(dir)))
            .unwrap_or_default();
        manager.get_profile_memories_scoped(
            crate::memory::MEMORY_PROFILE_MAX_ENTRIES,
            crate::memory::default_recall_scope(),
        )
    }

    /// Re-capture the frozen profile block. Session boundaries only.
    fn refresh_prompt_profile_snapshot(&self) {
        // Capture first, stamp second: a profile write landing during the read
        // is then re-read on the next request instead of being swallowed.
        let text = self.capture_prompt_profile();
        let mut state = self
            .prompt_profile_snapshot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Cause #2: a re-capture at a session boundary (new/restored session,
        // working-dir change) picks up cross-process DB writes with no journal
        // entry. Document it when the captured text actually changed so the
        // next miss can be attributed instead of reported as a harness bug.
        // Record before stamping captured_at so the entry is not immediately
        // swallowed by the new boundary.
        let previous = state.text.clone();
        if previous.is_some() && previous != text {
            jcode_base::cache_invalidation::record(
                "memory profile",
                "profile block changed on re-capture (session boundary)",
            );
        }
        *state = PromptProfileSnapshot {
            text,
            captured_at: Instant::now(),
        };
    }

    /// The profile block for this request.
    ///
    /// Returns the frozen snapshot unless THIS process documented a profile
    /// write since it was taken, in which case the snapshot is re-read and
    /// re-stamped. Cross-process writers journal in their own process, so they
    /// never rewrite a live session's cached prefix.
    fn prompt_profile_block(&self) -> Option<String> {
        let mut state = self
            .prompt_profile_snapshot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if jcode_base::cache_invalidation::most_recent_since_source(
            state.captured_at,
            "memory profile",
        )
        .is_some()
        {
            let text = self.capture_prompt_profile();
            *state = PromptProfileSnapshot {
                text: text.clone(),
                captured_at: Instant::now(),
            };
            return text;
        }
        state.text.clone()
    }

    /// Re-capture the frozen skills list. Only called at session boundaries
    /// (new/restored session, working directory change), never mid-turn.
    fn refresh_prompt_skills_snapshot(&mut self) {
        self.prompt_skills_snapshot = self.current_prompt_skill_infos();
        self.announced_skills = self
            .prompt_skills_snapshot
            .iter()
            .map(|skill| skill.name.clone())
            .collect();
        self.announced_skills_scan_index = 0;
    }

    fn current_prompt_skill_infos(&self) -> Vec<crate::prompt::SkillInfo> {
        self.current_skills_snapshot()
            .list()
            .iter()
            .map(|skill| crate::prompt::SkillInfo {
                name: skill.name.clone(),
                description: skill.description.clone(),
            })
            .collect()
    }

    fn should_track_client_cache(&self) -> bool {
        match std::env::var("JCODE_TRACK_CLIENT_CACHE") {
            Ok(value) => {
                let value = value.trim();
                !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
            }
            Err(_) => false,
        }
    }

    fn build_base(
        provider: Arc<dyn Provider>,
        registry: Registry,
        session: Session,
        allowed_tools: Option<HashSet<String>>,
        disabled_tools: HashSet<String>,
    ) -> Self {
        let t = Instant::now();
        provider.set_session_id(&session.id);
        // Swarm-worker status is derived from `session.is_swarm_worker` where
        // the budget is actually seeded (see `seed_compaction_from_session`),
        // not here: doing it here via a fallible `try_write` could silently
        // lose the flag and leave the manager in interactive mode forever. The
        // seed path holds the lock and sets the flag authoritatively.
        let skills = SkillRegistry::shared_snapshot();
        let skills_ms = t.elapsed().as_millis();
        let tool_config = &crate::config::config().tools;
        let working_dir = session.working_dir.as_deref().map(std::path::Path::new);
        let t = Instant::now();
        let agents_md_snapshot = crate::prompt::load_agents_md_files_from_dir(working_dir);
        let prompt_files_snapshot = crate::prompt::PromptFileSnapshot::capture_with_swarm_prompt(
            working_dir,
            session.parent_id.is_some(),
        );
        let agents_md_ms = t.elapsed().as_millis();
        let initial_provider_model = provider.model();
        let tool_policy_registration = crate::tool::register_session_tool_policy(
            &session.id,
            allowed_tools.clone(),
            disabled_tools.clone(),
        );
        let mut agent = Self {
            provider,
            registry,
            skills,
            session,
            active_skill: None,
            allowed_tools,
            disabled_tools,
            _tool_policy_registration: tool_policy_registration,
            mcp_tools_mode: tool_config.mcp_tools,
            provider_session_id: None,
            last_upstream_provider: None,
            last_connection_type: None,
            last_status_detail: None,
            pending_alerts: Vec::new(),
            current_turn_system_reminder: None,
            last_pressure_band: 0,
            pressure_notice_fired_this_turn: false,
            tool_call_ids: HashSet::new(),
            tool_result_ids: HashSet::new(),
            tool_output_scan_index: 0,
            soft_interrupt_queue: Arc::new(std::sync::Mutex::new(Vec::new())),
            background_tool_signal: InterruptSignal::new(),
            graceful_shutdown: InterruptSignal::new(),
            cache_tracker: CacheTracker::new(),
            kv_cache_monitor: Default::default(),
            last_usage: TokenUsage::default(),
            locked_tools: None,
            mcp_late_register_resolved: false,
            last_recovery_compaction: None,
            locked_tools_native_deferred: false,
            announced_mcp_tools: HashSet::new(),
            announced_mcp_scan_index: 0,
            agents_md_snapshot,
            prompt_files_snapshot,
            prompt_skills_snapshot: Vec::new(),
            prompt_profile_snapshot: std::sync::Mutex::new(PromptProfileSnapshot {
                text: None,
                captured_at: Instant::now(),
            }),
            announced_skills: HashSet::new(),
            announced_skills_scan_index: 0,
            memory_enabled: crate::config::config().features.memory,
            rewind_undo_snapshot: None,
            stdin_request_tx: None,
            provider_runtime_state: ProviderRuntimeState::observed(initial_provider_model),
            inline_output_tap: false,
            inline_tail: inline_tail::InlineTailBuffer::default(),
            transcript_telemetry_sent: false,
            telemetry_session_deferred: false,
            concurrency_session: None,
        };
        let t = Instant::now();
        agent.refresh_prompt_skills_snapshot();
        agent.refresh_prompt_profile_snapshot();
        logging::info(&format!(
            "[TIMING] agent build_base: skills={skills_ms}ms, agents_md={agents_md_ms}ms, prompt_skills={}ms",
            t.elapsed().as_millis()
        ));
        agent
    }

    fn current_skills_snapshot(&self) -> Arc<SkillRegistry> {
        // Global skills come from the process-wide shared registry; the
        // project-local overlay is composed fresh from this session's
        // workspace root so per-repo skills are session-scoped, immediately
        // visible, and never leak across sessions (issue #457).
        let global = self
            .registry
            .skills()
            .try_read()
            .map(|skills| Arc::new(skills.clone()))
            .unwrap_or_else(|_| self.skills.clone());
        let working_dir = self
            .session
            .working_dir
            .as_deref()
            .map(std::path::Path::new);
        Arc::new(SkillRegistry::effective_for_working_dir(
            &global,
            working_dir,
        ))
    }

    pub fn available_skill_names(&self) -> Vec<String> {
        self.current_skills_snapshot()
            .list()
            .iter()
            .map(|skill| skill.name.clone())
            .collect()
    }

    pub fn new(provider: Arc<dyn Provider>, registry: Registry) -> Self {
        Self::new_with_initial_working_dir(provider, registry, None)
    }

    pub(crate) fn new_with_initial_working_dir(
        provider: Arc<dyn Provider>,
        registry: Registry,
        working_dir: Option<&str>,
    ) -> Self {
        Self::new_with_initial_ownership(provider, registry, working_dir, None, true)
    }

    /// A connection may only be a viewer attaching to an existing Agent.
    /// Do not count its provisional session before that choice is resolved.
    pub(crate) fn new_provisional_with_initial_working_dir(
        provider: Arc<dyn Provider>,
        registry: Registry,
        working_dir: Option<&str>,
    ) -> Self {
        Self::new_with_initial_ownership(provider, registry, working_dir, None, false)
    }

    pub fn new_with_parent_and_initial_working_dir(
        provider: Arc<dyn Provider>,
        registry: Registry,
        working_dir: Option<&str>,
        parent_id: Option<String>,
    ) -> Self {
        Self::new_with_initial_ownership(provider, registry, working_dir, parent_id, true)
    }

    fn new_with_initial_ownership(
        provider: Arc<dyn Provider>,
        registry: Registry,
        working_dir: Option<&str>,
        parent_id: Option<String>,
        track_concurrency: bool,
    ) -> Self {
        let start = Instant::now();
        let mut marks: Vec<(&'static str, u128)> = Vec::with_capacity(10);
        let mut lap = Instant::now();
        let mut mark = |name: &'static str, lap: &mut Instant| {
            marks.push((name, lap.elapsed().as_millis()));
            *lap = Instant::now();
        };
        let tool_selection = crate::config::config().tools.selection();
        let mut session = Session::create(parent_id, None);
        if let Some(working_dir) = working_dir {
            session.working_dir = Some(working_dir.to_string());
        }
        mark("session", &mut lap);
        let mut agent = Self::build_base(
            provider,
            registry,
            session,
            tool_selection.allowed_tools,
            tool_selection.disabled_tools,
        );
        mark("build_base", &mut lap);
        // activate_concurrency_tracking writes the presence markers when the
        // session is committed. A provisional agent replaced by a resumed
        // session never touches the marker files.
        agent.session.mark_active_unregistered();
        mark("mark_active", &mut lap);
        agent.session.model = Some(agent.provider_model());
        agent.session.provider_key = agent.provider_key_for_new_session();
        agent.reconcile_explicit_provider_pin_route();
        mark("provider", &mut lap);
        // A provisional Agent is usually replaced by a resumed session (every
        // reconnect after a reload), so do not fork the git/hardware probes
        // for its context message until it actually becomes the session.
        if track_concurrency {
            agent.session.ensure_initial_session_context_message();
        }
        mark("context_msg", &mut lap);
        agent.seed_compaction_from_session();
        mark("compaction", &mut lap);
        agent.log_env_snapshot("create");
        mark("env_snapshot", &mut lap);
        agent.fire_session_lifecycle_hook("session_start", "create");
        if track_concurrency {
            agent.activate_concurrency_tracking();
        }
        mark("hooks_concurrency", &mut lap);
        let breakdown = marks
            .iter()
            .map(|(name, ms)| format!("{name}={ms}ms"))
            .collect::<Vec<_>>()
            .join(", ");
        logging::info(&format!("[TIMING] agent_new breakdown: {breakdown}"));
        let setup_ms = start.elapsed().as_millis();
        let telemetry_start = Instant::now();
        if track_concurrency {
            agent.begin_telemetry_session();
        } else {
            agent.telemetry_session_deferred = true;
        }
        logging::info(&format!(
            "[TIMING] agent_new: setup={}ms, telemetry={}ms, total={}ms",
            setup_ms,
            telemetry_start.elapsed().as_millis(),
            start.elapsed().as_millis(),
        ));
        agent
    }

    pub fn new_with_session(
        provider: Arc<dyn Provider>,
        registry: Registry,
        session: Session,
        allowed_tools: Option<HashSet<String>>,
    ) -> Self {
        let tool_selection = if let Some(allowed_tools) = allowed_tools {
            crate::config::ToolSelection {
                allowed_tools: Some(allowed_tools),
                disabled_tools: HashSet::new(),
            }
        } else {
            crate::config::config().tools.selection()
        };
        let mut agent = Self::build_base(
            provider,
            registry,
            session,
            tool_selection.allowed_tools,
            tool_selection.disabled_tools,
        );
        // begin_concurrency_tracking below writes the presence markers.
        agent.session.mark_active_unregistered();
        if agent.session.provider_key.is_none() {
            agent.session.provider_key = agent.provider_key_for_new_session();
        }
        agent.restore_session_model_from_session();
        agent.restore_reasoning_effort_from_session();
        agent.session.ensure_initial_session_context_message();
        agent.sync_memory_dedup_state_from_session();
        agent.seed_compaction_from_session();
        agent.log_env_snapshot("attach");
        agent.fire_session_lifecycle_hook("session_start", "attach");
        agent.begin_concurrency_tracking();
        crate::telemetry::begin_session_with_parent(
            agent.provider.name(),
            &agent.provider.model(),
            agent.session.parent_id.clone(),
            false,
        );
        agent
    }

    fn seed_compaction_from_session(&mut self) {
        logging::info(&format!(
            "seed_compaction_from_session: session has {} messages",
            self.session.messages.len()
        ));
        let compaction = self.registry.compaction();
        let mut manager = match compaction.try_write() {
            Ok(manager) => manager,
            Err(_) => {
                logging::warn(
                    "seed_compaction_from_session: compaction lock unavailable, skipping restore",
                );
                return;
            }
        };
        manager.reset();
        // Derive the worker role from the session being seeded, not from
        // whatever flag the shared manager happened to carry. This is the path
        // that runs on create, attach, resume, and concurrency activation, so
        // it is the single authoritative place the role gets set. Doing it
        // after reset() (which preserves the prior flag) overrides stale state.
        // The role is `session.is_swarm_worker`, NOT `parent_id.is_some()`:
        // forks, review sessions and transfers all record a parent, and
        // treating them as workers silently gave every fork the uncapped
        // worker budget (2026-12-05: a fork ran to 535k past a 500k cap and
        // took the emergency drop). A headed lane is launched with
        // `JCODE_SPAWN_SWARM_ID` in its env, so a prepared visible lane adopts
        // the role on first seed and keeps it in the session file.
        if !self.session.is_swarm_worker && std::env::var_os("JCODE_SPAWN_SWARM_ID").is_some() {
            self.session.is_swarm_worker = true;
        }
        manager.set_swarm_worker(self.session.is_swarm_worker);
        let budget = self.provider.context_window();
        manager.set_budget(budget);
        if let Some(state) = self.session.compaction.as_ref() {
            manager.restore_persisted_stored_state_with(state, &self.session.messages);
        } else {
            manager.seed_restored_stored_messages_with(&self.session.messages);
        }
        let sanitized_state = if manager.discard_oversized_openai_native_compaction() {
            Some(manager.persisted_state())
        } else {
            None
        };
        logging::info(&format!(
            "seed_compaction_from_session: seeded compaction with {} messages",
            self.session.messages.len()
        ));
        drop(manager);
        if let Some(state) = sanitized_state {
            self.session.compaction = state;
            self.persist_session_best_effort("sanitized oversized OpenAI native compaction");
        }
    }

    fn sync_memory_dedup_state_from_session(&self) {
        crate::memory::sync_injected_memories_aged(
            &self.session.id,
            &self.session.injected_memory_ages(),
        );
    }

    fn record_memory_injection_in_session(&mut self, memory: &crate::memory::PendingMemory) {
        let count = memory.count.max(1);
        let age_ms = memory.computed_at.elapsed().as_millis() as u64;
        let summary = if count == 1 {
            "🧠 auto-recalled 1 memory".to_string()
        } else {
            format!("🧠 auto-recalled {} memories", count)
        };
        let display_prompt = memory.display_prompt.clone().unwrap_or_else(|| {
            if memory.prompt.trim().is_empty() {
                "# Memory\n\n## Notes\n1. (empty injection payload)".to_string()
            } else {
                memory.prompt.clone()
            }
        });

        self.session.record_memory_injection(
            summary,
            display_prompt,
            count as u32,
            age_ms,
            memory.memory_ids.clone(),
        );
        if let Err(err) = self.session.save() {
            logging::warn(&format!(
                "Failed to persist memory injection for session {}: {}",
                self.session.id, err
            ));
        }
    }

    fn memory_injection_message(memory: &crate::memory::PendingMemory) -> Message {
        Message::user(&format!(
            "<system-reminder>\n{}\n</system-reminder>",
            memory.prompt
        ))
    }

    pub(super) fn prepare_memory_injection_message(
        &mut self,
        memory: &crate::memory::PendingMemory,
    ) -> (Message, bool) {
        let message = Self::memory_injection_message(memory);
        let persist = crate::config::config().features.persist_memory_injections;
        if persist {
            self.add_message_with_display_role(
                Role::User,
                message.content.clone(),
                Some(StoredDisplayRole::System),
            );
            self.persist_session_best_effort("persisted memory injection message");
        }
        (message, persist)
    }

    fn persist_session_best_effort(&mut self, context: &str) {
        if let Err(err) = self.session.save() {
            logging::warn(&format!(
                "Failed to persist {} for session {}: {}",
                context, self.session.id, err
            ));
        }
    }

    fn reset_runtime_state_for_session_change(&mut self) {
        self.active_skill = None;
        self.last_upstream_provider = None;
        self.last_connection_type = None;
        self.last_status_detail = None;
        self.pending_alerts.clear();
        self.current_turn_system_reminder = None;
        // Pressure state belongs to a session's cycle: a restored session
        // above the old band must still get its own notice.
        self.last_pressure_band = 0;
        self.pressure_notice_fired_this_turn = false;
        self.reset_tool_output_tracking();
        if let Ok(mut queue) = self.soft_interrupt_queue.lock() {
            queue.clear();
        }
        self.background_tool_signal.reset();
        self.graceful_shutdown.reset();
        self.cache_tracker.reset();
        self.kv_cache_monitor.reset();
        self.last_usage = TokenUsage::default();
        self.locked_tools = None;
        self.mcp_late_register_resolved = false;
        self.rewind_undo_snapshot = None;
    }

    /// Synchronize the remote client's selected skill, accepting only names
    /// present in the daemon's own registry snapshot.
    pub(super) fn set_remote_active_skill(&mut self, active_skill: Option<String>) -> bool {
        let skills = self.current_skills_snapshot();
        let recognized = active_skill
            .as_ref()
            .is_none_or(|name| skills.get(name).is_some());
        let next = active_skill.filter(|name| skills.get(name).is_some());
        if next != self.active_skill {
            self.active_skill = next;
            self.announce_active_skill();
        }
        recognized
    }

    /// Record the newly active skill's instructions as a hidden transcript
    /// message. The system prompt stays byte-identical across skill changes.
    pub(crate) fn announce_active_skill(&mut self) {
        let Some(name) = self.active_skill.clone() else {
            return;
        };
        let skills = self.current_skills_snapshot();
        let Some(skill) = skills.get(&name) else {
            return;
        };
        let text = format!(
            "<system-reminder>\n# Active Skill\n\n{}\n</system-reminder>",
            skill.get_prompt().trim()
        );
        self.add_message_with_display_role(
            Role::User,
            vec![ContentBlock::Text {
                text,
                cache_control: None,
            }],
            Some(StoredDisplayRole::System),
        );
        self.persist_session_best_effort("active skill announcement");
    }

    fn sync_session_compaction_state_from_manager(
        &mut self,
        manager: &crate::compaction::CompactionManager,
    ) {
        let new_state = manager.persisted_state();
        if self.session.compaction != new_state {
            self.session.compaction = new_state;
            if let Err(err) = self.session.save() {
                logging::error(&format!(
                    "Failed to persist compaction state for session {}: {}",
                    self.session.id, err
                ));
            }
        }
    }

    fn apply_openai_native_compaction(
        &mut self,
        encrypted_content: String,
        compacted_count: usize,
    ) -> Result<(Option<u64>, Option<u64>)> {
        // Measure the context before and after so clients can show what the
        // compaction did. OpenAI does not report these sizes for native
        // compaction, so jcode's own estimate is the best available figure.
        let compaction = self.registry.compaction();
        let pre_tokens = compaction
            .try_read()
            .ok()
            .map(|manager| manager.token_estimate_with(self.session.provider_messages()) as u64);
        let encrypted_content_len = encrypted_content.len();
        let (summary_text, openai_encrypted_content) =
            if crate::provider::openai_request::openai_encrypted_content_is_sendable(
                &encrypted_content,
            ) {
                (String::new(), Some(encrypted_content))
            } else {
                logging::warn(&format!(
                    "Discarding oversized OpenAI native compaction payload before persist ({} chars)",
                    encrypted_content_len,
                ));
                // No summary is written: absence is the signal. A discard notice stored
                // in the summary field reads as a summary to every later consumer
                // (model-lab handoff §6); the warn above is the machine-readable record.
                (String::new(), None)
            };
        let state = crate::session::StoredCompactionState {
            summary_text,
            openai_encrypted_content,
            covers_up_to_turn: compacted_count,
            original_turn_count: compacted_count,
            compacted_count,
            trigger: None,
            summarizer: Some("native".to_string()),
            mode: None,
        };

        self.session.compaction = Some(state.clone());
        let mut post_tokens = None;
        if let Ok(mut manager) = compaction.try_write() {
            manager.set_swarm_worker(self.session.is_swarm_worker);
            manager.set_budget(self.provider.context_window());
            manager.restore_persisted_stored_state_with(&state, &self.session.messages);
            post_tokens =
                Some(manager.token_estimate_with(self.session.provider_messages()) as u64);
        }

        self.cache_tracker.reset();
        self.kv_cache_monitor.reset();
        self.locked_tools = None;
        self.mcp_late_register_resolved = false;
        self.provider_session_id = None;
        self.session.provider_session_id = None;
        self.session.save()?;
        crate::runtime_memory_log::emit_event(
            crate::runtime_memory_log::RuntimeMemoryLogEvent::new(
                "native_compaction_applied",
                "provider_native_compaction_persisted",
            )
            .with_session_id(self.session.id.clone())
            .force_attribution(),
        );
        Ok((pre_tokens, post_tokens))
    }

    /// Results shorter than this are never stubbed: clearing them saves
    /// nothing and only adds noise.
    const TOOL_RESULT_CLEAR_MIN_CHARS: usize = 200;

    /// Max chars per offload chunk (§3 of phase1/01-masking-spec): results
    /// over the floor split into line-preserving chunks of at most this
    /// size so each masked unit stays coherent (ChunkKV mechanism).
    const TOOL_RESULT_OFFLOAD_CHUNK_CHARS: usize = 2000;
    /// Cue chars per chunk in the cue+ref substitution (§4): first-N chars
    /// of each chunk, truncated with `...` iff longer.
    const TOOL_RESULT_CUE_CHARS: usize = 60;

    /// Sanitize an id for use as a single path component: keep
    /// `[A-Za-z0-9-_]`, fold anything else to `_`, truncate, and suffix 8 hex
    /// of SHA-256 over the raw id so distinct raw ids that sanitize alike
    /// never share a file. Both ids reaching here are provider- or
    /// control-plane-influenced strings, never trust them as paths directly.
    pub(crate) fn sanitize_offload_component(raw: &str) -> String {
        const KEEP: usize = 64;
        let kept: String = raw
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(KEEP)
            .collect();
        let hash = format!("{:x}", Sha256::digest(raw.as_bytes()));
        format!("{kept}_{}", &hash[..8])
    }

    /// Split content into line-preserving chunks of at most
    /// `TOOL_RESULT_OFFLOAD_CHUNK_CHARS` chars (§3 of phase1/01-masking-spec).
    /// Never splits mid-line; a single over-long line is its own chunk.
    pub(crate) fn split_offload_chunks(content: &str) -> Vec<String> {
        let mut chunks: Vec<String> = Vec::new();
        let mut current = String::new();
        let mut current_len = 0usize;
        for line in content.lines() {
            let line_len = line.chars().count() + 1; // +1 for the newline
            if !current.is_empty() && current_len + line_len > Self::TOOL_RESULT_OFFLOAD_CHUNK_CHARS
            {
                chunks.push(std::mem::take(&mut current));
                current_len = 0;
            }
            current.push_str(line);
            current.push('\n');
            current_len += line_len;
        }
        if !current.is_empty() {
            chunks.push(current);
        }
        chunks
    }

    /// First-N-chars cue of one chunk (§4): truncated with `...` iff longer.
    pub(crate) fn chunk_cue(chunk: &str) -> String {
        let cue: String = chunk.chars().take(Self::TOOL_RESULT_CUE_CHARS).collect();
        if chunk.chars().count() > Self::TOOL_RESULT_CUE_CHARS {
            format!("{cue}...")
        } else {
            cue
        }
    }

    /// Chunk-aware offload (§3): split content into chunks, write one file
    /// per chunk (`<tool-id>_c{nn}.txt`, header gains `chunk: {nn}/{total}`),
    /// return the base path, the cue+ref substitution (§4), and the chunk
    /// count. `None` on any I/O failure (caller fails open to the stub).
    fn offload_chunk_result(
        session_id: &str,
        tool_use_id: &str,
        tool_name: Option<&str>,
        content: &str,
    ) -> Option<(PathBuf, String, usize)> {
        // AUTORESUME-DESIGN §2 (offload rule): a resumed turn must NEVER append
        // to (or rewrite) the crashed attempt's offload file. Offload files are
        // keyed by session id + tool-call id and written with `fs::write`, so a
        // replayed turn that reuses a tool-call id would overwrite the crashed
        // attempt's bytes under a path the surviving history text already names
        // — full-bytes-in-offload-file accounting then counts those bytes twice.
        //
        // The resumed attempt therefore writes into a FRESH namespace directory
        // derived from the crash timestamp, so the two attempts' files can never
        // collide. Default sessions get the plain session id (unchanged behavior).
        let dir_name = match crate::storage::active_auto_resume_offload_namespace() {
            Some(namespace) => {
                jcode_base::cache_invalidation::record(
                    "auto-resume offload",
                    format!("fresh namespace for session {session_id}: {namespace}"),
                );
                // A4 CRITICAL #2 (2026-10-18). This arm previously computed
                // `Self::sanitize_offload_component(session_id)` — IDENTICAL to
                // the `None` arm. The namespace was fetched, logged, then
                // discarded, so the resumed turn wrote into the crashed
                // attempt's directory with `fs::write` (overwrite) at
                // `<tool-use-id>_c{NN}.txt`: the crashed attempt's offload bytes
                // were destroyed in place under a path the SURVIVING history
                // text still names, and full-bytes accounting then counted those
                // bytes twice. The design's whole "fresh namespace" rule
                // (`AUTORESUME-DESIGN` §2) was inert.
                //
                // The sanitizer is deliberately NOT applied to the namespace: it
                // caps the component at 64 chars and appends a hash of the RAW
                // string, which would erase the `__autoresume_<stamp>` suffix that
                // makes the directory distinct. `offload_run_namespace` builds it
                // from the session id plus an ASCII-alphanumeric crash timestamp,
                // so it is already a safe single path component (no separators,
                // no dots, no traversal). Sanitizing would also merge two
                // attempts of the SAME session whose stamps share 8 chars, which
                // is exactly the collision being prevented.
                Self::sanitize_offload_component(&format!("{session_id}_{namespace}"))
            }
            None => Self::sanitize_offload_component(session_id),
        };
        let dir = crate::storage::jcode_dir()
            .ok()?
            .join("sessions")
            .join("offloaded")
            .join(dir_name);
        std::fs::create_dir_all(&dir).ok()?;
        let base = Self::sanitize_offload_component(tool_use_id);
        let was = content.chars().count();
        let chunks = Self::split_offload_chunks(content);
        let total = chunks.len().max(1);
        let tool_label = tool_name.unwrap_or("unknown");
        for (idx, chunk) in chunks.iter().enumerate() {
            let path = dir.join(format!("{base}_c{idx:02}.txt"));
            let body = format!(
                "# jcode offloaded tool result\nsession: {session_id}\ntool_use_id: {tool_use_id}\ntool: {tool_label}\nchars: {was}\nchunk: {idx}/{total}\n--- result ---\n{chunk}"
            );
            std::fs::write(&path, body).ok()?;
        }
        let first_path = dir.join(format!("{base}_c00.txt"));
        let mut refs = String::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            let path = dir.join(format!("{base}_c{idx:02}.txt"));
            let cue = Self::chunk_cue(chunk);
            let chunk_lines = chunk.lines().count().max(1);
            refs.push_str(&format!(
                "c{idx:02}: {cue} -> {}:1 (read file_path=\"{}\" limit={chunk_lines}); ",
                path.display(),
                path.display()
            ));
        }
        let substitution = format!(
            "[jcode-retention:offloaded was {was} chars, {total} chunks, tool {tool_label}; {refs}expand: read file_path=\"{}\" start_line=1 (1-based, whole chunk)]",
            first_path.display()
        );
        Some((first_path, substitution, total))
    }

    /// Proactive tool-result clearing (Anthropic `clear_tool_uses` primitive,
    /// deterministic edition). Results older than the configured window are
    /// offloaded to a session-scoped file with a path + preview substitution
    /// (Deep Agents tier-1: recoverable beats unrecoverable); when the offload
    /// write fails, falls back to the lossy `[cleared by retention]` stub.
    /// ToolUse blocks (name + input) and result IDs are always kept, so
    /// provider tool-pairing never breaks. Operates on the send view
    /// only — the session file keeps the full history for later compaction.
    /// Off when unconfigured: input returns unchanged.
    pub(crate) fn apply_tool_result_clearing(
        messages: Vec<Message>,
        session_id: &str,
    ) -> Vec<Message> {
        let keep = match crate::config::config()
            .compaction
            .clear_tool_results_older_than
        {
            Some(keep) => keep,
            None => return messages,
        };
        if messages.len() <= keep {
            return messages;
        }
        let mut messages = messages;
        let cutoff = messages.len() - keep;
        // Tool names live on the ToolUse blocks, not the results: correlate
        // once (owned — the borrow cannot survive the mutation loop below) so
        // offloaded files carry the originating tool name in their header.
        let mut tool_names: HashMap<String, String> = HashMap::new();
        for message in messages.iter() {
            for block in message.content.iter() {
                if let ContentBlock::ToolUse { id, name, .. } = block {
                    tool_names.entry(id.clone()).or_insert_with(|| name.clone());
                }
            }
        }
        for message in messages.iter_mut().take(cutoff) {
            // Tool-returned images ride in the same message as the ToolResult
            // (tool_output_to_content_blocks) as base64, often 100KB-1MB each:
            // the largest context hog and the first thing to go. Only images
            // in a message that also carries a ToolResult are tool output;
            // user-uploaded images arrive in plain user messages and must
            // survive — clearing those would destroy user-provided vision
            // context. Image blocks carry no tool-pairing ID, so a text
            // placeholder keeps message structure intact.
            let is_tool_message = message
                .content
                .iter()
                .any(|block| matches!(block, ContentBlock::ToolResult { .. }));
            if !is_tool_message {
                continue;
            }
            for block in message.content.iter_mut() {
                if let ContentBlock::Image { media_type, data } = block {
                    let was = data.len();
                    let media_type = media_type.clone();
                    *block = ContentBlock::Text {
                        text: format!(
                            "[cleared image by retention: was {media_type}, ~{was} base64 chars]"
                        ),
                        cache_control: None,
                    };
                }
            }
            for block in message.content.iter_mut() {
                if let ContentBlock::ToolResult {
                    tool_use_id,
                    content,
                    ..
                } = block
                    // Character count, not byte length: a 100-CJK-char result
                    // is 300 bytes but reads as 100 chars of context.
                    && content.chars().count() > Self::TOOL_RESULT_CLEAR_MIN_CHARS
                    && !content.starts_with("[jcode-retention:")
                {
                    let was = content.chars().count();
                    let tool_name = tool_names.get(tool_use_id).map(String::as_str);
                    match Self::offload_chunk_result(
                        session_id,
                        tool_use_id,
                        tool_name,
                        content,
                    ) {
                        Some((_path, substitution, nchunks)) => {
                            // O1 byte-min floor: the substitution must never
                            // exceed the original. Single-chunk refs carry
                            // ~600 chars of path/cue/recipe overhead, so
                            // small (200-600 char) results EXPAND when
                            // offloaded — pure waste plus cache churn, zero
                            // recoverability gain. Keep the original.
                            // T-O1: the journal must say which branch won —
                            // the provider saw the original on floor-kept
                            // results, so `-> offload` there misattributes.
                            if substitution.chars().count() < was {
                                *content = substitution;
                                jcode_base::cache_invalidation::record(
                                    "tool-result clearing",
                                    format!(
                                        "{}/{tool_use_id} {was}ch {nchunks}c -> offload",
                                        tool_name.unwrap_or("unknown"),
                                    ),
                                );
                            } else {
                                jcode_base::cache_invalidation::record(
                                    "tool-result clearing",
                                    format!(
                                        "{}/{tool_use_id} {was}ch {nchunks}c -> kept-original (floor)",
                                        tool_name.unwrap_or("unknown"),
                                    ),
                                );
                            }
                        }
                        // Fail open: an unwritable offload dir (read-only
                        // home, full disk) must never break a send.
                        None => {
                            *content = format!(
                                "[jcode-retention:cleared was {was} chars]"
                            );
                            jcode_base::cache_invalidation::record(
                                "tool-result clearing",
                                format!(
                                    "{}/{tool_use_id} {was}ch -> stub",
                                    tool_name.unwrap_or("unknown"),
                                ),
                            );
                        }
                    }
                }
            }
        }
        messages
    }

    /// Usage fraction at which the advisory pressure notice fires.
    ///
    /// Evidence: benchmark consensus (2026) puts the *effective* context of
    /// production LLMs at ~60-70% of the advertised window (lost-in-the-middle
    /// U-curve: Liu et al. 2023; FLLM 2025 notes newer flagships recover but
    /// smaller/free-tier models still degrade). Firing at 75% means the model
    /// is told to bank while its middle context is still readable — later,
    /// the bank instruction itself would sit in the rotted zone.
    const PRESSURE_ADVISORY: f64 = 0.75;
    /// Usage fraction at which the urgent pressure notice fires.
    ///
    /// Evidence: past ~90% the middle is fully diluted and only primacy /
    /// recency survive, so anything not banked or recent is already
    /// unreliable. The notice sets expectations instead of asking: stale
    /// tool output is dropped automatically and only banked facts plus the
    /// summary survive compaction.
    const PRESSURE_URGENT: f64 = 0.90;
    /// Usage fraction below which notification bands re-arm (hysteresis, so a
    /// turn hovering at a threshold notifies once, not every turn).
    const PRESSURE_REARM: f64 = 0.70;

    /// Decide whether a context-pressure notice fires this turn. Pure function
    /// of current usage and the highest band already notified: returns the
    /// band to notify (1 = advisory, 2 = urgent) or None. Bands only move
    /// upward until usage drops below the re-arm level.
    pub(crate) fn pressure_band_for_usage(usage: f64, last_band: u8) -> Option<u8> {
        if usage >= Self::PRESSURE_URGENT && last_band < 2 {
            Some(2)
        } else if usage >= Self::PRESSURE_ADVISORY && last_band < 1 {
            Some(1)
        } else {
            None
        }
    }

    /// Render the pressure notice for a band. Names only tools that exist
    /// (`memory` with remember/recall/search), so the session model can act
    /// immediately: bank durable facts now, recall on demand later.
    /// Render the pressure notice for a band. Names the `memory` tool only
    /// when the session can actually call it; otherwise stays tool-neutral
    /// so a restricted session never burns context on an unavailable tool.
    fn pressure_notice(band: u8, usage_pct: f64, tokens: u64, memory_exposed: bool) -> String {
        let bank_line = if memory_exposed {
            "Bank anything the next session must know with the memory tool (remember) NOW"
        } else {
            "Bank anything the next session must know in durable notes NOW"
        };
        let recall_line = if memory_exposed {
            "Recall (recall/search) on demand instead of keeping everything live."
        } else {
            "Keep only what is needed live."
        };
        match band {
            2 => format!(
                "Context is {usage_pct:.0}% full (~{tokens} tokens) and compaction is near. \
                 {bank_line} — after compaction only the summary plus the most recent messages survive, older tool output \
                 is dropped automatically, and middle context is already unreliable: do not \
                 trust details you have not banked or re-read. {recall_line}",
            ),
            _ => format!(
                "Context is {usage_pct:.0}% full (~{tokens} tokens). Before continuing, consider \
                 banking durable facts and decisions {} and recalling \
                 only what is needed, so the coming compaction has less to summarize. \
                 No action needed if the remaining work is short.",
                if memory_exposed {
                    "with the memory tool (remember)"
                } else {
                    "in durable notes"
                },
            ),
        }
    }

    pub(crate) fn messages_for_provider(&mut self) -> (Vec<Message>, Option<CompactionEvent>) {
        if self.provider.supports_compaction() || self.session.compaction.is_some() {
            let compaction = self.registry.compaction();
            match compaction.try_write() {
                Ok(mut manager) => {
                    let discarded_oversized_native =
                        manager.discard_oversized_openai_native_compaction();
                    // Pre-cloned for the compaction hooks below: `provider_messages`
                    // holds `&mut self` for the rest of this block.
                    let hook_session = self.session.id.clone();
                    let hook_model = self.provider_model();
                    let hook_cwd = self.working_dir().map(str::to_string);
                    let messages = {
                        let all_messages = self.session.provider_messages();
                        if self.provider.uses_jcode_compaction() {
                            // Announce BEFORE the blocking call. `ensure_context_fits`
                            // can run a synchronous critical rescue that holds this
                            // turn for minutes; without an event the client sits on
                            // `status=Sending` with nothing explaining the wait
                            // (2026-12-03: 180 s of silence, then a 585-message drop).
                            // The bus event is session-scoped so one session
                            // compacting never paints a notice in another.
                            // Decide on the view the transport will send. Tool-result
                            // clearing is a lossy transform applied after this point,
                            // so without the clamp the estimate can describe a request
                            // larger than the one that goes out (2026-12-03: 535,184
                            // estimated against 426,359 reported).
                            let wire_view = crate::config::config()
                                .compaction
                                .clear_tool_results_older_than
                                .is_some()
                                .then(|| {
                                    Self::apply_tool_result_clearing(
                                        all_messages.to_vec(),
                                        &hook_session,
                                    )
                                });
                            manager.set_estimate_view(wire_view.as_deref());
                            let pre_usage = manager.context_usage_with(all_messages);
                            let critical =
                                pre_usage >= crate::compaction::CRITICAL_THRESHOLD;
                            if critical || manager.should_compact_with(all_messages) {
                                jcode_base::bus::Bus::global().publish(
                                    jcode_base::bus::BusEvent::CompactionStarted {
                                        session_id: hook_session.clone(),
                                        trigger: if critical {
                                            "critical".to_string()
                                        } else {
                                            "reactive".to_string()
                                        },
                                        pre_tokens: manager
                                            .effective_token_count_with(all_messages)
                                            as u64,
                                        budget: manager.token_budget() as u64,
                                    },
                                );
                            }
                            let action =
                                manager.ensure_context_fits(all_messages, self.provider.clone());
                            match action {
                                crate::compaction::CompactionAction::BackgroundStarted {
                                    trigger,
                                } => {
                                    logging::info(&format!(
                                        "Background compaction started ({})",
                                        trigger
                                    ));
                                    Self::fire_compaction_hook(
                                        hook_session.clone(),
                                        hook_model.clone(),
                                        hook_cwd.clone(),
                                        "compaction_started",
                                        &[
                                            ("TRIGGER", trigger.clone()),
                                            ("MODE", manager.mode().as_str().to_string()),
                                            ("ACTIVE_MESSAGES", all_messages.len().to_string()),
                                            (
                                                "ESTIMATED_TOKENS",
                                                manager
                                                    .effective_token_count_with(all_messages)
                                                    .to_string(),
                                            ),
                                        ],
                                    );
                                    // This path has no event loop to retry a turn
                                    // through, so it waits for the in-flight
                                    // summary and applies it instead of sending an
                                    // oversized request. It never drops messages.
                                    // The TUI does the opposite: it returns the
                                    // signal and re-runs the turn.
                                    if manager.is_compacting()
                                        && manager.context_usage_with(all_messages)
                                            >= crate::compaction::CRITICAL_THRESHOLD
                                    {
                                        let applied = manager
                                            .await_pending_compaction(all_messages);
                                        logging::info(&format!(
                                            "Compaction in flight at critical threshold: waited for the summary, applied={}",
                                            applied
                                        ));
                                    }
                                }
                                crate::compaction::CompactionAction::HardCompacted(dropped) => {
                                    logging::warn(&format!(
                                        "Emergency hard compact: dropped {} messages (context was critical)",
                                        dropped
                                    ));
                                    Self::fire_compaction_hook(
                                        hook_session.clone(),
                                        hook_model.clone(),
                                        hook_cwd.clone(),
                                        "compaction_emergency",
                                        &[
                                            ("TRIGGER", "critical".to_string()),
                                            ("MODE", manager.mode().as_str().to_string()),
                                            ("MESSAGES_DROPPED", dropped.to_string()),
                                            (
                                                "USAGE_PCT",
                                                format!(
                                                    "{:.1}",
                                                    manager.context_usage_with(all_messages)
                                                        * 100.0
                                                ),
                                            ),
                                        ],
                                    );
                                }
                                crate::compaction::CompactionAction::None => {}
                            }
                        }
                        manager.messages_for_api_with(all_messages)
                    };
                    let event = manager.take_compaction_event();
                    // Deterministic budget notice: when usage crosses a band
                    // without compaction firing, tell the session model its
                    // budget state so it pages its own memory via tools
                    // (remember/recall) instead of needing a manager model.
                    let usage = manager.context_usage_with(&messages) as f64;
                    self.pressure_notice_fired_this_turn = false;
                    if usage < Self::PRESSURE_REARM {
                        self.last_pressure_band = 0;
                    } else if event.is_none()
                        && let Some(band) =
                            Self::pressure_band_for_usage(usage, self.last_pressure_band)
                    {
                        self.last_pressure_band = band;
                        self.pressure_notice_fired_this_turn = true;
                        PRESSURE_NOTICE_FIRED
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let tokens = manager.effective_token_count_with(&messages) as u64;
                        let memory_exposed = self
                            .allowed_tools
                            .as_ref()
                            .is_none_or(|allowed| allowed.contains("memory"))
                            && !self.disabled_tools.contains("memory")
                            && crate::tool::session_tool_policy_allows_tool(
                                &self.session.id,
                                "memory",
                            );
                        self.current_turn_system_reminder = Some(Self::pressure_notice(
                            band,
                            usage * 100.0,
                            tokens,
                            memory_exposed,
                        ));
                        // The notice rides the UNCACHED dynamic block, but the
                        // miss detector hashes the whole system prompt
                        // (static + dynamic), so a band crossing still shows up
                        // as a changed signature. Journal it: a documented cause
                        // beats an unexplained `harness: system changed`.
                        jcode_base::cache_invalidation::record(
                            "context pressure notice",
                            format!("band {band} notice added ({:.0}% full)", usage * 100.0),
                        );
                        logging::info(&format!(
                            "Context pressure band {band} notified ({:.0}% full)",
                            usage * 100.0
                        ));
                    }
                    if event.is_some() || discarded_oversized_native {
                        self.sync_session_compaction_state_from_manager(&manager);
                    }
                    if event.is_some() {
                        self.note_compaction_applied();
                        self.persist_session_best_effort("compaction completion");
                    }
                    let user_count = messages
                        .iter()
                        .filter(|message| matches!(message.role, Role::User))
                        .count();
                    let assistant_count = messages.len().saturating_sub(user_count);
                    logging::info(&format!(
                        "messages_for_provider (compaction): returning {} messages (user={}, assistant={})",
                        messages.len(),
                        user_count,
                        assistant_count,
                    ));
                    return (
                        Self::apply_tool_result_clearing(messages, &self.session.id),
                        event,
                    );
                }
                Err(_) => {
                    logging::info("messages_for_provider: compaction lock failed, using session");
                }
            };
        }

        let all_messages = self.session.provider_messages();
        let messages = all_messages.to_vec();
        let user_count = messages
            .iter()
            .filter(|message| matches!(message.role, Role::User))
            .count();
        let assistant_count = messages.len().saturating_sub(user_count);
        logging::info(&format!(
            "messages_for_provider (session): returning {} messages (user={}, assistant={})",
            messages.len(),
            user_count,
            assistant_count,
        ));
        (
            Self::apply_tool_result_clearing(messages, &self.session.id),
            None,
        )
    }

    fn record_client_cache_request(&mut self, messages: &[Message]) {
        if !self.should_track_client_cache() {
            return;
        }

        let fast_snapshot =
            if !self.provider.uses_jcode_compaction() && self.session.compaction.is_none() {
                let previous_count = self.cache_tracker.previous_message_count();
                let prefix_hashes = self.session.provider_message_prefix_hashes();
                let current_count = prefix_hashes.len();
                let current_full_hash = prefix_hashes.last().copied();
                let prefix_hash_at_previous_count =
                    if previous_count == 0 || previous_count > current_count {
                        None
                    } else {
                        Some(prefix_hashes[previous_count - 1])
                    };
                Some((
                    current_count,
                    prefix_hash_at_previous_count,
                    current_full_hash,
                ))
            } else {
                None
            };

        let violation =
            if let Some((current_count, prefix_hash_at_previous_count, current_full_hash)) =
                fast_snapshot
            {
                self.cache_tracker.record_prefix_hash_snapshot(
                    current_count,
                    prefix_hash_at_previous_count,
                    current_full_hash,
                )
            } else {
                self.cache_tracker.record_request(messages)
            };

        if let Some(violation) = violation {
            logging::warn(&format!(
                "CLIENT_CACHE_VIOLATION: {} | turn={} messages={}",
                violation.reason, violation.turn, violation.message_count
            ));
        }
    }

    fn repair_missing_tool_outputs(&mut self) -> usize {
        if self.tool_output_scan_index > self.session.messages.len() {
            self.reset_tool_output_tracking();
        }

        let scan_start = self.tool_output_scan_index;
        let mut new_result_ids = Vec::new();
        let mut assistant_tool_uses: Vec<(usize, Vec<String>)> = Vec::new();

        for (index, msg) in self.session.messages.iter().enumerate().skip(scan_start) {
            match msg.role {
                Role::User => {
                    for block in &msg.content {
                        if let ContentBlock::ToolResult { tool_use_id, .. } = block {
                            new_result_ids.push(tool_use_id.clone());
                        }
                    }
                }
                Role::Assistant => {
                    let tool_uses = msg
                        .content
                        .iter()
                        .filter_map(|block| match block {
                            ContentBlock::ToolUse { id, .. } => Some(id.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    if !tool_uses.is_empty() {
                        assistant_tool_uses.push((index, tool_uses));
                    }
                }
            }
        }

        self.tool_result_ids.extend(new_result_ids);

        let mut missing_repairs: Vec<(usize, Vec<String>)> = Vec::new();
        for (index, tool_uses) in assistant_tool_uses {
            let mut missing_for_message = Vec::new();
            for id in tool_uses {
                self.tool_call_ids.insert(id.clone());
                if self.tool_result_ids.contains(&id) {
                    continue;
                }
                // A tool that is still executing is not an interrupted tool:
                // its real result is on the way, and synthesizing a
                // placeholder now produces a duplicate tool_result that
                // Anthropic rejects outright. See `tool::inflight`.
                if crate::tool::inflight::is_tool_in_flight(&id) {
                    logging::info(&format!(
                        "Skipping missing tool-output repair for {id}: tool is still executing"
                    ));
                    continue;
                }
                missing_for_message.push(id);
            }
            if !missing_for_message.is_empty() {
                missing_repairs.push((index, missing_for_message));
            }
        }

        self.tool_output_scan_index = self.session.messages.len();

        let mut repaired = 0usize;
        let mut inserted = 0usize;
        for (index, missing_for_message) in missing_repairs {
            for (offset, id) in missing_for_message.iter().enumerate() {
                let tool_block = ContentBlock::ToolResult {
                    tool_use_id: id.clone(),
                    content: TOOL_OUTPUT_MISSING_TEXT.to_string(),
                    is_error: Some(true),
                };
                let stored_message = StoredMessage {
                    id: id::new_id("message"),
                    role: Role::User,
                    content: vec![tool_block],
                    display_role: None,
                    timestamp: Some(chrono::Utc::now()),
                    tool_duration_ms: None,
                    token_usage: None,
                };
                self.session
                    .insert_message(index + 1 + inserted + offset, stored_message);
                self.tool_result_ids.insert(id.clone());
                repaired += 1;
            }
            inserted += missing_for_message.len();
        }

        self.tool_output_scan_index = self.session.messages.len();

        if repaired > 0 {
            self.persist_session_best_effort("missing tool-output repair");
            self.cache_tracker.reset();
            self.kv_cache_monitor.reset();
            self.locked_tools = None;
            self.mcp_late_register_resolved = false;
        }

        repaired
    }

    fn reset_tool_output_tracking(&mut self) {
        self.tool_call_ids.clear();
        self.tool_result_ids.clear();
        self.tool_output_scan_index = 0;
    }

    pub fn session_id(&self) -> &str {
        &self.session.id
    }

    /// Mutable view of the stored session, for the auto-resume executor's
    /// discard-partial step. Narrow on purpose: that step needs the message
    /// list and nothing else, so the executor cannot reach the rest of the
    /// agent's session state.
    pub(crate) fn session_mut(&mut self) -> &mut Session {
        &mut self.session
    }

    /// Test probe for the A6-2 disposition pin (keeps `session` private).
    #[cfg(test)]
    pub(crate) fn session_status_for_test(&self) -> &SessionStatus {
        &self.session.status
    }

    /// Desktop self-development is selected by the session checkout, including
    /// restored sessions. It must not set the CLI canary/reload flags.
    pub fn is_desktop_selfdev(&self) -> bool {
        self.session
            .working_dir
            .as_deref()
            .map(std::path::Path::new)
            .and_then(jcode_selfdev_types::desktop_repo_root)
            .is_some()
    }

    pub(crate) fn set_working_dir_for_pending_context(&mut self, working_dir: Option<String>) {
        if working_dir.is_some() {
            self.session.working_dir = working_dir;
            self.unlock_tools();
            self.session.refresh_initial_session_context_message();
        }
    }

    /// Mark this agent session as closed and persist it.
    pub fn mark_closed(&mut self) {
        self.mark_closed_with_reason(crate::telemetry::SessionEndReason::NormalExit);
    }

    /// Close the current session because this Agent is about to adopt another
    /// one in-process (resume after reconnect). Nothing is exiting, so lifecycle
    /// telemetry goes to the ordered background worker instead of two bounded
    /// blocking flushes (up to ~800ms each), which stalled every reload
    /// reconnect's restore by 0.4-2s.
    pub(crate) fn mark_closed_for_replacement(&mut self) {
        if let Some(mut guard) = self.concurrency_session.take() {
            guard.finish_background();
        }
        self.mark_closed_with_reason(crate::telemetry::SessionEndReason::Superseded);
        // The adopted session continues under whatever telemetry state this
        // Agent had. An uncommitted placeholder's never-begun session is moot.
        self.telemetry_session_deferred = false;
    }

    fn begin_telemetry_session(&self) {
        crate::telemetry::begin_session_with_parent(
            self.provider.name(),
            &self.provider.model(),
            self.session.parent_id.clone(),
            false,
        );
    }

    fn mark_closed_with_reason(&mut self, end_reason: crate::telemetry::SessionEndReason) {
        self.finish_concurrency_tracking();
        self.persist_soft_interrupt_snapshot();
        self.session.mark_closed();
        if !self.session.messages.is_empty() {
            self.persist_session_best_effort("session close state");
        }
        self.upload_transcript_telemetry(end_reason);
        // A deferred (never begun) session has nothing to end. Ending anyway
        // would close whichever session currently owns the process slot.
        if !self.telemetry_session_deferred {
            crate::telemetry::end_session_with_reason(
                self.provider.name(),
                &self.provider.model(),
                end_reason,
            );
        }
        self.fire_session_lifecycle_hook("session_end", "close");
        // Swarm write safety: attribute the paths this session actually changed
        // instead of relying on a hand-typed ownership list.
        let changed = crate::tool::file_tracker::changed_paths(&self.session.id);
        if !changed.is_empty() {
            crate::logging::info(&format!(
                "session {} changed paths ({}): {}",
                self.session.id,
                changed.len(),
                changed
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        crate::tool::file_tracker::clear_session(&self.session.id);
        // R3 episode recorder: scan the closing transcript for high-signal
        // correction/preference patterns and persist episodes for future
        // rule proposals. Fail-open (records nothing on any error), zero
        // behavior change otherwise. Automation sessions (hook-spawned
        // historians, parented workers) are skipped: they are not user
        // behavior, and their tool loops + prompt boilerplate are exactly
        // the noise the recorder must not learn from (2026-10-04 audit).
        if self.session.hook_trigger.is_none() && self.session.parent_id.is_none() {
            Self::record_transcript_episodes(&self.session.messages, &self.session.id);
        }
    }

    /// Session-end episode scan (R3 wiring). Extracts user text + assistant
    /// tool-call names from stored messages, scans for episodes, appends to
    /// the persisted rule buffer. Best-effort: never panics, never propagates.
    fn record_transcript_episodes(
        messages: &[StoredMessage],
        session_id: &str,
    ) {
        let outcome = std::panic::catch_unwind(|| {
            let mut user_texts = Vec::new();
            let mut tool_names = Vec::new();
            for msg in messages {
                if msg.role == Role::User {
                    for block in &msg.content {
                        if let ContentBlock::Text { text, .. } = block {
                            user_texts.push(text.clone());
                        }
                    }
                } else if msg.role == Role::Assistant {
                    for block in &msg.content {
                        if let ContentBlock::ToolUse { name, .. } = block {
                            tool_names.push(name.clone());
                        }
                    }
                }
            }
            let scope = jcode_base::transcript_rules::RuleScope::Project;
            let mut episodes = jcode_base::transcript_recorder::scan_user_text(
                &user_texts,
                session_id,
                scope,
            );
            episodes.extend(jcode_base::transcript_recorder::scan_tool_runs(
                &tool_names,
                session_id,
                scope,
            ));
            jcode_base::transcript_recorder::append_episodes(&episodes);
        });
        if outcome.is_err() {
            eprintln!("transcript episode recorder panicked; buffer unchanged");
        }
    }

    /// Fire a compaction lifecycle observer hook (`compaction_started` /
    /// `compaction_completed` / `compaction_emergency`). No-op when the hook
    /// is not configured. Free function (not a method): several call sites
    /// hold a `&mut self` borrow from `provider_messages()`, so callers pass
    /// pre-cloned identity values instead of `&self`.
    pub(crate) fn fire_compaction_hook(
        session_id: String,
        model: String,
        cwd: Option<String>,
        event_name: &'static str,
        fields: &[(&'static str, String)],
    ) {
        if !crate::hooks::hook_configured(event_name) {
            return;
        }
        let mut event = crate::hooks::HookEvent::new(event_name)
            .session_id(session_id)
            .field("MODEL", model);
        for (key, value) in fields {
            event = event.field(key, value.clone());
        }
        if let Some(cwd) = cwd {
            event = event.cwd(cwd);
        }
        crate::hooks::dispatch_observer(event);
    }

    /// Fire a session lifecycle observer hook (`session_start`/`session_end`).
    /// No-op when the hook is not configured.
    pub(crate) fn fire_session_lifecycle_hook(&self, event_name: &'static str, source: &str) {
        if !crate::hooks::hook_configured(event_name) {
            return;
        }
        let mut event = crate::hooks::HookEvent::new(event_name)
            .session_id(self.session.id.clone())
            .field("SOURCE", source)
            .field("MODEL", self.provider_model());
        if let Some(cwd) = self.working_dir() {
            event = event.cwd(cwd);
        }
        crate::hooks::dispatch_observer(event);
    }

    pub fn mark_crashed(&mut self, message: Option<String>) {
        self.finish_concurrency_tracking();
        self.persist_soft_interrupt_snapshot();
        self.session.mark_crashed(message);
        if !self.session.messages.is_empty() {
            self.persist_session_best_effort("session crash state");
        }
        self.upload_transcript_telemetry(crate::telemetry::SessionEndReason::Unknown);
        crate::telemetry::record_crash(
            self.provider.name(),
            &self.provider.model(),
            crate::telemetry::SessionEndReason::Unknown,
        );
        // A6-2: crashed sessions hold recoverable transcripts (mid-turn
        // disconnect, reload) that nothing ever consolidated. Fire
        // session_end with a crash SOURCE tag so the historian consolidates
        // them; the script appends a mid-turn cut-off caveat when
        // JCODE_HOOK_SOURCE=crash. Same automation skip as the close path.
        // Design §4 (auto-resume): when auto-resume is armed for this crash
        // (positive streaming marker), suppress the crash-time historian
        // fire — the session did not "end", it died mid-turn. The historian
        // runs exactly once, after the resumed turn completes/dead-letters
        // (crash_resume fires session_end there). This avoids a double
        // write into the same store from two writers.
        let suppress_historian = crate::autoresume::auto_resume_enabled()
            && crate::session::positive_streaming_marker(&self.session.id).is_positive()
            && crate::autoresume::streaming_marker_dir_readable();
        if !suppress_historian {
            self.fire_session_lifecycle_hook("session_end", "crash");
        }
        let changed = crate::tool::file_tracker::changed_paths(&self.session.id);
        if !changed.is_empty() {
            crate::logging::info(&format!(
                "session {} changed paths ({}): {}",
                self.session.id,
                changed.len(),
                changed
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        crate::tool::file_tracker::clear_session(&self.session.id);
        if self.session.hook_trigger.is_none() && self.session.parent_id.is_none() {
            Self::record_transcript_episodes(&self.session.messages, &self.session.id);
        }
    }

    fn begin_concurrency_tracking(&mut self) {
        // Release the old identity before registering a new one. An Agent can
        // survive /clear and /resume, but its logical session does not.
        self.finish_concurrency_tracking();
        self.activate_concurrency_tracking();
    }

    /// Commit a provisional Agent to logical session ownership exactly once.
    pub(crate) fn activate_concurrency_tracking(&mut self) {
        if self.concurrency_session.is_some() {
            return;
        }
        // Provisional agents defer their presence markers, telemetry session,
        // and context message until committed.
        if self.session.status == crate::session::SessionStatus::Active {
            self.session.register_presence_markers();
        }
        if self.telemetry_session_deferred {
            self.telemetry_session_deferred = false;
            self.begin_telemetry_session();
        }
        if self.session.ensure_initial_session_context_message() {
            self.seed_compaction_from_session();
        }
        self.concurrency_session = Some(crate::telemetry::begin_concurrency_session(
            &self.session.id,
            self.session.parent_id.as_deref(),
        ));
    }

    pub(crate) fn finish_concurrency_tracking(&mut self) {
        if let Some(mut guard) = self.concurrency_session.take() {
            guard.finish();
        }
    }

    /// Detach the concurrency telemetry guard so the caller can finish it off
    /// a latency-sensitive path. `finish` performs a blocking delivery (up to
    /// ~800ms) that must not run under server-wide locks.
    pub(crate) fn take_concurrency_session(
        &mut self,
    ) -> Option<crate::telemetry::ConcurrencySession> {
        self.concurrency_session.take()
    }

    #[cfg(test)]
    pub(crate) fn has_concurrency_tracking(&self) -> bool {
        self.concurrency_session.is_some()
    }

    fn upload_transcript_telemetry(&mut self, end_reason: crate::telemetry::SessionEndReason) {
        if self.transcript_telemetry_sent || self.session.messages.is_empty() {
            return;
        }
        // Keep code and ordinary transcript content intact, but reuse the
        // session export redactor so credentials are removed recursively from
        // text, reasoning, tool inputs, and tool results before leaving the
        // machine.
        let redacted_session = self.session.redacted_for_export();
        let Ok(messages) = serde_json::to_value(&redacted_session.messages) else {
            crate::logging::warn("failed to serialize consented transcript telemetry");
            return;
        };
        if crate::telemetry::record_transcript(
            self.provider.name(),
            &self.provider.model(),
            end_reason,
            messages,
        ) {
            self.transcript_telemetry_sent = true;
        }
    }

    /// Get the last token usage from the most recent API request
    pub fn last_usage(&self) -> &TokenUsage {
        &self.last_usage
    }

    pub fn token_usage_totals(&self) -> crate::protocol::TokenUsageTotals {
        self.session.token_usage_totals()
    }
}

#[cfg(test)]
#[path = "agent_tests.rs"]
mod tests;
