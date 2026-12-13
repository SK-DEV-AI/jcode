//! Background compaction for conversation context management
//!
//! When context reaches 80% of the limit, kicks off background summarization.
//! User continues chatting while summary is generated. When ready, seamlessly
//! swaps in the compacted context.
//!
//! The CompactionManager does NOT store its own copy of messages. Instead,
//! callers pass `&[Message]` references when needed. The manager tracks how
//! many messages from the front have been compacted via `compacted_count`.
//!
//! ## Compaction Modes
//!
//! - **Reactive** (default): compact when context hits a fixed threshold (80%).
//! - **Proactive**: compact early based on predicted EWMA token growth rate.
//! - **Semantic**: compact based on embedding-detected topic shifts and
//!   relevance scoring. Falls back to proactive if embeddings are unavailable.

use crate::message::{ContentBlock, Message, Role};
use crate::provider::Provider;
use crate::provider::openai_request::{
    openai_encrypted_content_fallback_summary, openai_encrypted_content_is_sendable,
};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::task::JoinHandle;

pub use jcode_compaction_core::{
    CHARS_PER_TOKEN, COMPACTION_THRESHOLD, CRITICAL_THRESHOLD, CompactionAction, CompactionEvent,
    CompactionStats, DEFAULT_TOKEN_BUDGET, EMBED_MAX_CHARS_PER_MSG, EMBEDDING_HISTORY_WINDOW,
    EMERGENCY_IMAGE_MAX_CHARS, EMERGENCY_TOOL_RESULT_MAX_CHARS, MANUAL_COMPACT_MIN_THRESHOLD,
    MIN_TURNS_TO_KEEP, PAYLOAD_IMAGE_CHAR_BUDGET, RECENT_TURNS_TO_KEEP,
    SEMANTIC_EMBED_CACHE_CAPACITY, SUMMARY_PROMPT, SYSTEM_OVERHEAD_TOKENS, Summary,
    TOKEN_HISTORY_WINDOW, build_compaction_prompt, build_compaction_prompt_with_drop,
    build_emergency_summary_text,
    compacted_summary_text_block, content_char_count, effective_context_tokens_from_usage,
    emergency_strip_large_images, emergency_truncate_large_payloads, estimate_compaction_tokens,
    inject_last_assistant_message, is_context_limit_error, is_image_rejection_error,
    is_request_payload_too_large_error, mean_embedding,
    message_char_count, reusable_cache_tokens_from_usage, safe_compaction_cutoff,
    semantic_cache_key, semantic_goal_text, semantic_message_text, strip_large_images_in_contents,
    summary_payload_char_count,
    // Content-aware tool-result compressor (crates/jcode-compaction-core/src/compress.rs).
    compress::compress_tool_result, compress::maybe_compress_tool_output, compress::should_compress,
    compress::tool_compress_enabled, compress::is_compressible_tool, compress::is_repetition_heavy,
    compress::COMPRESS_HEAD_LINES, compress::COMPRESS_TAIL_LINES, compress::COMPRESS_MIN_CHARS,
    compress::COMPRESS_MIN_LINES, compress::COMPRESS_MIN_REPEAT_COUNT,
};

/// Poll interval for the bounded waits that watch an in-flight compaction.
const HARD_THRESHOLD_PENDING_POLL_MS: u64 = 50;

/// How long [`CompactionManager::await_pending_compaction`] may wait for an
/// in-flight summary before letting the caller send anyway.
///
/// Only the headless `Agent` path uses that wait: it has no event loop to retry
/// a turn through, so waiting is how it avoids sending an oversized request.
/// The TUI does not wait at all; it retries the turn
/// (`crates/jcode-tui/src/tui/app/turn.rs`).
const AWAIT_PENDING_COMPACTION_TIMEOUT_MS: u64 = 15_000;

/// Trigger label recorded for a budget-shrink rescue compaction, so the
/// rescued pass is distinguishable from ordinary reactive/proactive work in
/// the event stream, persisted state, and log lines.
const SHRINK_RESCUE_TRIGGER: &str = "budget_shrink";

/// Trigger label recorded for a compaction taken at the CRITICAL line on a
/// transcript that was not stranded by a budget change. Distinct from
/// `budget_shrink` so the logs say which rescue ran: the cap makes this path
/// reachable on ordinary growth, which it never was under a 1M window.
const CRITICAL_RESCUE_TRIGGER: &str = "critical_rescue";

/// Hard ceiling on how long a rescue may block the caller before falling back
/// to the emergency drop. One-time cost of a model switch, so it is generous
/// rather than snappy: the alternative on timeout is losing the un-summarized
/// span.
///
/// This bounds the WHOLE chained rescue; one pass inside it is bounded
/// separately by `SHRINK_RESCUE_PASS_DEADLINE_MS`. Both used to share 180 s,
/// which was too tight to be useful: the 2026-12-03 incident logged
/// `summarize pass did not finish within 180000ms` for a single pass over a
/// 535k-token span on a free route, then dropped 585 messages. The pass is
/// announced on the wire (`CompactionStarted`) so a long wait is visible
/// instead of silent.
///
/// Deliberately NOT `MAX_PASSES x PASS_DEADLINE` (20 min): the rescue runs only
/// at the critical line, and a turn blocked for 20 minutes is its own defect.
/// Two slow 5-minute passes cover the realistic shape (a 535k span needs 1-2
/// folds); anything beyond that drops only the remainder, which the first
/// passes have already summarized.
const SHRINK_RESCUE_DEADLINE_MS: u64 = 600_000;

/// Ceiling for ONE chained summarize pass.
///
/// Separate from the whole-rescue budget on purpose: sharing one constant made
/// each pass able to consume the entire chain budget, so a single slow pass
/// could starve the passes behind it.
const SHRINK_RESCUE_PASS_DEADLINE_MS: u64 = 300_000;

/// Maximum chained summarize passes in one shrink rescue. A transcript much
/// larger than one summarization request needs several passes (each one folds
/// a chunk into the summary it inherits); this bounds both the wall-clock cost
/// and the number of provider calls. Whatever is left over after the last pass
/// is dropped by the caller's emergency path, with the chained summary intact.
const SHRINK_RESCUE_MAX_PASSES: usize = 4;

const SHRINK_RESCUE_POLL_MS: u64 = 50;

/// Cap on summary-command stdout: summaries are meant to be small, and a
/// runaway command must not balloon the session file. Oversize output is
/// truncated at a char boundary (with a warning), never a hard failure.
const SUMMARY_COMMAND_STDOUT_LIMIT: usize = 1024 * 1024;

/// Result from background compaction task
struct CompactionResult {
    summary_text: String,
    openai_encrypted_content: Option<String>,
    covers_up_to_turn: usize,
    duration_ms: u64,
    summarized_messages: usize,
    /// Which summarizer produced the text: custom, native, or builtin.
    summarizer: &'static str,
    /// The concrete-token anchors of the span the summarizer was shown.
    ///
    /// Carried with the artifact so the gate at the apply site judges the
    /// summary against the evidence it was ACTUALLY given, rather than
    /// against a span reconstructed later from a message list that may have
    /// moved on.
    evidence_anchors: crate::evidence_fluent::EvidenceAnchors,
    /// The character count of that same span — the denominator for the
    /// summary's length floor.
    span_chars: usize,
    /// Whether a corrective retry was attempted because the first draft was
    /// `TooLong`. Carried so the apply site can count retries.
    retried: bool,
}

struct CompactionOutcomeLog<'a> {
    trigger: &'a str,
    pre_tokens: u64,
    post_tokens: u64,
    messages_compacted: usize,
    messages_dropped: Option<usize>,
    duration_ms: u64,
    all_messages: &'a [Message],
}

/// Rolling character-count estimate for the active (non-compacted) message
/// suffix.
///
/// Token estimation needs the size of the live message tail without rescanning
/// the entire history on every call, so this caches that sum next to a dirty
/// flag. The value and the flag must always move together: previously they were
/// two independent `CompactionManager` fields, and a code path that updated one
/// without the other silently corrupted token accounting. Keeping the raw
/// fields private and forcing every mutation through these named operations
/// makes that class of bug unrepresentable.
#[derive(Debug, Clone, Default)]
struct ActiveCharEstimate {
    chars: usize,
    dirty: bool,
}

impl ActiveCharEstimate {
    /// The currently cached character count. Only trustworthy when not dirty;
    /// readers must consult [`Self::is_dirty`] (and any external invariants)
    /// before relying on it.
    fn value(&self) -> usize {
        self.chars
    }

    /// Whether the cached value is stale and must be recomputed from history.
    fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Mark the cached value stale so the next read recomputes from history.
    fn invalidate(&mut self) {
        self.dirty = true;
    }

    /// Record an exact, freshly computed count as the trusted value.
    fn set_exact(&mut self, chars: usize) {
        self.chars = chars;
        self.dirty = false;
    }

    /// Extend a trusted count by a newly appended message's characters.
    ///
    /// Mirrors the append-only fast path: the prior value is assumed accurate,
    /// so the running sum stays trusted (dirty cleared).
    fn append_exact(&mut self, chars: usize) {
        self.chars = self.chars.saturating_add(chars);
        self.dirty = false;
    }

    /// Reset to zero after a restore/clamp. Stays dirty when there may be active
    /// messages whose characters have not been measured yet.
    fn reset_pending(&mut self, maybe_has_active: bool) {
        self.chars = 0;
        self.dirty = maybe_has_active;
    }
}

/// Manages background compaction of conversation context.
///
/// Does NOT own message data. The caller owns the messages and passes
/// references into methods that need them. After compaction, the manager
/// records `compacted_count` — the number of leading messages that have
/// been summarized and should be skipped when building API payloads.
pub struct CompactionManager {
    /// Number of leading messages that have been compacted into the summary.
    /// When building API messages, skip the first `compacted_count` messages.
    compacted_count: usize,

    /// Active summary (if we've compacted before)
    active_summary: Option<Summary>,

    /// Rolling char estimate for the active (non-compacted) message suffix.
    ///
    /// In the common append-only case this is maintained incrementally, so token
    /// estimation does not need to rescan the entire active history every time.
    /// Bundled with its own dirty flag so the value and staleness can never
    /// drift apart (see [`ActiveCharEstimate`]).
    active_chars: ActiveCharEstimate,

    /// Background compaction task handle
    pending_task: Option<JoinHandle<Result<CompactionResult>>>,

    /// User-facing trigger label for the currently running background compaction.
    pending_trigger: Option<String>,

    /// Turn index (relative to uncompacted messages) where pending compaction will cut off
    pending_cutoff: usize,

    /// Total turns seen (for tracking)
    total_turns: usize,

    /// When true, session restore/reseed has just loaded old history and
    /// compaction must stay disabled until a genuinely new message is added.
    suppress_compaction_until_new_message: bool,

    /// Token budget
    token_budget: usize,

    /// Model window before the operator cap, retained so removing/raising a cap
    /// can restore the budget without switching models.
    model_token_budget: usize,

    /// Set when the effective token budget *decreased* while a transcript was
    /// already in memory, recording the budget it came from.
    ///
    /// A shrink is qualitatively different from ordinary context growth: the
    /// transcript was built under a larger window, so it is over budget before
    /// any threshold had a chance to fire, and the only action the critical
    /// path knows is to DROP. Remembering the shrink lets the next critical
    /// check summarize that span instead (see
    /// [`CompactionManager::summarize_after_budget_shrink`]).
    pending_shrink_from_budget: Option<usize>,

    /// Provider-reported input token usage from the latest request.
    /// Used to trigger compaction with real token counts instead of only heuristics.
    observed_input_tokens: Option<u64>,

    /// Upper bound on the char-based estimate, taken from the message view the
    /// transport will actually send.
    ///
    /// `apply_tool_result_clearing` runs AFTER the threshold decision and swaps
    /// old tool results and images for short placeholders, so the estimate can
    /// describe a request larger than the one that goes out (2026-12-03:
    /// estimate 535,184 against a provider-reported 426,359). A lossy transform
    /// can only shrink the request, so clamping is the safe direction: it can
    /// never talk the manager out of a compaction the history needs, only stop
    /// it counting bytes the provider never sees.
    estimate_ceiling: Option<usize>,

    /// Last compaction event (if any)
    last_compaction: Option<CompactionEvent>,

    /// Which summarizer produced the active summary (custom/native/builtin).
    /// Set when a background result is applied; carried into persisted state
    /// so external tools can audit or rebuild it.
    applied_summarizer: Option<String>,

    /// Trigger label of the compaction that produced the active summary.
    applied_trigger: Option<String>,

    /// How many compaction summaries the gate has refused.
    ///
    /// A refusal is not a failure of the session — it is the gate refusing to
    /// store a summary it cannot trust, with the messages kept intact. This
    /// counter makes the refusals COUNTABLE, so "the gate fired" is a fact
    /// rather than a suspicion.
    summary_refusals: usize,
    /// How many corrective retries were attempted because a first draft was
    /// `TooLong`.
    summary_retries: usize,
    /// How many summaries were stored despite still exceeding the ceiling
    /// after the corrective retry (the ceiling is a TARGET, not a cliff).
    summary_over_ceiling: usize,

    /// The effective token count at the moment of the last refusal.
    ///
    /// While the context has not grown past this mark, no new compaction is
    /// started. Without it, a refused summary in the reactive path would
    /// re-fire on every following turn — the context is unchanged (the
    /// messages were kept), so the threshold is still crossed, and the model
    /// would be asked to summarize the same span again and again.
    ///
    /// The retry is deferred, not cancelled: as soon as the context grows
    /// past the mark (i.e. new messages arrived), compaction may start again.
    summary_refusal_marker: Option<u64>,
    /// Standing constraints a new summary dropped and the deterministic
    /// carry-forward had to re-instate (T14 P1, 2026-10-25). Countable, so
    /// "constraints decayed" is a measurement rather than a fear.
    constraints_reinstated: usize,
    /// What the last deterministic per-section merge did (T14 P1 / CURATOR-1):
    /// the `curator::MergeMode` label, or `disabled` when the flag is off.
    last_merge_mode: Option<String>,
    /// Counters from that merge. `None` when the flag is off or no merge ran.
    last_merge_stats: Option<jcode_compaction_core::curator::MergeStats>,
    /// Per-manager override for the merge flag. `None` uses the environment
    /// flag; tests and a future config wiring set it explicitly.
    section_merge_override: Option<bool>,

    // ── Mode & strategy ────────────────────────────────────────────────────
    /// Active compaction mode (set from config at construction)
    mode: crate::config::CompactionMode,

    /// Config snapshot for mode-specific parameters
    compaction_config: crate::config::CompactionConfig,

    // ── Proactive mode state ───────────────────────────────────────────────
    /// Rolling window of observed token counts, one entry per turn snapshot.
    /// Used to compute EWMA growth rate for proactive compaction.
    token_history: VecDeque<u64>,

    /// Total turns elapsed since the last successful compaction.
    /// Used as a cooldown anti-signal.
    turns_since_last_compact: usize,

    // ── Semantic mode state ────────────────────────────────────────────────
    /// Per-turn embedding snapshots for topic-shift detection.
    /// Each entry is the L2-normalized embedding of the last assistant message
    /// of that turn (truncated to EMBED_MAX_CHARS_PER_MSG for speed).
    embedding_history: VecDeque<Vec<f32>>,

    /// Local cache for semantic compaction embeddings keyed by truncated-text hash.
    /// Stores both successful embeddings and failed lookups (`None`) so repeated
    /// semantic scans do not redo the same work.
    semantic_embed_cache: HashMap<u64, (Option<Vec<f32>>, u64)>,

    /// Monotonic recency counter for the semantic embedding cache LRU.
    semantic_embed_cache_counter: u64,

    /// True for spawned child sessions (swarm workers, subagents, hook agents).
    ///
    /// A worker inherits the operator's `[compaction] max_context_tokens` cap,
    /// which exists to bound interactive-session spend. Research workers are
    /// the opposite case: they need the model's whole window, so
    /// `max_context_tokens_swarm` overrides the cap for them. The flag lives on
    /// the manager because the cap is applied wherever the budget is set, not
    /// where the session is built.
    swarm_worker: bool,
}

/// Whether the deterministic per-section merge is armed (T14 P1 / CURATOR-1).
///
/// `JCODE_COMPACTION_SECTION_MERGE` (default OFF). The intended permanent home
/// is a `[compaction] anchored_section_merge` config field; that type lives
/// outside this lane's file claim, so the environment flag is the in-scope
/// switch and the config field is a coordinator follow-up.
pub(crate) fn section_merge_enabled() -> bool {
    match std::env::var("JCODE_COMPACTION_SECTION_MERGE") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    }
}

/// The deterministic per-section merge decision for one accepted summary
/// (T14 P1 / CURATOR-1).
///
/// Split out of the apply site so the OFF contract is testable in one place:
/// `enabled == false` returns `new_summary` byte-identically, with no stats and
/// no parser involvement. When ON, the previous summary is stripped of its
/// machine-made appendices first (verbatim excerpts, re-entry index, user
/// decisions, anchor block): those are re-attached by their own modules after
/// this merge and must not be carried as model text.
///
/// Returns `(text, stats, mode)` where `mode` is `"disabled"` or the
/// `curator::MergeMode` label, so a `CompactionEvent` can trend A/B.
pub(crate) fn section_merge_choice(
    enabled: bool,
    previous_summary: Option<&str>,
    new_summary: &str,
    max_chars: usize,
) -> (
    String,
    Option<jcode_compaction_core::curator::MergeStats>,
    String,
) {
    if !enabled {
        return (new_summary.to_string(), None, "disabled".to_string());
    }
    let stripped_previous = previous_summary.map(|previous| {
        let without_generated = crate::compaction_excerpts::strip_generated_sections(previous);
        crate::compaction_anchors::strip_anchors(without_generated)
            .trim_end()
            .to_string()
    });
    let outcome = jcode_compaction_core::curator::merge_summary_text(
        stripped_previous.as_deref(),
        new_summary,
        max_chars,
    );
    (
        outcome.text,
        Some(outcome.stats),
        outcome.mode.as_str().to_string(),
    )
}

impl CompactionManager {
    pub fn new() -> Self {
        let cfg = crate::config::config().compaction.clone();
        let mode = cfg.mode.clone();
        Self {
            compacted_count: 0,
            active_summary: None,
            active_chars: ActiveCharEstimate::default(),
            pending_task: None,
            pending_trigger: None,
            pending_cutoff: 0,
            total_turns: 0,
            suppress_compaction_until_new_message: false,
            // A fresh manager starts interactive; `set_swarm_worker` re-derives
            // this for spawned child sessions.
            token_budget: Self::capped_budget(&cfg, DEFAULT_TOKEN_BUDGET, false),
            model_token_budget: DEFAULT_TOKEN_BUDGET,
            pending_shrink_from_budget: None,
            observed_input_tokens: None,
            estimate_ceiling: None,
            last_compaction: None,
            applied_summarizer: None,
            applied_trigger: None,
            summary_refusals: 0,
            summary_retries: 0,
            summary_over_ceiling: 0,
            summary_refusal_marker: None,
            constraints_reinstated: 0,
            last_merge_mode: None,
            last_merge_stats: None,
            section_merge_override: None,
            mode,
            compaction_config: cfg,
            token_history: VecDeque::with_capacity(TOKEN_HISTORY_WINDOW + 1),
            turns_since_last_compact: 0,
            embedding_history: VecDeque::with_capacity(EMBEDDING_HISTORY_WINDOW + 1),
            semantic_embed_cache: HashMap::with_capacity(SEMANTIC_EMBED_CACHE_CAPACITY),
            semantic_embed_cache_counter: 0,
            swarm_worker: false,
        }
    }

    /// Reset all compaction state
    pub fn reset(&mut self) {
        // The worker role is a property of the session, not of compaction
        // state: a reset (session restore, model switch) must not silently
        // re-apply the operator cap to a worker.
        let swarm_worker = self.swarm_worker;
        *self = Self::new();
        if swarm_worker {
            self.set_swarm_worker(true);
        }
    }

    /// Mark this manager as belonging to a spawned child session.
    ///
    /// Safe to call before or after the budget is set; it re-derives the cap so
    /// the role takes effect immediately.
    pub fn set_swarm_worker(&mut self, swarm_worker: bool) {
        self.swarm_worker = swarm_worker;
        self.refresh_context_cap();
    }

    /// Whether this manager is running on a swarm lane (worker) budget.
    ///
    /// The role comes from `Session::is_swarm_worker`, never from a session
    /// having a parent: forks record a parent too.
    pub fn is_swarm_worker(&self) -> bool {
        self.swarm_worker
    }

    pub fn with_budget(mut self, budget: usize) -> Self {
        self.set_budget(budget);
        self
    }

    /// Enable or disable the deterministic per-section summary merge (T14 P1 /
    /// CURATOR-1) for this manager. Default OFF; `None` follows the
    /// `JCODE_COMPACTION_SECTION_MERGE` environment flag. This builder exists so
    /// tests can arm the merge without a process-wide environment write.
    pub fn with_section_merge(mut self, enabled: bool) -> Self {
        self.section_merge_override = Some(enabled);
        self
    }

    /// Update the token budget (e.g., when model changes)
    pub fn set_budget(&mut self, budget: usize) {
        self.model_token_budget = budget;
        self.refresh_context_cap();
    }

    fn refresh_context_cap(&mut self) {
        let live = crate::config::config().compaction.clone();
        self.compaction_config.max_context_tokens = live.max_context_tokens;
        self.compaction_config.max_context_tokens_swarm = live.max_context_tokens_swarm;
        let previous_budget = self.token_budget;
        self.token_budget =
            Self::capped_budget(&self.compaction_config, self.model_token_budget, self.swarm_worker);
        self.record_budget_shrink(previous_budget);
    }

    /// Remember a budget decrease so the next critical check summarizes rather
    /// than drops. The `total_turns > 0` guard keeps a fresh manager's initial
    /// budget from registering as a shrink — there is no transcript to lose, so
    /// the rescue must not fire (and must not block) on an empty session.
    fn record_budget_shrink(&mut self, previous_budget: usize) {
        if self.token_budget >= previous_budget || self.total_turns == 0 {
            return;
        }

        crate::logging::warn(&format!(
            "[compaction/budget-shrink] token budget shrank {} -> {} with an existing transcript ({} turns, {} already compacted) — the next critical check will summarize before dropping",
            previous_budget,
            self.token_budget,
            self.total_turns,
            self.compacted_count,
        ));
        self.pending_shrink_from_budget = Some(previous_budget);
    }

    /// Apply `[compaction] max_context_tokens` so a large-window model cannot
    /// push per-turn context past the operator's chosen ceiling.
    ///
    /// Spawned child sessions use `max_context_tokens_swarm` when it is set, so
    /// a research worker can keep its full model window without the operator
    /// having to raise the ceiling for every interactive session too.
    fn capped_budget(
        cfg: &crate::config::CompactionConfig,
        budget: usize,
        swarm_worker: bool,
    ) -> usize {
        let cap = if swarm_worker {
            cfg.max_context_tokens_swarm
                .unwrap_or(cfg.max_context_tokens)
        } else {
            cfg.max_context_tokens
        };
        if cap > 0 {
            budget.min(cap)
        } else {
            budget
        }
    }

    /// Get current token budget
    pub fn token_budget(&self) -> usize {
        self.token_budget
    }

    /// Notify the manager that a message was added.
    ///
    /// Legacy callers that do not provide the message content keep turn counts
    /// correct, but mark the rolling char estimate dirty so the next token
    /// estimate will resync from the provided history slice.
    pub fn notify_message_added(&mut self) {
        self.total_turns += 1;
        self.suppress_compaction_until_new_message = false;
        self.active_chars.invalidate();
    }

    /// Notify the manager that a message was added and update the rolling char
    /// estimate incrementally.
    pub fn notify_message_added_with(&mut self, message: &Message) {
        self.notify_message_added_blocks(&message.content);
    }

    pub fn notify_message_added_blocks(&mut self, content: &[ContentBlock]) {
        self.total_turns += 1;
        self.suppress_compaction_until_new_message = false;
        self.active_chars.append_exact(content_char_count(content));
    }

    /// Backward-compatible alias for `notify_message_added`.
    /// Accepts (and ignores) the message — callers that haven't been
    /// updated yet can still call `add_message(msg)`.
    pub fn add_message(&mut self, message: Message) {
        self.notify_message_added_with(&message);
    }

    /// Seed the manager from already-existing history that was restored from
    /// disk or otherwise replayed into memory.
    ///
    /// This updates turn counts but deliberately suppresses compaction until a
    /// genuinely new message is added after the restore. Restoring history must
    /// not itself trigger compaction.
    pub fn seed_restored_messages(&mut self, count: usize) {
        self.total_turns = count;
        self.suppress_compaction_until_new_message = count > 0;
        self.active_chars.reset_pending(count > 0);
    }

    /// Seed the manager from already-existing history with an exact rolling char
    /// estimate for the active suffix.
    pub fn seed_restored_messages_with(&mut self, all_messages: &[Message]) {
        self.total_turns = all_messages.len();
        self.suppress_compaction_until_new_message = !all_messages.is_empty();
        self.active_chars
            .set_exact(all_messages.iter().map(message_char_count).sum());
    }

    pub fn seed_restored_stored_messages_with(
        &mut self,
        all_messages: &[crate::session::StoredMessage],
    ) {
        self.total_turns = all_messages.len();
        self.suppress_compaction_until_new_message = !all_messages.is_empty();
        self.active_chars.set_exact(
            all_messages
                .iter()
                .map(|message| content_char_count(&message.content))
                .sum(),
        );
    }

    /// Restore a previously persisted compacted view.
    pub fn restore_persisted_state(
        &mut self,
        state: &crate::session::StoredCompactionState,
        total_messages: usize,
    ) {
        self.pending_task = None;
        self.pending_trigger = None;
        self.pending_cutoff = 0;
        self.observed_input_tokens = None;
        self.last_compaction = None;
        self.token_history.clear();
        self.turns_since_last_compact = 0;
        self.embedding_history.clear();
        self.semantic_embed_cache.clear();
        self.semantic_embed_cache_counter = 0;
        self.total_turns = total_messages;
        self.compacted_count = state.compacted_count.min(total_messages);
        self.active_chars
            .reset_pending(total_messages > self.compacted_count);
        self.active_summary = Some(Summary {
            text: state.summary_text.clone(),
            openai_encrypted_content: state.openai_encrypted_content.clone(),
            covers_up_to_turn: state.covers_up_to_turn,
            original_turn_count: state.original_turn_count,
        });
        self.applied_trigger = state.trigger.clone();
        self.applied_summarizer = state.summarizer.clone();
        self.suppress_compaction_until_new_message = total_messages > 0;
    }

    /// Restore persisted compaction state and compute the active-suffix char
    /// estimate from the provided full message list.
    pub fn restore_persisted_state_with(
        &mut self,
        state: &crate::session::StoredCompactionState,
        all_messages: &[Message],
    ) {
        self.restore_persisted_state(state, all_messages.len());
        self.active_chars.set_exact(
            self.active_messages(all_messages)
                .iter()
                .map(message_char_count)
                .sum(),
        );
    }

    pub fn restore_persisted_stored_state_with(
        &mut self,
        state: &crate::session::StoredCompactionState,
        all_messages: &[crate::session::StoredMessage],
    ) {
        self.restore_persisted_state(state, all_messages.len());
        let start = self.compacted_count.min(all_messages.len());
        self.active_chars.set_exact(
            all_messages[start..]
                .iter()
                .map(|message| content_char_count(&message.content))
                .sum(),
        );
    }

    /// Export the currently active compacted view for persistence.
    pub fn persisted_state(&self) -> Option<crate::session::StoredCompactionState> {
        self.active_summary
            .as_ref()
            .map(|summary| crate::session::StoredCompactionState {
                summary_text: summary.text.clone(),
                openai_encrypted_content: summary.openai_encrypted_content.clone(),
                covers_up_to_turn: summary.covers_up_to_turn,
                original_turn_count: summary.original_turn_count,
                compacted_count: self.compacted_count,
                trigger: self.applied_trigger.clone(),
                summarizer: self.applied_summarizer.clone(),
                mode: Some(self.mode_trigger_label().to_string()),
            })
    }

    /// Drop provider-native OpenAI compaction state when it can no longer be
    /// replayed within OpenAI's per-string request limit. The compacted prefix
    /// remains compacted, but future requests use a small text fallback instead
    /// of bricking the session with an oversized `encrypted_content` field.
    pub fn discard_oversized_openai_native_compaction(&mut self) -> bool {
        let Some(summary) = self.active_summary.as_mut() else {
            return false;
        };
        let Some(encrypted_content) = summary.openai_encrypted_content.as_ref() else {
            return false;
        };
        if openai_encrypted_content_is_sendable(encrypted_content) {
            return false;
        }

        let encrypted_content_len = encrypted_content.len();
        crate::logging::warn(&format!(
            "[compaction] Discarding oversized OpenAI native compaction payload ({} chars)",
            encrypted_content_len,
        ));
        summary.openai_encrypted_content = None;
        // The notice does NOT go into the summary. It describes the payload that was
        // dropped, not the span; storing it here made 42 of 220 stored records a notice
        // instead of a summary (model-lab handoff §6). The discard is reported by this
        // warn, and a span with no text summary renders as "no summary available" rather
        // than as prose that looks like one.
        self.observed_input_tokens = None;
        true
    }

    // ── Token snapshot (proactive mode) ────────────────────────────────────

    /// Record the observed token count after a completed turn.
    ///
    /// Called by the agent after `update_compaction_usage_from_stream`.
    /// Pushes the value into the rolling history window used by the proactive
    /// and semantic modes. Also increments the cooldown counter.
    pub fn push_token_snapshot(&mut self, tokens: u64) {
        self.token_history.push_back(tokens);
        if self.token_history.len() > TOKEN_HISTORY_WINDOW {
            self.token_history.pop_front();
        }
        self.turns_since_last_compact += 1;
    }

    /// Record an embedding snapshot for the current turn (semantic mode).
    ///
    /// `text` should be a short representation of the turn's assistant output
    /// (first EMBED_MAX_CHARS_PER_MSG chars). Silently skipped if the
    /// embedding model is unavailable.
    pub fn push_embedding_snapshot(&mut self, text: &str) {
        let snippet: String = text.chars().take(EMBED_MAX_CHARS_PER_MSG).collect();
        if let Some(emb) = self.cached_semantic_embedding(&snippet) {
            self.embedding_history.push_back(emb);
            if self.embedding_history.len() > EMBEDDING_HISTORY_WINDOW {
                self.embedding_history.pop_front();
            }
        }
    }

    // ── Anti-signal guard (shared by proactive + semantic) ──────────────────

    /// Returns `true` when any anti-signal fires and we should NOT compact
    /// proactively right now.
    ///
    /// Anti-signals are universal guards applied before the mode-specific
    /// trigger logic. They prevent wasted work and respect user intent.
    fn anti_signals_block(&self, all_messages: &[Message]) -> bool {
        let cfg = &self.compaction_config;

        // 1. Already compacting — never double-trigger.
        if self.pending_task.is_some() {
            return true;
        }

        // 2. Either the percentage or absolute token floor permits prediction.
        let usage = self.context_usage_with(all_messages);
        let token_floor_reached = cfg.proactive_floor_tokens > 0
            && self.effective_token_count_with(all_messages) >= cfg.proactive_floor_tokens;
        if usage < cfg.proactive_floor && !token_floor_reached {
            return true;
        }

        // 3. Not enough token history to project from.
        if self.token_history.len() < cfg.min_samples {
            return true;
        }

        // 4. Growth has stalled: last stall_window snapshots show no increase.
        //    If tokens haven't grown, there's no urgency.
        if self.token_history.len() >= cfg.stall_window {
            let recent: Vec<u64> = self
                .token_history
                .iter()
                .rev()
                .take(cfg.stall_window)
                .cloned()
                .collect();
            let oldest = recent[recent.len() - 1];
            let newest = recent[0];
            if newest <= oldest {
                return true;
            }
        }

        // 5. Cooldown: too soon after the last compaction.
        self.turns_since_last_compact < cfg.min_turns_between_compactions
    }

    // ── Proactive mode trigger ──────────────────────────────────────────────

    /// Returns `true` if the proactive strategy thinks we should compact now.
    ///
    /// Uses an EWMA over the token history to project forward `lookahead_turns`
    /// turns. If the projected token count would exceed the 80% threshold,
    /// it's time to compact before we get there.
    fn should_compact_proactively(&self, all_messages: &[Message]) -> bool {
        if self.anti_signals_block(all_messages) {
            return false;
        }

        let cfg = &self.compaction_config;
        let budget = self.token_budget as f64;
        let threshold = COMPACTION_THRESHOLD as f64 * budget;

        // Compute EWMA of per-turn token deltas.
        // We need at least 2 snapshots to get a delta.
        let snapshots: Vec<u64> = self.token_history.iter().cloned().collect();
        if snapshots.len() < 2 {
            return false;
        }

        let alpha = cfg.ewma_alpha as f64;
        let mut ewma_delta: f64 = (snapshots[1] as f64) - (snapshots[0] as f64);
        ewma_delta = ewma_delta.max(0.0);
        for i in 2..snapshots.len() {
            let delta = ((snapshots[i] as f64) - (snapshots[i - 1] as f64)).max(0.0);
            ewma_delta = alpha * delta + (1.0 - alpha) * ewma_delta;
        }
        let Some(current) = snapshots.last().copied().map(|value| value as f64) else {
            return false;
        };
        let projected = current + ewma_delta * cfg.lookahead_turns as f64;

        crate::logging::info(&format!(
            "[compaction/proactive] current={:.0} ewma_delta={:.1}/turn projected@{}turns={:.0} threshold={:.0}",
            current, ewma_delta, cfg.lookahead_turns, projected, threshold
        ));

        projected >= threshold
    }

    // ── Semantic mode trigger ───────────────────────────────────────────────

    /// Returns `true` if the semantic strategy detects a topic shift or
    /// predicts we should compact now.
    ///
    /// Topic-shift detection: compares the mean embedding of the oldest half
    /// of the history window against the newest half. A low cosine similarity
    /// between the two clusters indicates a topic boundary was crossed —
    /// the previous topic is complete and safe to summarize.
    ///
    /// Falls back to proactive logic if embeddings are unavailable.
    fn should_compact_semantic(&self, all_messages: &[Message]) -> bool {
        if self.anti_signals_block(all_messages) {
            return false;
        }

        // Need enough embedding history to split into two halves.
        let history_len = self.embedding_history.len();
        if history_len < 4 {
            // Fall back to proactive trigger.
            return self.should_compact_proactively(all_messages);
        }

        let cfg = &self.compaction_config;
        let half = history_len / 2;

        let old_embeddings: Vec<&Vec<f32>> = self.embedding_history.iter().take(half).collect();
        let new_embeddings: Vec<&Vec<f32>> = self.embedding_history.iter().skip(half).collect();

        let dim = old_embeddings[0].len();

        // Compute mean embedding for each half.
        let mean_old = mean_embedding(&old_embeddings, dim);
        let mean_new = mean_embedding(&new_embeddings, dim);

        let similarity = crate::embedding::cosine_similarity(&mean_old, &mean_new);

        crate::logging::info(&format!(
            "[compaction/semantic] topic similarity (old vs new half) = {:.3} (threshold={:.2})",
            similarity, cfg.topic_shift_threshold
        ));

        if similarity < cfg.topic_shift_threshold {
            crate::logging::info(
                "[compaction/semantic] Topic shift detected — triggering proactive compaction",
            );
            return true;
        }

        // No topic shift — still fall back to proactive growth check.
        self.should_compact_proactively(all_messages)
    }

    /// Build a relevance-scored keep set for semantic compaction.
    ///
    /// Embeds the last `goal_window_turns` messages to represent the current
    /// goal, then scores all active messages by cosine similarity. Returns the
    /// cutoff index: messages before the cutoff will be summarized, messages at
    /// or after are kept verbatim.
    ///
    /// Messages above `relevance_keep_threshold` anywhere in the history are
    /// pulled out of the summarize set. Falls back to the standard recency
    /// cutoff if embeddings fail.
    fn semantic_cutoff(&mut self, active: &[Message]) -> usize {
        let goal_window_turns = self.compaction_config.goal_window_turns;
        let relevance_keep_threshold = self.compaction_config.relevance_keep_threshold;
        let standard_cutoff = active.len().saturating_sub(RECENT_TURNS_TO_KEEP);
        if standard_cutoff == 0 {
            return 0;
        }

        // Build goal text from recent turns.
        let goal_turns = goal_window_turns.min(active.len());
        let goal_text = semantic_goal_text(&active[active.len() - goal_turns..]);

        if goal_text.is_empty() {
            return standard_cutoff;
        }

        let goal_emb = match self.cached_semantic_embedding(&goal_text) {
            Some(embedding) => embedding,
            None => return standard_cutoff,
        };

        // Score each candidate message (those before standard_cutoff).
        let mut high_relevance_count = 0usize;
        let mut earliest_high_relevance = standard_cutoff;

        for (idx, msg) in active[..standard_cutoff].iter().enumerate() {
            let text = semantic_message_text(msg);

            if text.is_empty() {
                continue;
            }

            if let Some(embedding) = self.cached_semantic_embedding(&text) {
                let sim = crate::embedding::cosine_similarity(&goal_emb, &embedding);
                if sim >= relevance_keep_threshold {
                    high_relevance_count += 1;
                    earliest_high_relevance = earliest_high_relevance.min(idx);
                }
            }
        }

        if high_relevance_count == 0 {
            return standard_cutoff;
        }

        // Find the latest high-relevance message before standard_cutoff.
        // We can't have gaps in the summarized range (tool call integrity),
        // so we move the cutoff up to just before the earliest high-relevance
        // message in the tail of the compaction range.
        let adjusted_cutoff = earliest_high_relevance;

        // Ensure we actually compact something meaningful.
        if adjusted_cutoff < 2 {
            return standard_cutoff;
        }

        crate::logging::info(&format!(
            "[compaction/semantic] relevance scoring: {} high-relevance msgs kept, cutoff {} -> {}",
            high_relevance_count, standard_cutoff, adjusted_cutoff
        ));

        adjusted_cutoff
    }

    /// Get the active (uncompacted) messages from a full message list.
    /// Skips the first `compacted_count` messages.
    fn active_messages<'a>(&self, all_messages: &'a [Message]) -> &'a [Message] {
        // If session restore/replay leaves the manager with bookkeeping from a
        // longer message vector, never fall back to the full transcript. That
        // makes already-compacted messages active again and can drive repeated
        // emergency compaction loops. Clamp to the end instead: all available
        // messages are covered by the summary until new turns arrive.
        let start = self.compacted_count.min(all_messages.len());
        &all_messages[start..]
    }

    fn clamp_compacted_count_to_messages(
        &mut self,
        all_messages: &[Message],
        reason: &str,
    ) -> bool {
        // Some backward-compatible call paths intentionally poll/apply without
        // caller-owned message history. An empty slice there means "unknown",
        // not necessarily an empty transcript, so do not treat it as an
        // authoritative upper bound.
        if all_messages.is_empty() {
            return false;
        }
        if self.compacted_count <= all_messages.len() {
            return false;
        }

        crate::logging::warn(&format!(
            "[compaction/invariant] compacted_count_exceeded_messages reason={} compacted_count={} messages_len={} total_turns={} has_summary={} summary_chars={} observed_input_tokens={:?}",
            reason,
            self.compacted_count,
            all_messages.len(),
            self.total_turns,
            self.active_summary.is_some(),
            self.summary_chars(),
            self.observed_input_tokens,
        ));
        self.compacted_count = all_messages.len();
        self.active_chars.set_exact(0);
        true
    }

    fn log_compaction_state(&self, phase: &str, trigger: &str, all_messages: &[Message]) {
        let active_len = self.active_messages(all_messages).len();
        crate::logging::info(&format!(
            "[compaction/state] phase={} trigger={} messages_len={} active_messages={} compacted_count={} total_turns={} token_budget={} token_estimate={} effective_tokens={} observed_input_tokens={:?} has_summary={} summary_chars={} pending_cutoff={} is_compacting={}",
            phase,
            trigger,
            all_messages.len(),
            active_len,
            self.compacted_count,
            self.total_turns,
            self.token_budget,
            self.token_estimate_with(all_messages),
            self.effective_token_count_with(all_messages),
            self.observed_input_tokens,
            self.active_summary.is_some(),
            self.summary_chars(),
            self.pending_cutoff,
            self.pending_task.is_some(),
        ));
    }

    fn log_compaction_outcome(&self, outcome: CompactionOutcomeLog<'_>) {
        let tokens_saved = outcome.pre_tokens.saturating_sub(outcome.post_tokens);
        let grew = outcome.post_tokens > outcome.pre_tokens;
        let level = if grew { "warn" } else { "info" };
        let line = format!(
            "[compaction/outcome] level={} trigger={} duration_ms={} pre_tokens={} post_tokens={} tokens_saved={} grew={} messages_len={} active_messages={} compacted_count={} total_turns={} messages_compacted={} messages_dropped={} summary_chars={} observed_input_tokens={:?}",
            level,
            outcome.trigger,
            outcome.duration_ms,
            outcome.pre_tokens,
            outcome.post_tokens,
            tokens_saved,
            grew,
            outcome.all_messages.len(),
            self.active_messages(outcome.all_messages).len(),
            self.compacted_count,
            self.total_turns,
            outcome.messages_compacted,
            outcome.messages_dropped.unwrap_or(0),
            self.summary_chars(),
            self.observed_input_tokens,
        );
        if grew {
            crate::logging::warn(&line);
        } else {
            crate::logging::info(&line);
        }
    }

    fn active_message_chars_with(&self, all_messages: &[Message]) -> usize {
        // Recompute from history when the cache is stale, or when the
        // display-side turn estimate disagrees with the real active slice
        // length (the two can diverge across restore/clamp/compaction paths,
        // and trusting a mismatched cache is exactly what corrupts token
        // accounting).
        if self.active_chars.is_dirty()
            || self.active_messages_count() != self.active_messages(all_messages).len()
        {
            self.active_messages(all_messages)
                .iter()
                .map(message_char_count)
                .sum()
        } else {
            self.active_chars.value()
        }
    }

    /// Get current token estimate using the caller's message list
    pub fn token_estimate_with(&self, all_messages: &[Message]) -> usize {
        let estimate = estimate_compaction_tokens(
            self.active_summary.as_ref(),
            self.active_message_chars_with(all_messages),
            self.token_budget,
        );
        match self.estimate_ceiling {
            Some(ceiling) => estimate.min(ceiling),
            None => estimate,
        }
    }

    /// Bound the estimate by the message view the transport will send.
    ///
    /// `None` clears the bound (the caller is not applying a lossy transform
    /// this turn). See [`CompactionManager::estimate_ceiling`].
    pub fn set_estimate_view(&mut self, wire_messages: Option<&[Message]>) {
        self.estimate_ceiling = wire_messages.map(|view| self.active_message_chars_with(view));
    }

    /// Get current token estimate (backward compat — uses 0 messages, only summary + observed)
    pub fn token_estimate(&self) -> usize {
        estimate_compaction_tokens(self.active_summary.as_ref(), 0, self.token_budget)
    }

    /// Store provider-reported input token usage for compaction decisions.
    pub fn update_observed_input_tokens(&mut self, tokens: u64) {
        self.observed_input_tokens = Some(tokens);
    }

    /// Best-effort current token count using the caller's messages.
    pub fn effective_token_count_with(&self, all_messages: &[Message]) -> usize {
        let estimate = self.token_estimate_with(all_messages);
        let observed = self
            .observed_input_tokens
            .and_then(|tokens| usize::try_from(tokens).ok())
            .unwrap_or(0);
        estimate.max(observed)
    }

    /// Best-effort token count without message data (uses only observed tokens)
    pub fn effective_token_count(&self) -> usize {
        let estimate = self.token_estimate();
        let observed = self
            .observed_input_tokens
            .and_then(|tokens| usize::try_from(tokens).ok())
            .unwrap_or(0);
        estimate.max(observed)
    }

    /// Get current context usage as percentage (using caller's messages)
    pub fn context_usage_with(&self, all_messages: &[Message]) -> f32 {
        self.effective_token_count_with(all_messages) as f32 / self.token_budget as f32
    }

    /// Get current context usage (without messages, uses observed tokens only)
    pub fn context_usage(&self) -> f32 {
        self.effective_token_count() as f32 / self.token_budget as f32
    }

    /// Handle a summary the gate refused.
    ///
    /// The refusal is LOUD — a `warn` line, a runtime-memory-log event, and a
    /// counter — because the whole point of the gate is that a bad summary
    /// used to pass through SILENTLY. A quiet refusal would be a different
    /// bug.
    ///
    /// It also does NOT lose anything: the summary is not stored and
    /// `compacted_count` is not advanced, so the messages the summary would
    /// have covered remain in the model's context. The context simply does
    /// not shrink, and the emergency path still handles a genuine overflow.
    fn refuse_compaction_summary(
        &mut self,
        check: &crate::evidence_fluent::CompactionSummaryCheck,
        result: &CompactionResult,
        trigger: &str,
        context_tokens: u64,
    ) {
        self.summary_refusals = self.summary_refusals.saturating_add(1);
        // Mark the current context size so the next compaction is deferred
        // until the context has actually grown. Without this, the reactive
        // path would re-ask for the same summary on every following turn,
        // because the context did not shrink.
        //
        // 2026-10-25 (audit F2): this used `effective_token_count_with(&[])` —
        // an EMPTY message list — which returns `max(0, observed_input_tokens)`.
        // Whenever no provider usage had been observed yet (the normal case
        // outside a provider round-trip) the marker was 0, so the deferral gate
        // `count <= marker` was false on the very next turn and the reactive
        // path re-asked and re-refused, burning one model call per turn — the
        // exact behaviour the marker exists to prevent. The caller now passes
        // the context size it actually measured (`pre_tokens`).
        self.summary_refusal_marker = Some(context_tokens);

        let kept = self.pending_cutoff;
        crate::logging::warn(&format!(
            "[compaction] Refused a summary from the {} summarizer (trigger={}, {}) — the summary was NOT stored and the {} message(s) it would have covered are KEPT in the context. summary_chars={}, span_chars={}, floor={}, refusals={}",
            result.summarizer,
            trigger,
            check.verdict,
            kept,
            result.summary_text.chars().count(),
            result.span_chars,
            check.floor,
            self.summary_refusals,
        ));
        crate::runtime_memory_log::emit_event(
            crate::runtime_memory_log::RuntimeMemoryLogEvent::new(
                "compaction_summary_refused",
                "compaction_summary_gate_refusal",
            )
            .with_detail(format!(
                "verdict={}, summarizer={}, trigger={}, summary_chars={}, span_chars={}, floor={}, messages_kept={}, refusals={}",
                check.verdict,
                result.summarizer,
                trigger,
                result.summary_text.chars().count(),
                result.span_chars,
                check.floor,
                kept,
                self.summary_refusals,
            ))
            .force_attribution(),
        );

        // Persist the refused text so a human can grep it later. The ordinary
        // log only carries counts (a 36 KB body in every warn is not
        // acceptable); the full body goes to a dedicated, bounded/rotated file.
        persist_refused_compaction_summary(check, result, trigger, kept, self.summary_refusals);
    }

    /// How many compaction summaries the gate has refused.
    pub fn summary_refusal_count(&self) -> usize {
        self.summary_refusals
    }

    /// How many summaries were stored despite still exceeding the ceiling
    /// after the corrective retry.
    pub fn summary_over_ceiling_count(&self) -> usize {
        self.summary_over_ceiling
    }

    /// How many corrective retries were attempted.
    pub fn summary_retry_count(&self) -> usize {
        self.summary_retries
    }

    /// How many standing constraints a new summary dropped and the
    /// carry-forward had to re-instate (T14 P1).
    pub fn constraint_reinstatement_count(&self) -> usize {
        self.constraints_reinstated
    }

    /// The outcome of the last deterministic per-section merge (T14 P1 /
    /// CURATOR-1): the mode label plus its counters, or `None` before any merge
    /// decision on this manager. Kept on the manager instead of
    /// `CompactionEvent` because the event's literal constructors include
    /// files outside this lane's claim; the follow-up is a five-line TUI
    /// constructor update plus the two fields.
    pub fn last_section_merge(
        &self,
    ) -> Option<(&str, Option<&jcode_compaction_core::curator::MergeStats>)> {
        self.last_merge_mode
            .as_deref()
            .map(|mode| (mode, self.last_merge_stats.as_ref()))
    }

    /// Check if we should start compaction
    pub fn should_compact_with(&self, all_messages: &[Message]) -> bool {
        use crate::config::CompactionMode;
        if self.suppress_compaction_until_new_message {
            return false;
        }
        let active = self.active_messages(all_messages);
        match self.mode {
            CompactionMode::Reactive => {
                // An explicitly uncapped worker uses the model-relative threshold,
                // not the fixed token trigger used by ordinary sessions.
                let uncapped_worker = self.swarm_worker
                    && self.compaction_config.max_context_tokens_swarm == Some(0);
                self.pending_task.is_none()
                    && (self.context_usage_with(all_messages)
                        >= self.compaction_config.reactive_threshold
                        || (!uncapped_worker
                            && self.compaction_config.reactive_threshold_tokens > 0
                            && self.effective_token_count_with(all_messages)
                                >= self.compaction_config.reactive_threshold_tokens))
                    && active.len() > RECENT_TURNS_TO_KEEP
            }
            CompactionMode::Proactive => {
                active.len() > RECENT_TURNS_TO_KEEP && self.should_compact_proactively(all_messages)
            }
            CompactionMode::Semantic => {
                active.len() > RECENT_TURNS_TO_KEEP && self.should_compact_semantic(all_messages)
            }
        }
    }

    /// Start background compaction if needed
    pub fn maybe_start_compaction_with(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
    ) {
        if !self.should_compact_with(all_messages) {
            return;
        }

        // A refused summary left the context UNCHANGED (the messages were
        // kept), so the threshold is still crossed. Asking for the same
        // summary again on every following turn would burn a model call per
        // turn and refuse again — so the retry is deferred until the context
        // has actually grown.
        if let Some(marker) = self.summary_refusal_marker
            && self.effective_token_count_with(all_messages) as u64 <= marker
        {
            return;
        }

        let active = self.active_messages(all_messages);

        // Calculate cutoff within active messages.
        // Semantic mode uses relevance scoring; other modes use recency.
        let mut cutoff = match self.mode {
            crate::config::CompactionMode::Semantic => self.semantic_cutoff(active),
            _ => active.len().saturating_sub(RECENT_TURNS_TO_KEEP),
        };
        if cutoff == 0 {
            return;
        }

        // Adjust cutoff to not split tool call/result pairs
        cutoff = safe_compaction_cutoff(active, cutoff);
        if cutoff == 0 {
            return;
        }

        // Snapshot messages to summarize (must clone for the async task)
        let messages_to_summarize: Vec<Message> = active[..cutoff].to_vec();
        let msg_count = messages_to_summarize.len();
        let existing_summary = self.active_summary.clone();
        let mode_label = self.mode_trigger_label().to_string();
        let estimated_tokens = self.effective_token_count_with(all_messages);
        crate::logging::info(&format!(
            "[TIMING] compaction_start: trigger={}, active_messages={}, cutoff={}, estimated_tokens={}, has_existing_summary={}",
            mode_label,
            active.len(),
            cutoff,
            estimated_tokens,
            existing_summary.is_some(),
        ));

        self.pending_cutoff = cutoff;
        self.pending_trigger = Some(mode_label.clone());

        // Spawn background task that notifies via Bus when done
        self.pending_task = crate::runtime_activity::spawn(async move {
            let start = std::time::Instant::now();
            let result = generate_compaction_artifact(
                provider,
                messages_to_summarize,
                existing_summary,
                &mode_label,
            )
            .await;
            let duration_ms = start.elapsed().as_millis() as u64;
            crate::logging::info(&format!(
                "Compaction ({}) finished in {:.2}s ({} messages summarized)",
                mode_label,
                duration_ms as f64 / 1000.0,
                msg_count,
            ));
            crate::bus::Bus::global().publish(crate::bus::BusEvent::CompactionFinished);
            result.map(|mut result| {
                result.duration_ms = duration_ms;
                result.summarized_messages = msg_count;
                result
            })
        });
    }

    /// Ensure context fits before an API call.
    ///
    /// Starts background compaction when the configured strategy triggers.
    /// Reactive defaults to 80% or 400K tokens, whichever comes first.
    /// If context is critically full
    /// (>=95%), also performs an immediate hard-compact (drops old messages) so
    /// the next API call doesn't fail with "prompt too long".
    pub fn ensure_context_fits(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
    ) -> CompactionAction {
        self.refresh_context_cap();
        // A budget shrink can strand an already-built transcript far above the
        // critical threshold on the very first call after the switch, where the
        // only response today would be an un-summarized drop. Rescue the span
        // with a real summary first, and let the emergency drop below handle
        // only whatever still cannot fit.
        if let Some(previous_budget) = self.pending_shrink_from_budget {
            self.pending_shrink_from_budget = None;
            match self.summarize_after_budget_shrink(
                all_messages,
                provider.clone(),
                previous_budget,
            ) {
                ShrinkRescueOutcome::SummaryApplied {
                    messages_summarized,
                    passes,
                    duration_ms,
                } => {
                    let post_usage = self.context_usage_with(all_messages);
                    crate::logging::info(&format!(
                        "[compaction/budget-shrink] summarized {} message(s) over {} pass(es) in {}ms after the {} -> {} shrink; context now at {:.1}%{}",
                        messages_summarized,
                        passes,
                        duration_ms,
                        previous_budget,
                        self.token_budget,
                        post_usage * 100.0,
                        if post_usage >= CRITICAL_THRESHOLD {
                            " — still over the critical threshold, dropping only the excess"
                        } else {
                            ""
                        },
                    ));
                    if post_usage < CRITICAL_THRESHOLD {
                        // The summary brought the transcript back under the line.
                        // Report it as a normal background-started action so
                        // callers keep their existing hooks and UI notices; the
                        // event itself carries the rescue trigger.
                        return CompactionAction::BackgroundStarted {
                            trigger: SHRINK_RESCUE_TRIGGER.to_string(),
                        };
                    }
                }
                ShrinkRescueOutcome::NotNeeded { reason } => {
                    crate::logging::info(&format!(
                        "[compaction/budget-shrink] no rescue needed ({reason})"
                    ));
                }
                ShrinkRescueOutcome::FellBack { reason } => {
                    crate::logging::error(&format!(
                        "[compaction/budget-shrink] FELL BACK to emergency drop without summarizing: {reason}"
                    ));
                }
            }
        }
        // If we're already critically full, hard-compact synchronously *before*
        // kicking off any background compaction. Starting a background task here
        // would only get aborted by the hard compact (its summary is computed
        // against the pre-hard-compact offsets), so skip the wasted work and the
        // risk of a stale `pending_cutoff` being applied later.
        let usage = self.context_usage_with(all_messages);
        if usage >= CRITICAL_THRESHOLD {
            if self.pending_task.is_some() {
                // Non-blocking: a single poll. If the in-flight summary has
                // finished, apply it now. Otherwise signal the caller that
                // compaction is in flight and the turn must be retried when the
                // summary lands — instead of blocking the UI thread or dropping
                // messages while a summary is still being generated. The TUI
                // event loop is the consumer of that signal (`turn.rs`
                // retry_after_compaction); anything else that ignores it sees
                // only "compaction in flight" and must not treat it as a drop.
                if self
                    .pending_task
                    .as_ref()
                    .map(|task| task.is_finished())
                    .unwrap_or(false)
                {
                    self.check_and_apply_compaction_with(all_messages);
                }
                let post_poll_usage = self.context_usage_with(all_messages);
                if post_poll_usage < CRITICAL_THRESHOLD {
                    // The in-flight summary cleared the critical threshold.
                    // Fall through to the soft path below so a fresh background
                    // compaction can start if still warranted; no drop needed.
                } else {
                    // Still critical and (or) still in flight: tell the caller to
                    // retry this turn once the summary lands. No messages are
                    // dropped here.
                    crate::logging::warn(&format!(
                        "[compaction] Context at {:.1}% with background compaction in flight — signalling retry (compaction in flight) instead of blocking or dropping",
                        post_poll_usage * 100.0,
                    ));
                    return CompactionAction::BackgroundStarted {
                        trigger: self
                            .pending_trigger
                            .clone()
                            .unwrap_or_else(|| "compaction_in_flight".to_string()),
                    };
                }
            } else {
                crate::logging::warn(&format!(
                    "[compaction] Context at {:.1}% (critical threshold {:.0}%) — performing synchronous hard compact",
                    usage * 100.0,
                    CRITICAL_THRESHOLD * 100.0,
                ));
                if let Some(action) =
                    self.rescue_then_drop_at_critical(all_messages, provider.clone())
                {
                    return action;
                }
                match self.hard_compact_with(all_messages) {
                    Ok(dropped) => {
                        let post_usage = self.context_usage_with(all_messages);
                        crate::logging::info(&format!(
                            "[compaction] Hard compact dropped {} messages, context now at {:.1}%",
                            dropped,
                            post_usage * 100.0,
                        ));
                        return CompactionAction::HardCompacted(dropped);
                    }
                    Err(reason) => {
                        crate::logging::error(&format!(
                            "[compaction] Hard compact failed at critical threshold: {}",
                            reason
                        ));
                    }
                }
            }
        }

        let was_compacting = self.is_compacting();
        self.maybe_start_compaction_with(all_messages, provider);
        let bg_started = !was_compacting && self.is_compacting();

        if bg_started {
            CompactionAction::BackgroundStarted {
                trigger: self
                    .pending_trigger
                    .clone()
                    .unwrap_or_else(|| self.mode_trigger_label().to_string()),
            }
        } else {
            CompactionAction::None
        }
    }

    /// Block (polling) until the in-flight compaction lands, applying the
    /// summary the moment it finishes, and report whether one was applied.
    ///
    /// Deliberately NOT called from [`Self::ensure_context_fits`]: that fn now
    /// returns [`CompactionAction::BackgroundStarted`] so the TUI can retry the
    /// turn once the summary lands (`crates/jcode-tui/src/tui/app/turn.rs`,
    /// `retry_after_compaction`) instead of freezing the UI thread.
    ///
    /// The headless `Agent` path has no event loop to retry through, so it calls
    /// this when it sees `BackgroundStarted` while still critical: waiting here
    /// is what keeps a request from being sent oversized (413 / prompt-too-long)
    /// and, unlike the old `hard_compact_with` escalation, it never drops
    /// messages.
    pub fn await_pending_compaction(&mut self, all_messages: &[Message]) -> bool {
        let start = Instant::now();
        let timeout =
            std::time::Duration::from_millis(AWAIT_PENDING_COMPACTION_TIMEOUT_MS);
        let poll = std::time::Duration::from_millis(HARD_THRESHOLD_PENDING_POLL_MS);
        while start.elapsed() < timeout {
            if self
                .pending_task
                .as_ref()
                .map(|task| task.is_finished())
                .unwrap_or(false)
            {
                self.check_and_apply_compaction_with(all_messages);
                return self.last_compaction.is_some();
            }
            std::thread::sleep(poll);
        }
        false
    }

    /// Summarize a transcript stranded by a budget shrink, so the user keeps a
    /// real summary of the old span instead of an un-summarized drop.
    ///
    /// Runs a bounded number of chained summarize passes: each pass folds
    /// everything but a recent tail into the summary it inherits, which is what
    /// makes a transcript several times the new window tractable (the coordinator
    /// flagged that a single pass cuts at `RECENT_TURNS_TO_KEEP` and stops,
    /// leaving the rest still over budget). The caller then drops ONLY what still
    /// exceeds the budget — with the summary already covering the rest.
    ///
    /// Blocking by design: a model switch is not mid-turn, and the summary must
    /// land before the request that would otherwise be built from the dropped
    /// span. Bounded by `SHRINK_RESCUE_DEADLINE_MS` and
    /// `SHRINK_RESCUE_MAX_PASSES`; every other failure returns
    /// [`ShrinkRescueOutcome::FellBack`] and lets the ordinary emergency drop
    /// proceed, so the worst case is today's behaviour, never worse.
    fn summarize_after_budget_shrink(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
        previous_budget: usize,
    ) -> ShrinkRescueOutcome {
        if !provider.supports_compaction() {
            crate::logging::warn(&format!(
                "[compaction/budget-shrink] provider {} does not support compaction; falling back to the emergency drop",
                provider.name()
            ));
            return ShrinkRescueOutcome::FellBack {
                reason: format!(
                    "provider {} does not support compaction",
                    provider.name()
                ),
            };
        }
        if self.active_messages(all_messages).len() <= RECENT_TURNS_TO_KEEP {
            return ShrinkRescueOutcome::NotNeeded {
                reason: format!(
                    "only {} active message(s) at budget {} (was {previous_budget}), nothing worth summarizing",
                    self.active_messages(all_messages).len(),
                    self.token_budget
                ),
            };
        }
        if self.context_usage_with(all_messages) < CRITICAL_THRESHOLD {
            // The shrink did not actually strand us (e.g. the transcript was
            // already compacted down). Report as a non-event, not a fallback:
            // nothing was dropped and nothing needs diagnosing.
            return ShrinkRescueOutcome::NotNeeded {
                reason: format!(
                    "context at {:.1}% is already below the {:.0}% critical threshold",
                    self.context_usage_with(all_messages) * 100.0,
                    CRITICAL_THRESHOLD * 100.0
                ),
            };
        }

        // The bounded pass loop lives in `chained_summarize_passes` so the
        // critical-line rescue runs the identical machinery.
        self.chained_summarize_passes(
            all_messages,
            provider,
            SHRINK_RESCUE_TRIGGER,
            "budget-shrink",
        )
    }

    /// The critical line, summarized instead of dropped, then drop the excess.
    ///
    /// `hard_compact_with` deletes messages with NO summary: everything the
    /// summarizer would have preserved is gone. That is the path that already
    /// cost this project 1336 messages on 2026-10-17, and the reason a context
    /// cap was avoided afterwards. So before that path runs, try the same
    /// bounded chained summary the budget-shrink rescue uses. If the summary
    /// lands us under the critical line there is nothing to drop; if it does
    /// not, the caller's drop proceeds on top of the summary and therefore
    /// takes only the excess.
    ///
    /// `Some(action)` means a summary was applied and nothing needs dropping.
    /// `None` means "carry on with your ordinary drop", i.e. today's behaviour,
    /// so no failure mode here can be worse than before.
    fn rescue_then_drop_at_critical(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
    ) -> Option<CompactionAction> {
        match self.summarize_before_critical_drop(all_messages, provider) {
            ShrinkRescueOutcome::SummaryApplied {
                messages_summarized,
                passes,
                duration_ms,
            } => {
                let post_usage = self.context_usage_with(all_messages);
                crate::logging::warn(&format!(
                    "[compaction/critical-rescue] summarized {} message(s) over {} pass(es) in {}ms at the critical line; context now at {:.1}%{}",
                    messages_summarized,
                    passes,
                    duration_ms,
                    post_usage * 100.0,
                    if post_usage >= CRITICAL_THRESHOLD {
                        " — still over, dropping only the excess on top of the summary"
                    } else {
                        ""
                    },
                ));
                if post_usage < CRITICAL_THRESHOLD {
                    // Same action shape the budget-shrink rescue reports, so
                    // callers keep their existing hooks and UI notices.
                    return Some(CompactionAction::BackgroundStarted {
                        trigger: CRITICAL_RESCUE_TRIGGER.to_string(),
                    });
                }
                None
            }
            ShrinkRescueOutcome::NotNeeded { reason } => {
                crate::logging::info(&format!(
                    "[compaction/critical-rescue] no rescue needed ({reason})"
                ));
                None
            }
            ShrinkRescueOutcome::FellBack { reason } => {
                crate::logging::error(&format!(
                    "[compaction/critical-rescue] FELL BACK to the emergency drop without summarizing: {reason}"
                ));
                None
            }
        }
    }

    /// Prechecks for the critical-line rescue, then the shared pass loop.
    fn summarize_before_critical_drop(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
    ) -> ShrinkRescueOutcome {
        if !provider.supports_compaction() {
            return ShrinkRescueOutcome::FellBack {
                reason: format!("provider {} does not support compaction", provider.name()),
            };
        }
        let active = self.active_messages(all_messages).len();
        if active <= RECENT_TURNS_TO_KEEP {
            return ShrinkRescueOutcome::NotNeeded {
                reason: format!(
                    "only {active} active message(s) at the critical line, nothing worth summarizing"
                ),
            };
        }
        self.chained_summarize_passes(
            all_messages,
            provider,
            CRITICAL_RESCUE_TRIGGER,
            "critical-rescue",
        )
    }

    /// Bounded chained-summarize loop shared by both rescues.
    ///
    /// Each pass folds everything but a recent tail into the summary it
    /// inherits, which is what makes a transcript several times the budget
    /// tractable: a single pass cuts at `RECENT_TURNS_TO_KEEP` and stops,
    /// leaving the rest still over. Bounded by `SHRINK_RESCUE_DEADLINE_MS` and
    /// `SHRINK_RESCUE_MAX_PASSES`; every failure returns
    /// [`ShrinkRescueOutcome::FellBack`] so the caller falls back to its
    /// ordinary drop instead of hanging.
    fn chained_summarize_passes(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
        trigger: &str,
        log_label: &str,
    ) -> ShrinkRescueOutcome {
        let started = Instant::now();
        let mut summarized = 0usize;
        let mut passes = 0usize;
        let mut last_reason = "no summarize pass ran".to_string();

        while passes < SHRINK_RESCUE_MAX_PASSES {
            if started.elapsed() >= Duration::from_millis(SHRINK_RESCUE_DEADLINE_MS) {
                crate::logging::error(&format!(
                    "[compaction/{log_label}] deadline of {SHRINK_RESCUE_DEADLINE_MS}ms reached after {passes} pass(es); any remaining overage is dropped WITHOUT a summary"
                ));
                return ShrinkRescueOutcome::FellBack {
                    reason: format!(
                        "deadline of {SHRINK_RESCUE_DEADLINE_MS}ms reached after {passes} pass(es): {last_reason}"
                    ),
                };
            }
            if self.context_usage_with(all_messages) < CRITICAL_THRESHOLD {
                break;
            }

            match self.run_one_shrink_summarize_pass(
                all_messages,
                provider.clone(),
                passes,
                trigger,
                log_label,
            ) {
                Ok(pass_summarized) => {
                    if pass_summarized == 0 {
                        last_reason = format!("pass {passes} had nothing left to summarize");
                        break;
                    }
                    summarized += pass_summarized;
                    passes += 1;
                }
                Err(reason) => return ShrinkRescueOutcome::FellBack { reason },
            }
        }

        if passes == 0 {
            return ShrinkRescueOutcome::FellBack {
                reason: format!("no summarize pass could run: {last_reason}"),
            };
        }

        ShrinkRescueOutcome::SummaryApplied {
            messages_summarized: summarized,
            passes,
            duration_ms: started.elapsed().as_millis() as u64,
        }
    }

    /// One chained summarize pass, run to completion before returning so the
    /// next pass sees the advanced `compacted_count`.
    ///
    /// Reuses the normal background task + apply machinery rather than a
    /// bespoke code path: that keeps the staleness guard, the
    /// `openai_encrypted_content` handling, the token bookkeeping, and the
    /// event shape identical to every other compaction.
    fn run_one_shrink_summarize_pass(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
        pass: usize,
        trigger: &str,
        log_label: &str,
    ) -> Result<usize, String> {
        // An in-flight background compaction summarizes relative to the CURRENT
        // compacted_count. Adopting it is strictly better than aborting it: the
        // work already spent is reused, and its cutoff cannot go stale because
        // no drop can interleave while this is running.
        if self.pending_task.is_some() {
            let adopted = self.wait_for_pending_shrink_pass(all_messages)?;
            if adopted > 0 {
                return Ok(adopted);
            }
            // It finished with nothing usable; fall through and start a fresh pass.
        }

        let active = self.active_messages(all_messages);
        let mut cutoff = active.len().saturating_sub(RECENT_TURNS_TO_KEEP);
        if cutoff == 0 {
            return Ok(0);
        }
        cutoff = safe_compaction_cutoff(active, cutoff);
        if cutoff == 0 {
            return Ok(0);
        }

        let messages_to_summarize: Vec<Message> = active[..cutoff].to_vec();
        let existing_summary = self.active_summary.clone();
        let mode_label = self.mode_trigger_label().to_string();

        self.pending_cutoff = cutoff;
        self.pending_trigger = Some(trigger.to_string());

        self.pending_task = crate::runtime_activity::spawn(async move {
            let result = generate_compaction_artifact(
                provider,
                messages_to_summarize,
                existing_summary,
                &mode_label,
            )
            .await;
            crate::bus::Bus::global().publish(crate::bus::BusEvent::CompactionFinished);
            result
        });
        if self.pending_task.is_none() {
            self.pending_cutoff = 0;
            self.pending_trigger = None;
            return Err("a runtime replacement is in progress; the rescue task could not start"
                .to_string());
        }

        let summarized = self.wait_for_pending_shrink_pass(all_messages)?;
        crate::logging::info(&format!(
            "[compaction/{log_label}] pass {pass} summarized {summarized} message(s): {}",
            self.last_compaction
                .as_ref()
                .map(|event| format!(
                    "{:?} -> {:?} tokens",
                    event.pre_tokens, event.post_tokens
                ))
                .unwrap_or_else(|| "no event".to_string())
        ));
        Ok(summarized)
    }

    /// Block until the in-flight background compaction is applied, then report
    /// how many messages it folded into the summary.
    ///
    /// Returns an error only on the deadline. If the result was discarded as
    /// stale (or failed), `compacted_count` did not move and the caller simply
    /// starts another pass.
    fn wait_for_pending_shrink_pass(&mut self, all_messages: &[Message]) -> Result<usize, String> {
        let cutoff = self.pending_cutoff;
        let start = Instant::now();
        let deadline = Duration::from_millis(SHRINK_RESCUE_PASS_DEADLINE_MS);
        let poll = Duration::from_millis(SHRINK_RESCUE_POLL_MS);

        while start.elapsed() < deadline {
            if self
                .pending_task
                .as_ref()
                .map(|task| task.is_finished())
                .unwrap_or(false)
            {
                let before = self.compacted_count;
                self.check_and_apply_compaction_with(all_messages);
                if self.compacted_count > before {
                    return Ok(self.compacted_count.saturating_sub(before));
                }
                // Discarded as stale, or the task failed: nothing was folded in.
                return Ok(0);
            }
            std::thread::sleep(poll);
        }

        Err(format!(
            "summarize pass did not finish within {SHRINK_RESCUE_PASS_DEADLINE_MS}ms (cutoff={cutoff})"
        ))
    }

    /// Force immediate compaction (for manual /compact command).
    pub fn force_compact_with(
        &mut self,
        all_messages: &[Message],
        provider: Arc<dyn Provider>,
    ) -> Result<(), String> {
        if self.pending_task.is_some() {
            return Err("Compaction already in progress".to_string());
        }

        let active = self.active_messages(all_messages);

        if active.len() <= RECENT_TURNS_TO_KEEP {
            return Err(format!(
                "Not enough messages to compact (need more than {}, have {})",
                RECENT_TURNS_TO_KEEP,
                active.len()
            ));
        }

        if self.context_usage_with(all_messages) < MANUAL_COMPACT_MIN_THRESHOLD {
            return Err(format!(
                "Context usage too low ({:.1}%) - nothing to compact",
                self.context_usage_with(all_messages) * 100.0
            ));
        }

        let mut cutoff = active.len().saturating_sub(RECENT_TURNS_TO_KEEP);
        if cutoff == 0 {
            return Err("No messages available to compact after keeping recent turns".to_string());
        }

        cutoff = safe_compaction_cutoff(active, cutoff);
        if cutoff == 0 {
            return Err("Cannot compact - would split tool call/result pairs".to_string());
        }

        let messages_to_summarize: Vec<Message> = active[..cutoff].to_vec();
        let msg_count = messages_to_summarize.len();
        let existing_summary = self.active_summary.clone();

        self.pending_cutoff = cutoff;
        self.pending_trigger = Some("manual".to_string());
        // Hoisted: the spawned task is 'static and cannot borrow self.
        let mode_label: &'static str = self.mode_trigger_label();

        self.pending_task = crate::runtime_activity::spawn(async move {
            let start = std::time::Instant::now();
            let result = generate_compaction_artifact(
                provider,
                messages_to_summarize,
                existing_summary,
                mode_label,
            )
            .await;
            let duration_ms = start.elapsed().as_millis() as u64;
            crate::logging::info(&format!(
                "Compaction finished in {:.2}s ({} messages summarized)",
                duration_ms as f64 / 1000.0,
                msg_count,
            ));
            crate::bus::Bus::global().publish(crate::bus::BusEvent::CompactionFinished);
            result.map(|mut result| {
                result.duration_ms = duration_ms;
                result.summarized_messages = msg_count;
                result
            })
        });

        Ok(())
    }

    /// Check if background compaction is done and apply it, updating rolling
    /// token-estimate state from the provided full message list.
    pub fn check_and_apply_compaction_with(&mut self, all_messages: &[Message]) {
        self.clamp_compacted_count_to_messages(all_messages, "check_and_apply_start");
        let task = match self.pending_task.take() {
            Some(task) => task,
            None => return,
        };

        // Check if done without blocking
        if !task.is_finished() {
            // Not done yet, put it back
            self.pending_task = Some(task);
            return;
        }

        // Get result
        match futures::executor::block_on(task) {
            Ok(Ok(result)) => {
                let trigger = self
                    .pending_trigger
                    .clone()
                    .unwrap_or_else(|| self.mode_trigger_label().to_string());
                self.log_compaction_state("apply_start", &trigger, all_messages);

                // Defense-in-depth: `pending_cutoff` was computed against the
                // active slice as it existed when the background task started. If
                // the active slice has since shrunk (e.g. an interleaving hard
                // compaction advanced `compacted_count`), the produced summary no
                // longer aligns with the current offsets, and applying the stale
                // cutoff would over-advance `compacted_count` and wipe out live
                // messages (observed as "kept 0 recent messages"). A soft
                // compaction must always leave a healthy active tail, so detect
                // the mismatch and discard the stale result instead of applying
                // it. Hard compacts already abort the pending task, so this is a
                // belt-and-suspenders guard.
                let active_len = self.active_messages(all_messages).len();
                let leaves_no_healthy_tail =
                    self.pending_cutoff > active_len.saturating_sub(MIN_TURNS_TO_KEEP);
                if !all_messages.is_empty() && leaves_no_healthy_tail {
                    crate::logging::warn(&format!(
                        "[compaction] Discarding stale background compaction result (pending_cutoff={}, active_len={}, trigger={}) — context changed since it started",
                        self.pending_cutoff, active_len, trigger,
                    ));
                    self.pending_cutoff = 0;
                    self.pending_trigger = None;
                    return;
                }

                let pre_tokens = self.effective_token_count_with(all_messages) as u64;

                // ── THE GATE ──────────────────────────────────────────────
                //
                // The summarizer's output is the resuming model's ONLY record
                // of the compacted span. Before this gate existed, whatever
                // came back was stored verbatim: no length check, no echo
                // check, no loop check, no log. A truncated, empty, or
                // degenerate summary silently became the entire memory of the
                // session (the compaction-loss audit's M2).
                //
                // A REFUSAL DOES NOT LOSE ANYTHING. `compacted_count` is NOT
                // advanced and the summary is NOT stored, so the messages the
                // summary would have covered stay visible to the model. The
                // context does not shrink — but nothing is lost, and the
                // emergency path (which is already loud) still handles a
                // genuine overflow.
                let check = crate::evidence_fluent::accept_compaction_summary_with(
                    &result.summary_text,
                    &result.evidence_anchors,
                    result.span_chars,
                    crate::config::config().compaction.summary_max_chars,
                );
                if result.retried {
                    self.summary_retries = self.summary_retries.saturating_add(1);
                }
                if !check.is_accepted() {
                    if result.retried
                        && matches!(
                            check.verdict,
                            crate::evidence_fluent::CompactionSummaryVerdict::TooLong { .. }
                        )
                    {
                        // The ceiling is a TARGET, not a cliff (user order
                        // 2026-11-07): after the corrective retry has been
                        // attempted once, a summary that is still over the
                        // ceiling is STORED rather than refused, so compaction
                        // still lands instead of deferring until the context
                        // grows and eventually hard-compacting (the v1 failure
                        // that dropped messages). The overage is counted and
                        // logged loudly.
                        let (chars, max) = match check.verdict {
                            crate::evidence_fluent::CompactionSummaryVerdict::TooLong { chars, max } => {
                                (chars, max)
                            }
                            _ => (result.summary_text.chars().count(), 0),
                        };
                        self.summary_over_ceiling = self.summary_over_ceiling.saturating_add(1);
                        crate::logging::warn(&format!(
                            "[compaction] Summary still over ceiling after corrective retry: storing anyway. summary_chars={}, ceiling={}, over_by={}, over_ceiling_count={}",
                            chars,
                            max,
                            chars.saturating_sub(max),
                            self.summary_over_ceiling,
                        ));
                    } else {
                        // Empty text and provider refusals land here with every
                        // other gate failure and go through the SAME loud refusal
                        // path (upstream #2089): the summary is not stored and
                        // `compacted_count` does not advance, so the messages it
                        // would have covered stay in the model's context. There is
                        // no mechanical fallback: a generated "the summariser
                        // produced nothing" document was still a summary nobody
                        // wrote standing in for the real span, and refusing keeps
                        // the span itself.
                        self.refuse_compaction_summary(&check, &result, &trigger, pre_tokens);
                        self.pending_cutoff = 0;
                        self.pending_trigger = None;
                        return;
                    }
                }
                // grounding advisory etc continues...
                // The grounding report is ADVISORY — it never refuses. It is
                // logged so a human can see invented tokens when they happen.
                if !check.grounding.fabricated.is_empty() {
                    crate::logging::warn(&format!(
                        "[compaction] Summary carries {} concrete token(s) absent from the span it summarizes (advisory, not refused): {}",
                        check.grounding.fabricated.len(),
                        crate::logging::truncate_for_log(&check.grounding.fabricated.join(", "), 400),
                    ));
                }

                // T14 P1 backstop (2026-10-25): deterministic constraint carry-forward.
                // Audit fixes 1-3 (2026-11-07): cap/tier constraints, attach bounded
                // excerpts/re-entry under one shared budget, then check the STORED
                // payload ceiling and warn (ceiling is a target, not a cliff).
                let previous_text = self.active_summary.as_ref().map(|s| s.text.clone());
                let merge_ceiling = crate::evidence_fluent::compaction_summary_ceiling_with(
                    self.compaction_config.summary_max_chars,
                );
                let (merged_model_text, merge_stats, merge_mode) = section_merge_choice(
                    self.section_merge_override
                        .unwrap_or_else(section_merge_enabled),
                    previous_text.as_deref(),
                    &result.summary_text,
                    merge_ceiling,
                );
                self.last_merge_mode = Some(merge_mode.clone());
                self.last_merge_stats = merge_stats.clone();
                if let Some(stats) = merge_stats.as_ref() {
                    crate::logging::info(&format!(
                        "[compaction] section_merge: mode={}, items_prior={}, items_new={}, appended={}, deduped={}, superseded={}, unparsed={}, conflicts={}, sections_carried={}, chars_added={}, parse_ok={}",
                        merge_mode,
                        stats.items_prior,
                        stats.items_new,
                        stats.items_appended,
                        stats.items_deduped,
                        stats.items_superseded,
                        stats.items_unparsed,
                        stats.conflicts_unresolved,
                        stats.sections_carried,
                        stats.chars_added,
                        stats.parse_ok,
                    ));
                }
                let (merged_text, reinstated, constraints_dropped) =
                    jcode_compaction_core::reinstate_missing_constraints(
                        previous_text.as_deref(),
                        &merged_model_text,
                    );
                self.constraints_reinstated = self
                    .constraints_reinstated
                    .saturating_add(reinstated.len());
                if !reinstated.is_empty() || constraints_dropped > 0 {
                    crate::logging::warn(&format!(
                        "[compaction] constraints_reinstated={}, constraints_dropped={}; reinstated: {}",
                        reinstated.len(),
                        constraints_dropped,
                        crate::logging::truncate_for_log(&reinstated.join(" | "), 400),
                    ));
                }

                let active = self.active_messages(all_messages);
                let span = &active[..self.pending_cutoff.min(active.len())];
                let mut stored = crate::compaction_excerpts::attach_bounded_sections(
                    merged_text,
                    span,
                    previous_text.as_deref(),
                );
                // Deterministic user-decision carry-forward (model-lab ML-007/008/010):
                // preserve uncovered user instructions in their normalized words, with
                // source indices and an explicit supersession warning. The block is capped
                // at 25% of the model summary and consumes the same shared append budget as
                // anchors; it is attached first so anchors use only what remains.
                let appended_before_decisions = stored
                    .constraints_chars
                    .saturating_add(stored.excerpts_chars)
                    .saturating_add(stored.reentry_chars)
                    .saturating_add(stored.handoff_chars);
                let decisions_budget = jcode_compaction_core::APPENDED_SECTIONS_BUDGET_CHARS
                    .saturating_sub(appended_before_decisions);
                let (decisions_text, decision_stats) =
                    crate::compaction_decisions::attach_decisions(
                        &stored.text,
                        span,
                        decisions_budget,
                    );
                stored.text = decisions_text;
                stored.decisions_chars = decision_stats.chars;
                crate::logging::info(&format!(
                    "[compaction] decisions: candidates={} lost={} kept={} chars={} ratio={:.3}",
                    decision_stats.candidates,
                    decision_stats.lost,
                    decision_stats.kept,
                    decision_stats.chars,
                    decision_stats.ratio(),
                ));
                // Deterministic verbatim anchors (model-lab handoff §2A/§2C): append the
                // exact paths, `file:line` refs, versions, flags and quantities the span
                // carried but the summary dropped. This is the same post-accept seam the
                // excerpts use, and `attach_anchors` strips its own previous block first,
                // so a re-compaction replaces rather than stacks it. The block's own budget
                // is relative to the summary it replaces (model-lab ML-006: a fixed 3k cap
                // cost ~30 points of anchor recall), and it is fitted inside whatever the
                // shared append budget left, so the 40k payload ceiling (24k model + 16k
                // append) is unchanged.
                let appended_before_anchors = stored
                    .constraints_chars
                    .saturating_add(stored.excerpts_chars)
                    .saturating_add(stored.reentry_chars)
                    .saturating_add(stored.decisions_chars)
                    .saturating_add(stored.handoff_chars);
                let anchors_budget = jcode_compaction_core::APPENDED_SECTIONS_BUDGET_CHARS
                    .saturating_sub(appended_before_anchors);
                let (anchored_text, anchor_stats) = crate::compaction_anchors::attach_anchors(
                    &stored.text,
                    span,
                    anchors_budget,
                );
                stored.text = anchored_text;
                crate::logging::info(&format!(
                    "[compaction] anchors: kept={} dropped={} chars={} ratio={:.3}",
                    anchor_stats.kept,
                    anchor_stats.dropped,
                    anchor_stats.chars,
                    anchor_stats.ratio(),
                ));
                let ceiling = crate::evidence_fluent::compaction_summary_ceiling_with(
                    crate::config::config().compaction.summary_max_chars,
                );
                // The stored payload is model text PLUS the appended sections, so the
                // model ceiling is the wrong yardstick for it: comparing a healthy
                // 26k payload against 24k fired on every long summary. Measure the
                // final size (handoff included) against model + append budget, and
                // keep the model ceiling in the line for continuity.
                let payload_ceiling = crate::evidence_fluent::stored_payload_ceiling_with(
                    crate::config::config().compaction.summary_max_chars,
                );
                let payload_chars = stored.final_chars();
                if payload_chars > payload_ceiling {
                    self.summary_over_ceiling = self.summary_over_ceiling.saturating_add(1);
                    crate::logging::warn(&format!(
                        "[compaction] final stored payload over ceiling (stored anyway): payload_chars={}, ceiling={}, over_by={}, model_ceiling={}, model_chars={}, constraints_chars={}, excerpts_chars={}, reentry_chars={}, decisions_chars={}, handoff_chars={}",
                        payload_chars, payload_ceiling, payload_chars.saturating_sub(payload_ceiling),
                        ceiling,
                        stored.model_chars, stored.constraints_chars, stored.excerpts_chars,
                        stored.reentry_chars, stored.decisions_chars, stored.handoff_chars,
                    ));
                } else {
                    // A healthy payload used to leave NO record: the only line carrying the
                    // appended-section composition fired on the failure path, so "did the
                    // constraint echo survive this compaction?" was answerable only when the
                    // answer was "it overflowed". Log the same fields at INFO whenever the
                    // payload fits, so the composition of a normal compaction is provable.
                    crate::logging::info(&format!(
                        "[compaction] final stored payload within ceiling: payload_chars={}, ceiling={}, headroom={}, model_ceiling={}, model_chars={}, constraints_chars={}, excerpts_chars={}, reentry_chars={}, decisions_chars={}, handoff_chars={}",
                        payload_chars, payload_ceiling, payload_ceiling.saturating_sub(payload_chars),
                        ceiling,
                        stored.model_chars, stored.constraints_chars, stored.excerpts_chars,
                        stored.reentry_chars, stored.decisions_chars, stored.handoff_chars,
                    ));
                }
                let summary = Summary {
                    text: stored.text,
                    openai_encrypted_content: result.openai_encrypted_content,
                    covers_up_to_turn: result.covers_up_to_turn,
                    original_turn_count: self.pending_cutoff,
                };

                // Advance the compacted count — these messages are now summarized
                self.compacted_count = self.compacted_count.saturating_add(self.pending_cutoff);
                if !all_messages.is_empty() {
                    self.compacted_count = self.compacted_count.min(all_messages.len());
                }
                // Re-measure the POST-advance active slice (`[compacted_count..]`)
                // directly. The previous form computed the compacted span from the
                // active slice BEFORE the advance and subtracted it from the cache,
                // which is only exact while the cache is dirty (so the total
                // recomputes from history): with a TRUSTED cache — the normal case
                // after `notify_message_added_with`, where each message is appended
                // exactly — the cached total already described the pre-advance
                // slice, so the same messages were subtracted twice and the
                // estimate sank toward zero. That is the class of bug
                // `ActiveCharEstimate` exists to prevent, and it also stalled a
                // chained summarize pass at a mid-pass cutoff (the shrinking
                // estimate eventually landed under the critical threshold, and
                // `ensure_context_fits` reported "under budget" while the request
                // was still far over it). One slice sum over what is left is
                // always exact and always agrees with the slice.
                let active_start = self.compacted_count.min(all_messages.len());
                self.active_chars.set_exact(
                    all_messages[active_start..]
                        .iter()
                        .map(message_char_count)
                        .sum(),
                );

                // Store summary
                self.active_summary = Some(summary);
                self.applied_summarizer = Some(result.summarizer.to_string());
                self.applied_trigger = Some(trigger.clone());
                self.discard_oversized_openai_native_compaction();
                self.observed_input_tokens = None;
                let post_tokens = self.effective_token_count_with(all_messages) as u64;
                self.last_compaction = Some(CompactionEvent {
                    trigger: trigger.clone(),
                    pre_tokens: Some(pre_tokens),
                    post_tokens: Some(post_tokens),
                    tokens_saved: Some(pre_tokens.saturating_sub(post_tokens)),
                    duration_ms: Some(result.duration_ms),
                    messages_dropped: None,
                    messages_compacted: Some(result.summarized_messages),
                    summary_chars: self
                        .active_summary
                        .as_ref()
                        .map(|summary| summary.text.len()),
                    active_messages: Some(self.active_messages_count()),
                });
                crate::logging::info(&format!(
                    "[TIMING] compaction_complete: trigger={}, duration={}ms, pre_tokens={}, post_tokens={}, tokens_saved={}, messages_compacted={}, summary_chars={}, active_messages={}",
                    self.last_compaction
                        .as_ref()
                        .map(|event| event.trigger.as_str())
                        .unwrap_or("unknown"),
                    result.duration_ms,
                    pre_tokens,
                    post_tokens,
                    pre_tokens.saturating_sub(post_tokens),
                    result.summarized_messages,
                    self.active_summary
                        .as_ref()
                        .map(|summary| summary.text.len())
                        .unwrap_or(0),
                    self.active_messages_count(),
                ));
                self.log_compaction_outcome(CompactionOutcomeLog {
                    trigger: &trigger,
                    pre_tokens,
                    post_tokens,
                    messages_compacted: result.summarized_messages,
                    messages_dropped: None,
                    duration_ms: result.duration_ms,
                    all_messages,
                });

                // Reset cooldown counter so proactive/semantic modes don't
                // fire again immediately after a successful compaction.
                self.turns_since_last_compact = 0;

                self.pending_cutoff = 0;
                self.pending_trigger = None;
            }
            Ok(Err(e)) => {
                crate::logging::error(&format!("[compaction] Failed to generate summary: {}", e));
                self.pending_trigger = None;
                self.pending_cutoff = 0;
            }
            Err(e) => {
                crate::logging::error(&format!("[compaction] Task panicked: {}", e));
                self.pending_trigger = None;
                self.pending_cutoff = 0;
            }
        }
    }

    /// Test-only: install a pre-completed background result so tests can drive
    /// the apply path without a live provider. Blocks until the task finishes
    /// before returning.
    #[cfg(test)]
    pub(crate) fn inject_completed_result_for_test(
        &mut self,
        cutoff: usize,
        trigger: &str,
        summary_text: &str,
        summarizer: &'static str,
        span_messages: &[Message],
    ) {
        let summary_text = summary_text.to_string();
        // The evidence is computed from the SAME span the real summarizer
        // would have seen, so the gate at the apply site judges the injected
        // summary against a realistic evidence set rather than an empty one.
        // The injected result stands for the CUSTOM path, which receives the
        // raw messages.
        let (evidence_anchors, span_chars) = raw_message_evidence(span_messages);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        self.pending_cutoff = cutoff;
        self.pending_trigger = Some(trigger.to_string());
        runtime.block_on(async {
            self.pending_task = Some(tokio::spawn(async move {
                Ok(CompactionResult {
                    summary_text,
                    openai_encrypted_content: None,
                    covers_up_to_turn: cutoff,
                    duration_ms: 1,
                    summarized_messages: cutoff,
                    summarizer,
                    evidence_anchors,
                    span_chars,
                    retried: false,
                })
            }));
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        });
    }

    /// Backward-compatible completion check without caller history.
    pub fn check_and_apply_compaction(&mut self) {
        self.check_and_apply_compaction_with(&[]);
        self.active_chars.invalidate();
    }

    /// Take the last compaction event (if any)
    pub fn take_compaction_event(&mut self) -> Option<CompactionEvent> {
        self.last_compaction.take()
    }

    /// Get messages for API call (with summary if compacted).
    /// Takes the full message list from the caller.
    pub fn messages_for_api_with(&mut self, all_messages: &[Message]) -> Vec<Message> {
        self.check_and_apply_compaction_with(all_messages);
        self.discard_oversized_openai_native_compaction();

        let active = self.active_messages(all_messages);

        match &self.active_summary {
            Some(summary) => {
                let summary_block = summary
                    .openai_encrypted_content
                    .as_ref()
                    .map(|encrypted_content| ContentBlock::OpenAICompaction {
                        encrypted_content: encrypted_content.clone(),
                    })
                    .unwrap_or_else(|| ContentBlock::Text {
                        text: compacted_summary_text_block(
                            &summary.text,
                            self.compacted_count,
                        ),
                        cache_control: None,
                    });

                let mut result = Vec::with_capacity(active.len() + 1);

                result.push(Message {
                    role: Role::User,
                    content: vec![summary_block],
                    timestamp: None,
                    tool_duration_ms: None,
                });

                // Clone only the active (non-compacted) messages
                result.extend(active.iter().cloned());

                result
            }
            None => active.to_vec(),
        }
    }

    /// Check if compaction is in progress
    pub fn is_compacting(&self) -> bool {
        self.pending_task.is_some()
    }

    /// Get the active compaction mode
    pub fn mode(&self) -> crate::config::CompactionMode {
        self.mode.clone()
    }

    /// Change the active compaction mode for this session at runtime.
    pub fn set_mode(&mut self, mode: crate::config::CompactionMode) {
        self.mode = mode.clone();
        self.compaction_config.mode = mode;
    }

    fn mode_trigger_label(&self) -> &'static str {
        self.mode.as_str()
    }

    /// Get the number of compacted (summarized) messages
    pub fn compacted_count(&self) -> usize {
        self.compacted_count
    }

    /// Get the character count of the active summary (0 if none)
    pub fn summary_chars(&self) -> usize {
        self.active_summary
            .as_ref()
            .map(summary_payload_char_count)
            .unwrap_or(0)
    }

    /// Get the current number of active, un-compacted messages.
    pub fn active_messages_count(&self) -> usize {
        self.total_turns.saturating_sub(self.compacted_count)
    }

    /// Get stats about current state (without message data)
    pub fn stats(&self) -> CompactionStats {
        CompactionStats {
            total_turns: self.total_turns,
            active_messages: 0, // unknown without messages
            has_summary: self.active_summary.is_some(),
            is_compacting: self.is_compacting(),
            token_estimate: self.token_estimate(),
            effective_tokens: self.effective_token_count(),
            observed_input_tokens: self.observed_input_tokens,
            context_usage: self.context_usage(),
        }
    }

    /// Get stats with full message data
    pub fn stats_with(&self, all_messages: &[Message]) -> CompactionStats {
        let active = self.active_messages(all_messages);
        CompactionStats {
            total_turns: self.total_turns,
            active_messages: active.len(),
            has_summary: self.active_summary.is_some(),
            is_compacting: self.is_compacting(),
            token_estimate: self.token_estimate_with(all_messages),
            effective_tokens: self.effective_token_count_with(all_messages),
            observed_input_tokens: self.observed_input_tokens,
            context_usage: self.context_usage_with(all_messages),
        }
    }

    fn cached_semantic_embedding(&mut self, text: &str) -> Option<Vec<f32>> {
        let key = semantic_cache_key(text);

        if let Some((cached, recency)) = self.semantic_embed_cache.get_mut(&key) {
            let counter = self.semantic_embed_cache_counter;
            self.semantic_embed_cache_counter = counter.wrapping_add(1);
            *recency = counter;
            return cached.clone();
        }

        let embedding = crate::embedding::embed(text).ok();
        self.insert_semantic_embedding_cache(key, embedding.clone());
        embedding
    }

    fn insert_semantic_embedding_cache(&mut self, key: u64, embedding: Option<Vec<f32>>) {
        if self.semantic_embed_cache.len() >= SEMANTIC_EMBED_CACHE_CAPACITY {
            let oldest_key = self
                .semantic_embed_cache
                .iter()
                .min_by_key(|(_, (_, recency))| *recency)
                .map(|(&key, _)| key);
            if let Some(oldest_key) = oldest_key {
                self.semantic_embed_cache.remove(&oldest_key);
            }
        }

        let counter = self.semantic_embed_cache_counter;
        self.semantic_embed_cache_counter = counter.wrapping_add(1);
        self.semantic_embed_cache.insert(key, (embedding, counter));
    }

    /// Poll for compaction completion and return an event if one was applied.
    pub fn poll_compaction_event_with(
        &mut self,
        all_messages: &[Message],
    ) -> Option<CompactionEvent> {
        self.check_and_apply_compaction_with(all_messages);
        self.take_compaction_event()
    }

    /// Emergency hard compaction: drop old messages without summarizing.
    /// Takes the caller's full message list to inspect content.
    ///
    /// When the remaining turns (after keeping `RECENT_TURNS_TO_KEEP`) still
    /// exceed the token budget, progressively keeps fewer turns down to
    /// `MIN_TURNS_TO_KEEP`.
    pub fn hard_compact_with(&mut self, all_messages: &[Message]) -> Result<usize, String> {
        if self.clamp_compacted_count_to_messages(all_messages, "hard_compact_start") {
            self.log_compaction_state("hard_compact_clamped", "hard_compact", all_messages);
        }

        let active = self.active_messages(all_messages);

        if active.len() <= MIN_TURNS_TO_KEEP {
            return Err(format!(
                "Not enough messages to compact (have {}, need more than {})",
                active.len(),
                MIN_TURNS_TO_KEEP
            ));
        }

        let pre_tokens = self.effective_token_count_with(all_messages) as u64;
        self.log_compaction_state("hard_compact_start", "hard_compact", all_messages);
        let active_char_counts: Vec<usize> = active.iter().map(message_char_count).collect();
        let mut remaining_suffix_chars = vec![0usize; active_char_counts.len() + 1];
        for idx in (0..active_char_counts.len()).rev() {
            remaining_suffix_chars[idx] =
                remaining_suffix_chars[idx + 1].saturating_add(active_char_counts[idx]);
        }

        let mut turns_to_keep = RECENT_TURNS_TO_KEEP.min(active.len().saturating_sub(1));
        let mut cutoff;
        loop {
            cutoff = active.len().saturating_sub(turns_to_keep);
            cutoff = safe_compaction_cutoff(active, cutoff);

            if cutoff > 0 {
                let remaining_tokens = remaining_suffix_chars[cutoff] / CHARS_PER_TOKEN;
                if remaining_tokens <= self.token_budget {
                    break;
                }
            }

            if turns_to_keep <= MIN_TURNS_TO_KEEP {
                cutoff = active.len().saturating_sub(MIN_TURNS_TO_KEEP);
                cutoff = safe_compaction_cutoff(active, cutoff);
                break;
            }
            turns_to_keep = (turns_to_keep / 2).max(MIN_TURNS_TO_KEEP);
        }

        if cutoff == 0 {
            return Err("Cannot compact — would split tool call/result pairs".to_string());
        }

        // This hard compact will advance `compacted_count` and supersede any
        // in-flight background (reactive/proactive/semantic) compaction. That
        // background task summarized messages relative to the *old*
        // `compacted_count`; if it completed afterwards, `check_and_apply_*`
        // would add its stale `pending_cutoff` on top of the already-advanced
        // `compacted_count`, double-compacting and wiping out all live messages
        // (observed as "kept 0 recent messages"). Abort and discard it now that
        // we're committed to the hard compact.
        if let Some(task) = self.pending_task.take() {
            task.abort();
            crate::logging::warn(&format!(
                "[compaction] Aborting in-flight background compaction (pending_cutoff={}, trigger={:?}) — superseded by hard compact",
                self.pending_cutoff, self.pending_trigger,
            ));
            self.pending_cutoff = 0;
            self.pending_trigger = None;
        }

        let dropped_count = cutoff;
        let summary_text = build_emergency_summary_text(
            self.active_summary
                .as_ref()
                .map(|summary| summary.text.as_str()),
            dropped_count,
            pre_tokens,
            self.token_budget,
            &active[..cutoff],
        );

        let summary = Summary {
            text: summary_text,
            openai_encrypted_content: None,
            covers_up_to_turn: cutoff,
            original_turn_count: cutoff,
        };

        self.compacted_count = self
            .compacted_count
            .saturating_add(cutoff)
            .min(all_messages.len());
        self.active_chars.set_exact(remaining_suffix_chars[cutoff]);
        self.active_summary = Some(summary);
        self.observed_input_tokens = None;
        let post_tokens = self.effective_token_count_with(all_messages) as u64;
        self.last_compaction = Some(CompactionEvent {
            trigger: "hard_compact".to_string(),
            pre_tokens: Some(pre_tokens),
            post_tokens: Some(post_tokens),
            tokens_saved: Some(pre_tokens.saturating_sub(post_tokens)),
            duration_ms: Some(0),
            messages_dropped: Some(dropped_count),
            messages_compacted: Some(dropped_count),
            summary_chars: self
                .active_summary
                .as_ref()
                .map(|summary| summary.text.len()),
            active_messages: Some(self.active_messages_count()),
        });
        self.log_compaction_outcome(CompactionOutcomeLog {
            trigger: "hard_compact",
            pre_tokens,
            post_tokens,
            messages_compacted: dropped_count,
            messages_dropped: Some(dropped_count),
            duration_ms: 0,
            all_messages,
        });

        Ok(dropped_count)
    }

    /// Emergency truncation: shorten large tool results in active messages.
    ///
    /// When hard compaction isn't sufficient (the remaining few turns are
    /// individually too large), this truncates tool result content so the
    /// conversation can fit within the token budget.
    ///
    /// Returns the number of tool results that were truncated.
    pub fn emergency_truncate_with(&mut self, all_messages: &mut [Message]) -> usize {
        let start = self.compacted_count.min(all_messages.len());
        let active = &mut all_messages[start..];
        let truncated = emergency_truncate_large_payloads(
            active,
            EMERGENCY_TOOL_RESULT_MAX_CHARS,
            EMERGENCY_IMAGE_MAX_CHARS,
        );

        if truncated > 0 {
            self.observed_input_tokens = None;
            self.active_chars.invalidate();
        }
        truncated
    }

    /// Synchronously force the context back under budget without waiting for a
    /// background summary.
    ///
    /// This is the shared escalation policy used by every emergency-recovery
    /// caller: drop old turns via [`hard_compact_with`], then — only if the
    /// context is *still* over budget — shorten oversized tool results via
    /// [`emergency_truncate_with`]. Previously each caller open-coded this
    /// sequence with subtly different escalation (one retried after a hard
    /// compact without re-checking the budget), so centralizing it both removes
    /// the duplication and guarantees consistent behavior.
    ///
    /// Returns a structured outcome so callers can render their own
    /// user-facing message. `pre_usage` is the context usage fraction observed
    /// before recovery (captured here so the report matches what triggered it).
    pub fn recover_within_budget(&mut self, all_messages: &mut [Message]) -> EmergencyRecovery {
        let pre_usage = self.context_usage_with(all_messages);

        let dropped = match self.hard_compact_with(all_messages) {
            Ok(dropped) => Some(dropped),
            Err(reason) => {
                crate::logging::warn(&format!(
                    "[compaction] recover_within_budget: hard compact failed ({reason})"
                ));
                None
            }
        };

        // Only escalate to truncation when dropping turns did not get us under
        // budget (or could not run at all).
        let still_over_budget = self.context_usage_with(all_messages) > 1.0 || dropped.is_none();
        let truncated = if still_over_budget {
            self.emergency_truncate_with(all_messages)
        } else {
            0
        };

        EmergencyRecovery {
            pre_usage,
            dropped,
            truncated,
        }
    }
}

/// Result of [`CompactionManager::summarize_after_budget_shrink`].
///
/// Every variant except [`ShrinkRescueOutcome::SummaryApplied`] means the
/// caller's ordinary emergency path should proceed unchanged, so the worst
/// case is exactly today's behaviour and never worse.
enum ShrinkRescueOutcome {
    /// At least one summarize pass landed. The transcript may still exceed the
    /// budget — the caller drops only the excess, and the summary covers the rest.
    SummaryApplied {
        messages_summarized: usize,
        passes: usize,
        duration_ms: u64,
    },
    /// Nothing was at stake (e.g. too few active messages to summarize). Proceed
    /// with the normal path without logging an error.
    NotNeeded { reason: String },
    /// Summarizing was attempted and could not complete. The caller falls back to
    /// the emergency drop, loudly, so the next occurrence is diagnosable.
    FellBack { reason: String },
}

/// Outcome of [`CompactionManager::recover_within_budget`].
#[derive(Debug, Clone, Copy)]
pub struct EmergencyRecovery {
    /// Context usage fraction (1.0 == full budget) observed before recovery.
    pub pre_usage: f32,
    /// Messages dropped by the hard compact, or `None` if it could not run.
    pub dropped: Option<usize>,
    /// Number of oversized tool results that were truncated as a fallback.
    pub truncated: usize,
}

impl EmergencyRecovery {
    /// Whether any space-reclaiming action actually happened.
    pub fn did_anything(&self) -> bool {
        self.dropped.unwrap_or(0) > 0 || self.truncated > 0
    }

    /// A user-facing description of what recovery did, without a trailing
    /// call to action (callers append their own, e.g. "Retrying..." or
    /// "You can continue."). `trigger_usage` is the usage fraction that
    /// triggered recovery (rendered as a percentage).
    pub fn summary_line(&self, trigger_usage: f32) -> String {
        let pct = trigger_usage * 100.0;
        match (self.dropped, self.truncated) {
            (Some(dropped), 0) => format!(
                "⚡ Emergency compaction: dropped {dropped} old messages (context was at {pct:.0}%).",
            ),
            (Some(dropped), truncated) => format!(
                "⚡ Emergency compaction: dropped {dropped} old messages and truncated {truncated} tool result(s) (context was at {pct:.0}%).",
            ),
            (None, truncated) => format!(
                "⚡ Emergency truncation: shortened {truncated} large tool result(s) to fit context.",
            ),
        }
    }
}

impl Default for CompactionManager {
    fn default() -> Self {
        Self::new()
    }
}

/// The evidence the CUSTOM and NATIVE summarizers were shown.
///
/// Those two paths receive the raw `Message` list — the custom command gets
/// it as JSON, the native path gets it directly — so the honest evidence is
/// the FULL content of those messages, with no 500-char tool-result
/// truncation (that truncation belongs to the built-in renderer only).
///
/// Returns the concrete-token anchors and the character count.
fn raw_message_evidence(
    messages: &[Message],
) -> (crate::evidence_fluent::EvidenceAnchors, usize) {
    let mut text = String::new();
    for message in messages {
        for block in &message.content {
            match block {
                ContentBlock::Text { text: body, .. } => {
                    text.push_str(body);
                    text.push('\n');
                }
                ContentBlock::ToolUse { name, input, .. } => {
                    text.push_str(name);
                    text.push(' ');
                    text.push_str(&input.to_string());
                    text.push('\n');
                }
                ContentBlock::ToolResult { content, .. } => {
                    text.push_str(content);
                    text.push('\n');
                }
                ContentBlock::Reasoning { text: body }
                | ContentBlock::ReasoningTrace { text: body }
                | ContentBlock::AnthropicThinking {
                    thinking: body, ..
                } => {
                    text.push_str(body);
                    text.push('\n');
                }
                ContentBlock::OpenAIReasoning { summary, .. } => {
                    for part in summary {
                        text.push_str(part);
                        text.push('\n');
                    }
                }
                _ => {}
            }
        }
    }
    (
        crate::evidence_fluent::EvidenceAnchors::from_text(&text),
        text.chars().count(),
    )
}

/// The evidence the BUILT-IN summarizer was shown.
///
/// The built-in path renders the span into a prompt and the prompt is
/// TRUNCATED to the provider's budget — a head cut, keeping the deepest
/// history (see `build_compaction_prompt`'s doc comment). So the honest
/// denominator is the TRUNCATED span, not the whole one.
///
/// This matters concretely: the span can be tens of megabytes while the
/// prompt budget is `(context_window - 4000) * 4` chars — at the default
/// 200k window, 784,000 chars. Measuring the floor against the full span
/// instead of the truncated one would raise the floor by more than an order
/// of magnitude on a big session and refuse a perfectly good summary.
fn builtin_evidence(
    messages: &[Message],
    existing_summary: Option<&Summary>,
    max_prompt_chars: usize,
    summary_max_chars: usize,
) -> (crate::evidence_fluent::EvidenceAnchors, usize) {
    let summary_prompt_text = jcode_compaction_core::summary_prompt(summary_max_chars);
    let (prompt, _dropped) =
        build_compaction_prompt_with_drop(messages, existing_summary, max_prompt_chars, summary_max_chars);
    let tail = format!("\n\n---\n\n{}", summary_prompt_text);
    let conversation_text = prompt.strip_suffix(&tail).unwrap_or(&prompt);
    (
        crate::evidence_fluent::EvidenceAnchors::from_text(conversation_text),
        conversation_text.chars().count(),
    )
}

/// Attach the verbatim excerpts section to a finished summary.
///
/// The summarizer never sees a tool result longer than
/// `COMPACTION_TOOL_RESULT_MAX_CHARS` (2000 since 2026-10-29; 500 before that)
/// characters, so a summary that names a long result — a file body, a log tail, a diff —
/// carries a pointer to text
/// nobody kept. `crate::compaction_excerpts` copies the few results the summary
/// actually names back in, verbatim and bounded.
///
/// This is the ONE place all three summarizer paths (custom, native, builtin)
/// pass through, and it runs AFTER the model has written the summary and never
/// before: the section is evidence, not instructions to the summarizer. The
/// acceptance gate strips it before judging, so verbatim repetition inside the
/// excerpts cannot be mistaken for a degenerating model.
fn attach_verbatim_excerpts(mut result: CompactionResult, span: &[Message]) -> CompactionResult {
    if result.summary_text.trim().is_empty() || span.is_empty() {
        return result;
    }
    let (text, stats) =
        crate::compaction_excerpts::append_verbatim_excerpts(&result.summary_text, span);
    // Log whenever the span HAD clip-worthy candidates, including when none were
    // carried: firing only on `emitted > 0` made every zero-excerpt compaction
    // invisible, which is exactly the case worth seeing (no citation matched, or
    // the summarizer said "keep none").
    if stats.candidates > 0 {
        crate::logging::info(&format!(
            "[compaction] carried {} verbatim excerpt(s) ({} chars) covering {} cited tool result(s) \
of {} clipped candidate(s); {} cited item(s) left out of the budget",
            stats.emitted, stats.chars, stats.cited, stats.candidates, stats.dropped,
        ));
    }
    result.summary_text = text;
    result
}

async fn corrective_retry_summary(
    provider: Arc<dyn Provider>,
    too_long: &str,
    measured_chars: usize,
    max_chars: usize,
) -> Option<String> {
    let prompt = format!(
        "Your previous compaction summary was {measured_chars} characters, above the hard limit \
of {max_chars} characters. Rewrite it as a shorter summary that does not exceed {max_chars} \
characters total. Preserve every must-keep fact: every user constraint verbatim, every failed \
attempt with its cause, every relevant file path and identifier, decisions and rationale, and \
next steps. Drop narration and restated history first; never drop constraints, failed attempts, \
or file paths. Output the summary only: no preamble, no closing remark, no code fence.\n\n\
Previous (too long) summary:\n{too_long}"
    );
    let (summary, _usage) = provider
        .complete_simple_with_usage(&prompt, "You are a helpful assistant that summarizes conversations.")
        .await
        .ok()?;
    if summary.trim().is_empty() {
        return None;
    }
    Some(summary)
}

async fn generate_compaction_artifact(
    provider: Arc<dyn Provider>,
    messages: Vec<Message>,
    mut existing_summary: Option<Summary>,
    mode_label: &str,
) -> Result<CompactionResult> {
    let start = Instant::now();
    // The custom and native paths receive the RAW messages; the built-in path
    // receives a rendered, budget-truncated prompt. The evidence must match
    // what each summarizer actually saw, so it is computed per path.
    let (raw_anchors, raw_chars) = raw_message_evidence(&messages);
    if let Some(summary) = existing_summary.as_mut()
        && let Some(encrypted_content) = summary.openai_encrypted_content.as_ref()
        && !openai_encrypted_content_is_sendable(encrypted_content)
    {
        let encrypted_content_len = encrypted_content.len();
        crate::logging::warn(&format!(
            "[compaction] Existing OpenAI native compaction payload is oversized ({} chars); falling back to text summary",
            encrypted_content_len,
        ));
        summary.openai_encrypted_content = None;
        // Same rule as `discard_oversized_openai_native_compaction`: a discard notice is
        // not a summary and must never be stored in the summary field.
    }

    // Custom summarizer first when configured (documented precedence): a
    // successful custom summary returns before the native path is attempted.
    if crate::config::config()
        .compaction
        .summary_command
        .as_ref()
        .is_some_and(|command| !command.trim().is_empty())
        && let Some(first_text) =
            run_summary_command(&messages, existing_summary.as_ref(), mode_label).await
    {
        let first_check = crate::evidence_fluent::accept_compaction_summary_with(
            &first_text,
            &raw_anchors,
            raw_chars,
            crate::config::config().compaction.summary_max_chars,
        );
        let (summary_text, retried) = if let crate::evidence_fluent::CompactionSummaryVerdict::TooLong {
            chars,
            max,
        } = first_check.verdict
        {
            match corrective_retry_summary(provider.clone(), &first_text, chars, max).await {
                Some(new_text) => (new_text, true),
                None => (first_text, true),
            }
        } else {
            (first_text, false)
        };
        return Ok(CompactionResult {
                summary_text,
                openai_encrypted_content: None,
                covers_up_to_turn: messages.len(),
                duration_ms: start.elapsed().as_millis() as u64,
                summarized_messages: messages.len(),
                summarizer: "custom",
                evidence_anchors: raw_anchors,
                span_chars: raw_chars,
                retried,
            },
            );
    }

    if let Ok(native) = provider
        .native_compact(
            &messages,
            existing_summary
                .as_ref()
                .map(|summary| summary.text.as_str()),
            existing_summary
                .as_ref()
                .and_then(|summary| summary.openai_encrypted_content.as_deref()),
        )
        .await
    {
        if let Some(usage) = native.usage {
            crate::telemetry::record_simple_completion_usage(
                None,
                provider.name(),
                &provider.model(),
                crate::telemetry::UsageSource::Compaction,
                usage,
            );
        }
        if let Some(encrypted_content) = native.openai_encrypted_content.as_ref()
            && !openai_encrypted_content_is_sendable(encrypted_content)
        {
            crate::logging::warn(&format!(
                "[compaction] OpenAI native compaction returned oversized encrypted_content ({} chars); falling back to text summary",
                encrypted_content.len(),
            ));
        } else if native.openai_encrypted_content.is_some() || native.summary_text.is_some() {
            let first_text = native.summary_text.clone().unwrap_or_default();
            let first_check = crate::evidence_fluent::accept_compaction_summary_with(
                &first_text,
                &raw_anchors,
                raw_chars,
            crate::config::config().compaction.summary_max_chars,
            );
            let mut encrypted = native.openai_encrypted_content.clone();
            let (summary_text, retried) = if let crate::evidence_fluent::CompactionSummaryVerdict::TooLong {
                chars,
                max,
            } = first_check.verdict
            {
                match corrective_retry_summary(provider.clone(), &first_text, chars, max).await {
                    Some(new_text) => (new_text, true),
                    None => (first_text, true),
                }
            } else {
                (first_text, false)
            };
            // A corrective retry produces text only; drop encrypted content then.
            if retried {
                encrypted = None;
            }
            return Ok(attach_verbatim_excerpts(
                CompactionResult {
                    summary_text,
                    openai_encrypted_content: encrypted,
                    covers_up_to_turn: messages.len(),
                    duration_ms: start.elapsed().as_millis() as u64,
                    summarized_messages: messages.len(),
                    summarizer: "native",
                    evidence_anchors: raw_anchors,
                    span_chars: raw_chars,
                    retried,
                },
                &messages,
            ));
        }
    }

    // (Custom summarizer already attempted first, above; reaching here means
    // it is unconfigured or failed open.)
    let max_prompt_chars = provider.context_window().saturating_sub(4000) * CHARS_PER_TOKEN;
    let summary_max_chars = crate::config::config().compaction.summary_max_chars;
    let (builtin_anchors, builtin_chars) =
        builtin_evidence(&messages, existing_summary.as_ref(), max_prompt_chars, summary_max_chars);
    let (prompt, dropped_chars) =
        build_compaction_prompt_with_drop(&messages, existing_summary.as_ref(), max_prompt_chars, summary_max_chars);
    if dropped_chars > 0 {
        // Logged LOUDLY (2026-10-19): the truncation used to be SILENT — nothing
        // in the prompt or the logs said the span was incomplete, so a degraded
        // summary was indistinguishable from a good one. The in-band marker
        // also described the cut BACKWARDS ("earlier conversation truncated"
        // while actually dropping the earlier content).
        //
        // The cut itself is CORRECT: the summary is a STATE document (see
        // `SUMMARY_PROMPT`), so it is built from the most recent messages and
        // the full transcript still holds the rest. The coordinator initially
        // read this the other way round and a mutation probe proved the
        // inverted claim wrong — recorded in the doc comment on
        // `build_compaction_prompt`.
        crate::logging::warn(&format!(
            "compaction prompt truncated: dropped {dropped_chars} OLDEST chars of the span \
to fit max_prompt_chars={max_prompt_chars} (the summary is built from the most recent \
messages; the full transcript remains on disk)"
        ));
    }

    // Generate summary using simple completion
    let (first_summary, usage) = provider
        .complete_simple_with_usage(
            &prompt,
            "You are a helpful assistant that summarizes conversations.",
        )
        .await
        .inspect_err(|error| {
            crate::telemetry::record_simple_completion_failure_usage(
                None,
                crate::telemetry::UsageSource::Compaction,
                error,
            );
        })?;
    crate::telemetry::record_simple_completion_usage(
        None,
        provider.name(),
        &provider.model(),
        crate::telemetry::UsageSource::Compaction,
        usage,
    );

    let first_check = crate::evidence_fluent::accept_compaction_summary_with(
        &first_summary,
        &builtin_anchors,
        builtin_chars,
        crate::config::config().compaction.summary_max_chars,
    );
    let (summary, retried) = if let crate::evidence_fluent::CompactionSummaryVerdict::TooLong {
        chars,
        max,
    } = first_check.verdict
    {
        match corrective_retry_summary(provider.clone(), &first_summary, chars, max).await {
            Some(new_text) => (new_text, true),
            None => (first_summary, true),
        }
    } else {
        (first_summary, false)
    };

    Ok(CompactionResult {
        summary_text: summary,
        openai_encrypted_content: None,
        covers_up_to_turn: messages.len(),
        duration_ms: start.elapsed().as_millis() as u64,
        summarized_messages: messages.len(),
        summarizer: "builtin",
        evidence_anchors: builtin_anchors,
        span_chars: builtin_chars,
        retried,
        },
    )
}

/// Attempt the configured external summary command, if any.
///
/// Returns the summary text on success, or None to fall through to the
/// built-in summarizer. Every failure mode fails open: unconfigured, invalid
/// command line, spawn failure, non-zero exit, empty output, timeout.
/// Oversize output is truncated at a char boundary instead of failing.
///
/// Like every other hook, the command runs with `JCODE_HOOKS_DISABLED=1`, so
/// a command that itself invokes jcode cannot recurse into another summary.
async fn run_summary_command(
    messages: &[Message],
    existing_summary: Option<&Summary>,
    mode_label: &str,
) -> Option<String> {
    let command_line = crate::config::config()
        .compaction
        .summary_command
        .clone()
        .map(|command| command.trim().to_string())
        .filter(|command| !command.is_empty())?;
    let request_json = serde_json::json!({
        "event": "summarize",
        "mode": mode_label,
        "message_count": messages.len(),
        "existing_summary": existing_summary.map(|summary| summary.text.as_str()),
        "messages": messages,
    })
    .to_string();

    let parts = match crate::terminal_launch::parse_hook_command(&command_line) {
        Ok(parts) => parts,
        Err(error) => {
            crate::logging::warn(&format!(
                "Summary command '{command_line}' is invalid: {error} (using built-in summarizer)"
            ));
            return None;
        }
    };
    let (program, args) = parts.split_first().expect("parser guarantees a program");
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    cmd.env("JCODE_HOOKS_DISABLED", "1");
    cmd.env("JCODE_HOOK_EVENT", "summarize");
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(error) => {
            crate::logging::warn(&format!(
                "Summary command '{command_line}' failed to start: {error} (using built-in summarizer)"
            ));
            return None;
        }
    };
    // One deadline covers the whole interaction: a child that never reads
    // stdin can no longer wedge the write before the timeout starts, and
    // stdout is capped while reading so a runaway child is killed at the
    // limit instead of buffered without bound.
    let timeout = std::time::Duration::from_millis(
        crate::config::config()
            .compaction
            .summary_command_timeout_ms
            .max(1),
    );
    let deadline = tokio::time::Instant::now() + timeout;
    // Stdin and stdout run concurrently: a summarizer that streams stdout
    // while incrementally reading stdin would otherwise deadlock against a
    // sequential write-then-drain (each side blocking on the other's full
    // pipe). One shared deadline covers both halves; expiry kills the child.
    let stdin_future = async {
        if let Some(mut stdin) = child.stdin.take() {
            use tokio::io::AsyncWriteExt;
            let result = tokio::time::timeout_at(deadline, async {
                stdin.write_all(request_json.as_bytes()).await?;
                stdin.shutdown().await
            })
            .await;
            match result {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(format!("stdin write failed: {error}")),
                Err(_elapsed) => Some(format!(
                    "stdin write timed out after {}ms",
                    timeout.as_millis()
                )),
            }
        } else {
            None
        }
    };
    let stdout_future = async {
        use tokio::io::AsyncReadExt;
        let mut capped: Vec<u8> = Vec::new();
        if let Some(stdout) = child.stdout.take() {
            let mut limited = stdout.take((SUMMARY_COMMAND_STDOUT_LIMIT + 1) as u64);
            if tokio::time::timeout_at(deadline, limited.read_to_end(&mut capped))
                .await
                .is_err()
            {
                return (
                    capped,
                    Some(format!(
                        "stdout read timed out after {}ms",
                        timeout.as_millis()
                    )),
                );
            }
        }
        (capped, None)
    };
    let (stdin_error, (mut capped, stdout_error)) = tokio::join!(stdin_future, stdout_future);
    if let Some(reason) = stdin_error.or(stdout_error) {
        let _ = child.kill().await;
        crate::logging::warn(&format!(
            "Summary command '{command_line}' {reason} (using built-in summarizer)"
        ));
        return None;
    }
    let status = match tokio::time::timeout_at(deadline, child.wait()).await {
        Ok(Ok(status)) => status,
        Ok(Err(error)) => {
            crate::logging::warn(&format!(
                "Summary command '{command_line}' failed: {error} (using built-in summarizer)"
            ));
            return None;
        }
        Err(_elapsed) => {
            let _ = child.kill().await;
            crate::logging::warn(&format!(
                "Summary command '{command_line}' timed out after {}ms (using built-in summarizer)",
                timeout.as_millis()
            ));
            return None;
        }
    };
    let output_truncated = capped.len() > SUMMARY_COMMAND_STDOUT_LIMIT;
    if output_truncated {
        capped.truncate(SUMMARY_COMMAND_STDOUT_LIMIT);
    }
    // Over-limit output closed the pipe early, so the child typically dies
    // of SIGPIPE with a nonzero status; the truncation is the documented
    // outcome, not a failure. The exit check applies only when all output
    // was read.
    if !output_truncated && !status.success() {
        crate::logging::warn(&format!(
            "Summary command '{command_line}' exited with {:?} (using built-in summarizer)",
            status.code()
        ));
        return None;
    }
    if output_truncated {
        crate::logging::warn(&format!(
            "Summary command output exceeds {} bytes; truncating",
            SUMMARY_COMMAND_STDOUT_LIMIT
        ));
    }
    // capped is already cut at the byte limit; trim to a char boundary so no
    // split UTF-8 sequence survives (lossy conversion would inflate it back
    // over the limit with replacement chars).
    let mut end = capped.len();
    while end > 0 && std::str::from_utf8(&capped[..end]).is_err() {
        end -= 1;
    }
    capped.truncate(end);
    let stdout = String::from_utf8_lossy(&capped);
    let summary = stdout.trim();
    if summary.is_empty() {
        return None;
    }
    Some(summary.to_string())
}

pub async fn build_transfer_compaction_state(
    provider: Arc<dyn Provider>,
    messages: Vec<Message>,
    existing_state: Option<crate::session::StoredCompactionState>,
) -> Result<Option<crate::session::StoredCompactionState>> {
    let existing_summary = existing_state.as_ref().map(|state| Summary {
        text: state.summary_text.clone(),
        openai_encrypted_content: state.openai_encrypted_content.clone(),
        covers_up_to_turn: state.covers_up_to_turn,
        original_turn_count: state.original_turn_count,
    });

    if messages.is_empty() {
        return Ok(existing_state.map(|mut state| {
            state.compacted_count = 0;
            state
        }));
    }

    let prior_turns = existing_state
        .as_ref()
        .map(|state| state.original_turn_count.max(state.covers_up_to_turn))
        .unwrap_or(0);
    let result =
        generate_compaction_artifact(provider, messages.clone(), existing_summary, "transfer")
            .await?;
    let total_turns = prior_turns + messages.len();

    // The transferred session is created with its messages CLEARED and
    // `compacted_count: 0`, so the summary is the ONLY record of what was
    // transferred. A bad summary here does not merely fail to compact — it
    // loses the transferred content outright. So the gate runs here too, and
    // a refusal FAILS THE TRANSFER LOUDLY rather than creating a session
    // whose entire content is a truncated summary.
    let check = crate::evidence_fluent::accept_compaction_summary_with(
        &result.summary_text,
        &result.evidence_anchors,
        result.span_chars,
        crate::config::config().compaction.summary_max_chars,
    );
    if !check.is_accepted() {
        crate::logging::warn(&format!(
            "[compaction] Transfer aborted: the {} summarizer's output was refused ({}). The transfer would have created a session whose only content is that summary, so it was not created.",
            result.summarizer,
            check.verdict,
        ));
        crate::runtime_memory_log::emit_event(
            crate::runtime_memory_log::RuntimeMemoryLogEvent::new(
                "compaction_summary_refused",
                "transfer_summary_gate_refusal",
            )
            .with_detail(format!(
                "verdict={}, summarizer={}, summary_chars={}, span_chars={}, floor={}",
                check.verdict,
                result.summarizer,
                result.summary_text.chars().count(),
                result.span_chars,
                check.floor,
            ))
            .force_attribution(),
        );
        return Err(anyhow::anyhow!(
            "transfer aborted: the summarizer's output failed the summary gate ({})",
            check.verdict
        ));
    }

    Ok(Some(crate::session::StoredCompactionState {
        summary_text: result.summary_text,
        openai_encrypted_content: result.openai_encrypted_content,
        covers_up_to_turn: total_turns,
        original_turn_count: total_turns,
        compacted_count: 0,
        trigger: Some("transfer".to_string()),
        summarizer: Some(result.summarizer.to_string()),
        mode: None,
    }))
}

/// May this process append refusal diagnostics to the on-disk log directory?
///
/// A unit test that never chose a home must not write into the developer's real
/// `~/.jcode/logs`. It did: the compaction gate suite grew
/// `refused-compaction-summaries.log` by ~2 KB per run, so the file held dozens
/// of fabricated refusals exactly when someone went looking for a real one.
/// Tests that verify this file set `JCODE_HOME` to a temp dir and keep working.
fn refusal_persistence_allowed() -> bool {
    !(cfg!(test) && std::env::var_os("JCODE_HOME").is_none())
}

/// Persist a refused compaction summary's full text to a dedicated,
/// bounded/rotated file so it can be grepped later, without bloating the
/// ordinary log.
///
/// File: `<logs_dir>/refused-compaction-summaries.log`. Rotated to `.1`
/// when it exceeds ~1 MB; oldest half truncated if a single append still
/// overflows. A pointer (path + char count) is also written to the ordinary
/// log so a coordinator knows where to look.
fn persist_refused_compaction_summary(
    check: &crate::evidence_fluent::CompactionSummaryCheck,
    result: &CompactionResult,
    trigger: &str,
    messages_kept: usize,
    refusals: usize,
) {
    const MAX_BYTES: u64 = 1_000_000;
    const KEEP_BYTES: u64 = 500_000;

    if !refusal_persistence_allowed() {
        return;
    }

    let Ok(dir) = crate::storage::logs_dir() else {
        return;
    };
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("refused-compaction-summaries.log");

    // Rotate when the file has grown too large.
    if let Ok(meta) = std::fs::metadata(&path)
        && meta.len() > MAX_BYTES
    {
        let rotated = dir.join("refused-compaction-summaries.log.1");
        let _ = std::fs::remove_file(&rotated);
        let _ = std::fs::rename(&path, &rotated);
    }

    {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            let ts = chrono::Utc::now().to_rfc3339();
            let _ = writeln!(f, "===== refused compaction summary @ {} =====", ts);
            let _ = writeln!(
                f,
                "verdict={} summarizer={} trigger={} summary_chars={} span_chars={} floor={} messages_kept={} refusals={}",
                check.verdict,
                result.summarizer,
                trigger,
                result.summary_text.chars().count(),
                result.span_chars,
                check.floor,
                messages_kept,
                refusals,
            );
            let _ = writeln!(f, "----- body ({} chars) -----", result.summary_text.chars().count());
            let _ = f.write_all(result.summary_text.as_bytes());
            let _ = writeln!(f);
            let _ = writeln!(f, "===== end =====");
            let _ = f.flush();
        }
    }

    // Bound a single oversized append.
    if let Ok(meta) = std::fs::metadata(&path)
        && meta.len() > MAX_BYTES
        && let Ok(data) = std::fs::read(&path)
    {
        let keep = KEEP_BYTES as usize;
        let start = data.len().saturating_sub(keep);
        let mut s = start;
        while s < data.len() && data[s] != b'\n' {
            s += 1;
        }
        let s = if s < data.len() { s + 1 } else { start };
        let _ = std::fs::write(&path, &data[s..]);
    }

    crate::logging::warn(&format!(
        "[compaction] Refused summary text persisted to {} ({} chars). Grep for 'refused compaction summary'.",
        path.display(),
        result.summary_text.chars().count(),
    ));
}

#[cfg(test)]
#[path = "compaction_tests.rs"]
mod tests;
