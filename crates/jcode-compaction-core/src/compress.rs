//! Content-aware tool-result compressor.
//!
//! Reimplemented in Rust from headroom's approach (headroomlabs-ai/headroom):
//! keep error/fatal/panic/traceback/backtrace lines, keep head N + tail M
//! lines, and collapse runs of identical or whitespace-equivalent boilerplate
//! into a single counted marker. Every surviving *content* line is emitted
//! byte-for-byte identical to its source line; only the synthetic markers are
//! new text.
//!
//! Apply at tool-result storage time so the live context benefits, not just
//! compaction. See `compress_tool_result`.

use std::collections::HashMap;

/// Number of leading lines always retained.
pub const COMPRESS_HEAD_LINES: usize = 20;
/// Number of trailing lines always retained.
pub const COMPRESS_TAIL_LINES: usize = 10;
/// Minimum run length before a run of identical/whitespace-equivalent lines
/// is collapsed into a marker instead of being emitted verbatim.
const COMPRESS_COLLAPSE_MIN_RUN: usize = 3;

/// Compress a tool result using the default head/tail budget.
pub fn compress_tool_result(content: &str) -> String {
    compress(content, COMPRESS_HEAD_LINES, COMPRESS_TAIL_LINES)
}

/// Compress with an explicit head/tail budget (handy for tests and callers
/// with different budgets).
pub fn compress(content: &str, head: usize, tail: usize) -> String {
    let lines: Vec<&str> = content.split('\n').collect();
    let n = lines.len();

    // Important lines: anything mentioning an error-class keyword. These are
    // never collapsed and always survive.
    let mut important = vec![false; n];
    for (i, l) in lines.iter().enumerate() {
        if is_important(l) {
            important[i] = true;
        }
    }

    // Retained lines: head, tail, and important. Survive verbatim unless they
    // belong to a collapsible boilerplate run (handled below).
    let mut retained = vec![false; n];
    let head_n = head.min(n);
    retained[..head_n].fill(true);
    let tail_start = n.saturating_sub(tail);
    retained[tail_start..].fill(true);
    for (i, is_important_line) in important.iter().enumerate() {
        if *is_important_line {
            retained[i] = true;
        }
    }

    // Phase A: find maximal runs of identical (after whitespace normalisation)
    // lines. A run is collapsible when it is long enough and contains no
    // important line.
    let mut collapsible = vec![false; n];
    let mut i = 0;
    while i < n {
        let key = normalize(lines[i]);
        let mut j = i;
        while j < n && normalize(lines[j]) == key {
            j += 1;
        }
        let run_len = j - i;
        let has_important = (i..j).any(|k| important[k]);
        if run_len >= COMPRESS_COLLAPSE_MIN_RUN && !has_important {
            collapsible[i..j].fill(true);
        }
        i = j;
    }

    // Phase B: emit. Collapsible runs become `first line + counted marker`.
    // Retained/important lines survive verbatim. Everything else (middle
    // noise that is not a collapsible run) is dropped, accumulated into a
    // single counted `... (N lines omitted)` marker per contiguous block.
    let mut out: Vec<String> = Vec::new();
    let mut idx = 0;
    while idx < n {
        if collapsible[idx] {
            let key = normalize(lines[idx]);
            let mut j = idx;
            while j < n && collapsible[j] && normalize(lines[j]) == key {
                j += 1;
            }
            out.push(lines[idx].to_string());
            out.push(format!("... ({} similar lines collapsed)", j - idx - 1));
            idx = j;
            continue;
        }
        if retained[idx] || important[idx] {
            out.push(lines[idx].to_string());
            idx += 1;
            continue;
        }
        // Dropped block.
        let mut j = idx;
        let mut count = 0usize;
        while j < n && !collapsible[j] && !retained[j] && !important[j] {
            j += 1;
            count += 1;
        }
        if count > 0 {
            out.push(format!("... ({} lines omitted)", count));
        }
        idx = j;
    }

    out.join("\n")
}

/// Tools whose output is log-shaped and safe to compress. `bash` first; a
/// blanket cap is deliberately NOT used, because `read` output and source
/// files must survive byte-for-byte.
pub fn is_compressible_tool(tool_name: &str) -> bool {
    matches!(tool_name, "bash")
}

/// Minimum output size before compression is even considered.
pub const COMPRESS_MIN_CHARS: usize = 4096;
/// Minimum line count before compression is even considered.
pub const COMPRESS_MIN_LINES: usize = 40;
/// A normalized line must appear at least this many times to count as a
/// repetition-heavy run.
pub const COMPRESS_MIN_REPEAT_COUNT: usize = 5;

/// Whether tool-result compression is enabled at all.
///
/// Default OFF: flip with `JCODE_TOOL_COMPRESS=1` (or true/yes/on). Follows
/// the `JCODE_PLAN_REINJECT` precedent: the change is only provably safe
/// behind an explicit opt-in until measured.
pub fn tool_compress_enabled() -> bool {
    enabled_from_env_value(std::env::var("JCODE_TOOL_COMPRESS").ok().as_deref())
}

/// Pure env parsing and the only place the accepted spellings live, so they are
/// testable without touching the process environment.
pub fn enabled_from_env_value(value: Option<&str>) -> bool {
    match value {
        Some(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Whether `content` is repetition-heavy (log-shaped: many near-identical
/// lines). A long linear file with all-distinct lines returns false, so it
/// passes through untouched.
pub fn is_repetition_heavy(content: &str) -> bool {
    let lines: Vec<&str> = content.split('\n').collect();
    if lines.len() < COMPRESS_MIN_LINES {
        return false;
    }
    let mut counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for l in &lines {
        *counts.entry(normalize(l)).or_insert(0) += 1;
    }
    let max_repeat = counts.values().copied().max().unwrap_or(0);
    let unique = counts.len();
    let total = lines.len();
    max_repeat >= COMPRESS_MIN_REPEAT_COUNT
        || (total > 0 && (unique as f64 / total as f64) < 0.5)
}

/// Whether this particular tool result should be compressed.
pub fn should_compress(tool_name: &str, content: &str) -> bool {
    should_compress_when_enabled(tool_name, content, tool_compress_enabled())
}

/// The gate with the enable switch passed in, so tests can exercise both
/// branches without mutating the process env (env mutation from parallel tests
/// races and made the enabled branch fail intermittently, observed 2026-11-06).
pub fn should_compress_when_enabled(tool_name: &str, content: &str, enabled: bool) -> bool {
    if !enabled {
        return false;
    }
    if !is_compressible_tool(tool_name) {
        return false;
    }
    if content.chars().count() < COMPRESS_MIN_CHARS {
        return false;
    }
    if content.lines().count() < COMPRESS_MIN_LINES {
        return false;
    }
    is_repetition_heavy(content)
}

/// Compress `content` only when eligible; otherwise return it unchanged.
/// Single call site helper for tool-result paths.
pub fn maybe_compress_tool_output(tool_name: &str, content: &str) -> String {
    maybe_compress_tool_output_when_enabled(tool_name, content, tool_compress_enabled())
}

/// `maybe_compress_tool_output` with the enable switch passed in (tests).
pub fn maybe_compress_tool_output_when_enabled(
    tool_name: &str,
    content: &str,
    enabled: bool,
) -> String {
    if should_compress_when_enabled(tool_name, content, enabled) {
        compress_tool_result(content)
    } else {
        content.to_string()
    }
}

// ---------------------------------------------------------------------------
// Session-scoped tool-result dedup
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit offset basis (primary digest).
const FNV_OFFSET_A: u64 = 0xcbf2_9ce4_8422_2325;
/// A second, independent FNV-1a seed so a 64-bit collision alone cannot make
/// two different payloads compare equal.
const FNV_OFFSET_B: u64 = 0x8422_2325_cbf2_9ce4;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn fnv1a(bytes: &[u8], offset: u64) -> u64 {
    let mut hash = offset;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// One previously observed tool result, keyed by its primary digest.
#[derive(Clone, Debug)]
struct DedupEntry {
    second_hash: u64,
    chars: usize,
    lines: usize,
    call_id: String,
    tool_name: String,
    digest_hex: String,
}

/// Session-scoped dedup for byte-identical tool results.
///
/// Deterministic by construction: for one fixed sequence of
/// `(call_id, tool_name, content)` observations, a fresh manager always emits
/// exactly the same bytes, so replaying a session reproduces the same prompt
/// prefix and cannot break the prompt cache. The first occurrence of any
/// content is passed through verbatim; a later byte-identical occurrence is
/// replaced by a short reference naming the original tool call (and a content
/// digest), so the omitted body stays recoverable from the session transcript.
///
/// Disabled unless the existing `JCODE_TOOL_COMPRESS` switch is on, matching
/// the compressor this module already ships. A disabled manager records
/// nothing, so enabling it later starts from a clean, deterministic state.
#[derive(Default)]
pub struct ToolResultDedup {
    seen: HashMap<u64, DedupEntry>,
}

impl ToolResultDedup {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed one tool result and return the text to send to the model.
    pub fn observe(&mut self, call_id: &str, tool_name: &str, content: &str) -> String {
        self.observe_when_enabled(call_id, tool_name, content, tool_compress_enabled())
    }

    /// `observe` with the enable switch passed in, so tests never mutate the
    /// process environment (same convention as `should_compress_when_enabled`).
    pub fn observe_when_enabled(
        &mut self,
        call_id: &str,
        tool_name: &str,
        content: &str,
        enabled: bool,
    ) -> String {
        if !enabled || content.is_empty() {
            return content.to_string();
        }

        let primary = fnv1a(content.as_bytes(), FNV_OFFSET_A);
        let secondary = fnv1a(content.as_bytes(), FNV_OFFSET_B);
        let chars = content.chars().count();

        if let Some(entry) = self.seen.get(&primary) {
            if entry.second_hash == secondary && entry.chars == chars {
                let reference = dedup_reference(
                    &entry.call_id,
                    &entry.tool_name,
                    entry.lines,
                    entry.chars,
                    &entry.digest_hex,
                );
                // Only substitute when it actually shrinks the payload; a tiny
                // result is cheaper than the reference that points at it.
                if reference.len() < content.len() {
                    return reference;
                }
                return content.to_string();
            }
        }

        self.seen.entry(primary).or_insert_with(|| DedupEntry {
            second_hash: secondary,
            chars,
            lines: content.lines().count(),
            call_id: call_id.to_string(),
            tool_name: tool_name.to_string(),
            digest_hex: format!("{:016x}{:016x}", primary, secondary),
        });
        content.to_string()
    }

    /// Drop all recorded results, e.g. when the transcript is rewritten by
    /// compaction or rewind and old references may no longer resolve.
    pub fn clear(&mut self) {
        self.seen.clear();
    }

    /// Number of distinct results recorded (diagnostics and tests).
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

/// The stable reference emitted in place of a repeated tool result. Its bytes
/// depend only on the original call, so it is deterministic across replays.
pub fn dedup_reference(
    original_call_id: &str,
    tool_name: &str,
    lines: usize,
    chars: usize,
    digest_hex: &str,
) -> String {
    let digest_prefix = &digest_hex[..digest_hex.len().min(16)];
    format!(
        "[dedup: identical to earlier tool result id={original_call_id} tool={tool_name} \
         ({lines} lines, {chars} chars, digest={digest_prefix}) - body omitted; \
         the earlier result remains in this session]"
    )
}

fn normalize(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_important(line: &str) -> bool {
    let l = line.to_lowercase();
    l.contains("error")
        || l.contains("fatal")
        || l.contains("panic")
        || l.contains("traceback")
        || l.contains("backtrace")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_important_lines() {
        let src = "info 1\nerror: boom\ninfo 2\nfatal: crash\npanic: oops\n\
                   Traceback (most recent call last):\n  File x\nBacktrace:\n  at y\n";
        let out = compress_tool_result(src);
        for kw in [
            "error: boom",
            "fatal: crash",
            "panic: oops",
            "Traceback (most recent call last):",
            "Backtrace:",
        ] {
            assert!(out.contains(kw), "missing {kw}\nout: {out}");
        }
    }

    #[test]
    fn keeps_head_and_tail() {
        let src: String = (0..40).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        let out = compress_tool_result(&src);
        for i in 0..20 {
            assert!(out.contains(&format!("line {i}")), "missing head line {i}");
        }
        for i in 30..40 {
            assert!(out.contains(&format!("line {i}")), "missing tail line {i}");
        }
    }

    #[test]
    fn collapses_identical_run() {
        let src = (0..50).map(|_| "x").collect::<Vec<_>>().join("\n");
        let out = compress_tool_result(&src);
        assert!(out.contains("similar lines collapsed"), "no collapse marker:\n{out}");
        // Far fewer than 50 copies of "x" survive.
        assert!(out.matches("\nx").count() + if out.starts_with("x") { 1 } else { 0 } < 5,
                "too many surviving x lines:\n{out}");
    }

    #[test]
    fn whitespace_equivalent_collapse() {
        let src = (0..40)
            .map(|_| "  hello   world  ")
            .collect::<Vec<_>>()
            .join("\n");
        // Mix in a whitespace variant to prove equivalence.
        let src = src.replace("  hello   world  \n  hello   world  \n", "  hello   world  \nhello world\n");
        let out = compress_tool_result(&src);
        assert!(out.contains("similar lines collapsed"), "no collapse:\n{out}");
    }

    #[test]
    fn fatal_at_item_67_survives() {
        let mut v: Vec<String> = (0..200).map(|i| format!("INFO processing item {i}")).collect();
        v[66] = "FATAL: disk full at item 66".to_string();
        let src = v.join("\n");
        let out = compress_tool_result(&src);
        assert!(
            out.contains("FATAL: disk full at item 66"),
            "fatal line did not survive:\n{}",
            &out[..out.len().min(400)]
        );
    }

    #[test]
    fn boilerplate_10k_shrinks_below_1k() {
        let line = "INFO 2026-11-01T00:00:00Z worker: processing batch ok";
        let src = (0..340).map(|_| line).collect::<Vec<_>>().join("\n");
        assert!(src.len() > 9000, "src len {}", src.len());
        let out = compress_tool_result(&src);
        assert!(out.len() < 1000, "out len {} >= 1000\nout: {}", out.len(), out);
    }

    #[test]
    fn surviving_content_lines_are_byte_for_byte() {
        let src = "alpha\nbeta\ngamma\ndelta\nepsilon\n";
        let out = compress_tool_result(&src);
        let src_lines: Vec<&str> = src.split('\n').collect();
        for ol in out.split('\n') {
            // Skip synthetic markers.
            if ol.starts_with("... (") && ol.ends_with(")") {
                continue;
            }
            assert!(
                src_lines.contains(&ol),
                "output line not byte-identical to a source line: {ol:?}"
            );
        }
    }

    #[test]
    fn empty_input() {
        assert_eq!(compress_tool_result(""), "");
    }

    #[test]
    fn preserves_trailing_newline() {
        let src = "a\nb\nc\n";
        let out = compress_tool_result(src);
        assert!(out.ends_with('\n'), "trailing newline lost: {out:?}");
    }

    #[test]
    fn whitespace_variants_collapse_together() {
        // Lines differing only in internal/edge whitespace are equivalent.
        let src = (0..40)
            .map(|i| {
                if i % 2 == 0 {
                    "  hello   world  ".to_string()
                } else {
                    "hello world".to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
        let out = compress_tool_result(&src);
        assert!(out.contains("similar lines collapsed"), "no collapse:\n{out}");
    }

    #[test]
    fn case_insensitive_important() {
        let mut big = vec!["INFO".to_string(); 40];
        big[5] = "ERROR: x".to_string();
        big[30] = "FATAL: y".to_string();
        let src = big.join("\n");
        let out = compress_tool_result(&src);
        assert!(out.contains("ERROR: x"));
        assert!(out.contains("FATAL: y"));
    }

    #[test]
    fn read_is_not_compressible() {
        assert!(!is_compressible_tool("read"));
        assert!(!is_compressible_tool("grep"));
        assert!(is_compressible_tool("bash"));
    }

    #[test]
    fn repetition_heavy_detects_duplicates() {
        let line = "INFO 2026-11-01T00:00:00Z worker: processing batch ok";
        let src = (0..200).map(|_| line).collect::<Vec<_>>().join("\n");
        assert!(is_repetition_heavy(&src));
    }

    #[test]
    fn distinct_lines_not_repetition_heavy() {
        let src: String = (0..200).map(|i| format!("unique line number {}", i)).collect::<Vec<_>>().join("\n");
        assert!(!is_repetition_heavy(&src));
    }

    #[test]
    fn should_compress_false_for_read_even_large() {
        let line = "x";
        let src = (0..200).map(|_| line).collect::<Vec<_>>().join("\n");
        assert!(!should_compress("read", &src));
    }

    #[test]
    fn maybe_compress_passthrough_when_disabled() {
        let line = "INFO ok";
        let src = (0..200).map(|_| line).collect::<Vec<_>>().join("\n");
        let out = maybe_compress_tool_output_when_enabled("bash", &src, false);
        assert_eq!(out, src);
    }

    #[test]
    fn maybe_compress_compresses_when_enabled() {
        let line = "INFO 2026-11-01T00:00:00Z worker: processing batch ok";
        let src = (0..200).map(|_| line).collect::<Vec<_>>().join("\n");
        let out = maybe_compress_tool_output_when_enabled("bash", &src, true);
        assert!(out.len() < src.len(), "expected shrink; src={} out={}", src.len(), out.len());
    }

    #[test]
    fn enabled_from_env_value_accepts_the_documented_spellings() {
        for on in ["1", "true", "TRUE", " yes ", "on"] {
            assert!(enabled_from_env_value(Some(on)), "{on} must enable");
        }
        for off in ["", "0", "false", "off", "no", "2"] {
            assert!(!enabled_from_env_value(Some(off)), "{off} must not enable");
        }
        assert!(!enabled_from_env_value(None), "unset must be off");
    }

    #[test]
    fn emptying_the_env_switch_is_the_default_off_path() {
        // The public entry point must be a no-op on this machine's default
        // (unset switch), which is what every non-opted-in session sees.
        if std::env::var("JCODE_TOOL_COMPRESS").is_ok() {
            return;
        }
        let line = "INFO ok";
        let src = (0..200).map(|_| line).collect::<Vec<_>>().join("\n");
        assert_eq!(maybe_compress_tool_output("bash", &src), src);
    }

    fn long_body(tag: &str) -> String {
        (0..40)
            .map(|i| format!("{tag} line {i} with enough content to make a dedup reference worth it"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn dedup_first_occurrence_untouched_second_becomes_reference() {
        let mut dedup = ToolResultDedup::new();
        let body = long_body("alpha");

        let first = dedup.observe_when_enabled("call_a", "read", &body, true);
        assert_eq!(first, body, "first occurrence must be byte-identical to source");
        assert_eq!(dedup.len(), 1);

        let second = dedup.observe_when_enabled("call_b", "read", &body, true);
        assert_ne!(second, body, "second identical result must be replaced");
        assert!(second.starts_with("[dedup:"), "unexpected reference: {second}");
        assert!(second.len() < body.len(), "reference must shrink the payload");
    }

    #[test]
    fn dedup_different_bytes_never_dedup() {
        let mut dedup = ToolResultDedup::new();
        let a = long_body("alpha");
        let mut b = long_body("alpha");
        // Same length, one byte different: must not be treated as a repeat.
        b = b.replacen("alpha line 0", "alpha line_0", 1);
        assert_ne!(a, b);

        let first = dedup.observe_when_enabled("call_a", "read", &a, true);
        let second = dedup.observe_when_enabled("call_b", "read", &b, true);
        assert_eq!(first, a);
        assert_eq!(second, b, "different bytes must pass through untouched");
        assert_eq!(dedup.len(), 2);
    }

    #[test]
    fn dedup_reference_names_original_so_it_can_be_recovered() {
        let mut dedup = ToolResultDedup::new();
        let body = long_body("alpha");
        let chars = body.chars().count();
        let lines = body.lines().count();

        dedup.observe_when_enabled("call_original_123", "read", &body, true);
        let reference = dedup.observe_when_enabled("call_repeat_456", "read", &body, true);

        assert!(reference.contains("id=call_original_123"), "reference lost the original id: {reference}");
        assert!(!reference.contains("call_repeat_456"), "reference must name the original, not the repeat");
        assert!(reference.contains("tool=read"), "reference lost the tool name: {reference}");
        assert!(reference.contains(&format!("({lines} lines")), "reference lost the line count: {reference}");
        assert!(reference.contains(&format!("{chars} chars")), "reference lost the char count: {reference}");
        assert!(reference.contains("digest="), "reference lost the digest: {reference}");
    }

    #[test]
    fn dedup_is_deterministic_across_fresh_managers() {
        let sequence = [
            ("call_1", "read", long_body("one")),
            ("call_2", "bash", long_body("two")),
            ("call_3", "read", long_body("one")),
            ("call_4", "read", long_body("two")),
            ("call_5", "read", long_body("one")),
        ];

        let replay = || {
            let mut dedup = ToolResultDedup::new();
            sequence
                .iter()
                .map(|(id, tool, content)| dedup.observe_when_enabled(id, tool, content, true))
                .collect::<Vec<_>>()
        };

        let a = replay();
        let b = replay();
        assert_eq!(a, b, "a fresh manager must reproduce identical bytes");
        // Non-repeat, first-repeat, and repeat-of-repeat all behave.
        assert_eq!(a[0], sequence[0].2);
        assert_eq!(a[1], sequence[1].2);
        assert!(a[2].starts_with("[dedup:"));
        assert!(a[3].starts_with("[dedup:"));
        assert!(a[4].starts_with("[dedup:"));
        // The transient tail (digest) stays stable across replays.
        assert_eq!(a[4], b[4]);
    }

    #[test]
    fn dedup_disabled_records_nothing_and_passes_through() {
        let mut dedup = ToolResultDedup::new();
        let body = long_body("alpha");
        let out = dedup.observe_when_enabled("call_a", "read", &body, false);
        assert_eq!(out, body);
        assert!(dedup.is_empty(), "disabled manager must not record");
    }

    #[test]
    fn dedup_does_not_inflate_tiny_results() {
        let mut dedup = ToolResultDedup::new();
        dedup.observe_when_enabled("call_a", "bash", "ok", true);
        let out = dedup.observe_when_enabled("call_b", "bash", "ok", true);
        assert_eq!(out, "ok", "a tiny result is cheaper than its reference");
    }

    #[test]
    fn dedup_clear_forgets_prior_results() {
        let mut dedup = ToolResultDedup::new();
        let body = long_body("alpha");
        dedup.observe_when_enabled("call_a", "read", &body, true);
        dedup.clear();
        let out = dedup.observe_when_enabled("call_b", "read", &body, true);
        assert_eq!(out, body, "after clear, the same body is a first occurrence again");
    }
}
