#!/usr/bin/env bash
# ~/bin/jcode-historian
# session_end observer: consolidate the closed session into memory.
# Env: JCODE_HOOK_EVENT, JCODE_HOOK_SESSION_ID. Spawns headless, exits 0 immediately.
# Fail-open by design: hook exit code never breaks the session that triggered it.
[ "$JCODE_HOOK_EVENT" = "session_end" ] || exit 0
[ -n "$JCODE_HOOK_SESSION_ID" ] || exit 0
# The session file must exist: forked/resumed worker sessions can fire
# session_end with a runtime ID that was never persisted. Without this
# guard the historian flails (find ~, ls elsewhere) then crashes,
# burning hundreds of k tokens for nothing (2026-10-04: 8 dead runs).
[ -f "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" ] || exit 0
# Swarm workers carry parent_id (same tag the picker filters on); their
# transcripts are task chatter already captured in report files, so
# consolidating them pollutes the corpus. Skip them (2026-10-09: raccoon's
# 2KB test notes spawned a 5-min consolidation run). No python/jq needed:
# grep the parent_id field in either JSON shape (`"parent_id": "…" pretty
# or `"parent_id":"…"` compact; `null` = user session, keep going).
if grep -q '"parent_id": *"[^"]' "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null; then
  exit 0
fi
# Empty sessions carry nothing to consolidate: a bare open-close (or a
# crashed-before-first-write stub) has zero user/assistant message volume,
# so spawning a 5-min consolidate run can only NOOP. Skip the spawn, not
# just the writes (2026-10-10: 15 zero-message + 78 one-to-two-message
# session files on disk; user idea — don't burn the run at all).
# Counts "role" markers with grep (no python/jq in hooks): fewer than 2
# user/assistant turns = nothing durable to extract. A single greeting
# exchange stays under the bar on purpose — "hi" is not a memory.
if [ "$(grep -o '"role"[ ]*:[ ]*"\(user\|assistant\)"' "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null | wc -l)" -lt 2 ]; then
  exit 0
fi
# Timeout-bounded; empty extraction writes nothing.
# Provider auto-detect is the default; no --model flag needed.
# Recursion guard (JCODE_HOOKS_DISABLED=1) means the nested `jcode run`
# will not re-trigger hooks.
timeout 300 /home/sk/.jcode/builds/custom \
  run --parent "$JCODE_HOOK_SESSION_ID" "Consolidate session $JCODE_HOOK_SESSION_ID into memory. You see its current (possibly compacted) transcript via this resume. The FULL raw history — every message before any compaction — lives on disk at ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json (messages array; role/content blocks) plus the append log $JCODE_HOOK_SESSION_ID.journal.jsonl in the same dir. Compaction summaries can drop or distort early facts, so before concluding, pull what you need from the raw files yourself (grep/python via bash; user-role texts first, then tool results for open questions). For EACH candidate fact, in order: (1) search memory for the same predicate and show the query + verdict (skip if an existing row says the same thing — exact dupes are caught, paraphrase near-dupes are your job); state what the new fact ADDS over the closest existing row, and if nothing material, write nothing (NOOP); (2) verify survivors against the raw transcript AND any newer rows (timestamps on disk beat compaction summaries); (3) on contradiction with a live row, forget the old (tombstone, history kept) and remember the new, or tag-link them. Time-sensitive facts MUST carry 'As of YYYY-MM-DD' in content. Extract durable facts in the resume-critical shape (decisions+why, discoveries, failed attempts, open gaps). Write new facts via the memory tool, project scope. If nothing durable, write nothing." \
  >/dev/null 2>&1 &
exit 0
