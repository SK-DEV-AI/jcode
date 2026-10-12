#!/usr/bin/env bash
# ~/bin/jcode-historian
# session_end observer: consolidate the closed session into memory.
# Env: JCODE_HOOK_EVENT, JCODE_HOOK_SESSION_ID. Spawns headless, exits 0 immediately.
# Fail-open by design: hook exit code never breaks the session that triggered it.
#
# Observability (D-P1-1): every session_end decision lands one line in
# $HOME/.jcode/historian.log (UTC timestamp, session id, started/finished with
# exit code + duration, or skip reason). The nested run's own stdout stays
# /dev/null (its chatter is not signal); the exit code is the outcome
# (124 = 300s timeout, 127 = binary missing, 0 = run completed -- NOOP vs
# facts-written is decided inside the run, not visible here).
# Dedup: one lock dir per session under $HOME/.jcode/historian-locks/
# (mkdir is atomic); N rapid closes -> one run. Locks older than 10 min
# (2x the timeout) are treated as stale (host died mid-run) and stolen.
# The non-session_end gate below is intentionally unlogged: it fires on
# every other hook event and would flood the log.
set -euo pipefail
HIST_LOG="$HOME/.jcode/historian.log"
hlog() { printf '%s sid=%s %s\n' "$(date -u '+%FT%TZ')" "${JCODE_HOOK_SESSION_ID:-none}" "$*" >>"$HIST_LOG" 2>/dev/null || true; }
[ "${JCODE_HOOK_EVENT:-}" = "session_end" ] || exit 0
[ -n "${JCODE_HOOK_SESSION_ID:-}" ] || { hlog "skip reason=empty-session-id"; exit 0; }
# The session file must exist: forked/resumed worker sessions can fire
# session_end with a runtime ID that was never persisted. Without this
# guard the historian flails (find ~, ls elsewhere) then crashes,
# burning hundreds of k tokens for nothing (2026-10-04: 8 dead runs).
[ -f "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" ] || { hlog "skip reason=no-session-file"; exit 0; }
# Swarm workers carry parent_id (same tag the picker filters on); their
# transcripts are task chatter already captured in report files, so
# consolidating them pollutes the corpus. Skip them (2026-10-09: raccoon's
# 2KB test notes spawned a 5-min consolidation run). No python/jq needed:
# grep the parent_id field in either JSON shape (`"parent_id": "…" pretty
# or `"parent_id":"…"` compact; `null` = user session, keep going).
if grep -q '"parent_id": *"[^"]' "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null; then
  hlog "skip reason=worker-parent-id"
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
ROLES="$({ grep -o '"role"[ ]*:[ ]*"\(user\|assistant\)"' "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null || true; } | wc -l | tr -d ' ')"
if [ "$ROLES" -lt 2 ]; then
  hlog "skip reason=thin-transcript roles=$ROLES"
  exit 0
fi
# Giant sessions cannot finish inside the 300s bound: the worker's own
# transcript fills with multi-MB grep dumps (2026-10-12: this session's
# 65MB file regressed into the context at ~10MB/turn, 6 straight 124s).
# Route by size: under 8MB consolidate whole; at/over, extract from the
# journal TAIL only (recent-first deltas, not the body). The boundary is
# bytes on disk (cheap stat, no parse). MODE travels in the env so the
# detached subshell inherits it without re-statting.
SESS_BYTES="$(wc -c < "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null | tr -d ' ' || echo 0)"
HIST_MODE="full"
if [ "${SESS_BYTES:-0}" -ge 8388608 ]; then HIST_MODE="tail"; fi
# Timeout-bounded; empty extraction writes nothing.
# Provider auto-detect is the default; no --model flag needed.
# Recursion guard: JCODE_HOOKS_DISABLED=1 is EXPORTED (not just a comment)
# because hooks.rs:246 only suppresses hooks when the var is PRESENT in the
# nested process env -- a comment does nothing. Verified 2026-10-10:
# dispatch sets it (hooks.rs:301), suppression reads it (hooks.rs:246).
# Dedup: atomic mkdir per session -- a second close within the same session
# logs skip=duplicate-run instead of burning a second 300s model run.
LOCKDIR="$HOME/.jcode/historian-locks/$JCODE_HOOK_SESSION_ID"
mkdir -p "$HOME/.jcode/historian-locks" 2>/dev/null || true
if mkdir "$LOCKDIR" 2>/dev/null; then
  :
elif [ -n "$(find "$LOCKDIR" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then
  rmdir "$LOCKDIR" 2>/dev/null || true
  mkdir "$LOCKDIR" 2>/dev/null || { hlog "skip reason=duplicate-run"; exit 0; }
  hlog "stale-lock stolen"
else
  hlog "skip reason=duplicate-run"
  exit 0
fi
hlog "started mode=$HIST_MODE bytes=$SESS_BYTES"
START=$(date +%s)
# The run detaches (hook must exit 0 fast) and reports its OWN outcome:
# the subshell inherits HIST_LOG/LOCKDIR/START, logs finished with the
# timeout exit code (124 = hit the 300s bound, 127 = binary missing),
# then releases the lock so a later resume-then-close may consolidate
# again. The lock only dedups CONCURRENT runs, never future ones.
# TAIL mode prompt: journal-tail + capped-grep discipline (never bare
# greps into context — every read pipes through head/max-count so the
# worker transcript stays small and turns stay fast). FULL mode prompt:
# the original whole-transcript shape (unchanged for normal sessions).
if [ "$HIST_MODE" = "tail" ]; then
  HIST_PROMPT="Consolidate session $JCODE_HOOK_SESSION_ID into memory. This is a GIANT session (whole-transcript reads time out) so work TAIL-ONLY: read the append log at ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.journal.jsonl with tail (last 50 lines first; older only if the tail references them) plus AT MOST 5 capped greps on the body file ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json — every grep MUST pipe through head -c 20000 or --max-count=20 so dumps never enter your context (bare greps regress megabytes per turn and guarantee a timeout). Extract only facts from the tail window that are not already banked: for EACH candidate (1) search memory and show query + verdict, state what it ADDS, else write nothing; (2) verify against the tail text; (3) contradiction with a live row: tombstone old, remember new, or tag-link. Time-sensitive facts MUST carry 'As of YYYY-MM-DD'. Resume-critical shape (decisions+why, discoveries, failed attempts, open gaps). Memory tool, project scope. Nothing durable: write nothing."
else
  HIST_PROMPT="Consolidate session $JCODE_HOOK_SESSION_ID into memory. You see its current (possibly compacted) transcript via this resume. The FULL raw history — every message before any compaction — lives on disk at ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json (messages array; role/content blocks) plus the append log $JCODE_HOOK_SESSION_ID.journal.jsonl in the same dir. Compaction summaries can drop or distort early facts, so before concluding, pull what you need from the raw files yourself (grep/python via bash; user-role texts first, then tool results for open questions). For EACH candidate fact, in order: (1) search memory for the same predicate and show the query + verdict (skip if an existing row says the same thing — exact dupes are caught, paraphrase near-dupes are your job); state what the new fact ADDS over the closest existing row, and if nothing material, write nothing (NOOP); (2) verify survivors against the raw transcript AND any newer rows (timestamps on disk beat compaction summaries); (3) on contradiction with a live row, forget the old (tombstone, history kept) and remember the new, or tag-link them. Time-sensitive facts MUST carry 'As of YYYY-MM-DD' in content. Extract durable facts in the resume-critical shape (decisions+why, discoveries, failed attempts, open gaps). Write new facts via the memory tool, project scope. If nothing durable, write nothing."
fi
( CODE=0
  JCODE_HOOKS_DISABLED=1 timeout 300 "$HOME/.jcode/builds/custom" \
  run --parent "$JCODE_HOOK_SESSION_ID" "$HIST_PROMPT" \
  >/dev/null 2>&1 || CODE=$?
  END=$(date +%s)
  if [ "$CODE" -eq 124 ]; then
    hlog "finished exit=124 dur=$((END - START))s timeout-bounded-incomplete mode=$HIST_MODE (not a crash: work exceeded the window, partial writes kept)"
  else
    hlog "finished exit=$CODE dur=$((END - START))s mode=$HIST_MODE"
  fi
  rmdir "$LOCKDIR" 2>/dev/null || true
) &
exit 0
