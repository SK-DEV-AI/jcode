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
# (124 = budget timeout, 127 = binary missing, 0 = run completed -- NOOP vs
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
# A6-2: crash sessions arrive as session_end with JCODE_HOOK_SOURCE=crash
# (Agent::mark_crashed). They pass through the same gates below; at send
# time a mid-turn cut-off caveat is appended to the prompt. Anything else
# (close/reload paths) consolidates with the unmodified prompt.
HIST_SOURCE="${JCODE_HOOK_SOURCE:-close}"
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
# Byte size is the cheap signal (one stat, no parse); role count alone is
# not signal. A 2-role one-shot can carry a 100KB tool dump with durable
# facts, while a 10-role greeting exchange carries none — so skip only when
# the transcript is BOTH thin (< 3 user/assistant roles) AND small (< 4KB).
# (A6-3 roles-not-signal; doubles as the A6-4 cheap half: this gate kills
# the NOOP-spend on greeting stubs and crashed-before-first-write stubs.)
# SESS_BYTES is statted once here and reused by the ceiling + tail routing
# below. Ceiling is checked BEFORE the role grep: on a ~500MB runaway the
# stat is instant while the grep would scan the whole body first.
SESS_BYTES="$(wc -c < "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null | tr -d ' ' || echo 0)"
SESS_BYTES="${SESS_BYTES:-0}"
# CEILING: a ~500MB+ session file means a runaway (tool loop dumping
# megabytes per turn — 2026-10-12's 65MB regression at 10x). Even the tail
# worker cannot earn back a 300s run on that shape; skip loudly so the log
# shows the pathology instead of a timeout string.
if [ "$SESS_BYTES" -ge 524288000 ]; then
  hlog "skip reason=runaway-size bytes=$SESS_BYTES"
  exit 0
fi
# Counts "role" markers with grep (no python/jq in hooks).
ROLES="$({ grep -o '"role"[ ]*:[ ]*"\(user\|assistant\)"' "$HOME/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json" 2>/dev/null || true; } | wc -l | tr -d ' ')"
if [ "${ROLES:-0}" -lt 3 ] && [ "$SESS_BYTES" -lt 4096 ]; then
  hlog "skip reason=thin-and-small roles=$ROLES bytes=$SESS_BYTES"
  exit 0
fi
# Giant sessions cannot finish inside the 300s bound: the worker's own
# transcript fills with multi-MB grep dumps (2026-10-12: this session's
# 65MB file regressed into the context at ~10MB/turn, 6 straight 124s).
# Route by size: under 8MB consolidate whole; at/over, extract from the
# journal TAIL only (recent-first deltas, not the body). SESS_BYTES was
# statted once above (cheap stat, no parse). MODE travels in the env so the
# detached subshell inherits it without re-statting.
HIST_MODE="full"
if [ "$SESS_BYTES" -ge 8388608 ]; then HIST_MODE="tail"; fi
# MODEL CHAIN (2026-10-24, measured). Durable memory is the product, so the
# failure that matters is a run that never happens or a fact that is wrong
# forever. Tier order is set by TODAY's numbers, not by preference:
#   beam:free        271 completed calls, 0 rate limits  -> tier 1
#   laguna-s-2.1      16 completed, 116 x 429 (88% fail, "at capacity",
#                     and still 429 on a single probe at 10:33Z) -> retired
#   glyph-cluster     70 completed, 38 x 429, and 100/day quota exhausted
#                     by mid-day -> retired
#   deepseek-v4.1     653 completed, 24 x 429 -> sole paid tier, last resort
# The old order put the two dead tiers first, so every session_end spent its
# 300s budget hammering 429s (jcode retries each attempt 8x internally) and
# then escalated to paid anyway: the worst of both costs.
# A 429 is a momentary rate limit, so the free tier retries HIST_ATTEMPTS
# times with HIST_RETRY_DELAY between them; a 300s timeout (exit 124) is never
# retried and never escalates, because a slower tier hits the same bound.
# The retired tiers stay reachable via JCODE_HISTORIAN_MODEL /
# _FALLBACK_MODEL overrides for the day their capacity comes back.
HIST_MODEL="${JCODE_HISTORIAN_MODEL:-cmdcode2api:reflection/beam:free}"
HIST_FALLBACK_MODEL="${JCODE_HISTORIAN_FALLBACK_MODEL:-cmdcode2api:poolside/laguna-s-2.1-free}"
HIST_LAST_MODEL="${JCODE_HISTORIAN_LAST_MODEL:-cmdcode2api:deepseek/deepseek-v4.1-flash}"
HIST_ATTEMPTS="${JCODE_HISTORIAN_ATTEMPTS:-3}"
HIST_RETRY_DELAY="${JCODE_HISTORIAN_RETRY_DELAY:-20}"
# TODO MANDATE: both prompts open with it (see CM below). A hook-spawned run can
# stop without warning and jcode only auto-pokes a session that still has
# pending todos, so the todo list is the resume point, not bookkeeping.
# Recursion guard: JCODE_HOOKS_DISABLED=1 is EXPORTED (not just a comment)
# because hooks.rs:246 only suppresses hooks when the var is PRESENT in the
# nested process env -- a comment does nothing. Verified 2026-10-10:
# dispatch sets it (hooks.rs:301), suppression reads it (hooks.rs:246).
# Dedup: atomic mkdir per session -- a second close within the same session
# logs skip=duplicate-run instead of burning a second 300s model run.
# Wall-clock budget for one consolidation run, and the lock staleness derived
# from it (2x). 300 s was measured too tight on 2026-10-26: a worker doing real
# work (13 todo, 11 batch, 9 memory, 6 bash calls) was still mid-consolidation
# when the axe fell, and every one of those runs logged an incomplete result.
# Free-tier calls cost nothing but the window, and partial writes are kept, so
# the wider bound converts "gave up half-done" into "finished".
HIST_TIMEOUT="${JCODE_HISTORIAN_TIMEOUT:-600}"
# Turn cap for the nested run's own poke loop (see the long note at run_hist):
# without it a run is chased until the timeout wall, so the log records it.
HIST_MAX_TURNS="${JCODE_HISTORIAN_MAX_TURNS:-6}"
HIST_STALE_MIN="$(( HIST_TIMEOUT * 2 / 60 ))"
LOCKDIR="$HOME/.jcode/historian-locks/$JCODE_HOOK_SESSION_ID"
mkdir -p "$HOME/.jcode/historian-locks" 2>/dev/null || true
if mkdir "$LOCKDIR" 2>/dev/null; then
  :
elif [ -n "$(find "$LOCKDIR" -maxdepth 0 -mmin "+$HIST_STALE_MIN" 2>/dev/null)" ]; then
  rmdir "$LOCKDIR" 2>/dev/null || true
  mkdir "$LOCKDIR" 2>/dev/null || { hlog "skip reason=duplicate-run"; exit 0; }
  hlog "stale-lock stolen"
else
  hlog "skip reason=duplicate-run"
  exit 0
fi
# A death between `started` and the subshell must be VISIBLE, not silent
# (lesson 99: a start line with no exit line looks like work in progress
# forever). set -e can abort this script from anywhere below — the 2026-10-24
# prompt carried a backtick pair inside double quotes, bash ran it as a
# command, `todo` did not exist, and the hook died after logging `started`,
# leaving its lock behind for 10 minutes. This trap logs any such exit and
# releases the lock so the next close can run. The subshell owns the lock for
# the normal path; it exits 0 here only after forking, so this fires only on an
# abnormal death.
trap 'rc=$?; if [ "$rc" -ne 0 ]; then hlog "aborted-before-run code=$rc"; rmdir "$LOCKDIR" 2>/dev/null || true; fi' EXIT
hlog "started mode=$HIST_MODE bytes=$SESS_BYTES source=$HIST_SOURCE max_turns=$HIST_MAX_TURNS timeout=${HIST_TIMEOUT}s"
START=$(date +%s)
# The run detaches (hook must exit 0 fast) and reports its OWN outcome:
# the subshell inherits HIST_LOG/LOCKDIR/START, logs finished with the
# timeout exit code (124 = hit the budget, 127 = binary missing),
# then releases the lock so a later resume-then-close may consolidate
# again. The lock only dedups CONCURRENT runs, never future ones.
# TAIL mode prompt: journal-tail + capped-grep discipline (never bare
# greps into context — every read pipes through head/max-count so the
# worker transcript stays small and turns stay fast). FULL mode prompt:
# the original whole-transcript shape (unchanged for normal sessions).
if [ "$HIST_MODE" = "tail" ]; then
  HIST_PROMPT="Consolidate session $JCODE_HOOK_SESSION_ID into memory. FIRST ACTION, before any other tool call: write a todo list with one item per step of this consolidation (search a candidate, verify it, write or skip it, next candidate), then mark each item in_progress before you start it and completed the instant it is done, never batched at the end. You are a hook-spawned run that can stop without warning, and jcode only auto-pokes a session that still has pending todos, so the todo list IS your resume point. Do not begin the work before the todo list exists. This is a GIANT session (whole-transcript reads time out) so work TAIL-ONLY: read the append log at ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.journal.jsonl with tail (last 50 lines first; older only if the tail references them) plus AT MOST 5 capped greps on the body file ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json — every grep MUST pipe through head -c 20000 or --max-count=20 so dumps never enter your context (bare greps regress megabytes per turn and guarantee a timeout). Retraction sweep (bounded, then stop): run ONE grep over the head for retraction markers — grep -a -m 20 -i -E 'retract|ignore .*above|no longer true|wrong .*earlier|disregard .*earlier' FILE | head -c 20000 — and honor any hit that retracts a tail-window candidate. BLINDNESS, stated plainly: beyond that single sweep the head is unverified; if the tail references an earlier decision you cannot see, record it in the open-gaps shape rather than banking it as verified. Extract only facts from the tail window that are not already banked: for EACH candidate (1) search memory and show query + verdict, state what it ADDS, else write nothing; (2) verify against the tail text; (3) contradiction with a live row: tombstone old, remember new, or tag-link. Time-sensitive facts MUST carry 'As of YYYY-MM-DD'. Resume-critical shape (decisions+why, discoveries, failed attempts, open gaps). Memory tool, project scope. Nothing durable: write nothing."
else
  HIST_PROMPT="Consolidate session $JCODE_HOOK_SESSION_ID into memory. FIRST ACTION, before any other tool call: write a todo list with one item per step of this consolidation (search a candidate, verify it, write or skip it, next candidate), then mark each item in_progress before you start it and completed the instant it is done, never batched at the end. You are a hook-spawned run that can stop without warning, and jcode only auto-pokes a session that still has pending todos, so the todo list IS your resume point. Do not begin the work before the todo list exists. You see its current (possibly compacted) transcript via this resume. The FULL raw history — every message before any compaction — lives on disk at ~/.jcode/sessions/$JCODE_HOOK_SESSION_ID.json (messages array; role/content blocks) plus the append log $JCODE_HOOK_SESSION_ID.journal.jsonl in the same dir. Compaction summaries can drop or distort early facts, so before concluding, pull what you need from the raw files yourself (grep/python via bash; user-role texts first, then tool results for open questions). For EACH candidate fact, in order: (1) search memory for the same predicate and show the query + verdict (skip if an existing row says the same thing — exact dupes are caught, paraphrase near-dupes are your job); state what the new fact ADDS over the closest existing row, and if nothing material, write nothing (NOOP); (2) verify survivors against the raw transcript AND any newer rows (timestamps on disk beat compaction summaries); (3) on contradiction with a live row, forget the old (tombstone, history kept) and remember the new, or tag-link them. Time-sensitive facts MUST carry 'As of YYYY-MM-DD' in content. Extract durable facts in the resume-critical shape (decisions+why, discoveries, failed attempts, open gaps). Write new facts via the memory tool, project scope. If nothing durable, write nothing."
fi
# Crash cut-off caveat (A6-2): a crashed transcript may end mid-thought —
# the worker must mine completed turns, never bank the cut-off itself.
# Placed AFTER the mode prompt is chosen (both tail and full shapes).
if [ "$HIST_SOURCE" = "crash" ]; then
  HIST_PROMPT="$HIST_PROMPT NOTE: this session ended in a crash (interrupted mid-turn — disconnect, reload, or killed process), so the transcript tail may cut off mid-thought. Still extract durable facts from completed turns; never bank the cut-off itself as a fact."
fi
# BOUNDED SCOPE + DEADLINE (2026-10-26, after 2 days of exit=124 on every run).
# The prompts above are unbounded by construction ("for EACH candidate"), and a
# model that can always find one more candidate never returns. The window is
# finite, so the work must be too: name a candidate ceiling and a write-early
# rule, and make finishing the run an explicit instruction. A run that banks 3
# verified facts and exits is worth more than a run that reaches 10 and is killed
# with its reasoning still in its head.
HIST_PROMPT="$HIST_PROMPT SCOPE AND DEADLINE: handle AT MOST 3 candidate facts — pick the 3 highest-value ones and do them properly, then STOP looking and finish. Write every fact the moment it is verified (never hold writes to the end: the run can be killed at ${HIST_TIMEOUT}s). Before your final message, mark every remaining todo item completed or cancelled, because the harness keeps poking a run whose todo list still shows open work and that poke loop is what eats the budget."
( CODE=0
  # BOUNDED POKES (root cause of the 2026-10-25/26 timeout streak). `jcode run`
  # re-pokes the agent while its todo list has unfinished items and NO default
  # turn cap exists (src/cli/commands.rs run_single_message_command_*_with_auto_poke).
  # A historian prompt that says "one todo item per candidate" therefore keeps
  # being chased for as long as the model can find new candidates, and every run
  # ended at exit=124 on the 600s wall instead of returning its result. Capping
  # turns makes the run stop on its own schedule with its partial result, which
  # is the outcome we want: memory written, process exits.
  run_hist() {
    JCODE_HOOKS_DISABLED=1 JCODE_RUN_AUTO_POKE_MAX_TURNS="$HIST_MAX_TURNS" \
      timeout "$HIST_TIMEOUT" "$HOME/.jcode/builds/custom" \
      run --parent "$JCODE_HOOK_SESSION_ID" -m "$1" "$HIST_PROMPT" \
      >/dev/null 2>&1
  }
  USED_MODEL="$HIST_MODEL"
  ATTEMPT=0
  # One tier = one model tried up to N times. Returns 0 on success, 2 when the
  # failure was the budget timeout (never escalate), 1 when the budget is spent.
  run_tier() {
    local model="$1" tries="$2" i=1
    while :; do
      ATTEMPT=$i
      if run_hist "$model"; then
        CODE=0
        USED_MODEL="$model"
        return 0
      else
        # $? INSIDE the else branch is run_hist's status. Capturing it after the
        # whole `if` returns 0 and silently breaks the 124 test.
        CODE=$?
      fi
      [ "$CODE" -eq 124 ] && return 2
      [ "$i" -ge "$tries" ] && return 1
      hlog "retry-attempt n=$i/$tries model=$model exit=$CODE wait=${HIST_RETRY_DELAY}s"
      sleep "$HIST_RETRY_DELAY"
      i=$((i + 1))
    done
  }
  if run_tier "$HIST_MODEL" "$HIST_ATTEMPTS"; then
    :
  elif [ "$CODE" -eq 124 ]; then
    :
  else
    hlog "tier-exhausted tier=1 model=$HIST_MODEL attempts=$ATTEMPT last_exit=$CODE -> $HIST_FALLBACK_MODEL"
    if run_tier "$HIST_FALLBACK_MODEL" "$HIST_ATTEMPTS"; then
      :
    elif [ "$CODE" -eq 124 ]; then
      :
    else
      hlog "tier-exhausted tier=2 model=$HIST_FALLBACK_MODEL attempts=$ATTEMPT last_exit=$CODE -> $HIST_LAST_MODEL (paid, last resort)"
      run_tier "$HIST_LAST_MODEL" 1 || :
    fi
  fi
  END=$(date +%s)
  if [ "$CODE" -eq 124 ]; then
    hlog "finished exit=124 dur=$((END - START))s timeout-bounded-incomplete mode=$HIST_MODE source=$HIST_SOURCE model=$USED_MODEL (not a crash: work exceeded the ${HIST_TIMEOUT}s window, partial writes kept)"
  else
    hlog "finished exit=$CODE dur=$((END - START))s mode=$HIST_MODE source=$HIST_SOURCE model=$USED_MODEL attempts_at_that_tier=$ATTEMPT"
  fi
  rmdir "$LOCKDIR" 2>/dev/null || true
) &
exit 0
