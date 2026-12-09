#!/usr/bin/env bash
# scripts/historian-v2.sh  (v2 of the session_end historian; wired 2026-10-31)
# v2 of the session_end historian observer. Adds, over ~/bin/jcode-historian:
#   - corruption detection + quarantine + journal-only fallback
#   - battery/power-aware budget policy
#   - control file (finish_fast|pause|yield|cancel) polling
#   - checkpoint file for resumability
#   - heartbeat-aware (advisory) staleness
# Fail-open: exit 0 always; exit code never breaks the triggering session.
# State lives in ~/.jcode/historian-state/<sid>/{checkpoint.json,control,heartbeat};
# the LOCK is a separate empty dir so it can be released.
set -euo pipefail

HIST_LOG="$HOME/.jcode/historian.log"
V2TAG="v2"
hlog() { printf '%s sid=%s %s\n' "$(date -u '+%FT%TZ')" "${JCODE_HOOK_SESSION_ID:-none}" "$*" >>"$HIST_LOG" 2>/dev/null || true; }

[ "${JCODE_HOOK_EVENT:-}" = "session_end" ] || exit 0
[ -n "${JCODE_HOOK_SESSION_ID:-}" ] || { hlog "skip reason=empty-session-id"; exit 0; }

SID="$JCODE_HOOK_SESSION_ID"
SESS_FILE="$HOME/.jcode/sessions/$SID.json"
JOURNAL_FILE="$HOME/.jcode/sessions/$SID.journal.jsonl"
LOCKDIR="$HOME/.jcode/historian-locks/$SID"
STATEDIR="$HOME/.jcode/historian-state/$SID"
CKPT="$STATEDIR/checkpoint.json"
CONTROL="$STATEDIR/control"
HEARTBEAT="$STATEDIR/heartbeat"
QUARANTINE_DIR="$HOME/.jcode/sessions/quarantine"

HIST_SOURCE="${JCODE_HOOK_SOURCE:-close}"
# 900, raised 2026-12-01 from 600. Measured: on 2026-11-30 18:54 the tier-1 free
# model (flint) hit the 600 s cap mid-consolidation, and the OLD code treated a
# timeout as fatal (return 2), so the run ended with nothing written and the two
# fallback tiers were never tried. A slow free model must cost its tier, not the run.
HIST_TIMEOUT="${JCODE_HISTORIAN_TIMEOUT:-900}"
HIST_MAX_TURNS="${JCODE_HISTORIAN_MAX_TURNS:-6}"
HIST_CHUNK_MESSAGES="${JCODE_HISTORIAN_CHUNK_MESSAGES:-200}"
HIST_DRY_RUN="${JCODE_HISTORIAN_DRY_RUN:-0}"
case "$HIST_CHUNK_MESSAGES" in ''|*[!0-9]*|0) HIST_CHUNK_MESSAGES=200 ;; esac
[ "$HIST_CHUNK_MESSAGES" -gt 10000 ] && HIST_CHUNK_MESSAGES=10000
# Total wall clock for ONE invocation. Chunking turns a large session into many chunks (a
# 47k-message session is 240 chunks at 200 messages), and a per-chunk timeout multiplied by
# an unbounded chunk count would hold the session_end hook and its lock for tens of hours.
# The budget stops cleanly between chunks; confirmed coverage is already durable, so the next
# run resumes where this one stopped. 0 is rejected: an unbounded run is the bug.
HIST_RUN_BUDGET="${JCODE_HISTORIAN_RUN_BUDGET:-1800}"
case "$HIST_RUN_BUDGET" in ''|*[!0-9]*|0) HIST_RUN_BUDGET=1800 ;; esac
# Characters of one chunk handed to the model. The chunk is sliced here, never by the model:
# asking a child to inspect 200 of 47,000 messages by reading the session JSON is exactly the
# overflow chunking exists to remove, so the child gets a bounded file instead.
HIST_CHUNK_CHARS="${JCODE_HISTORIAN_CHUNK_CHARS:-400000}"
case "$HIST_CHUNK_CHARS" in ''|*[!0-9]*|0) HIST_CHUNK_CHARS=400000 ;; esac
HIST_STALE_MIN="$(( HIST_TIMEOUT * 2 / 60 ))"

# ---- corruption gate ----
CORRUPT_MARKER="$HOME/.jcode/sessions/$SID.corrupt"
if [ -f "$CORRUPT_MARKER" ]; then
  [ "$HIST_DRY_RUN" = "1" ] && exit 0
  hlog "skip reason=corrupt-marked $V2TAG"
  exit 0
fi
if [ ! -f "$SESS_FILE" ]; then
  hlog "skip reason=no-session-file $V2TAG"
  exit 0
fi

# validate JSON + shape via python (jq not guaranteed)
VALIDATE_OUT="$(python3 - "$SESS_FILE" <<'PY' 2>&1 || true
import json,sys
p=sys.argv[1]
try:
    with open(p,'rb') as f: raw=f.read()
    obj=json.loads(raw)
    if not isinstance(obj,dict) or not isinstance(obj.get('messages'),list):
        print("bad-shape")
    else:
        print("ok")
except Exception as e:
    print("corrupt:"+str(e)[:120])
PY
)"
case "$VALIDATE_OUT" in
  ok) : ;;
  bad-shape)
    [ "$HIST_DRY_RUN" = "1" ] && exit 0
    hlog "skip reason=corrupt-shape sid=$SID $V2TAG"
    mkdir -p "$QUARANTINE_DIR" 2>/dev/null || true
    ts="$(date -u '+%Y%m%dT%H%M%SZ')"
    cp "$SESS_FILE" "$QUARANTINE_DIR/$SID.$ts.json" 2>/dev/null || true
    printf '%s reason=bad-shape quarantine=%s\n' "$ts" "$QUARANTINE_DIR/$SID.$ts.json" > "$CORRUPT_MARKER" 2>/dev/null || true
    exit 0 ;;
  corrupt:*)
    [ "$HIST_DRY_RUN" = "1" ] && exit 0
    hlog "skip reason=corrupt-session detail=${VALIDATE_OUT#corrupt:} $V2TAG"
    mkdir -p "$QUARANTINE_DIR" 2>/dev/null || true
    ts="$(date -u '+%Y%m%dT%H%M%SZ')"
    cp "$SESS_FILE" "$QUARANTINE_DIR/$SID.$ts.json" 2>/dev/null || true
    printf '%s reason=corrupt quarantine=%s\n' "$ts" "$QUARANTINE_DIR/$SID.$ts.json" > "$CORRUPT_MARKER" 2>/dev/null || true
    # journal-only fallback: if journal is valid JSONL-ish, continue in tail mode
    if [ -s "$JOURNAL_FILE" ]; then
      hlog "fallback=journal-only $V2TAG"
      # fall through; mode forced to tail below
    else
      exit 0
    fi ;;
esac

# worker skip
if grep -q '"parent_id": *"[^"]' "$SESS_FILE" 2>/dev/null; then
  [ "$HIST_DRY_RUN" = "1" ] && exit 0
  hlog "skip reason=worker-parent-id $V2TAG"
  exit 0
fi

SESS_BYTES="$(wc -c < "$SESS_FILE" 2>/dev/null | tr -d ' ' || echo 0)"
SESS_BYTES="${SESS_BYTES:-0}"
if [ "$SESS_BYTES" -ge 524288000 ] && [ "$HIST_DRY_RUN" != "1" ]; then
  hlog "skip reason=runaway-size bytes=$SESS_BYTES $V2TAG"
  exit 0
fi
MESSAGE_COUNT="$(python3 - "$SESS_FILE" <<'PY'
import json,sys
try: print(len(json.load(open(sys.argv[1])).get('messages', [])))
except Exception: print(0)
PY
)"
MESSAGE_COUNT="${MESSAGE_COUNT:-0}"
CHUNK_COUNT=$(( (MESSAGE_COUNT + HIST_CHUNK_MESSAGES - 1) / HIST_CHUNK_MESSAGES ))
[ "$CHUNK_COUNT" -lt 1 ] && CHUNK_COUNT=1
if [ "$HIST_DRY_RUN" = "1" ]; then
  if [ "${JCODE_HISTORIAN_DRY_RUN_SELF_TEST:-0}" = "1" ]; then
    python3 - "$MESSAGE_COUNT" "$HIST_CHUNK_MESSAGES" <<'PY'
import sys
n, size = map(int, sys.argv[1:])
assert size > 0
spans=[(i,min(n,i+size)) for i in range(0,n,size)] or [(0,0)]
assert spans[0][0] == 0 and spans[-1][1] == n
assert all(a < b for a,b in spans) if n else spans == [(0,0)]
assert all(spans[i][1] == spans[i+1][0] for i in range(len(spans)-1))
assert all(b-a <= size for a,b in spans)
print(f"self-test=pass messages={n} chunks={len(spans)}");
PY
  fi
  python3 - "$MESSAGE_COUNT" "$HIST_CHUNK_MESSAGES" <<'PY'
import sys
n, size = map(int, sys.argv[1:])
count = max(1, (n + size - 1) // size)
print(f"dry-run messages={n} chunk_messages={size} chunks={count}")
for i in range(count):
    start, end = i * size, min(n, (i + 1) * size)
    print(f"chunk={i+1}/{count} messages=[{start},{end}) count={end-start} coverage={end}/{n}")
PY
  exit 0
fi
ROLES="$({ grep -o '"role"[ ]*:[ ]*"\(user\|assistant\)"' "$SESS_FILE" 2>/dev/null || true; } | wc -l | tr -d ' ')"
if [ "${ROLES:-0}" -lt 3 ] && [ "$SESS_BYTES" -lt 4096 ]; then
  hlog "skip reason=thin-and-small roles=$ROLES bytes=$SESS_BYTES $V2TAG"
  exit 0
fi

HIST_MODE="full"
if [ "$SESS_BYTES" -ge 8388608 ]; then HIST_MODE="tail"; fi
case "$VALIDATE_OUT" in corrupt:*) HIST_MODE="tail" ;; esac

# ---- power probe ----
power_state="unknown"; battery_pct="100"; on_ac="1"
if command -v upower >/dev/null 2>&1; then
  # prefer the real system battery (BAT*/battery_BAT*) — never a peripheral's cell
  batt_dev="$(upower -e 2>/dev/null | grep -Ei 'battery_(BAT|CMB)[0-9]|/BAT[0-9]' | head -1)"
  [ -n "$batt_dev" ] || batt_dev="$(upower -e 2>/dev/null | grep -i battery | head -1)"
  [ -n "$batt_dev" ] || batt_dev="/org/freedesktop/UPower/devices/battery_BAT1"
  info="$(upower -i "$batt_dev" 2>/dev/null || true)"
  battery_pct="$(printf '%s\n' "$info" | sed -n 's/.*percentage:[[:space:]]*\([0-9.]*\)%.*/\1/p' | head -1)"
  battery_pct="${battery_pct:-100}"
  st="$(printf '%s\n' "$info" | sed -n 's/.*state:[[:space:]]*\(.*\)/\1/p' | head -1 | tr -d ' ')"
  case "$st" in charging|fully-charged) on_ac="1" ;; *) on_ac="0" ;; esac
elif [ -r /sys/class/power_supply/BAT1/capacity ]; then
  battery_pct="$(cat /sys/class/power_supply/BAT1/capacity 2>/dev/null || echo 100)"
  st="$(cat /sys/class/power_supply/BAT1/status 2>/dev/null || echo Unknown)"
  case "$st" in Charging|Full) on_ac="1" ;; *) on_ac="0" ;; esac
fi
battery_pct_int="${battery_pct%.*}"
battery_pct_int="${battery_pct_int:-100}"

# load average
loadavg="$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo 0)"
nproc="$(nproc 2>/dev/null || echo 1)"
# available memory MB
avail_kb="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || echo 999999)"
avail_mb="$(( avail_kb / 1024 ))"

# policy
POWER_MODE="full"
if [ "$on_ac" = "1" ]; then POWER_MODE="full"; \
elif [ "$battery_pct_int" -ge 50 ]; then POWER_MODE="full"; \
elif [ "$battery_pct_int" -ge 20 ]; then POWER_MODE="reduced"; \
else POWER_MODE="micro"; fi
# load/memory pressure overrides
load_pressure="0"
if awk -v l="$loadavg" -v n="$nproc" 'BEGIN{ if (l+0 > n*0.8) exit 0; exit 1 }'; then load_pressure="1"; fi
if [ "$avail_mb" -lt 512 ]; then load_pressure="1"; fi
if [ "$load_pressure" = "1" ]; then
  case "$POWER_MODE" in full) POWER_MODE="reduced" ;; reduced) POWER_MODE="micro" ;; esac
fi

# defer tiny sessions on critical battery
if [ "$POWER_MODE" = "micro" ] && [ "${ROLES:-0}" -lt 3 ] && [ "$SESS_BYTES" -lt 4096 ]; then
  hlog "skip reason=low-battery-micro roles=$ROLES bytes=$SESS_BYTES pct=$battery_pct_int $V2TAG"
  exit 0
fi
case "$POWER_MODE" in
  full)    RUN_TIMEOUT="$HIST_TIMEOUT"; MAX_CANDS=3; ALLOW_PAID=1 ;;
  reduced) RUN_TIMEOUT=$(( HIST_TIMEOUT / 2 )); [ "$RUN_TIMEOUT" -lt 120 ] && RUN_TIMEOUT=120; MAX_CANDS=2; ALLOW_PAID=0 ;;
  micro)   RUN_TIMEOUT=120; MAX_CANDS=1; ALLOW_PAID=0 ;;
esac
HIST_MAX_TURNS="$HIST_MAX_TURNS"

# ---- lock with heartbeat-aware staleness ----
mkdir -p "$HOME/.jcode/historian-locks" 2>/dev/null || true
if mkdir "$LOCKDIR" 2>/dev/null; then
  :
else
  stale="0"
  if [ -n "$(find "$LOCKDIR" -maxdepth 0 -mmin "+$HIST_STALE_MIN" 2>/dev/null)" ]; then stale="1"; fi
  # heartbeat-aware: if heartbeat older than 2 min, treat as dead even if lock fresh
  if [ -f "$HEARTBEAT" ]; then
    if [ -n "$(find "$HEARTBEAT" -mmin +2 2>/dev/null)" ]; then stale="1"; fi
  fi
  if [ "$stale" = "1" ]; then
    rmdir "$LOCKDIR" 2>/dev/null || true
    mkdir "$LOCKDIR" 2>/dev/null || { hlog "skip reason=duplicate-run $V2TAG"; exit 0; }
    hlog "stale-lock stolen (heartbeat) $V2TAG"
  else
    hlog "skip reason=duplicate-run $V2TAG"
    exit 0
  fi
fi

trap 'rc=$?; rmdir "$LOCKDIR" 2>/dev/null || true; if [ "$rc" -ne 0 ]; then hlog "aborted-before-run code=$rc $V2TAG"; fi; exit 0' EXIT

# checkpoint init (state dir is NOT the lock dir, so the lock stays releasable)
mkdir -p "$STATEDIR" 2>/dev/null || true
if [ ! -f "$CKPT" ]; then
  printf '{"schema_version":1,"session_id":"%s","mode":"%s","bytes":%s,"started_at":"%s","last_heartbeat_at":"%s","candidates":[],"next_cursor":0,"covered_messages":0,"completed":false}\n' \
    "$SID" "$HIST_MODE" "$SESS_BYTES" "$(date -u '+%FT%TZ')" "$(date -u '+%FT%TZ')" > "$CKPT" 2>/dev/null || true
fi
touch "$HEARTBEAT" 2>/dev/null || true

# heartbeat refresher: keeps a long run from looking dead to a parallel session-end
( while :; do sleep 20; touch "$HEARTBEAT" 2>/dev/null || true; done ) &
HB_PID=$!
trap 'rc=$?; kill "$HB_PID" 2>/dev/null || true; rmdir "$LOCKDIR" 2>/dev/null || true; if [ "$rc" -ne 0 ]; then hlog "aborted code=$rc $V2TAG"; fi; exit 0' EXIT

hlog "started mode=$HIST_MODE bytes=$SESS_BYTES source=$HIST_SOURCE power=$POWER_MODE pct=$battery_pct_int load=$loadavg avail_mb=$avail_mb max_cands=$MAX_CANDS timeout=${RUN_TIMEOUT}s max_turns=$HIST_MAX_TURNS $V2TAG"

# control file helpers
check_control() {
  [ -f "$CONTROL" ] || { echo none; return; }
  tr -d ' \n' < "$CONTROL" 2>/dev/null || echo none
}
wait_if_paused() {
  while :; do
    c="$(check_control)"
    case "$c" in
      pause) sleep 2; continue ;;
      cancel) return 1 ;;
      *) return 0 ;;
    esac
  done
}

checkpoint_coverage() {
  local covered="$1" complete="$2"
  python3 - "$CKPT" "$covered" "$complete" "$MESSAGE_COUNT" <<'PY' 2>/dev/null || true
import json,sys,datetime,os
p,covered,complete,total=sys.argv[1:]
try:
    d=json.load(open(p))
    d['covered_messages']=int(covered)
    d['message_count']=int(total)
    d['completed']=(complete == '1' and int(covered) == int(total))
    d['last_heartbeat_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    tmp=p+'.tmp'
    with open(tmp,'w') as f: json.dump(d,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
except Exception: pass
PY
}

# Write messages [start,end) of the session to a bounded plain-text file and print the count.
#
# The slice is done here so the model never has to load the whole transcript to inspect part of
# it. Every message in the span appears, so coverage stays a property of the span, and long
# bodies are truncated with an explicit marker instead of being dropped silently.
slice_chunk() {
  python3 - "$SESS_FILE" "$1" "$2" "$3" "$HIST_CHUNK_CHARS" <<'PY'
import json,sys
src,start,end,out,budget=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5])
try:
    data=json.load(open(src))
except Exception:
    sys.exit(1)
messages=data.get('messages') or []
if not isinstance(messages,list):
    sys.exit(1)
chunk=messages[start:end]
def text_of(content):
    parts=[]
    if isinstance(content,str):
        parts.append(content)
    elif isinstance(content,list):
        for block in content:
            if isinstance(block,str):
                parts.append(block); continue
            if not isinstance(block,dict):
                continue
            for key in ('text','content','thinking','summary'):
                value=block.get(key)
                if isinstance(value,str):
                    parts.append(value)
                elif isinstance(value,list):
                    for item in value:
                        if isinstance(item,str):
                            parts.append(item)
    return "\n".join(parts)
per_message=max(400,min(8000,budget//max(1,len(chunk))))
with open(out,'w') as handle:
    handle.write(f"# session {data.get('id','?')} messages [{start},{end}) of {len(messages)}\n")
    for index,message in enumerate(chunk,start=start):
        body=text_of(message.get('content'))
        handle.write(f"\n===== message {index} role={message.get('role','?')} =====\n")
        if len(body)>per_message:
            handle.write(body[:per_message])
            handle.write(f"\n[truncated {len(body)-per_message} chars of this message]\n")
        else:
            handle.write(body)
            handle.write("\n")
print(len(chunk))
PY
}

# Route tiers, updated 2026-12-06 against the live upstream catalogue. `recursive/flint-v1.0:free`,
# `reflection/beam:free` and `poolside/laguna-s-2.1-free` are RETIRED: upstream answers 403
# ("Flint has been retired", "The free Beam 1.0 tier has ended"), so naming them costs a failover
# round on every run. The free set is now three routes, used before anything else:
#   flint 1.1    - 262k window, keeps multi-step consolidation coherent
#   glyph        - 256k window, stalled once on a long multi-step job, so it is the
#                  retry tier, not the primary
# beam-contrib - 1M window successor to beam 1.0, third free tier
# ds-v4.1-flash stays the LAST resort (paid tier) and is only reached when
# ALLOW_PAID=1. Never reach it by accident: the free tiers are tried first.
HIST_MODEL="${JCODE_HISTORIAN_MODEL:-cmdcode2api:recursive/flint-v1.1:free}"
HIST_FALLBACK_MODEL="${JCODE_HISTORIAN_FALLBACK_MODEL:-cmdcode2api:stealth/glyph-cluster:free}"
if [ "$ALLOW_PAID" = "0" ]; then
  HIST_LAST_MODEL="${JCODE_HISTORIAN_LAST_MODEL:-cmdcode2api:stealth/glyph-cluster:free}"
else
  HIST_LAST_MODEL="${JCODE_HISTORIAN_LAST_MODEL:-cmdcode2api:deepseek/deepseek-v4.1-flash}"
fi
HIST_ATTEMPTS="${JCODE_HISTORIAN_ATTEMPTS:-3}"
HIST_RETRY_DELAY="${JCODE_HISTORIAN_RETRY_DELAY:-20}"

# build prompt (based on shipped; add control/checkpoint/corruption instructions)
if [ "$HIST_MODE" = "tail" ]; then
  BASE_PROMPT="Consolidate session $SID into memory. FIRST ACTION: write a todo list. Resume: read $CKPT first and skip candidates already marked written. Control file: before each candidate read $CONTROL; if it says pause, wait; if cancel, stop and mark remaining todos cancelled; if finish_fast, finalize now. Corruption: if any read returns invalid JSON, stop extracting and write a correction memory noting corruption; never bank partial facts. Work TAIL-ONLY: read journal tail ($JOURNAL_FILE, last 50 lines) plus at most 5 capped greps on body. Handle AT MOST $MAX_CANDS candidates."
else
  BASE_PROMPT="Consolidate session $SID into memory. FIRST ACTION: write a todo list. Resume: read $CKPT first and skip candidates already marked written. Control file: before each candidate read $CONTROL; if it says pause, wait; if cancel, stop; if finish_fast, finalize now. Corruption: if any read returns invalid JSON, stop extracting and write a correction memory; never bank partial facts. Extract durable facts; for each candidate search memory first, verify, then write. Handle AT MOST $MAX_CANDS candidates."
fi
if [ "$HIST_SOURCE" = "crash" ]; then
  BASE_PROMPT="$BASE_PROMPT NOTE: session ended in a crash; mine completed turns only."
fi
HIST_PROMPT="$BASE_PROMPT SCOPE AND DEADLINE: handle AT MOST $MAX_CANDS candidate facts, then STOP. Write every fact the moment verified. Before final message mark all remaining todos completed or cancelled."

START=$(date +%s)
(
  CODE=0
  run_hist() {
    RUN_OUTPUT="$(mktemp "$STATEDIR/chunk-output.XXXXXX")" || return 1
    JCODE_HOOKS_DISABLED=1 JCODE_RUN_AUTO_POKE_MAX_TURNS="$HIST_MAX_TURNS" \
      timeout "$RUN_TIMEOUT" "$HOME/.jcode/builds/custom" \
      run --parent "$SID" -m "$1" "$2" \
      >"$RUN_OUTPUT" 2>&1
  }
  USED_MODEL="$HIST_MODEL"
  ATTEMPT=0
  COVERED="$(python3 - "$CKPT" "$MESSAGE_COUNT" <<'PY'
import json,sys
try:
 d=json.load(open(sys.argv[1])); n=int(d.get('covered_messages',0)); total=int(sys.argv[2]); print(n if d.get('message_count')==total and 0<=n<=total else 0)
except Exception: print(0)
PY
)"
  CHUNK_INDEX=$(( COVERED / HIST_CHUNK_MESSAGES ))
  if [ "$COVERED" -eq "$MESSAGE_COUNT" ]; then CHUNK_INDEX="$CHUNK_COUNT"; fi
  run_tier() {
    local model="$1" tries="$2" prompt="$3" i=1
    while :; do
      ATTEMPT=$i
      wait_if_paused || { CODE=0; return 2; }
      c="$(check_control)"; case "$c" in cancel|yield) CODE=0; return 2 ;; esac
      [ "$c" = "finish_fast" ] && { CODE=0; return 2; }
      if run_hist "$model" "$prompt"; then
        CODE=0; USED_MODEL="$model"; return 0
      else
        CODE=$?
      fi
      if [ "$CODE" -eq 124 ]; then
        # A tier that runs out of wall clock is a tier failure, not a run failure:
        # report it and let the next tier (free, then paid last resort) try.
        hlog "tier-timeout model=$model dur=${RUN_TIMEOUT}s attempt=$i/$tries $V2TAG"
        return 1
      fi
      [ "$i" -ge "$tries" ] && return 1
      hlog "retry-attempt n=$i/$tries model=$model exit=$CODE wait=${HIST_RETRY_DELAY}s $V2TAG"
      sleep "$HIST_RETRY_DELAY"
      i=$((i + 1))
    done
  }
  while [ "$CHUNK_INDEX" -lt "$CHUNK_COUNT" ]; do
    ELAPSED=$(( $(date +%s) - START ))
    if [ "$ELAPSED" -ge "$HIST_RUN_BUDGET" ]; then
      hlog "run-budget-exhausted elapsed=${ELAPSED}s budget=${HIST_RUN_BUDGET}s covered=$COVERED/$MESSAGE_COUNT chunks=$CHUNK_INDEX/$CHUNK_COUNT $V2TAG"
      CODE=0; break
    fi
    REMAINING=$(( HIST_RUN_BUDGET - ELAPSED ))
    if [ "$REMAINING" -lt "$RUN_TIMEOUT" ]; then
      RUN_TIMEOUT="$REMAINING"; [ "$RUN_TIMEOUT" -lt 60 ] && RUN_TIMEOUT=60
    fi
    if ! wait_if_paused; then CODE=0; break; fi
    control="$(check_control)"
    case "$control" in cancel|yield) CODE=0; break ;; finish_fast) CODE=0; break ;; esac
    chunk_start=$(( CHUNK_INDEX * HIST_CHUNK_MESSAGES ))
    chunk_end=$(( chunk_start + HIST_CHUNK_MESSAGES )); [ "$chunk_end" -gt "$MESSAGE_COUNT" ] && chunk_end="$MESSAGE_COUNT"
    CHUNK_PROMPT="$HIST_PROMPT Process ONLY transcript messages [${chunk_start},${chunk_end}) of ${MESSAGE_COUNT}. Confirm coverage by writing memory for every verified candidate from this span, then emit exact final marker HISTORIAN_COVERED=${chunk_end}/${MESSAGE_COUNT}; do not claim coverage unless all messages in this span were inspected."
    CHUNK_OK=0
    if [ "$CHUNK_COUNT" -eq 1 ]; then
      # Preserve the legacy prompt and run path for ordinary sessions.
      CHUNK_PROMPT="$HIST_PROMPT"
    else
      # Hand the model the slice, not the transcript: reading a 47k-message session to
      # inspect one 200-message span is the overflow this chunking exists to remove.
      CHUNK_FILE="$STATEDIR/chunk-input.txt"
      if ! slice_chunk "$chunk_start" "$chunk_end" "$CHUNK_FILE" >/dev/null 2>&1; then
        hlog "chunk-slice-failed index=$((CHUNK_INDEX+1)) span=[${chunk_start},${chunk_end}) $V2TAG"
        CODE=1; break
      fi
      CHUNK_PROMPT="$CHUNK_PROMPT The span is pre-sliced for you at $CHUNK_FILE - read that file and NOTHING else; never open $SESS_FILE to inspect the span and do not page through it. Long messages inside the slice carry an explicit '[truncated N chars]' marker, and a truncated message still counts as inspected for coverage."
    fi
    if run_tier "$HIST_MODEL" "$HIST_ATTEMPTS" "$CHUNK_PROMPT"; then
      CHUNK_OK=1
    else
      hlog "tier-exhausted tier=1 model=$HIST_MODEL attempts=$ATTEMPT last_exit=$CODE -> $HIST_FALLBACK_MODEL $V2TAG"
      if run_tier "$HIST_FALLBACK_MODEL" "$HIST_ATTEMPTS" "$CHUNK_PROMPT"; then
        CHUNK_OK=1
      elif [ "$ALLOW_PAID" = "1" ]; then
        hlog "tier-exhausted tier=2 model=$HIST_FALLBACK_MODEL attempts=$ATTEMPT last_exit=$CODE -> $HIST_LAST_MODEL (paid, last resort) $V2TAG"
        if run_tier "$HIST_LAST_MODEL" 1 "$CHUNK_PROMPT"; then CHUNK_OK=1; fi
      fi
    fi
    [ "$CHUNK_OK" = "1" ] || break
    # Exit 0 is insufficient: completion requires a child-supplied exact coverage marker.
    if ! grep -Fq "HISTORIAN_COVERED=${chunk_end}/${MESSAGE_COUNT}" "$RUN_OUTPUT" 2>/dev/null; then
      hlog "chunk-unconfirmed index=$((CHUNK_INDEX+1)) expected=${chunk_end}/${MESSAGE_COUNT} $V2TAG"
      CODE=1; break
    fi
    COVERED="$chunk_end"
    checkpoint_coverage "$COVERED" 0
    rm -f "$RUN_OUTPUT" 2>/dev/null || true
    rm -f "$CHUNK_FILE" 2>/dev/null || true
    CHUNK_INDEX=$((CHUNK_INDEX + 1))
  done
  # heartbeat touch + lock release happen in the parent trap after this subshell
  if [ "$COVERED" -eq "$MESSAGE_COUNT" ] && [ "$CHUNK_INDEX" -ge "$CHUNK_COUNT" ]; then checkpoint_coverage "$COVERED" 1; fi
  END=$(date +%s)
  if [ "$CODE" -eq 124 ]; then
    hlog "finished exit=124 dur=$((END - START))s timeout-bounded-incomplete mode=$HIST_MODE source=$HIST_SOURCE model=$USED_MODEL power=$POWER_MODE $V2TAG (not a crash)"
  else
    hlog "finished exit=$CODE dur=$((END - START))s mode=$HIST_MODE source=$HIST_SOURCE model=$USED_MODEL attempts_at_that_tier=$ATTEMPT power=$POWER_MODE $V2TAG"
  fi
) &
trap 'rc=$?; kill "$HB_PID" 2>/dev/null || true; rm -f "$STATEDIR"/chunk-output.* "$STATEDIR"/chunk-input.* 2>/dev/null || true; rmdir "$LOCKDIR" 2>/dev/null || true; if [ "$rc" -ne 0 ]; then hlog "aborted code=$rc $V2TAG"; fi; exit 0' EXIT
exit 0
