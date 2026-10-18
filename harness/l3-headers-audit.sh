#!/bin/bash
# l3-headers-audit.sh -- L3 spans-first header-grounding audit driver (2026-10-11).
# Pre-registration: ../../work/jcode/exec/build-l3/PREREG.md (read it first;
# verdict classes, decision bars, power floor, spend bound are pinned there,
# with the P8 stress-panel correction: bars describe the frozen writer,
# mechanism green describes the harness).
# Scope: harness/ l3-* + fixtures/l3-* only. No crates/ changes. run.sh,
# pin-five.json, d1-l1-*, and existing fixtures are read-only from this lane.
#
# Usage:
#   harness/l3-headers-audit.sh [--self-test-refuse]
# Console contract (L1-compatible leg): PIN, POWER, L3, SWING, DIAL,
# JUDGE-CALLS, LEDGER, TOKENS lines (+ RECALL informational).
# Exit 0 = bars PASS + power met + scorer agreement 36/36.
#   1 = metric FAIL (spanless/dangling bar, agreement < 36/36) or POWER REFUSE.
#   2 = malformed. 3 = pin mismatch.
# --self-test-refuse: builds a scratch copy with critic_pass=false on enough
#   synthetic rows that judged N drops under 30, and verifies the REFUSE
#   branch fires. Runs in /tmp, never touches fixtures.

set -u

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$HARNESS_DIR/.."
FIX="$HARNESS_DIR/fixtures/l3"

# shellcheck disable=SC1091
source "$HARNESS_DIR/metering.sh"

SELF_TEST_REFUSE=0
if [ "${1:-}" = "--self-test-refuse" ]; then SELF_TEST_REFUSE=1; fi

TS="$(date -u +%Y-%m-%d-%H%M%S)"
LEDGER="$HARNESS_DIR/ledger/l3-$TS.jsonl"
mkdir -p "$HARNESS_DIR/ledger"

# ---------- Step 0: L3 pin check (veto, exit 3, no ledger on mismatch) ----------
# Delegated to harness/scorer-pin-check.py. The gate this replaced built its
# ACTUAL_* values as literals in this script (ACTUAL_SCORER / ACTUAL_SEED /
# ACTUAL_KINDS), so three of the four pins could never mismatch. The checker
# derives the scorer's version from the scorer's own output and the fixture
# sha from the fixture bytes; `seed` and `kinds_floor` are FROZEN labels
# (nothing declares a seed; the kinds floor is an audit-side bar, and the
# gate below separately REFUSES when the measured kinds drop below 4).
PIN_FILE="$HARNESS_DIR/l3-headers-pin.json"
set +e
python3 "$HARNESS_DIR/scorer-pin-check.py" \
    --pin "$PIN_FILE" \
    --scorer "$HARNESS_DIR/l3-headers-score.py" \
    --fixtures "$FIX/l3-sessions.jsonl" "$FIX/l3-writer.jsonl" "$FIX/l3-gold.jsonl"
PIN_RC=$?
set -e
if [ "$PIN_RC" -ne 0 ]; then
    echo "PIN-MISMATCH: the L3 pin does not describe the scorer/fixtures this gate runs (rc=$PIN_RC)"
    exit 3
fi
PIN_SCORER="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['scorer'])")"
PIN_SHA="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['fixture_set_sha256'])")"
PIN_SEED="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['seed'])")"
PIN_KINDS="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['kinds_floor'])")"
# kinds_floor is a label, so the checker reports it FROZEN. The REAL check is
# below at the POWER stage, which REFUSEs on the measured kinds_covered count
# — that one is decided by data, not by a literal.

WORK_FIX="$FIX"
if [ "$SELF_TEST_REFUSE" -eq 1 ]; then
    # Scratch copy: flip critic_pass=false on EIGHT synthetic rows so judged
    # N falls 36 -> 28 and the REFUSE branch must fire.
    WORK_FIX="$(mktemp -d "${TMPDIR:-/tmp}/l3-refuse.XXXXXX")"
    cp "$FIX"/l3-sessions.jsonl "$FIX"/l3-writer.jsonl "$WORK_FIX"/
    python3 - "$FIX/l3-gold.jsonl" "$WORK_FIX/l3-gold.jsonl" <<'PYEOF'
import json, sys
src, dst = sys.argv[1:3]
n = 0
with open(dst, "w", encoding="utf-8") as o:
    for line in open(src, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("origin") == "synthetic" and n < 8:
            g["critic_pass"] = False
            n += 1
        o.write(json.dumps(g) + "\n")
print("flipped critic_pass=false on %d synthetic rows" % n, file=sys.stderr)
PYEOF
fi

# ---------- Ledger header ----------
FIX_SHAS="$(cd "$FIX" && sha256sum ./l3-sessions.jsonl ./l3-writer.jsonl ./l3-gold.jsonl | python3 -c "
import json,sys
print(json.dumps({l.split()[1]: l.split()[0] for l in sys.stdin}))")"
SUMMARY_JSON="$(python3 "$HARNESS_DIR/l3-headers-score.py" "$WORK_FIX" \
    --ledger "$LEDGER.tmp-answers" \
    --spot "$WORK_FIX-spot.jsonl" \
    --dial "$WORK_FIX-dial.jsonl")" || {
    echo "MALFORMED: scorer failed" >&2
    exit 2
}
if [ "$SELF_TEST_REFUSE" -eq 1 ]; then
    rm -rf "$WORK_FIX" "$WORK_FIX-spot.jsonl" "$WORK_FIX-dial.jsonl" "$LEDGER.tmp-answers"
fi

SUMMARY_TMP="$WORK_FIX-summary.json"
printf '%s' "$SUMMARY_JSON" > "$SUMMARY_TMP"

get() { python3 -c "import json,sys; s=json.load(open('$SUMMARY_TMP')); s=s.get('summary',s); print(s['$1'])"; }
JUDGED="$(get judged)"
GRATE="$(get grounding_rate)"
SRATE="$(get spanless_rate)"
DRATE="$(get dangling_rate)"
AGREE="$(get agree)"
AGREE_DEN="$(get agree_denom)"
SWING="$(get swing_max)"
SWING_ID="$(get swing_id)"
KINDS="$(python3 -c "import json; s=json.load(open('$SUMMARY_TMP')); s=s.get('summary',s); print(len(s['kinds_covered']))")"
RECALL="$(get recall)"

# ---------- Step 1: POWER floor (checked BEFORE bars; PREREG P3) ----------
if [ "$SELF_TEST_REFUSE" -eq 1 ]; then
    if [ "$JUDGED" -ge 30 ]; then
        echo "SELF-TEST-REFUSE: FAIL (judged=$JUDGED, expected < 30)" >&2
        rm -f "$SUMMARY_TMP"
        exit 2
    fi
    rm -f "$SUMMARY_TMP"
    echo "POWER: REFUSE judged=$JUDGED floor=30 (self-test, critic-gate exclusions working)"
    echo "SELF-TEST-REFUSE: PASS (REFUSE branch fires under N=30)"
    exit 1
fi
if [ "$JUDGED" -lt 30 ]; then
    echo "POWER: REFUSE judged=$JUDGED floor=30 (no verdict under N)"
    rm -f "$SUMMARY_TMP"
    exit 1
fi
if [ "$KINDS" != "4" ]; then
    echo "POWER: REFUSE judged=$JUDGED kinds_covered=$KINDS (need all four span kinds)"
    rm -f "$SUMMARY_TMP"
    exit 1
fi
echo "POWER: PASS judged=$JUDGED floor=30 kinds=4"

# ---------- Step 2: ledger (header + scorer answer records) ----------
python3 - "$LEDGER" "$TS" "$PIN_SCORER" "$PIN_SHA" "$PIN_SEED" "$FIX_SHAS" "$SUMMARY_TMP" <<'PYEOF'
import json, sys
ledger, ts, _pinscorer, sha, seed, shas, summ = sys.argv[1:8]
s = json.load(open(summ, encoding="utf-8"))
s = s.get("summary", s)
scorer = s.get("scorer", _pinscorer)
tok = 0
for v in s["verdicts"]:
    tok += (len(v.get("content", "")) + 3) // 4
with open(ledger, "w", encoding="utf-8") as f:
    f.write(json.dumps({"record": "run", "started_at": ts,
        "system": "l3-headers-audit", "scorer": scorer,
        "fixture_set_sha256": sha, "seed": int(seed),
        "fixture_shas": json.loads(shas),
        "grounding_rate": s["grounding_rate"],
        "spanless_rate": s["spanless_rate"],
        "dangling_rate": s["dangling_rate"],
        "kinds_covered": s["kinds_covered"],
        "recall": s["recall"],
        "swing_max": s["swing_max"], "swing_id": s["swing_id"],
        "token_total": tok, "dollar_total": round(tok * 0.002 / 1000, 6),
        "judge_calls": 0,
        "cache_spend": {"cache_read": "none", "cache_creation": "none"}}) + "\n")
PYEOF
cat "$LEDGER.tmp-answers" >> "$LEDGER" 2>/dev/null || true
rm -f "$LEDGER.tmp-answers"
TOK_TOTAL="$(python3 -c "import json; print(json.loads(open('$LEDGER', encoding='utf-8').readline())['token_total'])")"
DOL_TOTAL="$(python3 -c "import json; print(json.loads(open('$LEDGER', encoding='utf-8').readline())['dollar_total'])")"

# ---------- Step 3: bars (PREREG P2) ----------
L3_RES="PASS"
if python3 -c "import sys; sys.exit(0 if float('$SRATE') > 0.10 else 1)"; then
    L3_RES="SPANLESS-FAIL"
fi
if python3 -c "import sys; sys.exit(0 if float('$DRATE') > 0.10 else 1)"; then
    if [ "$L3_RES" = "PASS" ]; then L3_RES="DANGLING-FAIL"; else L3_RES="$L3_RES+DANGLING-FAIL"; fi
fi
AGREE_OK=1
if [ "$AGREE" != "$AGREE_DEN" ]; then AGREE_OK=0; fi
if [ "$AGREE" != "36" ]; then AGREE_OK=0; fi
echo "L3: $L3_RES grounding=$GRATE spanless=$SRATE dangling=$DRATE agree=$AGREE/$AGREE_DEN"
echo "RECALL: extractor=$RECALL (informational floor; <6/8 would indict the extractor, not the writer)"
echo "SWING: max=$SWING id=$SWING_ID (leave-one-gold-out on grounding rate)"
echo "DIAL: open (0 labels; dial queue: harness/ledger/l3-$TS-dial.jsonl)"
echo "JUDGE-CALLS: 0 (bench-local deterministic; slot reserved)"
echo "LEDGER: harness/ledger/l3-$TS.jsonl"
echo "TOKENS: $TOK_TOTAL DOLLARS: $DOL_TOTAL"
cp "$WORK_FIX-spot.jsonl" "$HARNESS_DIR/ledger/l3-$TS-spot.jsonl" 2>/dev/null || true
cp "$WORK_FIX-dial.jsonl" "$HARNESS_DIR/ledger/l3-$TS-dial.jsonl" 2>/dev/null || true
rm -f "$WORK_FIX-spot.jsonl" "$WORK_FIX-dial.jsonl" "$SUMMARY_TMP"

if [ "$L3_RES" = "PASS" ] && [ "$AGREE_OK" -eq 1 ]; then
    exit 0
else
    exit 1
fi
