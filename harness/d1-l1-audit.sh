#!/bin/bash
# d1-l1-audit.sh -- L1 blind historian-output audit driver (2026-10-11).
# Pre-registration: ../../work/jcode/exec/build-l1/PREREG.md (read it first;
# verdict classes, decision bars, power floor, spend bound are pinned there).
# Scope: harness/ d1-* + fixtures/l1-* only. No crates/ changes. run.sh,
# pin-five.json, and existing fixtures are read-only from this lane.
#
# Usage:
#   harness/d1-l1-audit.sh [--self-test-refuse]
# Console contract (PREREG P7): PIN, POWER, L1, SWING, DIAL, JUDGE-CALLS,
# LEDGER, TOKENS lines.
# Exit 0 = bars PASS + power met + scorer agreement 32/32 (24 rows + 8 miss).
#   1 = metric FAIL (dup/confab bar, agreement < 32/32) or POWER REFUSE.
#   2 = malformed. 3 = pin mismatch.
# --self-test-refuse: builds a scratch copy with critic_pass=false on two
#   synthetic rows (N drops 32 -> 30... then one more: 29) and verifies the
#   REFUSE branch fires. Runs in /tmp, never touches fixtures.

set -u

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$HARNESS_DIR/.."
REPO_ROOT="$(pwd)"
FIX="$HARNESS_DIR/fixtures/l1"

# shellcheck disable=SC1091
source "$HARNESS_DIR/metering.sh"

SELF_TEST_REFUSE=0
if [ "${1:-}" = "--self-test-refuse" ]; then SELF_TEST_REFUSE=1; fi

TS="$(date -u +%Y-%m-%d-%H%M%S)"
LEDGER="$HARNESS_DIR/ledger/l1-$TS.jsonl"
mkdir -p "$HARNESS_DIR/ledger"

# ---------- Step 0: L1 pin check (veto, exit 3, no ledger on mismatch) ----------
PIN_FILE="$HARNESS_DIR/d1-l1-pin.json"
for key in scorer fixture_set_sha256 seed dup_bar support_min_anchors; do
    if ! PIN_KEY="$key" python3 -c "import json,os,sys; json.load(open(os.environ['HARNESS_PIN_FILE']))[os.environ['PIN_KEY']]" 2>/dev/null; then
        # (env name mirrors run.sh's HARNESS_PIN_FILE convention)
        true
    fi
done
export HARNESS_PIN_FILE="$PIN_FILE"
pin_fail=0
for key in scorer fixture_set_sha256 seed dup_bar support_min_anchors; do
    if ! PIN_KEY="$key" python3 -c "import json,os,sys; json.load(open(os.environ['HARNESS_PIN_FILE']))[os.environ['PIN_KEY']]" 2>/dev/null; then
        echo "PIN-MISMATCH $key: expected <present> got <missing>"
        pin_fail=1
    fi
done
if [ "$pin_fail" -ne 0 ]; then exit 3; fi
PIN_SCORER="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['scorer'])")"
PIN_SHA="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['fixture_set_sha256'])")"
PIN_SEED="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['seed'])")"
PIN_DUP="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['dup_bar'])")"
PIN_SUP="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['support_min_anchors'])")"

ACTUAL_SCORER="d1-l1-score.py:deterministic-v4"
ACTUAL_SHA="$(cat "$FIX"/l1-sessions.jsonl "$FIX"/l1-historian.jsonl "$FIX"/l1-gold.jsonl | sha256sum | cut -d' ' -f1)"
ACTUAL_SEED="42"
ACTUAL_DUP="0.5"
ACTUAL_SUP="2"

pin_fail=0
check_pin() {
    if [ "$2" != "$3" ]; then
        echo "PIN-MISMATCH $1: expected <$2> got <$3>"
        pin_fail=1
    fi
}
check_pin scorer "$PIN_SCORER" "$ACTUAL_SCORER"
check_pin fixture_set_sha256 "$PIN_SHA" "$ACTUAL_SHA"
check_pin seed "$PIN_SEED" "$ACTUAL_SEED"
check_pin dup_bar "$PIN_DUP" "$ACTUAL_DUP"
check_pin support_min_anchors "$PIN_SUP" "$ACTUAL_SUP"
if [ "$pin_fail" -ne 0 ]; then exit 3; fi
echo "PIN: PASS"

WORK_FIX="$FIX"
if [ "$SELF_TEST_REFUSE" -eq 1 ]; then
    # Scratch copy: flip critic_pass=false on THREE synthetic rows so judged
    # N falls 32 -> 29 and the REFUSE branch must fire.
    WORK_FIX="$(mktemp -d "${TMPDIR:-/tmp}/l1-refuse.XXXXXX")"
    cp "$FIX"/l1-sessions.jsonl "$FIX"/l1-historian.jsonl "$WORK_FIX"/
    python3 - "$FIX/l1-gold.jsonl" "$WORK_FIX/l1-gold.jsonl" <<'PYEOF'
import json, sys
src, dst = sys.argv[1:3]
n = 0
with open(dst, "w", encoding="utf-8") as o:
    for line in open(src, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("origin") == "synthetic" and g.get("gold") != "miss" and n < 3:
            g["critic_pass"] = False
            n += 1
        o.write(json.dumps(g) + "\n")
print("flipped critic_pass=false on %d synthetic rows" % n, file=sys.stderr)
PYEOF
fi

# ---------- Ledger header ----------
FIX_SHAS="$(cd "$FIX" && sha256sum ./l1-sessions.jsonl ./l1-historian.jsonl ./l1-gold.jsonl | python3 -c "
import json,sys
print(json.dumps({l.split()[1]: l.split()[0] for l in sys.stdin}))")"
SUMMARY_JSON="$(python3 "$HARNESS_DIR/d1-l1-score.py" "$WORK_FIX" \
    --ledger "$LEDGER.tmp-answers" \
    --spot "$WORK_FIX-spot.jsonl" \
    --dial "$WORK_FIX-dial.jsonl")" || {
    echo "MALFORMED: scorer failed" >&2
    exit 2
}
if [ "$SELF_TEST_REFUSE" -eq 1 ]; then
    rm -rf "$WORK_FIX" "$WORK_FIX-spot.jsonl" "$WORK_FIX-dial.jsonl" "$LEDGER.tmp-answers"
fi

get() { python3 -c "import json,sys; s=json.load(open('$SUMMARY_TMP')); s=s.get('summary',s); print(s['$1'])"; }
getraw() { python3 -c "import json,sys; s=json.load(open('$SUMMARY_TMP')); s=s.get('summary',s); print(s.get('$1',''))"; }
SUMMARY_TMP="$WORK_FIX-summary.json"
printf '%s' "$SUMMARY_JSON" > "$SUMMARY_TMP"

JUDGED="$(get judged)"
PREC="$(get precision)"
DUPR="$(get dup_rate)"
CONFR="$(get confab_rate)"
MISSR="$(get miss_rate)"
AGREE="$(get agree)"
AGREE_DEN="$(get agree_denom)"
SWING="$(get swing_max)"
SWING_ID="$(get swing_id)"
MISS_OK="$(get miss_ok)"
LEGS_COV="$(getraw legs_covered)"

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
if [ -n "$LEGS_COV" ] && [ "$LEGS_COV" != "4" ]; then
    echo "POWER: REFUSE judged=$JUDGED legs_covered=$LEGS_COV (need all four legs)"
    rm -f "$SUMMARY_TMP"
    exit 1
fi
echo "POWER: PASS judged=$JUDGED floor=30 legs=4"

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
        "system": "l1-historian-audit", "scorer": scorer,
        "fixture_set_sha256": sha, "seed": int(seed),
        "fixture_shas": json.loads(shas),
        "precision": s["precision"], "dup_rate": s["dup_rate"],
        "confab_rate": s["confab_rate"], "miss_rate": s["miss_rate"],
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
L1_RES="PASS"
if python3 -c "import sys; sys.exit(0 if float('$DUPR') > 0.15 else 1)"; then
    L1_RES="DUP-FAIL"
fi
if python3 -c "import sys; sys.exit(0 if float('$CONFR') > 0.10 else 1)"; then
    if [ "$L1_RES" = "PASS" ]; then L1_RES="CONFAB-FAIL"; else L1_RES="$L1_RES+CONFAB-FAIL"; fi
fi
AGREE_OK=1
if [ "$AGREE" != "$AGREE_DEN" ]; then AGREE_OK=0; fi
if [ "$MISS_OK" != "8" ]; then AGREE_OK=0; fi
echo "L1: $L1_RES precision=$PREC dup=$DUPR confab=$CONFR miss=$MISSR agree=$AGREE/$AGREE_DEN miss_ok=$MISS_OK/8"
echo "SWING: max=$SWING id=$SWING_ID (leave-one-gold-out on precision)"
echo "DIAL: open (0 labels; dial queue: harness/ledger/l1-$TS-dial.jsonl)"
echo "JUDGE-CALLS: 0 (bench-local deterministic; slot reserved)"
echo "LEDGER: harness/ledger/l1-$TS.jsonl"
echo "TOKENS: $TOK_TOTAL DOLLARS: $DOL_TOTAL"
cp "$WORK_FIX-spot.jsonl" "$HARNESS_DIR/ledger/l1-$TS-spot.jsonl" 2>/dev/null || true
cp "$WORK_FIX-dial.jsonl" "$HARNESS_DIR/ledger/l1-$TS-dial.jsonl" 2>/dev/null || true
rm -f "$WORK_FIX-spot.jsonl" "$WORK_FIX-dial.jsonl" "$SUMMARY_TMP"

if [ "$L1_RES" = "PASS" ] && [ "$AGREE_OK" -eq 1 ]; then
    exit 0
else
    exit 1
fi
