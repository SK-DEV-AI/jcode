#!/bin/bash
# score-floor-selftest.sh — lesson-42 proof for the regate `score` vetoes.
#
# TWO BUGS IN THE `score` SUBCOMMAND (both fixed 2026-10-18)
# ---------------------------------------------------------
# 1. The PREREG R5 power floor was decorative. The file contained:
#        print(f"FLOOR-CHECK: judged={n} need>=36-total/>=12-confusable
#               (PREREG R5); below floor -> POWER-REFUSE")
#    There is no `if` anywhere near it. "POWER-REFUSE" was a literal INSIDE an
#    f-string that could never contain it, so an under-floor run printed a
#    reminder and exited 0.
#
# 2. A transport-flooded ledger produced confident CIs. The 2026-10-11 stamp
#    has 31/31 rows with arm="jfallback" (Jev HTTP 429, kept=0). Scoring that
#    as the judge arm is the pre-registered intent-to-treat, but every DIFF
#    number then measured "the judge was unreachable", and the old scorer
#    printed `DIFF-CONFUSABLE: mean=-0.9500 95%CI=[...]` as if it were a
#    routing result.
#
# This script drives the REAL scorer body (extracted verbatim from
# d2-router-regate.sh) against scratch margins/ledgers, and asserts:
#   - under-floor -> exit 4 with POWER-REFUSE
#   - all-transport-fallback -> exit 5 with DATA-INTEGRITY-VETO
#   - a clean, above-floor, mixed-arm run -> exit 0 with FLOOR-CHECK: PASS
#
# Usage: harness/score-floor-selftest.sh
# Exit 0 iff every branch behaves as declared.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
REGATE="$HARNESS_DIR/d2-router-regate.sh"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/score-floor.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

PASS=0
FAIL=0

# Extract the REAL scorer python body (from the shebang heredoc opener to its
# terminator) so this test drives the same code, not a copy.
START=$(grep -n 'D2OUT_ENV="\$D2OUT" python3 - <<.PYEOF.' "$REGATE" | head -1 | cut -d: -f1)
END=$(awk -v s="$START" 'NR>s && /^PYEOF$/ {print NR; exit}' "$REGATE")
if [ -z "$START" ] || [ -z "$END" ]; then
    echo "FAIL: could not extract the score body from $REGATE"
    exit 1
fi
sed -n "$((START + 1)),$((END - 1))p" "$REGATE" > "$SCRATCH/score_body.py"
echo "extracted score body: lines $((START + 1))..$((END - 1)) of $REGATE"
grep -c "FLOOR-CHECK\|DATA-INTEGRITY-VETO" "$SCRATCH/score_body.py" \
    | sed 's/^/  veto markers found in body: /'

# Build fixtures.
mkdir -p "$SCRATCH/out"
mk_margins() {
    # mk_margins <file> <n-rows> <margin-step>
    local f="$1" n="$2" step="$3"
    python3 - "$f" "$n" "$step" <<'PYEOF'
import json, sys
path, n, step = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
rows = []
for i in range(n):
    rows.append({"qid": f"Q{i:03d}", "set": "F2", "ranked_top5": [],
                 "scores_top2": [1.0, 1.0 - step], "margin": step * (i + 1),
                 "det_r5": 1.0, "gold": [f"G{i:03d}"], "ms": 0})
json.dump({"queries": rows}, open(path, "w"))
PYEOF
}

mk_ledger() {
    # mk_ledger <file> <n-rows> <arm> <hit-frac>
    local f="$1" n="$2" arm="$3" hitfrac="$4"
    python3 - "$f" "$n" "$arm" "$hitfrac" <<'PYEOF'
import json, sys
path, n, arm, hitfrac = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
with open(path, "w") as o:
    for i in range(n):
        gold = [f"G{i:03d}"]
        hit = gold if hitfrac >= 1.0 else []
        o.write(json.dumps({"qid": f"Q{i:03d}", "pool": "F2", "arm": arm,
                            "kept": hit, "gold": gold, "hit": hit,
                            "error": "HTTP 429" if arm == "jfallback" else None,
                            "query_chars": 20}) + "\n")
PYEOF
}

run_score() {
    # run_score <out-dir> -> output, exit code
    OUT_ENV="$1" D2OUT_ENV="$SCRATCH/no-d2" STAMP="$STAMP" \
        python3 "$SCRATCH/score_body.py" 2>&1
}

expect() {
    local name="$1" want_rc="$2" want="$3" out="$4" rc="$5"
    if [ "$rc" -ne "$want_rc" ] || ! printf '%s' "$out" | grep -q "$want"; then
        echo "  FAIL [$name] expected rc=$want_rc + '$want', got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  OK   [$name] rc=$rc :: $(printf '%s' "$out" | grep -m1 "$want")"
    PASS=$((PASS + 1))
}

echo
echo "== S1 under-floor (31 rows < 36): POWER-REFUSE, exit 4 =="
STAMP=t1
mkdir -p "$SCRATCH/out/t1"
mk_margins "$SCRATCH/out/t1/adet-margins-F2-t1.json" 31 0.0001
mk_ledger "$SCRATCH/out/t1/ajudge-regate-t1.jsonl" 31 ajudge 1.0
OUT="$(run_score "$SCRATCH/out/t1")"; RC=$?
expect "under-floor-power-refuse" 4 "POWER-REFUSE" "$OUT" "$RC"
printf '%s\n' "$OUT" | grep "FLOOR-CHECK" | sed 's/^/    /'

echo
echo "== S2 confusable stratum too small (36 rows, cut=12 ok) — control =="
STAMP=t2
mkdir -p "$SCRATCH/out/t2"
mk_margins "$SCRATCH/out/t2/adet-margins-F2-t2.json" 40 0.0001
mk_ledger "$SCRATCH/out/t2/ajudge-regate-t2.jsonl" 40 ajudge 1.0
OUT="$(run_score "$SCRATCH/out/t2")"; RC=$?
expect "above-floor-passes" 0 "FLOOR-CHECK: PASS" "$OUT" "$RC"
printf '%s\n' "$OUT" | grep "FLOOR-CHECK" | sed 's/^/    /'

echo
echo "== S3 ALL rows transport-fallback: DATA-INTEGRITY-VETO, exit 5 =="
STAMP=t3
mkdir -p "$SCRATCH/out/t3"
mk_margins "$SCRATCH/out/t3/adet-margins-F2-t3.json" 40 0.0001
mk_ledger "$SCRATCH/out/t3/ajudge-regate-t3.jsonl" 40 jfallback 0.0
OUT="$(run_score "$SCRATCH/out/t3")"; RC=$?
expect "transport-flood-veto" 5 "DATA-INTEGRITY-VETO" "$OUT" "$RC"
printf '%s\n' "$OUT" | grep -E "ARM-COMPOSITION|DATA-INTEGRITY" | sed 's/^/    /'

echo
echo "== S4 missing margins for the stamp: refuses, not a pass =="
STAMP=t4
mkdir -p "$SCRATCH/out/t4"
OUT="$(run_score "$SCRATCH/out/t4")"; RC=$?
expect "no-margins-refuses" 1 "no adet margins" "$OUT" "$RC"

echo
echo "SCORE-FLOOR-SELFTEST: $PASS ok, $FAIL wrong"
[ "$FAIL" -eq 0 ] || exit 1
exit 0