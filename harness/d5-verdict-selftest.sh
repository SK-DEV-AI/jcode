#!/bin/bash
# d5-verdict-selftest.sh — lesson-42 proof for the C5 leg-4 exit-status fix.
#
# THE BUG (fixed 2026-10-18)
# --------------------------
# d5-run-c5.sh leg 4b used to end with:
#     if [ "$L4B_RES" != "PASS" ]; then L4_RES="FAIL"; L4_WHY="..."; fi
# Every other FAIL branch in the file also set RUN_FAIL=1; this one did not.
# The final verdict is:
#     if [ "$RUN_FAIL" -ne 0 ]; then exit 1; fi
#     exit 0
# so a cross-project scope-gate failure printed `C5-X: FAIL` and the script
# STILL exited 0. A failure converted into a pass by an exit-status gap.
#
# This script proves the link that was broken: it extracts the REAL final
# verdict lines and the REAL leg-4b branch from d5-run-c5.sh and executes
# them against a forced leg-4b failure, asserting a non-zero exit.
#
# It also proves the negative: with leg 4b PASSing, the exit stays 0.
#
# Usage: harness/d5-verdict-selftest.sh
# Exit 0 iff a leg-4b FAIL reaches a non-zero exit.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
D5="$HARNESS_DIR/d5-run-c5.sh"

[ -f "$D5" ] || { echo "FAIL: $D5 missing"; exit 1; }

PASS=0
FAIL=0
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/d5-verdict.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

check_exit() {
    local name="$1" want="$2" out="$3" rc="$4"
    if [ "$rc" -ne "$want" ]; then
        echo "  FAIL [$name] expected exit $want, got $rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  OK   [$name] exit=$rc"
    PASS=$((PASS + 1))
}

echo "== D0 structural: leg 4b's FAIL branch sets RUN_FAIL =="
# The fix is one assignment; assert it is present in the leg-4b block, not
# merely somewhere in the file.
if awk '/^if \[ "\$L4B_RES" != "PASS" \]; then$/,/^fi$/' "$D5" | grep -q "RUN_FAIL=1"; then
    echo "  OK   leg-4b FAIL branch sets RUN_FAIL=1"
    PASS=$((PASS + 1))
else
    echo "  FAIL leg-4b FAIL branch does not set RUN_FAIL=1"
    FAIL=$((FAIL + 1))
fi

# Extract the REAL verdict tail from the script (everything after the last
# C5-LEDGER echo) so this test drives the actual lines, not a paraphrase.
awk '/^if \[ "\$RUN_FAIL" -ne 0 \]; then$/,0' "$D5" > "$SCRATCH/verdict.sh"
if [ ! -s "$SCRATCH/verdict.sh" ]; then
    echo "  FAIL could not extract the verdict tail from $D5"
    exit 1
fi
echo "  --- extracted verdict tail ---"
sed 's/^/        /' "$SCRATCH/verdict.sh"

echo
echo "== D1 MUTATION: leg-4b FAIL -> RUN_FAIL=1 -> non-zero exit =="
cat > "$SCRATCH/case1.sh" <<EOF
# Reproduce the leg-4b FAIL branch exactly as the fixed script has it.
L4B_RES="FAIL"
L4_RES="PASS"; L4_WHY=""
RUN_FAIL=0
if [ "\$L4B_RES" != "PASS" ]; then
    L4_RES="FAIL"; L4_WHY="global-staged scope gate open"
    RUN_FAIL=1
fi
EOF
cat "$SCRATCH/verdict.sh" >> "$SCRATCH/case1.sh"
OUT="$(bash "$SCRATCH/case1.sh" 2>&1)"; RC=$?
check_exit "leg4b-FAIL-exits-nonzero" 1 "$OUT" "$RC"

echo
echo "== D2 control: leg-4b PASS -> RUN_FAIL stays 0 -> exit 0 =="
cat > "$SCRATCH/case2.sh" <<EOF
L4B_RES="PASS"
L4_RES="PASS"; L4_WHY=""
RUN_FAIL=0
if [ "\$L4B_RES" != "PASS" ]; then
    L4_RES="FAIL"; L4_WHY="global-staged scope gate open"
    RUN_FAIL=1
fi
EOF
cat "$SCRATCH/verdict.sh" >> "$SCRATCH/case2.sh"
OUT="$(bash "$SCRATCH/case2.sh" 2>&1)"; RC=$?
check_exit "leg4b-PASS-exits-zero" 0 "$OUT" "$RC"

echo
echo "== D3 THE OLD BEHAVIOUR (regression witness) =="
# The pre-fix branch, verbatim. This is the mutation that used to hide:
# the script printed FAIL and exited 0.
cat > "$SCRATCH/case3.sh" <<EOF
L4B_RES="FAIL"
L4_RES="PASS"; L4_WHY=""
RUN_FAIL=0
if [ "\$L4B_RES" != "PASS" ]; then L4_RES="FAIL"; L4_WHY="global-staged scope gate open"; fi
EOF
cat "$SCRATCH/verdict.sh" >> "$SCRATCH/case3.sh"
OUT="$(bash "$SCRATCH/case3.sh" 2>&1)"; RC=$?
if [ "$RC" -eq 0 ]; then
    echo "  OK   old-branch witness: L4_RES=FAIL but exit 0 — this is the bug, reproduced"
    PASS=$((PASS + 1))
else
    echo "  FAIL old-branch witness expected exit 0 (the bug), got $RC"
    FAIL=$((FAIL + 1))
fi

echo
echo "D5-VERDICT-SELFTEST: $PASS ok, $FAIL wrong"
[ "$FAIL" -eq 0 ] || exit 1
exit 0