#!/bin/bash
# scorer-pin-selftest.sh — lesson-42 proof for the L1/L3 scorer pin gates.
#
# Same defect class as the pin-five gate (see harness/pin-check.py):
# d1-l1-audit.sh and l3-headers-audit.sh compared pin values against
# literals written into the shell script itself, so those pins could never
# mismatch. harness/scorer-pin-check.py now derives them from the scorer it
# describes. This script breaks the scorer's artifacts and shows the gate
# catches each one.
#
# Everything happens on COPIES under a scratch dir; the repo's scorers,
# pins and fixtures are never written.
#
# Usage: harness/scorer-pin-selftest.sh
# Exit 0 iff every mutation was caught and the honest state is green.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/scorer-pin.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

PASS=0
FAIL=0

D1_CONSTANTS="dup_bar=DUP_BAR,support_min_anchors=SUPPORT_MIN_ANCHORS"

build_l1() {
    local root="$1"
    mkdir -p "$root/harness/fixtures/l1"
    cp "$HARNESS_DIR/d1-l1-pin.json" "$root/harness/d1-l1-pin.json"
    cp "$HARNESS_DIR/d1-l1-score.py" "$root/harness/d1-l1-score.py"
    cp "$HARNESS_DIR"/fixtures/l1/*.jsonl "$root/harness/fixtures/l1/"
}

check_l1() {
    local root="$1"
    python3 "$HARNESS_DIR/scorer-pin-check.py" \
        --pin "$root/harness/d1-l1-pin.json" \
        --scorer "$root/harness/d1-l1-score.py" \
        --constants "$D1_CONSTANTS" \
        --fixtures "$root/harness/fixtures/l1/l1-sessions.jsonl" \
                    "$root/harness/fixtures/l1/l1-historian.jsonl" \
                    "$root/harness/fixtures/l1/l1-gold.jsonl" 2>&1
}

expect_red() {
    local name="$1" want="$2" out="$3" rc="$4"
    if [ "$rc" -eq 0 ] || ! printf '%s' "$out" | grep -q "$want"; then
        echo "  FAIL [$name] expected rc!=0 with '$want', got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  RED  [$name] rc=$rc :: $(printf '%s' "$out" | grep -m1 "$want")"
    PASS=$((PASS + 1))
}

expect_green() {
    local name="$1" out="$2" rc="$3"
    if [ "$rc" -ne 0 ] || ! printf '%s' "$out" | grep -q "PIN: PASS"; then
        echo "  FAIL [$name] expected rc=0 + PIN: PASS, got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  GREEN[$name] rc=0"
    PASS=$((PASS + 1))
}

echo "== baseline: the real L1 scorer and fixtures =="
BASE="$SCRATCH/base"
build_l1 "$BASE"
OUT="$(check_l1 "$BASE")"; RC=$?
expect_green "baseline" "$OUT" "$RC"
printf '%s\n' "$OUT" | grep "PIN-CHECK" | sed 's/^/    /'

echo
echo "== M1 the scorer's DUP_BAR drifts from the pin =="
M1="$SCRATCH/m1"
build_l1 "$M1"
python3 - "$M1/harness/d1-l1-score.py" <<'PYEOF'
import re, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
# Replace only the module-level DEFINITION line (column 0), not the
# docstring mention of the constant.
s, n = re.subn(r"(?m)^DUP_BAR = 0\.5$", "DUP_BAR = 0.42", s, count=1)
assert n == 1, "DUP_BAR definition line not found"
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(check_l1 "$M1")"; RC=$?
expect_red "M1-dup-bar-drift" "dup_bar" "$OUT" "$RC"

echo
echo "== M2 the scorer's SUPPORT_MIN_ANCHORS drifts =="
M2="$SCRATCH/m2"
build_l1 "$M2"
python3 - "$M2/harness/d1-l1-score.py" <<'PYEOF'
import re, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s, n = re.subn(r"(?m)^SUPPORT_MIN_ANCHORS = 2$", "SUPPORT_MIN_ANCHORS = 3", s, count=1)
assert n == 1, "SUPPORT_MIN_ANCHORS definition line not found"
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(check_l1 "$M2")"; RC=$?
expect_red "M2-anchor-floor-drift" "support_min_anchors" "$OUT" "$RC"

echo
echo "== M3 the scorer's declared version drifts =="
M3="$SCRATCH/m3"
build_l1 "$M3"
python3 - "$M3/harness/d1-l1-score.py" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = s.replace('"d1-l1-score.py:deterministic-v4"', '"d1-l1-score.py:deterministic-v5"')
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(check_l1 "$M3")"; RC=$?
expect_red "M3-scorer-version-drift" "scorer" "$OUT" "$RC"

echo
echo "== M4 a fixture's bytes change =="
M4="$SCRATCH/m4"
build_l1 "$M4"
printf '{"id":"SELFTEST","kind":"x"}\n' >> "$M4/harness/fixtures/l1/l1-gold.jsonl"
OUT="$(check_l1 "$M4")"; RC=$?
expect_red "M4-fixture-bytes-changed" "fixture_set_sha256" "$OUT" "$RC"

echo
echo "== M5 a fixture is deleted =="
M5="$SCRATCH/m5"
build_l1 "$M5"
rm "$M5/harness/fixtures/l1/l1-historian.jsonl"
OUT="$(check_l1 "$M5")"; RC=$?
expect_red "M5-fixture-deleted" "PIN-UNMEASURABLE" "$OUT" "$RC"

echo
echo "== M6 the PIN's seed is edited (the scorer declares no seed) =="
M6="$SCRATCH/m6"
build_l1 "$M6"
python3 - "$M6/harness/d1-l1-pin.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
d["seed"] = 43
json.dump(d, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(check_l1 "$M6")"; RC=$?
# `seed` is a FROZEN label, so it is NOT compared. This assertion exists to
# prove the gate says so out loud instead of implying it verified the seed.
expect_green "M6-frozen-seed-not-compared" "$OUT" "$RC"
if printf '%s' "$OUT" | grep -q "PIN-CHECK FROZEN   seed"; then
    echo "  OK   [M6-seed-labelled-frozen] the output says the seed is a label, not a check"
    PASS=$((PASS + 1))
else
    echo "  FAIL [M6-seed-labelled-frozen] the seed was not reported as FROZEN"
    echo "$OUT" | sed 's/^/        /'
    FAIL=$((FAIL + 1))
fi

echo
echo "== M7 the scorer's version tag is renamed (its output field moves) =="
M7="$SCRATCH/m7"
build_l1 "$M7"
python3 - "$M7/harness/d1-l1-score.py" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
# Drop the summary's "scorer" field: the checker must now refuse to conclude
# rather than quietly report the pin's own label back at itself.
s = s.replace('"scorer": "d1-l1-score.py:deterministic-v4",\n', "")
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(check_l1 "$M7")"; RC=$?
expect_red "M7-scorer-declares-no-version" "PIN-UNMEASURABLE" "$OUT" "$RC"

echo
echo "== restore proof: the untouched baseline is green again =="
OUT="$(check_l1 "$BASE")"; RC=$?
expect_green "restore" "$OUT" "$RC"

echo
echo "== L3 arm: the same checker on the real l3 scorer =="
L3="$SCRATCH/l3"
mkdir -p "$L3/harness/fixtures/l3"
cp "$HARNESS_DIR/l3-headers-pin.json" "$L3/harness/l3-headers-pin.json"
cp "$HARNESS_DIR/l3-headers-score.py" "$L3/harness/l3-headers-score.py"
cp "$HARNESS_DIR"/fixtures/l3/*.jsonl "$L3/harness/fixtures/l3/"
OUT="$(python3 "$HARNESS_DIR/scorer-pin-check.py" \
    --pin "$L3/harness/l3-headers-pin.json" \
    --scorer "$L3/harness/l3-headers-score.py" \
    --fixtures "$L3/harness/fixtures/l3/l3-sessions.jsonl" \
                "$L3/harness/fixtures/l3/l3-writer.jsonl" \
                "$L3/harness/fixtures/l3/l3-gold.jsonl" 2>&1)"; RC=$?
expect_green "l3-baseline" "$OUT" "$RC"
printf '\n' >> "$L3/harness/fixtures/l3/l3-writer.jsonl"
OUT="$(python3 "$HARNESS_DIR/scorer-pin-check.py" \
    --pin "$L3/harness/l3-headers-pin.json" \
    --scorer "$L3/harness/l3-headers-score.py" \
    --fixtures "$L3/harness/fixtures/l3/l3-sessions.jsonl" \
                "$L3/harness/fixtures/l3/l3-writer.jsonl" \
                "$L3/harness/fixtures/l3/l3-gold.jsonl" 2>&1)"; RC=$?
expect_red "l3-fixture-bytes-changed" "fixture_set_sha256" "$OUT" "$RC"

echo
echo "SCORER-PIN-SELFTEST: $PASS caught/green, $FAIL wrong"
[ "$FAIL" -eq 0 ] || exit 1
exit 0