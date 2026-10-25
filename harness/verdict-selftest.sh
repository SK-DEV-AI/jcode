#!/bin/bash
# verdict-selftest.sh — prove the harness's scoring rules without a 300-second
# acceptance run. Each case is one claim the harness makes on the console, with
# the fixture that would produce it.
#
# Run: bash harness/verdict-selftest.sh   (exit 0 = all cases behave, 1 = a case lies)
set -uo pipefail
HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=harness/verdict.sh
source "$HARNESS_DIR/verdict.sh"

FAILS=0
pass() { printf '  ok    %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; FAILS=$((FAILS + 1)); }
check() {  # <label> <want> <got>
    if [ "$2" = "$3" ]; then pass "$1"; else fail "$1 (want '$2', got '$3')"; fi
}

echo "== wilson.py figures =="
python3 "$HARNESS_DIR/wilson.py" --selftest >/dev/null 2>&1 && pass "wilson self-test" || fail "wilson self-test"

echo "== grading: ungraded is not a miss =="
TMP="$(mktemp -d)"
printf '{"qid":"graded_hit","recall@5":1.0}\n{"qid":"graded_miss","recall@5":0.4}\n' > "$TMP/side.jsonl"
build_qmap "$TMP/side.jsonl" "$TMP/map.json" "recall@5"
check "graded hit -> 1" "1" "$(q_state "$TMP/map.json" graded_hit)"
check "graded miss -> 0" "0" "$(q_state "$TMP/map.json" graded_miss)"
check "absent qid -> empty (ungraded)" "" "$(q_state "$TMP/map.json" never_seen)"
check "ledger boolean still 0 for absent" "0" "$(q_ok "$TMP/map.json" never_seen)"
build_qmap "$TMP/does-not-exist.jsonl" "$TMP/empty.json" "recall@5"
check "missing sidecar -> empty map" "" "$(q_state "$TMP/empty.json" graded_hit)"

echo "== n = 0 is no evidence, not a zero rate =="
check "wilson_json with n=0 is empty" "" "$(wilson_json 0 0 0.80)"
[ -z "$(wilson_json 0 0 0.80)" ] && pass "no invented 0/0 rate" || fail "invented a rate for n=0"

echo "== the gate: a PASS must carry its sample =="
check "6/6 clears the floor but not its own interval" "INCONCLUSIVE" \
      "$(gate_verdict PASS "$(wilson_field "$(wilson_json 6 6 0.80)" confidence)")"
check "16/16 is a supported PASS" "PASS" \
      "$(gate_verdict PASS "$(wilson_field "$(wilson_json 16 16 0.80)" confidence)")"
check "29/31 cannot claim 0.80" "INCONCLUSIVE" \
      "$(gate_verdict PASS "$(wilson_field "$(wilson_json 29 31 0.80)" confidence)")"
check "a failing estimate stays FAIL" "FAIL" \
      "$(gate_verdict FAIL "$(wilson_field "$(wilson_json 10 31 0.80)" confidence)")"
check "no grades at all is INCONCLUSIVE" "INCONCLUSIVE" "$(gate_verdict PASS NO-EVIDENCE)"
check "supported PASS passes through" "PASS" "$(gate_verdict PASS SUPPORTED)"

echo "== exit codes =="
check "all PASS -> 0" "0" "$(exit_for PASS PASS PASS PASS)"
check "any FAIL -> 1" "1" "$(exit_for PASS FAIL INCONCLUSIVE PASS)"
check "FAIL beats INCONCLUSIVE" "1" "$(exit_for INCONCLUSIVE FAIL PASS PASS)"
check "no FAIL, some INCONCLUSIVE -> 4" "4" "$(exit_for PASS PASS INCONCLUSIVE PASS)"
check "empty is not a pass" "4" "$(exit_for)"

echo "== run.sh wiring =="
grep -q 'source "$HARNESS_DIR/verdict.sh"' "$HARNESS_DIR/run.sh" \
    && pass "run.sh sources verdict.sh" || fail "run.sh does not source verdict.sh"
grep -q 'exit "$(exit_for' "$HARNESS_DIR/run.sh" \
    && pass "run.sh exits through exit_for" || fail "run.sh has its own exit logic"
! grep -q '^build_qmap() {' "$HARNESS_DIR/run.sh" \
    && pass "no duplicated helper definitions in run.sh" || fail "run.sh still defines build_qmap"
bash -n "$HARNESS_DIR/run.sh" && pass "run.sh parses" || fail "run.sh does not parse"

rm -rf "$TMP"
echo
if [ "$FAILS" -eq 0 ]; then
    echo "verdict-selftest: PASS"
    exit 0
fi
echo "verdict-selftest: $FAILS FAILED"
exit 1
