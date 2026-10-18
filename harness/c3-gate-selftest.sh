#!/bin/bash
# c3-gate-selftest.sh — lesson-42 mutation proof for the C3 compaction gate.
#
# The gate this replaces passed VACUOUSLY: `grep -q "test result: ok"` also
# matches `test result: ok. 0 passed; 0 failed; ...`, which is exactly what
# cargo prints when the filter matches nothing. The FID/ABS numbers it
# printed ("9/9", "3/3") were literals on the PASS branch.
#
# This script drives harness/c3-gate.py — the exact module run.sh calls —
# with synthetic cargo outputs covering every branch. No cargo run, no
# writes outside the scratch dir.
#
# Usage: harness/c3-gate-selftest.sh
# Exit 0 iff every branch behaves as declared.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/c3-selftest.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

PASS=0
FAIL=0

check() {
    # check <name> <expected-rc> <expected-verdict> <run-file> <list-file>
    local name="$1" want_rc="$2" want_verdict="$3" runf="$4" listf="$5"
    local out rc
    out="$(python3 "$HARNESS_DIR/c3-gate.py" --run-output "$runf" --list-output "$listf" \
        --filter harness_compaction 2>&1)"
    rc=$?
    if [ "$rc" -ne "$want_rc" ]; then
        echo "  FAIL [$name] expected rc=$want_rc, got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    if ! printf '%s' "$out" | grep -q "verdict=$want_verdict"; then
        echo "  FAIL [$name] expected verdict=$want_verdict"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  OK   [$name] rc=$rc verdict=$want_verdict"
    PASS=$((PASS + 1))
}

# --- case 1: the real thing (1 test resolved, 1 passed) -----------------
cat > "$SCRATCH/run-real.txt" <<'EOF'
running 1 test
test compaction::tests::harness_compaction_protected_and_cue_ref ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2189 filtered out; finished in 0.00s
EOF
cat > "$SCRATCH/list-real.txt" <<'EOF'
compaction::tests::harness_compaction_protected_and_cue_ref: test

1 test, 0 benchmarks
EOF
check "real-1-test-passes" 0 PASS "$SCRATCH/run-real.txt" "$SCRATCH/list-real.txt"

# --- case 2: THE VACUOUS PASS (the bug) ----------------------------------
# cargo prints `ok. 0 passed` when the filter matches nothing. The OLD gate
# called this PASS with fidelity=9/9. It must now be UNDECIDABLE.
cat > "$SCRATCH/run-vacuous.txt" <<'EOF'

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 2190 filtered out; finished in 0.00s
EOF
cat > "$SCRATCH/list-vacuous.txt" <<'EOF'

0 tests, 0 benchmarks
EOF
check "vacuous-0-test-ok-is-NOT-pass" 2 UNDECIDABLE "$SCRATCH/run-vacuous.txt" "$SCRATCH/list-vacuous.txt"

# --- case 3: 0-test 'ok' but the filter DOES resolve (e.g. all filtered) -
cat > "$SCRATCH/run-zero.txt" <<'EOF'

test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 5 filtered out; finished in 0.00s
EOF
cat > "$SCRATCH/list-zero.txt" <<'EOF'
some::other::test: test

1 test, 0 benchmarks
EOF
check "0-passed-with-tests-resolved" 2 UNDECIDABLE "$SCRATCH/run-zero.txt" "$SCRATCH/list-zero.txt"

# --- case 4: a test FAILED ----------------------------------------------
cat > "$SCRATCH/run-fail.txt" <<'EOF'
running 1 test
test compaction::tests::harness_compaction_protected_and_cue_ref ... FAILED

failures:

test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 2189 filtered out; finished in 0.00s
EOF
check "one-test-failed" 1 FAIL "$SCRATCH/run-fail.txt" "$SCRATCH/list-real.txt"

# --- case 5: compile error / no result line -----------------------------
cat > "$SCRATCH/run-broken.txt" <<'EOF'
error[E0432]: unresolved import `crate::foo`
error: could not compile `jcode-base` (lib test) due to 1 previous error
EOF
check "compile-error-no-result-line" 2 UNDECIDABLE "$SCRATCH/run-broken.txt" "$SCRATCH/list-real.txt"

# --- case 6: several tests pass -----------------------------------------
cat > "$SCRATCH/run-many.txt" <<'EOF'
running 3 tests
test a ... ok
test b ... ok
test c ... ok

test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 2187 filtered out; finished in 0.01s
EOF
cat > "$SCRATCH/list-many.txt" <<'EOF'
a: test
b: test
c: test

3 tests, 0 benchmarks
EOF
check "three-tests-pass" 0 PASS "$SCRATCH/run-many.txt" "$SCRATCH/list-many.txt"

# --- case 7: partial failure (2 pass, 1 fail) ---------------------------
cat > "$SCRATCH/run-partial.txt" <<'EOF'

test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 2187 filtered out; finished in 0.01s
EOF
check "partial-failure" 1 FAIL "$SCRATCH/run-partial.txt" "$SCRATCH/list-many.txt"

# --- case 8: empty inputs (defensive) -----------------------------------
: > "$SCRATCH/run-empty.txt"
: > "$SCRATCH/list-empty.txt"
check "empty-outputs" 2 UNDECIDABLE "$SCRATCH/run-empty.txt" "$SCRATCH/list-empty.txt"

echo
echo "C3-SELFTEST: $PASS ok, $FAIL wrong"
[ "$FAIL" -eq 0 ] || exit 1
exit 0