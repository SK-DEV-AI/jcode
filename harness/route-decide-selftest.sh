#!/bin/bash
# route-decide-selftest.sh — lesson-42 mutation proof for the C5-router leg.
#
# The leg this replaces could not fail:
#     judge_attempted = (... or r.returncode in (0, 1))   # always True
#     routed = margin_ok and judge_attempted               # == margin_ok
# so "any skip = FAIL" could never print a skip, and a 6/6 PASS was
# reported from a run that searched an EMPTY store.
#
# This script drives harness/route-decide.py — the exact module
# d2-router-regate.sh c5route calls — through the branches that must fail,
# then through the honest state, and shows each transition. Nothing in the
# repo is written; specs and graphs are copies under a scratch dir.
#
# Usage: harness/route-decide-selftest.sh
# Exit 0 iff every mutation was caught and the honest state is reported.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HARNESS_DIR/.." && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/route-selftest.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

JCODE_BIN="$REPO_ROOT/target/selfdev/jcode"
STALE_BIN="$REPO_ROOT/target/selfdev/stale_rank"
TEST_BIN="${TEST_BIN:-$(ls -t "$REPO_ROOT"/target/selfdev/deps/jcode_base-* 2>/dev/null \
    | grep -E '/jcode_base-[0-9a-f]+$' | head -1)}"

PASS=0
FAIL=0

for f in "$JCODE_BIN" "$STALE_BIN"; do
    [ -x "$f" ] || { echo "SKIP: $f missing (build the selfdev bins first)"; exit 0; }
done

mkdir -p "$SCRATCH/specs"
# Copy the six real specs (their graph paths point into the repo fixtures,
# which are read-only inputs).
cp "$HARNESS_DIR"/fixtures/d2route/*.json "$SCRATCH/specs/"

run_leg() {
    # run_leg <ledger-tag> <spec-glob-dir> [extra args...]
    local tag="$1" dir="$2"; shift 2
    python3 "$HARNESS_DIR/route-decide.py" \
        --repo-root "$REPO_ROOT" \
        --jcode-bin "$JCODE_BIN" \
        --stale-bin "$STALE_BIN" \
        --test-bin "$TEST_BIN" \
        --ledger "$SCRATCH/ledger-$tag.jsonl" \
        "$@" "$dir"/*.json 2>&1
}

expect() {
    # expect <name> <want-rc> <want-substring> <output> <rc>
    local name="$1" want_rc="$2" want="$3" out="$4" rc="$5"
    if [ "$rc" -ne "$want_rc" ]; then
        echo "  FAIL [$name] expected rc=$want_rc, got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    if ! printf '%s' "$out" | grep -q "$want"; then
        echo "  FAIL [$name] rc=$want_rc but output lacks '$want'"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1)); return
    fi
    echo "  OK   [$name] rc=$rc :: $(printf '%s' "$out" | grep -m1 "$want")"
    PASS=$((PASS + 1))
}

# What the mechanism pins actually say about this build, measured once, so
# the selftest asserts the MARGIN branch (the branch that used to be
# unreachable) without silently depending on a unit pin that fails for
# reasons unrelated to the routing decision (see the report: the high-margin
# pin fails when the ONNX model is unavailable under the temp JCODE_HOME).
MECH="$(
    python3 "$HARNESS_DIR/route-decide.py" \
        --repo-root "$REPO_ROOT" \
        --jcode-bin "$JCODE_BIN" \
        --stale-bin "$STALE_BIN" \
        --test-bin "$TEST_BIN" \
        --ledger "$SCRATCH/ledger-mechprobe.jsonl" \
        "$SCRATCH/specs"/*.json 2>&1
)"
MECH_RC=$?
if printf '%s' "$MECH" | grep -q "C5ROUTE-MECHANISM RED"; then
    echo "NOTE: at least one router mechanism unit pin is RED on this build"
    echo "      ($MECH_RC). It is a REAL assertion failure, and the leg reports it"
    echo "      as C5-VERDICT: FAIL. The margin assertions below are therefore"
    echo "      scoped to the MARGIN branch, which is what this self-test proves."
fi

echo "== R1 HONEST STATE: the six real adversarial pools =="
OUT="$(run_leg real "$SCRATCH/specs")"; RC=$?
# The margin result is asserted directly; the exit code additionally depends
# on the mechanism pins, which are reported separately above.
if ! printf '%s' "$OUT" | grep -q "C5-ROUTE: 6/6"; then
    echo "  FAIL [real-pools-confusable] margins did not read 6/6 confusable (rc=$RC)"
    echo "$OUT" | sed 's/^/        /'
    FAIL=$((FAIL + 1))
else
    echo "  OK   [real-pools-confusable] rc=$RC :: $(printf '%s' "$OUT" | grep -m1 "C5-ROUTE: 6/6")"
    PASS=$((PASS + 1))
fi
if ! printf '%s' "$OUT" | grep -q "SKIP-FAIL"; then
    echo "  OK   [real-pools-no-skip] no pool reported SKIP-FAIL"
    PASS=$((PASS + 1))
else
    echo "  FAIL [real-pools-no-skip] a real pool reported SKIP-FAIL"
    echo "$OUT" | sed 's/^/        /'
    FAIL=$((FAIL + 1))
fi
printf '%s\n' "$OUT" | grep -E "^C5ROUTE (a1|-)" | sed 's/^/    /'

echo
echo "== R2 SKIP-FAIL: a pool whose gap is WIDE must be reported as a skip =="
# The decoy fixtures sit at 0.001058, just under the 0.0012 threshold. Lower
# the threshold the gate reads (a copy of memory.rs) to 0.0001: the same
# shipped ranking output now reads WIDE. This is the mutation the old gate
# could not express — it hardcoded INTERIM = 0.0012 and never compared the
# pool against a moving bar.
mkdir -p "$SCRATCH/repo/crates/jcode-base/src"
cp "$REPO_ROOT/crates/jcode-base/src/memory.rs" "$SCRATCH/repo/crates/jcode-base/src/"
python3 - "$SCRATCH/repo/crates/jcode-base/src/memory.rs" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = s.replace("pub const JUDGE_ROUTE_INTERIM_MARGIN: f32 = 0.0012;",
              "pub const JUDGE_ROUTE_INTERIM_MARGIN: f32 = 0.0001;")
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(python3 "$HARNESS_DIR/route-decide.py" \
    --repo-root "$SCRATCH/repo" \
    --jcode-bin "$JCODE_BIN" \
    --stale-bin "$STALE_BIN" \
    --ledger "$SCRATCH/ledger-mut.jsonl" \
    "$SCRATCH/specs"/*.json 2>&1)"; RC=$?
expect "wide-margin-reads-SKIP-FAIL" 1 "SKIP-FAIL" "$OUT" "$RC"
printf '%s\n' "$OUT" | grep -E "C5ROUTE |C5-VERDICT|C5ROUTE-THRESHOLD" | sed 's/^/    /'

echo
echo "== R3 restore: threshold back to the shipped value =="
OUT="$(run_leg real "$SCRATCH/specs")"; RC=$?
if ! printf '%s' "$OUT" | grep -q "C5-ROUTE: 6/6"; then
    echo "  FAIL [restored-6/6] margins did not return to 6/6 (rc=$RC)"
    echo "$OUT" | sed 's/^/        /'
    FAIL=$((FAIL + 1))
else
    echo "  OK   [restored-6/6] rc=$RC :: $(printf '%s' "$OUT" | grep -m1 "C5-ROUTE: 6/6")"
    PASS=$((PASS + 1))
fi
if ! printf '%s' "$OUT" | grep -q "SKIP-FAIL"; then
    echo "  OK   [restored-no-skip] no pool reported SKIP-FAIL after restore"
    PASS=$((PASS + 1))
else
    echo "  FAIL [restored-no-skip] a pool still reported SKIP-FAIL"
    FAIL=$((FAIL + 1))
fi

echo
echo "== R4 UNCONCLUDED (not a pass): missing graph =="
mkdir -p "$SCRATCH/broken"
cp "$HARNESS_DIR"/fixtures/d2route/a1-decoy-01.json "$SCRATCH/broken/"
python3 - "$SCRATCH/broken/a1-decoy-01.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
d["graph"] = "/nonexistent/does-not-exist-graph.json"
json.dump(d, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_leg broken "$SCRATCH/broken")"; RC=$?
# No test-bin: the pins cannot run, so this must NOT be a pass.
expect "missing-graph-unconcluded" 2 "C5ROUTE-UNCONCLUDED" "$OUT" "$RC"

echo
echo "== R5 UNCONCLUDED (not a pass): a binary with no router markers =="
printf 'not the jcode binary\n' > "$SCRATCH/not-jcode"
OUT="$(python3 "$HARNESS_DIR/route-decide.py" \
    --repo-root "$REPO_ROOT" \
    --jcode-bin "$SCRATCH/not-jcode" \
    --stale-bin "$STALE_BIN" \
    --ledger "$SCRATCH/ledger-marker.jsonl" \
    "$SCRATCH/specs"/*.json 2>&1)"; RC=$?
expect "no-router-marker-unconcluded" 2 "does not carry the router serving-path" "$OUT" "$RC"

echo
echo "== R6 UNCONCLUDED (not a pass): pins cannot be executed =="
# No --test-bin at all: the margins are fine but the mechanism is unpinned,
# so the leg must refuse to claim a verdict.
OUT="$(python3 "$HARNESS_DIR/route-decide.py" \
    --repo-root "$REPO_ROOT" \
    --jcode-bin "$JCODE_BIN" \
    --stale-bin "$STALE_BIN" \
    --ledger "$SCRATCH/ledger-nopins.jsonl" \
    "$SCRATCH/specs"/*.json 2>&1)"; RC=$?
expect "no-test-bin-unconcluded" 2 "could not be executed" "$OUT" "$RC"

echo
echo "ROUTE-SELFTEST: $PASS ok, $FAIL wrong"
[ "$FAIL" -eq 0 ] || exit 1
exit 0