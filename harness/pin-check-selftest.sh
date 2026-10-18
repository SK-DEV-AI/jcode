#!/bin/bash
# pin-check-selftest.sh — lesson-42 mutation proof for the pin-five gate.
#
# "A check that has never gone RED is not evidence." The old pin gate could
# not go RED for 4 of its 5 keys (both sides were literals in the same file).
# This script proves every DERIVED pin in harness/pin-check.py CAN go RED,
# by breaking the artifact each pin measures and showing the gate catches it,
# then restoring and showing it goes green again.
#
# Everything happens on COPIES under a scratch dir. The repo's pin file,
# fixtures, crate sources, and run.sh are never written. The only exception
# is the repo-root copy of run.sh inside the scratch tree, which is a copy.
#
# Usage: harness/pin-check-selftest.sh
# Exit 0 iff every mutation was caught (RED) and every restore was green.

set -uo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HARNESS_DIR/.." && pwd)"
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/pin-selftest.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT

PASS=0
FAIL=0

# Build a throwaway tree that looks like the repo to pin-check.py:
#   $SCRATCH/repo/{harness/{pin-five.json,run.sh,fixtures/},crates/...}
build_tree() {
    local root="$1"
    mkdir -p "$root/harness" "$root/crates/jcode-base/src" "$root/crates/jcode-memory-types/src"
    cp "$HARNESS_DIR/pin-five.json" "$root/harness/pin-five.json"
    cp "$HARNESS_DIR/run.sh" "$root/harness/run.sh"
    cp "$HARNESS_DIR/pin-check.py" "$root/harness/pin-check.py"
    cp "$REPO_ROOT/crates/jcode-base/src/memory_tests.rs" "$root/crates/jcode-base/src/"
    cp "$REPO_ROOT/crates/jcode-memory-types/src/lib.rs" "$root/crates/jcode-memory-types/src/"
    mkdir -p "$root/harness/fixtures"
    cp "$HARNESS_DIR"/fixtures/*.jsonl "$root/harness/fixtures/"
    mkdir -p "$root/harness/fixtures/d2route/graphs"
    cp "$HARNESS_DIR"/fixtures/d2route/graphs/*.json "$root/harness/fixtures/d2route/graphs/"
}

# run_pin <root> [extra args...] -> prints output, returns exit code
# ---------------------------------------------------------------------------
# IMPORTANT: every run below must point at the SCRATCH tree. The repo's own
# pin file, fixtures, crate sources and run.sh are read-only inputs to this
# self-test and are never written. A previous version of this script passed
# --fixtures "$HARNESS_DIR/fixtures" (the repo) while mutating only the
# scratch copy, which meant M1 and M4 mutated nothing the checker could see.
# The baseline run below is what caught that.
# ---------------------------------------------------------------------------
run_pin() {
    local root="$1"; shift
    python3 "$root/harness/pin-check.py" \
        --pin "$root/harness/pin-five.json" \
        --fixtures "$root/harness/fixtures" \
        --repo-root "$root" \
        "$@" 2>&1
}

# Guard: the baseline tree must be identical to the repo's inputs, or the
# mutations below prove nothing about the real gate.
assert_baseline_matches_repo() {
    local root="$1"
    cmp -s "$root/harness/pin-five.json" "$HARNESS_DIR/pin-five.json" || {
        echo "  FAIL baseline pin differs from repo pin"; FAIL=$((FAIL+1)); return; }
    cmp -s "$root/harness/run.sh" "$HARNESS_DIR/run.sh" || {
        echo "  FAIL baseline run.sh differs from repo run.sh"; FAIL=$((FAIL+1)); return; }
    for f in "$HARNESS_DIR"/fixtures/*.jsonl; do
        cmp -s "$f" "$root/harness/fixtures/$(basename "$f")" || {
            echo "  FAIL baseline fixture $(basename "$f") differs"; FAIL=$((FAIL+1)); return; }
    done
    echo "  OK   baseline tree is byte-identical to the repo inputs"
    PASS=$((PASS + 1))
}

# expect_red <name> <expected-substring> — the gate must fail with rc 3
expect_red() {
    local name="$1" want="$2" out="$3" rc="$4"
    if [ "$rc" -ne 3 ]; then
        echo "  FAIL [$name] expected rc=3 (PIN-MISMATCH), got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1))
        return
    fi
    if ! printf '%s' "$out" | grep -q "$want"; then
        echo "  FAIL [$name] rc=3 but output lacks '$want'"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1))
        return
    fi
    echo "  RED  [$name] rc=3 caught: $(printf '%s' "$out" | grep -m1 "$want")"
    PASS=$((PASS + 1))
}

expect_green() {
    local name="$1" out="$2" rc="$3"
    if [ "$rc" -ne 0 ]; then
        echo "  FAIL [$name] expected rc=0 after restore, got rc=$rc"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1))
        return
    fi
    if ! printf '%s' "$out" | grep -q "PIN: PASS"; then
        echo "  FAIL [$name] rc=0 but no 'PIN: PASS' line"
        echo "$out" | sed 's/^/        /'
        FAIL=$((FAIL + 1))
        return
    fi
    echo "  GREEN[$name] rc=0 restored"
    PASS=$((PASS + 1))
}

echo "== pin-check-selftest: baseline =="
BASE="$SCRATCH/base"
build_tree "$BASE"
assert_baseline_matches_repo "$BASE"
OUT="$(run_pin "$BASE")"; RC=$?
expect_green "baseline-untouched" "$OUT" "$RC"
echo "$OUT" | sed 's/^/    /'

echo
echo "== M1 query_set_sha256: edit a pinned fixture's bytes =="
M1="$SCRATCH/m1"
build_tree "$M1"
printf '{"id":"SELFTEST-MUTATION","kind":"survival","probe":"x"}\n' >> "$M1/harness/fixtures/recall.jsonl"
OUT="$(run_pin "$M1")"; RC=$?
expect_red "M1-fixture-bytes-changed" "query_set_sha256" "$OUT" "$RC"

echo
echo "== M2 embedder: the crate's model id drifts from the pin =="
M2="$SCRATCH/m2"
build_tree "$M2"
# (edit-tool only edits files; this scratch file is a copy we own)
python3 - "$M2/crates/jcode-memory-types/src/lib.rs" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = s.replace('pub const LEGACY_EMBEDDING_MODEL: &str = "minilm-l6-v2";',
              'pub const LEGACY_EMBEDDING_MODEL: &str = "bge-small-en";')
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(run_pin "$M2")"; RC=$?
expect_red "M2-model-id-drift" "embedder model id" "$OUT" "$RC"

echo
echo "== M3 embedder: the scoring binary does not embed the model (stub build) =="
M3="$SCRATCH/m3"
build_tree "$M3"
printf 'stub build without embeddings\n' > "$M3/fake-stale_rank"
OUT="$(run_pin "$M3" --binary "$M3/fake-stale_rank")"; RC=$?
expect_red "M3-stub-binary" "stub build without the embeddings feature" "$OUT" "$RC"

echo
echo "== M4 embedder: stored corpus vectors are a different width =="
M4="$SCRATCH/m4"
build_tree "$M4"
python3 - "$M4/harness/fixtures/d2route/graphs/a1-poison-01-graph.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
g = json.load(open(p, encoding="utf-8"))
for entry in g["memories"].values():
    if isinstance(entry.get("embedding"), list) and entry["embedding"]:
        entry["embedding"] = entry["embedding"][:128]
json.dump(g, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_pin "$M4")"; RC=$?
expect_red "M4-one-graph-rewrong-dimensioned" "disagree on embedding width" "$OUT" "$RC"

echo
echo "== M4b embedder: EVERY stored vector re-dimensioned (uniform drift) =="
M4B="$SCRATCH/m4b"
build_tree "$M4B"
python3 - "$M4B/harness/fixtures/d2route/graphs" <<'PYEOF'
import glob, json, os, sys
d = sys.argv[1]
for p in glob.glob(os.path.join(d, "*-graph.json")):
    g = json.load(open(p, encoding="utf-8"))
    for entry in g["memories"].values():
        if isinstance(entry.get("embedding"), list) and entry["embedding"]:
            entry["embedding"] = entry["embedding"][:128]
    json.dump(g, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_pin "$M4B")"; RC=$?
expect_red "M4b-uniform-width-drift" "embedding width" "$OUT" "$RC"

echo
echo "== M5 seed: run.sh's corpus builder reseeds =="
M5="$SCRATCH/m5"
build_tree "$M5"
python3 - "$M5/harness/run.sh" <<'PYEOF'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
s = s.replace("rng = random.Random(42)", "rng = random.Random(7)", 1)
open(p, "w", encoding="utf-8").write(s)
PYEOF
OUT="$(run_pin "$M5")"; RC=$?
expect_red "M5-seed-drift" "seed drift" "$OUT" "$RC"

echo
echo "== M6 unknown key in the pin file (the silent-drift veto) =="
M6="$SCRATCH/m6"
build_tree "$M6"
python3 - "$M6/harness/pin-five.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
d["extra_pin"] = 1
json.dump(d, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_pin "$M6")"; RC=$?
expect_red "M6-unknown-key" "unknown-keys" "$OUT" "$RC"

echo
echo "== M7 missing key in the pin file =="
M7="$SCRATCH/m7"
build_tree "$M7"
python3 - "$M7/harness/pin-five.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
del d["judge_version"]
json.dump(d, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_pin "$M7")"; RC=$?
expect_red "M7-missing-key" "missing keys" "$OUT" "$RC"

echo
echo "== M8 a pinned fixture is deleted entirely =="
M8="$SCRATCH/m8"
build_tree "$M8"
rm "$M8/harness/fixtures/multihop.jsonl"
OUT="$(run_pin "$M8")"; RC=$?
# Absent artifact = cannot conclude, which must NOT be a green gate.
if [ "$RC" -eq 2 ] && printf '%s' "$OUT" | grep -q "PIN-UNMEASURABLE"; then
    echo "  RED  [M8-fixture-deleted] rc=2 refused to conclude: $(printf '%s' "$OUT" | grep -m1 PIN-UNMEASURABLE)"
    PASS=$((PASS + 1))
else
    echo "  FAIL [M8-fixture-deleted] expected rc=2 PIN-UNMEASURABLE, got rc=$RC"
    echo "$OUT" | sed 's/^/        /'
    FAIL=$((FAIL + 1))
fi

echo
echo "== M5b seed: the PIN FILE's seed is edited (derived seed unchanged) =="
M5B="$SCRATCH/m5b"
build_tree "$M5B"
python3 - "$M5B/harness/pin-five.json" <<'PYEOF'
import json, sys
p = sys.argv[1]
d = json.load(open(p, encoding="utf-8"))
d["seed"] = 43
json.dump(d, open(p, "w", encoding="utf-8"))
PYEOF
OUT="$(run_pin "$M5B")"; RC=$?
# This is the mutation that the OLD gate could not see: run.sh's seed is
# unchanged, only the pin moved. It must now be a MISMATCH.
expect_red "M5b-pin-seed-edited" "seed" "$OUT" "$RC"

echo
echo "== restore proof: M1 tree with the fixture put back =="
OUT="$(run_pin "$BASE")"; RC=$?
expect_green "restore-untouched" "$OUT" "$RC"

echo
echo "PIN-SELFTEST: $PASS caught/green, $FAIL missed"
if [ "$FAIL" -ne 0 ]; then
    exit 1
fi
exit 0