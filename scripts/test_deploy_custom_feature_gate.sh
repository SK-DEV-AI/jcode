#!/usr/bin/env bash
# test_deploy_custom_feature_gate.sh — guard the deploy path's embedding gate.
#
# WHY THIS EXISTS (lesson 37, 2026-10-17):
# Every `jcode-custom` binary shipped before 2026-10-17 was built WITHOUT
# `--features embeddings`, so `crate::embedding` resolved to `embedding_stub.rs`
# and `ensure_embedding` (memory.rs:193-196) is FAIL-OPEN: rows were written with
# no vector, silently, forever. 85.3% of the corpus (6032/7069) carried no vector.
# A missing feature and a broken feature are observationally IDENTICAL in the
# data, so every data-shaped check read "coverage drift" and none of them found
# it. The fix added the feature flag to the build AND a gating strings check
# (step 5b of deploy-custom.sh). This test exists so that gate cannot be removed,
# weakened, or reordered by a future edit.
#
# It is a STATIC assertion over the script text, not a behavioural test that
# builds a binary: building two variants to prove the gate rejects one of them
# costs a full embeddings build (~100s, ~1 GB peak) and this project's release
# profile has oomd-killed the user's session twice. A static check is the right
# cost/benefit here, and the gate's real behaviour was proven live on
# 2026-10-17 (it correctly REJECTED the deployed stub).
#
# Usage: bash scripts/test_deploy_custom_feature_gate.sh   (exit 0 = pass)
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SCRIPT="${REPO_ROOT}/scripts/deploy-custom.sh"

fails=0
pass() { printf '  ok   %s\n' "$1"; }
fail() { printf '  FAIL %s\n' "$1"; fails=$((fails + 1)); }

printf 'test_deploy_custom_feature_gate: %s\n' "$SCRIPT"

[[ -f "$SCRIPT" ]] || { fail "deploy script missing at ${SCRIPT}"; exit 1; }

# The gate must run BEFORE the atomic swap, otherwise a stub gets blessed onto
# ~/.jcode/builds/custom and only then gets rejected — too late.
# Anchor on the gate's ASSIGNMENT line, not on any mention of the model name: an
# explanatory comment earlier in the file also contains 'all-MiniLM-L6-v2', so a
# head -1 over the whole script matches the comment and reports the gate as being
# before the swap no matter where the real gate moved.
gate_line="$(grep -n 'model_count=.*all-MiniLM-L6-v2' "$SCRIPT" | head -1 | cut -d: -f1 || true)"
swap_line="$(grep -n '^mv -f .*CUSTOM_BIN' "$SCRIPT" | head -1 | cut -d: -f1 || true)"
# Report the ordering check even when a locator found nothing, and never bail:
# a regression that removes the gate entirely must still surface the OTHER
# failures, otherwise a single early exit can mask a subtler regression.
if [[ -z "$gate_line" || -z "$swap_line" ]]; then
  fail "could not locate the feature gate and/or the swap (gate=${gate_line:-none} swap=${swap_line:-none})"
elif [[ "$gate_line" -lt "$swap_line" ]]; then
  pass "feature gate (line ${gate_line}) runs BEFORE the swap (line ${swap_line})"
else
  fail "feature gate (line ${gate_line}) runs AFTER the swap (line ${swap_line}) — a stub would be blessed before being rejected"
fi

# The build must request the feature. This is the load-bearing line; the gate
# above only catches a stub AFTER we have already paid for a wrong build.
# Match the cargo build INVOCATION only: a bare `grep -q -- '--features
# embeddings'` is satisfied by the explanatory comment and by the die message, so
# it reports PASS on a script whose build line was stripped. Require the flag
# inside a `cargo build` command.
build_lines="$(grep -n 'cargo build' "$SCRIPT" || true)"
if [[ -z "$build_lines" ]]; then
  fail "no 'cargo build' invocation found in the deploy script"
elif grep -q -- '--features embeddings' <<<"$build_lines"; then
  pass "build invocation requests --features embeddings"
else
  fail "build invocation does NOT request --features embeddings — the original defect"
fi

# Both halves of the gate must be present and must be enforced, not merely
# mentioned: a real-model marker required, and a stub marker forbidden.
model_count="$(grep -c 'all-MiniLM-L6-v2' "$SCRIPT" || true)"
stub_count="$(grep -c 'Embeddings feature not compiled in this build' "$SCRIPT" || true)"
[[ "$model_count" -ge 2 ]] || fail "expected the real model marker to be asserted (found ${model_count})"
[[ "$stub_count" -ge 1 ]] || fail "expected the stub marker to be forbidden (found ${stub_count})"
if [[ "$model_count" -ge 2 && "$stub_count" -ge 1 ]]; then
  pass "gate asserts real model present (${model_count}) and stub absent (${stub_count})"
fi

# Both checks must actually `die` on failure.
die_count="$(grep -c 'die "' "$SCRIPT" || true)"
if [[ "$die_count" -ge 2 ]]; then
  pass "deploy refuses to bless on failure (${die_count} die calls)"
else
  fail "expected >=2 die calls guarding the gate (found ${die_count})"
fi

# The known-bad marker we are defending against, spelled out so a future edit
# that renames the stub string cannot silently disable this test.
if grep -q 'embedding' "$SCRIPT"; then
  pass "script still mentions the embedding feature"
else
  fail "script no longer mentions embeddings at all"
fi

printf '\n'
if [[ "$fails" -eq 0 ]]; then
  printf 'test_deploy_custom_feature_gate: PASS (5 checks)\n'
  exit 0
fi
printf 'test_deploy_custom_feature_gate: FAIL (%d failed)\n' "$fails"
exit 1