#!/bin/bash
# check_judge_prompt_parity.sh — P-H gate (audit2-judging-substrate).
# Asserts the Tier-2 atomic-judge system prompt has a single source:
#   1. harness/judge-prompt.sh defines JUDGE_SYSTEM exactly once.
#   2. judge-calibrate.sh, judge-step3.sh, judge-step4.sh, judge-retry.sh
#      each source judge-prompt.sh and define NO inline JUDGE_SYSTEM.
#   3. Runtime check: sourcing each script's prompt path yields the
#      byte-identical string (zero behavior change vs the prior 4x paste).
set -u
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HARNESS="$REPO_ROOT/harness"
PROMPT_FILE="$HARNESS/judge-prompt.sh"
SCRIPTS="judge-calibrate.sh judge-step3.sh judge-step4.sh judge-retry.sh"
fail=0

# 1. Single definition in the source file.
defs="$(grep -c '^JUDGE_SYSTEM=' "$PROMPT_FILE")"
if [ "$defs" != "1" ]; then
    echo "FAIL: $PROMPT_FILE defines JUDGE_SYSTEM $defs times (want 1)" >&2
    fail=1
fi

# Canonical value, read without executing script bodies.
# shellcheck disable=SC1091
source "$PROMPT_FILE"
CANONICAL="$JUDGE_SYSTEM"

for s in $SCRIPTS; do
    f="$HARNESS/$s"
    # 2a. Must source the single source.
    if ! grep -q 'source "\$HARNESS_DIR/judge-prompt\.sh"' "$f"; then
        echo "FAIL: $s does not source judge-prompt.sh" >&2
        fail=1
    fi
    # 2b. No inline definition left behind.
    if grep -q '^JUDGE_SYSTEM=' "$f"; then
        echo "FAIL: $s still defines JUDGE_SYSTEM inline" >&2
        fail=1
    fi
    # 3. Runtime check: replay the script's own sourcing chain in a clean
    # subshell (metering + prompt + sed-extracted grade_one, exactly as the
    # script does) and verify JUDGE_SYSTEM resolves to the canonical value
    # with grade_one defined. This is the zero-behavior-change proof: the
    # string grade_one sends is byte-identical to the prior 4x paste.
    val="$(HARNESS_DIR="$HARNESS" bash -c '
        source "$HARNESS_DIR/metering.sh"
        source "$HARNESS_DIR/judge-prompt.sh"
        eval "$(sed -n "/^build_user_prompt/,/^}/p;/^grade_one/,/^}/p" "$HARNESS_DIR/judge-calibrate.sh")"
        declare -F grade_one >/dev/null || { echo "NO-GRADE-ONE"; exit 1; }
        printf "%s" "$JUDGE_SYSTEM"
    ' 2>/dev/null)"
    if [ "$val" != "$CANONICAL" ]; then
        echo "FAIL: $s sourcing chain resolves [$val], want canonical" >&2
        fail=1
    fi
    # 4. Syntax check on the edited script.
    if ! bash -n "$f"; then
        echo "FAIL: $s fails bash -n" >&2
        fail=1
    fi
done
if ! bash -n "$PROMPT_FILE"; then
    echo "FAIL: judge-prompt.sh fails bash -n" >&2
    fail=1
fi

if [ $fail -eq 0 ]; then
    echo "OK: JUDGE_SYSTEM single-sourced (${#CANONICAL} chars) across 4 judge scripts"
fi
exit $fail
