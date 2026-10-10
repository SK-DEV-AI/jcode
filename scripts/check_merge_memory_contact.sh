#!/usr/bin/env bash
# usage: check_merge_memory_contact.sh [BASE] [HEAD] -- merge tripwire: greps a merge-range diff for memory-path semantic contact.
#   defaults: BASE=$(git merge-base sync/v0.90.0 origin/master) HEAD=origin/master. Prints CONTACT/CLEAN per group.
#   exit 0 + CLEAN means light gate suffices; exit 2 + CONTACT with file:line hits means full re-gate on those paths.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BASE="${1:-$(git merge-base sync/v0.90.0 origin/master)}"
HEAD="${2:-origin/master}"
RANGE="$BASE..$HEAD"
FILES=$(git diff --name-only "$RANGE" -- || true)
DIFF=$(git diff -U0 "$RANGE" -- || true)
echo "range: $RANGE ($(echo "$FILES" | grep -c . || true) files changed)"
HIT=0
fhit() { echo "$FILES" | grep -E "$1" || true; }
chit() { echo "$DIFF" | grep -E "$1" || true; }
fl() { echo "$FILES" | grep -E '\.(rs|py|sh|ts|js|md|toml)$' | xargs -r git grep -n -E "$1" "$HEAD" -- 2>/dev/null || true; }
group() {
  if [ -n "$2" ]; then echo "CONTACT $1"; printf '%s\n' "$2"; HIT=1; else echo "CLEAN $1"; fi
}
G1=$(fhit 'crates/jcode-base/src/memory\.rs|crates/jcode-base/src/memory_jev\.rs|crates/jcode-memory-types/')
G2A=$(fhit 'memory_log\.rs|memory_tests\.rs')
G2B=$(chit 'PrefilterWindowAggregate|read_prefilter_window|[Pp]refilter_[Ww]indow')
G2C=$(fl 'PrefilterWindowAggregate|read_prefilter_window')
G2=$(printf '%s\n%s\n%s\n' "$G2A" "$G2B" "$G2C" | grep -v '^$' || true)
G3A=$(chit 'memory_tier2_gate|memory_rerank|[Rr][Rr][Ff]|reciprocal_rank|[Ff]usion_[Ww]eight')
G3B=$(fl 'memory_tier2_gate|memory_rerank')
G3=$(printf '%s\n%s\n' "$G3A" "$G3B" | grep -v '^$' || true)
G4=$(fhit 'src/bin/memory_recall_bench\.rs|src/bin/stale_rank\.rs|(^|/)harness/|exp/judge-runner/')
G5=$(fhit 'crates/jcode-base/src/prompt\.rs|cache_invalidation\.rs|agent/prompting\.rs')
group recall-fusion "$G1"
group prefilter-window "$G2"
group tier2-rerank "$G3"
group bench-arms "$G4"
group prompt-cache "$G5"
if [ "$HIT" -ne 0 ]; then echo "verdict: CONTACT -- full re-gate on the contacted paths"; exit 2; fi
echo "verdict: CLEAN -- light gate suffices"
