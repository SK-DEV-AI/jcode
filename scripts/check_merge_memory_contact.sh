#!/usr/bin/env bash
# usage: check_merge_memory_contact.sh [BASE] [HEAD] -- merge tripwire: greps a merge-range diff for memory-path semantic contact.
#   defaults: BASE=$(git merge-base sync/v0.90.0 origin/master) HEAD=origin/master. Prints CONTACT/CLEAN per group.
#   exit 0 + CLEAN means light gate suffices; exit 2 + CONTACT with file:line hits means full re-gate on those paths.
#   exit codes: 0 = CLEAN (light gate suffices); 2 = CONTACT (full re-gate on the contacted paths);
#     anything else = SCRIPT FAILURE, not a verdict (e.g. 1 from grep under `set -e` leaking past an unguarded pipe,
#     128+ from git errors, 129+ from cd-into-nothing). Automation must treat non-0/2 as UNKNOWN, never as CLEAN.
#   arg shape: pass COMMIT RANGES, not branch names. If BASE is not an ancestor of HEAD the diff re-covers the whole
#     fork delta and every group fires CONTACT (proven this session: the false-CONTACT incident). The ancestor guard
#     below refuses that shape -- recompute BASE via `git merge-base <fork-tip> <upstream-tip>` instead.
#   blind spot (known, unfixable in grep): a NEW memory-path file (e.g. memory_tier3.rs) matches no filename group
#     and a new symbol set matches no content group. The reviewer must eyeball `git diff --stat` for new `memory*`
#     paths whenever this prints CLEAN (D-P1-2; BRANCH-POLICY tripwire lesson).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
BASE="${1:-$(git merge-base sync/v0.90.0 origin/master)}"
HEAD="${2:-origin/master}"
if ! git merge-base --is-ancestor "$BASE" "$HEAD" 2>/dev/null; then
  echo "REFUSED: BASE $BASE is not an ancestor of HEAD $HEAD -- an explicit-branch diff would re-cover the whole fork delta and CONTACT spuriously." >&2
  echo "recompute BASE via: git merge-base <fork-tip> <upstream-tip>" >&2
  exit 3
fi
RANGE="$BASE..$HEAD"
FILES=$(git diff --name-only "$RANGE" -- || true)
DIFF=$(git diff -U0 "$RANGE" -- || true)
echo "range: $RANGE ($(echo "$FILES" | grep -c . || true) files changed)"
HIT=0
fhit() { echo "$FILES" | grep -E "$1" || true; }
# chit scans ADDED/REMOVED lines only (`^[+-]`, excluding `+++`/`---` headers):
# bare `git diff | grep` also matches `diff --git` path headers, so a rename
# touching `memory_foo.rs` would CONTACT on the header alone, with zero
# semantic evidence. Content lines are the signal; the filename groups own paths.
chit() { echo "$DIFF" | grep -E '^[+-]' | grep -vE '^(\+\+\+|---)' | grep -E "$1" || true; }
# Portable: `xargs -r` is GNU-only (macOS xargs lacks it and would error).
# The `if [ -n ... ]` guard gives the same no-input-no-run semantics everywhere.
# `git grep ... HEAD` scans the POST-merge tree, so a memory symbol REMOVED by
# the merge still greps surviving uses -> CONTACT on stale evidence (false-positive
# direction, minor). Treat bare fl()-only hits with suspicion; diff hits are primary.
fl() { [ -n "$(echo "$FILES" | grep -E '\.(rs|py|sh|ts|js|md|toml)$' || true)" ] || return 0; echo "$FILES" | grep -E '\.(rs|py|sh|ts|js|md|toml)$' | xargs git grep -n -E "$1" "$HEAD" -- 2>/dev/null || true; }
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
# G6 config-defaults + shared helpers (D-P1-2): the 96/96 incident proved a one-line
# default flip (default_file.rs, config-types) moves memory behavior with zero G1
# filename contact; embedding/storage write-path changes do the same. Filenames
# catch the files, content catches memory symbols smuggled inside other paths.
G6A=$(fhit 'config/default_file\.rs|config/env_overrides\.rs|jcode-config-types|embedding[^/]*\.rs|crates/jcode-storage/|crates/jcode-base/src/storage/')
G6B=$(chit 'memory_|prefilter|rrf|reciprocal_rank|recency|embedding')
G6=$(printf '%s\n%s\n' "$G6A" "$G6B" | grep -v '^$' || true)
group recall-fusion "$G1"
group prefilter-window "$G2"
group tier2-rerank "$G3"
group bench-arms "$G4"
group prompt-cache "$G5"
group config-defaults "$G6"
# exit 2 = CONTACT (full re-gate); exit 0 = CLEAN (light gate); exit 3 = refused bad arg shape.
if [ "$HIT" -ne 0 ]; then echo "verdict: CONTACT -- full re-gate on the contacted paths"; exit 2; fi
echo "verdict: CLEAN -- light gate suffices"
