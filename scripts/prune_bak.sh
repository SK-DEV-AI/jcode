#!/bin/bash
# prune_bak.sh — reclaim disk from stale `.bak` crash-recovery copies under
# ~/.jcode (2026-12-06).
#
# WHY THESE EXIST
#   crates/jcode-storage/src/lib.rs (`write_bytes_inner`) preserves the previous
#   version of every atomically-written JSON file as a single rolling
#   `<file>.bak` hard link. Every session, todo file (4 per session:
#   todos/-goals/-plan/-review-state), selfdev build request and memory store
#   therefore leaves one. The rolling file is replaced on the next write, so the
#   only growth is ABANDONED files whose owner is never written again.
#
# WHAT ROTATES ALREADY
#   crates/jcode-base/src/session/maintenance.rs prunes `.bak` older than 30
#   days, but ONLY in `~/.jcode/sessions`, at most once per 24h, and it claims
#   the slot before walking, so a short-lived process can burn the day's slot
#   without finishing. `~/.jcode/todos`, `memory/`, `selfdev-build-requests/`,
#   `state/` and `scratch/` are never pruned by it.
#
# WHAT THIS SCRIPT DOES
#   Default is a dry run: prints total `.bak` count/bytes, the candidates older
#   than --days, and what it would delete. `--apply` deletes the candidates.
#   A file is never deleted while a live jcode process holds it (or holds its
#   primary `.json`), so a session mid-write keeps its recovery copy.
#
# USAGE
#   scripts/prune_bak.sh                 # dry run, 7-day threshold
#   scripts/prune_bak.sh --days 30       # dry run, 30-day threshold
#   scripts/prune_bak.sh --apply --days 30
#   scripts/prune_bak.sh --root /tmp/test-home --apply --days 1
#
# EXIT: 0 ok, 2 usage error.

set -euo pipefail

ROOT="${JCODE_HOME:-$HOME/.jcode}"
DAYS=7
APPLY=0

usage() {
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

die() {
    echo "prune_bak.sh: $*" >&2
    exit 2
}

while [ $# -gt 0 ]; do
    case "$1" in
        --apply) APPLY=1 ;;
        --days) [ $# -ge 2 ] || die "--days needs a value"; DAYS="$2"; shift ;;
        --days=*) DAYS="${1#--days=}" ;;
        --root) [ $# -ge 2 ] || die "--root needs a value"; ROOT="$2"; shift ;;
        --root=*) ROOT="${1#--root=}" ;;
        -h|--help) usage ;;
        *) die "unknown argument: $1 (see --help)" ;;
    esac
    shift
done

case "$DAYS" in
    ''|*[!0-9]*) die "--days must be a positive integer, got '$DAYS'" ;;
esac
[ "$DAYS" -ge 1 ] || die "--days must be at least 1"
[ -d "$ROOT" ] || die "root is not a directory: $ROOT"

find_bak() {
    # -print0 so paths with spaces are safe.
    find "$ROOT" -type f -name '*.bak' -print0 2>/dev/null
}

stats() {
    # stdin: NUL-separated paths -> "count bytes"
    local n=0 b=0 f
    while IFS= read -r -d '' f; do
        n=$((n + 1))
        b=$((b + $(stat -c '%s' "$f" 2>/dev/null || echo 0)))
    done
    printf '%d %d\n' "$n" "$b"
}

human_mb() {
    awk -v b="$1" 'BEGIN { printf "%.1f MB", b / 1048576 }'
}

echo "root:  $ROOT"
echo "days:  $DAYS"
echo "mode:  $([ "$APPLY" -eq 1 ] && echo apply || echo 'dry run (use --apply to delete)')"

read -r total_n total_b < <(find_bak | stats)
echo "total: $total_n files, $(human_mb "$total_b")"

# --- live-handle guard -------------------------------------------------------
# Collect every path a running jcode process has open. If a candidate .bak, or
# its primary .json sibling, is open, the writer is mid-flight and the recovery
# copy must survive. Everything runs as the same user, so /proc/<pid>/fd is
# readable.
declare -A HELD=()
shopt -s nullglob
for proc in /proc/[0-9]*; do
    exe=$(readlink "$proc/exe" 2>/dev/null) || continue
    case "$exe" in
        *jcode*) ;;
        *) continue ;;
    esac
    for fd in "$proc"/fd/*; do
        target=$(readlink "$fd" 2>/dev/null) || continue
        case "$target" in
            "$ROOT"/*) HELD["$target"]=1 ;;
        esac
    done
done
shopt -u nullglob
echo "held:  ${#HELD[@]} open path(s) under root (live jcode processes)"

# --- candidates --------------------------------------------------------------
cand_n=0
cand_b=0
eligible_n=0
eligible_b=0
held_n=0
held_b=0
deleted_n=0
deleted_b=0
failed_n=0

while IFS= read -r -d '' f; do
    cand_n=$((cand_n + 1))
    size=$(stat -c '%s' "$f" 2>/dev/null || echo 0)
    cand_b=$((cand_b + size))
    primary="${f%.bak}.json"
    if [ -n "${HELD["$f"]:-}" ] || [ -n "${HELD["$primary"]:-}" ]; then
        held_n=$((held_n + 1))
        held_b=$((held_b + size))
        continue
    fi
    if [ "$APPLY" -eq 1 ]; then
        if rm -f -- "$f" 2>/dev/null; then
            deleted_n=$((deleted_n + 1))
            deleted_b=$((deleted_b + size))
        else
            failed_n=$((failed_n + 1))
        fi
    else
        eligible_n=$((eligible_n + 1))
        eligible_b=$((eligible_b + size))
    fi
done < <(find "$ROOT" -type f -name '*.bak' -mtime +"$DAYS" -print0 2>/dev/null)

echo "older than ${DAYS}d: $cand_n files, $(human_mb "$cand_b")"
echo "  held (skip):    $held_n files, $(human_mb "$held_b")"

if [ "$APPLY" -eq 1 ]; then
    echo "  deleted:        $deleted_n files, $(human_mb "$deleted_b")"
    [ "$failed_n" -eq 0 ] || echo "  failed:         $failed_n files (permission or race)"
else
    echo "  would delete:   $eligible_n files, $(human_mb "$eligible_b")"
fi

read -r after_n after_b < <(find_bak | stats)
echo "after: $after_n files, $(human_mb "$after_b")"
