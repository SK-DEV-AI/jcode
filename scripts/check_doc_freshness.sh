#!/bin/bash
# check_doc_freshness.sh — anti-stale gate for fork docs (2026-10-13).
# Rule: docs/POSITION.md is the ONLY file that pins the live tip.
# Every other doc points at it for position; tip hashes elsewhere are
# dated history, not position.
#
# Usage: run from the sync-wt repo root. Exit 0 = POSITION matches live
# tip (retired-SHA hits, if any, are advisory notes for a human to
# classify as history-vs-position). Exit 1 = POSITION itself is stale.
set -u
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
POS="$HOME/session-root/work/jcode/docs/POSITION.md"

LIVE="$(git -C "$REPO_ROOT" log --format=%h -1)"
POS_TIP="$(grep -oP 'MAIN `sync/v0\.90\.0 @ \K[0-9a-f]{7,40}' "$POS" | head -1)"

echo "LIVE tip:     $LIVE"
echo "POSITION tip: $POS_TIP"
if [ "$LIVE" != "$POS_TIP" ]; then
    echo "STALE: docs/POSITION.md does not match live tip — update it first."
    exit 1
fi
echo "OK: POSITION.md matches live tip."

# Advisory scan: retired tip SHAs in live-position lines (NOT dated history).
# Lines that label the SHA as history ("was @", "at write time", "frozen at")
# are already rolled — skip them. Human classifies remaining hits;
# the script never rewrites docs.
RETIRED="5f0405101 93888541e c3c89d343 998b82017 705cf7d3d 77f4f9d50"
HISTORY_MARK="was @|was \`|at write time|frozen at"
WORK="$HOME/session-root/work/jcode"
HITS=0
for spec in \
    "BRANCHES.md:1,20" \
    "PARKED-REGISTER.md:1,10" \
    "HALF-BAKED-REGISTER.md:1,10" \
    "BRANCH-POLICY.md:1,12" \
    "docs/REMAINING.md:1,8" \
    "docs/RESEARCH-MAP.md:1,8" \
    "docs/DEV-GUIDE.md:1,8" \
    "docs/shipped/INDEX.md:1,6" \
    "SYNC-MAP.md:1,8" \
; do
    f="${spec%%:*}"; range="${spec##*:}"
    start="${range%%,*}"; end="${range##*,}"
    for sha in $RETIRED; do
        while IFS=: read -r ln _; do
            line="$(sed -n "${ln}p" "$WORK/$f")"
            if echo "$line" | grep -Eq "$HISTORY_MARK"; then continue; fi
            echo "NOTE: $f:$ln pins retired $sha (classify: history or position?)"
            HITS=$((HITS + 1))
        done < <(sed -n "${start},${end}p" "$WORK/$f" 2>/dev/null | grep -n "$sha" | cut -d: -f1 | while read -r n; do echo "$((start + n - 1))"; done)
    done
done
[ "$HITS" = "0" ] && echo "OK: no retired tip SHAs in live-position lines."
exit 0
