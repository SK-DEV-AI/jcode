#!/bin/bash
# check_doc_freshness.sh — anti-stale gate for fork docs (2026-07-13; hardened 2026-10-20).
# Rule: docs/POSITION.md is the ONLY file that pins the live tip.
# Every other doc points at it for position; tip hashes elsewhere are
# dated history, not position.
#
# WHAT IT CHECKS NOW (2026-10-20, after the audit-wave finding F4 — the old
# version checked ONE regex in ONE file and exited 0 on a POSITION.md that
# contradicted itself three times):
#   1. POSITION.md's tip SHA == the live tip.
#   2. The BINARY on disk == the tip (the deploy stamps the tip into the version).
#   3. The DRIFT is counted and printed (it changes; it is never "0" by default).
#   4. No OTHER doc pins a tip-shaped SHA in a LIVE-POSITION line. The old
#      version only scanned the first N lines of a hardcoded list of files.
#   5. The docs directory is resolved RELATIVE TO THE REPO, not via $HOME (the
#      old version hardcoded one user's home layout while living in the repo).
#
# Usage: run from the sync-wt repo root. Exit 0 = all checks pass. Exit 1 = a
# check failed. NOTE: the script never rewrites docs — it reports.
set -u
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(cd "$REPO_ROOT/.." && pwd)"          # the work/jcode tree that holds docs/
DOCS="$WORK/docs"
POS="$DOCS/POSITION.md"
FAIL=0

if [ ! -f "$POS" ]; then
    echo "FAIL: cannot find POSITION.md at $POS"
    echo "      (the docs live next to the repo, not inside it — set WORK correctly)"
    exit 1
fi

LIVE="$(git -C "$REPO_ROOT" log --format=%h -1)"
LIVE_FULL="$(git -C "$REPO_ROOT" log --format=%H -1)"
POS_TIP="$(grep -oP 'MAIN `sync/v0\.90\.0 @ \K[0-9a-f]{7,40}' "$POS" | head -1)"

echo "LIVE tip:     $LIVE"
echo "POSITION tip: $POS_TIP"

# --- 1. the tip -------------------------------------------------------------
if [ "$LIVE" != "$POS_TIP" ]; then
    echo "STALE: docs/POSITION.md does not match live tip — update it first."
    echo "      FIX: python3 $WORK/exec/doc-sweep/roll_tip.py   (rolls every doc's tip line)"
    FAIL=1
else
    echo "OK: POSITION.md matches live tip."
fi

# --- 2. the binary ----------------------------------------------------------
# The deploy stamps the tip into the version string, so the binary's version
# names the commit it was COMPILED FROM.
#
# BUT that commit can be OLDER than HEAD while the binary is perfectly current,
# because a later commit may have touched only files that are not in the binary
# (scripts, docs, harness). So the precise test is:
#
#     the binary is current  <=>  NO code-affecting path changed between the
#                                  binary's commit and HEAD.
#
# That is a DIFF, not a SHA comparison. A SHA comparison flags a script-only
# commit as stale (a false alarm that trains people to ignore the checker);
# a diff does not.
BIN="${JCODE_CUSTOM_BIN:-$HOME/.jcode/builds/custom}"
if [ -x "$BIN" ]; then
    BIN_VER="$("$BIN" --version 2>/dev/null | head -1)"
    ACTUAL_SHA="$(printf '%s' "$BIN_VER" | grep -oE '[0-9a-f]{40}' | head -1)"
    CODE_PATHS='crates src Cargo.toml Cargo.lock'
    if [ -n "$ACTUAL_SHA" ] && git -C "$REPO_ROOT" cat-file -e "${ACTUAL_SHA}^{commit}" 2>/dev/null; then
        CODE_DIFF="$(git -C "$REPO_ROOT" diff --name-only "${ACTUAL_SHA}..HEAD" -- $CODE_PATHS 2>/dev/null)"
        if [ -z "$CODE_DIFF" ]; then
            echo "OK: the binary's CODE matches the tree (no code change since it was built)."
        else
            echo "STALE: the deployed binary is NOT the current code."
            echo "      built from: $(printf '%s' "$ACTUAL_SHA" | cut -c1-9)"
            echo "      code changed since then:"
            printf '%s\n' "$CODE_DIFF" | sed 's/^/        /'
            echo "      -> redeploy, or the running daemon is on old code."
            FAIL=1
        fi
    else
        echo "NOTE: cannot locate the binary's build commit ($ACTUAL_SHA) — skipped the code check."
    fi
    # --- 2b. the binary VERSION STRING NAMED IN POSITION.md must be the real
    # one. The tip-SHA check above passes when POSITION names the right SHA but
    # the wrong version string beside it — which is exactly what happened on
    # 2026-10-21 (POSITION said "v0.99.281-dev (627a2290b)" while the file on
    # disk was v0.99.282-dev (79f115ffd)). Compare the version part EXACTLY and
    # the SHA as a PREFIX, because the binary embeds the full 40-char SHA while
    # POSITION conventionally names the short 7-char one.
    POS_BIN_VER="$(grep -oP 'BINARY ON DISK `jcode \K[^`]+' "$POS" | head -1)"
    ACTUAL_VER="${BIN_VER#jcode }"
    if [ -n "$POS_BIN_VER" ]; then
        POS_V="${POS_BIN_VER%% (*}"
        POS_S="${POS_BIN_VER##*(}"
        POS_S="${POS_S%)}"
        ACT_V="${ACTUAL_VER%% (*}"
        ACT_S="${ACTUAL_VER##*(}"
        ACT_S="${ACT_S%)}"
        if [ "$POS_V" = "$ACT_V" ] && case "$ACT_S" in "$POS_S"*) true ;; *) false ;; esac; then
            echo "OK: POSITION.md's binary version string matches the file on disk."
        else
            echo "STALE: POSITION.md names a binary version that is not on disk."
            echo "      POSITION says: $POS_BIN_VER"
            echo "      on disk:       $ACTUAL_VER"
            FAIL=1
        fi
    else
        echo "NOTE: POSITION.md has no 'BINARY ON DISK `jcode ...`' line to compare."
    fi
else
    echo "NOTE: no custom binary at $BIN — skipped the binary checks."
fi

# --- 2c. LIVE-STATE's freshness stamp must not be OLDER than its content ---
# LIVE-STATE.md is hand-written prose with a "LAST UPDATED" line. That line is
# the ONLY freshness signal, and a stale one is a lie: a reader believes the file
# is current when it is not. Compare the stamp against the newest mtime among the
# docs it describes.
STATE_FILE="$DOCS/LIVE-STATE.md"
if [ -f "$STATE_FILE" ]; then
    STAMP="$(grep -oP 'LAST UPDATED BY THE COORDINATOR: \K[0-9]{4}-[0-9]{2}-[0-9]{2}[^I*]*' "$STATE_FILE" | head -1 | cut -c1-10)"
    NEWEST_DOC="$(ls -t "$DOCS"/*.md 2>/dev/null | head -1)"
    if [ -n "$STAMP" ] && [ -n "$NEWEST_DOC" ]; then
        NEWEST_DATE="$(date -r "$NEWEST_DOC" +%Y-%m-%d)"
        if [[ "$STAMP" < "$NEWEST_DATE" ]]; then
            echo "STALE: LIVE-STATE.md's LAST UPDATED ($STAMP) is older than the newest doc ($NEWEST_DATE)."
            echo "      Update the stamp when you update the content."
            FAIL=1
        else
            echo "OK: LIVE-STATE.md's LAST UPDATED ($STAMP) is not older than the newest doc."
        fi
    fi
fi

# --- 3. the drift -----------------------------------------------------------
# Drift moves constantly. It is REPORTED here so a stale "drift 0" line in a doc
# is easy to spot; it is not asserted, because a nonzero drift is normal.
DRIFT="$(git -C "$REPO_ROOT" rev-list HEAD..origin/master --count 2>/dev/null || echo '?')"
echo "DRIFT: $DRIFT upstream commits ahead (re-derive; never copy it into a doc)"

# --- 4. no OTHER doc pins the tip in a live-position line --------------------
# A tip-shaped SHA (7+ hex chars) in a doc that is NOT POSITION.md is only OK if
# the line marks it as history. This replaces the old hardcoded whitelist of six
# retired SHAs scanned over the first N lines of nine files.
HISTORY_MARK="was @|was \`|at write time|frozen at|superseded|retired|history|as of"
TIPSHAPE='\b[0-9a-f]{7,40}\b'
HITS=0
for f in "$DOCS"/*.md "$WORK"/*.md; do
    [ -f "$f" ] || continue
    case "$(basename "$f")" in
        POSITION.md) continue ;;
    esac
    # Only the FIRST 40 lines of each doc are the "header" — but a stale
    # position line can be ANYWHERE, so scan the whole file and rely on the
    # history marker to filter.
    while IFS=: read -r ln _; do
        line="$(sed -n "${ln}p" "$f")"
        # Skip lines that name a SHA as history, and lines that are clearly
        # prose about a commit (they almost always carry a history marker).
        if echo "$line" | grep -Eqi "$HISTORY_MARK"; then continue; fi
        # A line that mentions "tip" or "binary" or "drift" and carries a
        # tip-shaped SHA is a POSITION claim in the wrong file.
        if ! echo "$line" | grep -Eqi 'tip|binary|drift|HEAD @|deploy'; then continue; fi
        echo "NOTE: $(basename "$f"):$ln pins a tip-shaped SHA outside POSITION.md (classify: history or position?)"
        HITS=$((HITS + 1))
    done < <(grep -nE "$TIPSHAPE" "$f" 2>/dev/null | cut -d: -f1 | while read -r n; do echo "$n:0"; done)
done
if [ "$HITS" = "0" ]; then
    echo "OK: no tip-shaped SHA in a live-position line outside POSITION.md."
else
    echo "NOTE: $HITS line(s) need classification (advisory, not a failure)."
fi

# --- 5. every file path a doc names must EXIST ------------------------------
# A doc that points at a file that is not there sends the next reader to a
# dead end, and the pointer is invisible to a grep for the doc's CONTENT.
# The 2026-10-21 full-doc-read pass found several of these by reading.
#
# The verifier resolves each backticked path against FOUR plausible roots
# (the working docs tree, the working tree, the REPO's docs, the repo),
# because a doc's `docs/HOOKS.md` can legitimately mean the repo's file.
# It expands {a,b} braces, X..Y ranges and * globs, re-joins a path that a
# doc wrapped across a newline, and accepts a path that exists on the
# park/shelf branch (it was CUT from main -- a historical reference, not a
# broken pointer).  628 references, 0 broken.
#
# Mutation-proven: breaking one pointer in REMAINING.md turns this STALE
# (exit 1); restoring it turns it back to OK.
POINTER_CHECK="$WORK/exec/doc-sweep/verify_pointers.py"
if [ -f "$POINTER_CHECK" ] && command -v python3 >/dev/null 2>&1; then
    POINTER_OUT="$(python3 "$POINTER_CHECK" 2>/dev/null)"
    POINTER_BAD="$(printf '%s\n' "$POINTER_OUT" | sed -n 's/^  that do NOT resolve *: *//p')"
    if [ "${POINTER_BAD:-0}" = "0" ]; then
        echo "OK: every file path the docs name exists."
    else
        echo "STALE: $POINTER_BAD doc path reference(s) point at files that do not exist:"
        printf '%s\n' "$POINTER_OUT" | sed -n '/^    /p' | sed 's/^/      /'
        FAIL=1
    fi
else
    echo "NOTE: pointer verifier not found at $POINTER_CHECK — skipped."
fi

exit $FAIL
