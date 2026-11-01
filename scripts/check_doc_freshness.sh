#!/bin/bash
# check_doc_freshness.sh — anti-stale gate for fork docs (2026-07-13; hardened 2026-10-20;
# re-entry budget + ORIENT gates added 2026-10-22).
# Rule: docs/POSITION.md is the ONLY file that pins the live tip.
# Every other doc points at it for position; tip hashes elsewhere are
# dated history, not position.
#
# POLICY (2026-11-01): tip-pin-on-runtime-stamps is KEEP, not pointer-only.
# SIDEQUEST/LIVE-STATE/STATE keep daemon/build SHAs in their verification
# stamps, because gate 10 derives its pid/version check from LIVE-STATE's
# own text and lesson 77 needs the evidence. Do not rewrite those stamps
# to pointers.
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
#   7. The RE-ENTRY BUDGET is measured (chars/4 over ORIENT + STATE + COMPACT +
#      POSITION + INDEX + REMAINING §0b) and must stay under 8,000 tokens, with
#      no single file over 5,000. Measured, not estimated — a budget nobody
#      measures decays back to the 32k re-entry in a month.
#   8. docs/ORIENT.md is CURRENT — it is generated, so a hand-edit or a moved
#      tip makes it a lie. `scripts/gen_orient.sh --check` decides. This script
#      never regenerates it.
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
    # The stamp is `v0.99.394-dev (dd9714796, dirty)` or the full 40-char form
    # `v0.99.390-dev (cf7d7cc8c52ce5d10feb4af9623de5f450fc17d3)`. Accept 7-40 hex
    # and resolve it, otherwise a short-stamped build silently skips the check
    # (that is lesson 103 shape: a green that tested nothing).
    ACTUAL_SHA="$(printf '%s' "$BIN_VER" | grep -oE '\([0-9a-f]{7,40}[,)]' | head -1 | tr -d '(),')"
    [ -n "$ACTUAL_SHA" ] && ACTUAL_SHA="$(git -C "$REPO_ROOT" rev-parse --verify --quiet "${ACTUAL_SHA}^{commit}" 2>/dev/null || printf '%s' "$ACTUAL_SHA")"
    ACTUAL_SHA_SHORT="$(printf '%s' "$ACTUAL_SHA" | cut -c1-7)"
    case "$BIN_VER" in *dirty*) DIRTY_BUILD=1 ;; *) DIRTY_BUILD=0 ;; esac
    CODE_PATHS='crates src Cargo.toml Cargo.lock'
    if [ "$DIRTY_BUILD" = "1" ]; then
        echo "NOTE: the on-disk binary was built from a DIRTY tree ($ACTUAL_SHA_SHORT + uncommitted changes),"
        echo "      so 'built from commit X' understates it. The check below compares X..HEAD only."
    fi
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
        # POSITION.md is the human-authored position file. ORIENT.md is the
        # GENERATED position carrier (tip/drift/binary for the re-entry path),
        # and STATE.md cites commits as evidence for decisions. All three are
        # supposed to name the tip; every other doc must mark a SHA as history.
        POSITION.md|ORIENT.md|STATE.md) continue ;;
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

# --- 7. the re-entry budget -------------------------------------------------
# The re-entry is the set of files a cold agent must read before it can act.
# It is MEASURED here, never estimated: tokens = chars/4 from `wc -c`, the
# convention BUDGET.md used, so the numbers stay comparable across the redesign.
# Without this gate the set decays back to the 32k re-entry within a month, and
# it decays silently (nothing in the tree gets "wrong", it just gets expensive).
#
# The set: ORIENT.md + STATE.md + COMPACT.md + POSITION.md + INDEX.md whole,
# plus ONLY §0b of REMAINING.md (the live backlog; §0c and the done tables are
# history and belong in docs/history/). Per-file caps exist because one fat
# file is the usual failure shape: POSITION.md carried 10,257 tokens of
# completed-work ledger before this gate existed.
# Raised 8000 -> 10000 on 2026-10-24, deliberately and once. The measured value
# had reached 7895 of 8000: a ceiling you hover at is not a signal, it just makes
# every doc edit fail the gate. 8000 was chosen for a 200k window; the session now
# runs a 1M route, where 10000 is still under 1% of context.
#
# 2026-10-26, user order: "why make a budget for handoffs? every handoff is not
# the same." Correct — the size of a handoff is a property of how much actually
# changed, so 10000 is a TARGET (NOTE when exceeded) and 15000 is the CEILING
# (FAIL), i.e. 7.5% of a 200k window. Trimming good handoff content to shave 16
# tokens is the over-engineering this change removes; letting the set drift back
# to 32k is what the FAIL still prevents. Same for the per-file caps: 5000 warns,
# 8000 fails.
BUDGET_MAX=10000
BUDGET_CEILING=15000
SINGLE_MAX=5000
SINGLE_CEILING=8000
RE_ORIENT="$DOCS/ORIENT.md"
RE_STATE="$DOCS/STATE.md"
RE_COMPACT="$DOCS/COMPACT.md"
RE_INDEX="$DOCS/INDEX.md"
RE_REMAINING="$DOCS/REMAINING.md"

# chars/4 of a file; a missing file is 0 tokens, NOT a failure (ORIENT.md and
# STATE.md are new — the first run after the migration must not look broken).
tok_of() {
    local c=0
    [ -f "$1" ] && c="$(wc -c < "$1" | tr -d '[:space:]')"
    echo $(( ${c:-0} / 4 ))
}

MISSING=""
for f in "$RE_ORIENT" "$RE_STATE" "$RE_COMPACT" "$POS" "$RE_INDEX" "$RE_REMAINING"; do
    [ -f "$f" ] || MISSING="$MISSING $(basename "$f")"
done
[ -n "$MISSING" ] && echo "NOTE: re-entry file(s) not present yet:$MISSING — counted as 0 tokens."

T_ORIENT="$(tok_of "$RE_ORIENT")"
T_STATE="$(tok_of "$RE_STATE")"
T_COMPACT="$(tok_of "$RE_COMPACT")"
T_POSITION="$(tok_of "$POS")"
T_INDEX="$(tok_of "$RE_INDEX")"

# §0b only: from the `^## 0b` heading to the next `^## ` heading. When the
# anchor is absent the WHOLE file is counted, with a NOTE: counting 0 would let
# any lane dodge the budget by deleting a heading, and the silent under-count is
# worse than a strict reading.
T_REMAINING=0
if [ -f "$RE_REMAINING" ]; then
    if grep -q '^## 0b' "$RE_REMAINING"; then
        REMAINING_CHARS="$(awk '/^## 0b/{f=1} f && /^## / && !/^## 0b/{exit} f' "$RE_REMAINING" | wc -c | tr -d '[:space:]')"
        T_REMAINING=$(( ${REMAINING_CHARS:-0} / 4 ))
    else
        T_REMAINING="$(tok_of "$RE_REMAINING")"
        echo "NOTE: docs/REMAINING.md has no '## 0b' anchor — counted the WHOLE file ($T_REMAINING tokens)."
    fi
else
    echo "NOTE: docs/REMAINING.md not found — §0b counted as 0 tokens."
fi

TOTAL=$(( T_ORIENT + T_STATE + T_COMPACT + T_POSITION + T_INDEX + T_REMAINING ))
BREAKDOWN="ORIENT $T_ORIENT + STATE $T_STATE + COMPACT $T_COMPACT + POSITION $T_POSITION + INDEX $T_INDEX + REMAINING-0b $T_REMAINING"
RE_FAIL=0

if [ "$TOTAL" -gt "$BUDGET_CEILING" ]; then
    echo "FAIL: re-entry cost $TOTAL tokens exceeds the $BUDGET_CEILING ceiling by $((TOTAL - BUDGET_CEILING)):"
    echo "      $BREAKDOWN"
    echo "      -> move history out of the live section (docs/history/), do not delete it."
    RE_FAIL=1
elif [ "$TOTAL" -gt "$BUDGET_MAX" ]; then
    echo "NOTE: re-entry cost $TOTAL tokens is $((TOTAL - BUDGET_MAX)) over the $BUDGET_MAX target (ceiling $BUDGET_CEILING)."
    echo "      $BREAKDOWN"
    echo "      Not a failure: a big handoff is a big day. Trim only if the extra text is HISTORY."
fi

for pair in "ORIENT.md:$T_ORIENT" "STATE.md:$T_STATE" "COMPACT.md:$T_COMPACT" \
            "POSITION.md:$T_POSITION" "INDEX.md:$T_INDEX"; do
    name="${pair%%:*}"
    cost="${pair##*:}"
    if [ "$cost" -gt "$SINGLE_CEILING" ]; then
        echo "FAIL: $name alone is $cost tokens, over the $SINGLE_CEILING single-file ceiling by $((cost - SINGLE_CEILING))."
        echo "      -> split the live head (kept) from the ledger (moved to docs/history/)."
        RE_FAIL=1
    elif [ "$cost" -gt "$SINGLE_MAX" ]; then
        echo "NOTE: $name alone is $cost tokens, over the $SINGLE_MAX single-file target (ceiling $SINGLE_CEILING)."
    fi
done

if [ "$RE_FAIL" = "0" ]; then
    if [ "$TOTAL" -gt "$BUDGET_MAX" ]; then
        echo "OK: re-entry cost $TOTAL tokens, under the $BUDGET_CEILING ceiling (target $BUDGET_MAX exceeded, advisory): $BREAKDOWN"
    else
        echo "OK: re-entry cost $TOTAL tokens of $BUDGET_MAX ($BREAKDOWN)"
    fi
else
    FAIL=1
fi

# --- 8. ORIENT is current ---------------------------------------------------
# ORIENT.md is generated, never hand-written: every stale claim found in the
# 2026-10-22 audit was a fact a human restated by hand. `--check` exits 1 when
# the file on disk differs from what the generator would produce. This script
# NEVER runs the generator without --check — a checker must not rewrite docs.
GEN="$REPO_ROOT/scripts/gen_orient.sh"
if [ ! -f "$GEN" ]; then
    echo "NOTE: scripts/gen_orient.sh not found — cannot verify docs/ORIENT.md (gate 8 skipped)."
elif [ ! -f "$RE_ORIENT" ]; then
    echo "NOTE: docs/ORIENT.md not found — run scripts/gen_orient.sh to generate it (gate 8 skipped)."
else
    GEN_OUT="$(bash "$GEN" --check 2>&1)"
    GEN_RC=$?
    if [ "$GEN_RC" -eq 0 ]; then
        echo "OK: docs/ORIENT.md is current (scripts/gen_orient.sh --check)."
    else
        echo "FAIL: docs/ORIENT.md is out of date (scripts/gen_orient.sh --check exited $GEN_RC):"
        printf '%s\n' "$GEN_OUT" | sed '/^[[:space:]]*$/d' | head -5 | sed 's/^/      /'
        echo "      FIX: run scripts/gen_orient.sh to regenerate."
        FAIL=1
    fi
fi

# --- 9. a duplicated artifact must actually be the same artifact ------------
# DEV-GUIDE §9 says edit the repo copy of the historian hook, then cp it live.
# That was followed ONE WAY for nine days: the repo copy carried the A6-3
# lifecycle work (crash caveat, runaway ceiling, thin-and-small skip) that the
# LIVE hook never got, while the live copy alone carried the model pin. Both
# files were plausible on their own, so no position gate could see it: a copy
# step needs its own gate, because "should be identical" is a claim nobody
# re-derived (WAVE-LESSONS 82).
HIST_REPO="$REPO_ROOT/scripts/jcode-historian.sh"
HIST_LIVE="$HOME/bin/jcode-historian"
if [ -f "$HIST_REPO" ] && [ -f "$HIST_LIVE" ]; then
    if diff -q "$HIST_REPO" "$HIST_LIVE" >/dev/null 2>&1; then
        echo "OK: the historian hook's repo copy and live copy are identical."
    else
        echo "STALE: scripts/jcode-historian.sh and ~/bin/jcode-historian DIFFER."
        echo "      One of them is running behaviour the other does not have. Reconcile, then cp."
        diff "$HIST_REPO" "$HIST_LIVE" | head -8 | sed 's/^/      /'
        FAIL=1
    fi
else
    echo "NOTE: historian hook copy missing (repo or ~/bin) — parity gate skipped."
fi

# --- 10. LIVE-STATE's named pid and version must be the live ones ------------
# LIVE-STATE is the only file that answers "what is running right now", and it
# states a pid and a version by hand. On 2026-10-24 it still named pid 2073 /
# v0.99.282 while the machine ran pid 2623 / v0.99.294: a hand-written runtime
# fact with no gate behind it. Derive the truth from /proc and compare.
if [ -f "$STATE_FILE" ]; then
    LS_PID="$(grep -oP 'pid \*\*\K[0-9]+' "$STATE_FILE" | head -1)"
    LS_VER="$(grep -oP 'v[0-9]+\.[0-9]+\.[0-9]+-dev' "$STATE_FILE" | head -1)"
    if [ -n "$LS_PID" ]; then
        if [ ! -d "/proc/$LS_PID" ]; then
            echo "STALE: LIVE-STATE.md names pid $LS_PID, which is not running."
            FAIL=1
        else
            LIVE_VER="$(timeout 5 "/proc/$LS_PID/exe" --version 2>/dev/null | head -1 | sed -E 's/^jcode //; s/ \(.*//')"
            if [ -n "$LS_VER" ] && [ -n "$LIVE_VER" ] && [ "$LS_VER" != "$LIVE_VER" ]; then
                echo "STALE: LIVE-STATE.md says the daemon runs $LS_VER; pid $LS_PID actually runs $LIVE_VER."
                FAIL=1
            else
                echo "OK: LIVE-STATE.md's pid $LS_PID and version $LS_VER match the running process."
            fi
        fi
    else
        echo "NOTE: LIVE-STATE.md names no pid — runtime gate skipped."
    fi
fi

exit $FAIL
