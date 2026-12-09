#!/bin/bash
# gen_orient.sh — generate docs/ORIENT.md, the L0 re-entry file (2026-10-22).
#
# WHY THIS EXISTS: every stale position claim found in the 2026-10-22 audit was a
# fact a human restated by hand (daemon commit, drift 112 vs 141, "tree clean" vs
# 3 dirty files). A generated file cannot drift. So ORIENT is generated, and it is
# the ONLY place a machine-printed tip/binary/drift may be copied from.
#
# WHAT IT DOES: emits docs/ORIENT.md — <=120 lines, every line a machine-derived
# fact or a pointer with a trigger. Facts come from git, /proc, readlink, wc.
# No network, no `git fetch`, works from any cwd, well under one second.
#
# USAGE
#   gen_orient.sh            write docs/ORIENT.md atomically (temp file + mv)
#   gen_orient.sh --check    exit 0 if the on-disk file matches, 1 if it differs,
#                            2 on an operational error. NEVER writes docs/ORIENT.md.
#   gen_orient.sh --print    write to stdout, touch nothing
#   gen_orient.sh --check --strict
#                            also compare the volatile lines (generated:, tree:)
#
# WHAT --check IGNORES, AND WHY (deliberate, documented):
#   * `generated:` — a timestamp makes every check fail every minute, which trains
#     people to ignore the checker.
#   * `tree:`      — the working-tree file list changes on every edit; comparing it
#     would make the gate fail on any uncommitted work, i.e. always. The line is
#     still emitted (it is a fact), and --strict compares it when you want that.
#   * the ORIENT field and the total of `cost:` — both are functions of THIS file's
#     own size, which contains the volatile `tree:` line (a circle: comparing them
#     would fail on any edit). The per-file doc sizes and advisory verdict in that
#     line ARE compared.
#   Everything else that encodes POSITION (branch, tip, drift, live binary,
#   channels, fault, next, docs map) is always compared.
#
# Exit codes: 0 ok, 1 check failed, 2 operational error.
set -u
export LC_ALL=C

SELF="$0"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(cd "$REPO_ROOT/.." && pwd)"          # the work/jcode tree that holds docs/
DOCS="$WORK/docs"
TARGET="$DOCS/ORIENT.md"
JCODE_HOME="${JCODE_HOME:-$HOME/.jcode}"
BUILDS="$JCODE_HOME/builds"
MAX_LINES=120
MAX_BYTES=10000
# Raised 8000 -> 10000 on 2026-10-24 in step with check_doc_freshness.sh;
# see the note there for why. The measured entry was 7895 of 8000.
DEFAULT_CONTEXT_TOKENS=500000
reentry_context_tokens() {
    if [ -n "${JCODE_REENTRY_CONTEXT_TOKENS:-}" ]; then
        printf '%s\n' "$JCODE_REENTRY_CONTEXT_TOKENS"
        return 0
    fi
    local cfg="${JCODE_CONFIG:-$HOME/.jcode/config.toml}"
    [ -f "$cfg" ] || return 0
    awk '
        /^[[:space:]]*\[/ { insec = ($0 ~ /^[[:space:]]*\[compaction\][[:space:]]*$/); next }
        insec && /^[[:space:]]*max_context_tokens[[:space:]]*=/ {
            line = $0
            sub(/^[^=]*=[[:space:]]*/, "", line)
            gsub(/[^0-9].*$/, "", line)
            if (line != "") { print line; exit }
        }' "$cfg"
}
REENTRY_CTX="$(reentry_context_tokens)"
case "$REENTRY_CTX" in ''|*[!0-9]*) REENTRY_CTX="$DEFAULT_CONTEXT_TOKENS" ;; esac
BUDGET_CEILING=$(( REENTRY_CTX * 4 / 100 ))
[ "$BUDGET_CEILING" -lt 12000 ] && BUDGET_CEILING=12000
[ "$BUDGET_CEILING" -gt 40000 ] && BUDGET_CEILING=40000
BUDGET_TOK=$(( BUDGET_CEILING * 2 / 3 ))
PER_FILE_TOK=$(( BUDGET_CEILING / 3 ))
SINGLE_CEILING=$(( PER_FILE_TOK * 8 / 5 ))

MODE=write
STRICT=0
for arg in "$@"; do
    case "$arg" in
        --check)  MODE=check ;;
        --print)  MODE=print ;;
        --strict) STRICT=1 ;;
        -h|--help)
            sed -n '1,40p' "$SELF" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) echo "FAIL: unknown argument '$arg' (use --check, --print, --strict)" >&2; exit 2 ;;
    esac
done

# --- operational preconditions (exit 2, not 1: these are not doc drift) ------
command -v git >/dev/null 2>&1 || { echo "FAIL: git not found" >&2; exit 2; }
git -C "$REPO_ROOT" rev-parse --git-dir >/dev/null 2>&1 \
    || { echo "FAIL: $REPO_ROOT is not a git repository" >&2; exit 2; }
[ -d "$DOCS" ] \
    || { echo "FAIL: docs directory not found at $DOCS (expected $WORK/docs)" >&2; exit 2; }

TMPD="$(mktemp -d "${TMPDIR:-/tmp}/gen_orient.XXXXXX")" || { echo "FAIL: mktemp failed" >&2; exit 2; }
trap 'rm -rf "$TMPD"' EXIT

# --- small helpers -----------------------------------------------------------
gitr() { git -C "$REPO_ROOT" "$@" 2>/dev/null; }

# thousands separators for the cost line
commas() { printf '%s' "$1" | sed -E ':a;s/\B[0-9]{3}\b/,&/;ta'; }

# bytes/4 as an integer token estimate
tok_of() {
    local f="$1" c
    [ -f "$f" ] && c="$(wc -c < "$f")" || c=0
    printf '%s' $(( c / 4 ))
}

# Tokens of the live backlog in REMAINING.md. The spec measures §0b (heading to the
# next `## `). If a rewrite dropped that heading, the whole file is used and the
# cost line says so — a silent 0 would read as "free" and hide real bytes.
remaining_backlog_tok() {
    local f="$DOCS/REMAINING.md" n
    REMAINING_LABEL='REMAINING §0b'
    if [ ! -f "$f" ]; then REMAINING_LABEL='REMAINING (missing)'; R0B_TOK=0; return; fi
    if grep -q '^## 0b' "$f"; then
        n="$(awk '/^## 0b/{p=1;next} p && /^## /{exit} p{n+=length($0)+1} END{print n+0}' "$f")"
    else
        n="$(wc -c < "$f")"
        REMAINING_LABEL='REMAINING (whole: no §0b heading)'
    fi
    R0B_TOK=$(( n / 4 ))
}

# --- facts: position ---------------------------------------------------------
BRANCH="$(gitr rev-parse --abbrev-ref HEAD)"
[ -n "$BRANCH" ] || BRANCH="(detached)"
TIP="$(gitr log -1 --format=%h)"
[ -n "$TIP" ] || TIP="unknown"

# --- facts: drift ------------------------------------------------------------
DRIFT_STATE=""
if gitr rev-parse --verify --quiet origin/master >/dev/null; then
    DRIFT_N="$(gitr rev-list HEAD..origin/master --count)"
    MB="$(gitr merge-base HEAD origin/master | cut -c1-9)"
    if [ -n "$DRIFT_N" ] && [ -n "$MB" ]; then
        DRIFT_LINE="$DRIFT_N commits behind origin/master, merge-base $MB"
        DRIFT_STATE=ok
    else
        DRIFT_LINE="unknown (origin/master resolves but the count or merge-base failed)"
        DRIFT_STATE=unknown
    fi
else
    DRIFT_LINE="unknown (origin/master not resolvable here; no fetch is run)"
    DRIFT_STATE=unknown
fi

# --- facts: working tree -----------------------------------------------------
DIRTY_LIST="$(gitr status --porcelain)"
DIRTY_N=0
DIRTY_PATHS=()
if [ -n "$DIRTY_LIST" ]; then
    while IFS= read -r ln; do
        [ -n "$ln" ] || continue
        p="${ln:3}"                       # strip the 2-char status + space
        p="${p##* -> }"                   # renames: keep the destination
        DIRTY_PATHS+=("$p")
    done <<< "$DIRTY_LIST"
    DIRTY_N="${#DIRTY_PATHS[@]}"
fi
TREE_LINE="clean"
if [ "$DIRTY_N" -gt 0 ]; then
    shown=0
    acc=""
    for p in "${DIRTY_PATHS[@]}"; do
        shown=$((shown + 1))
        if [ "$shown" -gt 10 ]; then break; fi
        [ -n "$acc" ] && acc="$acc, "
        acc="$acc$p"
    done
    if [ "$DIRTY_N" -gt 10 ]; then acc="$acc, +$((DIRTY_N - 10)) more"; fi
    TREE_LINE="dirty ($DIRTY_N) — $acc"
fi

# --- facts: live processes ---------------------------------------------------
# active_pids/<session_id> holds the pid that owns the session (4-5 bytes, no
# newline). Many sessions share ONE daemon, so dedupe by resolved exe. A dead
# pid is skipped silently (it is normal). Never `ps` with a pattern: it matches
# its own command line.
declare -A EXE_SESSIONS=()   # exe -> live session count
declare -A EXE_FIRSTPID=()   # exe -> NEWEST live pid (max: it is the build the user last started)
ALL_LIVE_PIDS=()            # every live jcode pid, so two live builds can be reported
declare -A EXE_DELETED=()    # exe -> 1 when the process's exe was replaced on disk
if [ -d "$JCODE_HOME/active_pids" ]; then
    for f in "$JCODE_HOME"/active_pids/*; do
        [ -f "$f" ] || continue
        pid="$(tr -dc '0-9' < "$f" 2>/dev/null)"
        [ -n "$pid" ] || continue
        [ -d "/proc/$pid" ] || continue                 # dead -> skip silently
        exe="$(readlink "/proc/$pid/exe" 2>/dev/null)"
        [ -n "$exe" ] || continue
        # A deploy is a temp+mv swap, so a running daemon keeps the OLD inode and
        # /proc/<pid>/exe reads "<path> (deleted)" while the path itself now holds
        # the NEW file. Reading `--version` from the path would then describe a
        # file the process is not running — the exact trap COMPACT.md §4 warns
        # about. Keep the flag and read the version through /proc/<pid>/exe.
        deleted=0
        case "$exe" in
            *' (deleted)') exe="${exe% (deleted)}"; deleted=1 ;;
        esac
        [ "$deleted" -eq 1 ] && EXE_DELETED["$exe"]=1
        EXE_SESSIONS["$exe"]=$(( ${EXE_SESSIONS["$exe"]:-0} + 1 ))
        ALL_LIVE_PIDS+=("$pid")
        # NEWEST, not first (2026-10-25): several sessions can share one exe path
        # while a restart leaves an older process alive. Reporting the first pid
        # described a build the user had already replaced, so `fault:` said
        # "restart loads the deployed build" about a process nobody was using.
        if [ -z "${EXE_FIRSTPID["$exe"]:-}" ] || [ "$pid" -gt "${EXE_FIRSTPID["$exe"]}" ]; then
            EXE_FIRSTPID["$exe"]="$pid"
        fi
    done
fi

# `~` for the reader; a full home path is noise in a 120-line file
short_home() {
    local p="$1"
    [ -n "$p" ] || { printf '(missing)'; return; }
    case "$p" in
        "$HOME"/*) printf '~%s' "${p#"$HOME"}" ;;
        *) printf '%s' "$p" ;;
    esac
}

BINARY_LINES=()
LIVE_EXES=()
LIVE_EXE_BAD=()          # live pid whose /proc/<pid>/exe no longer exists
LIVE_EXE_STALE=()        # live pid still running an inode that was swapped out
VERIFY_PID=""
if [ "${#EXE_SESSIONS[@]}" -eq 0 ]; then
    BINARY_LINES+=("binary: (no live jcode pid in $JCODE_HOME/active_pids — nothing running)")
else
    # mapfile, not `for x in $(...)`: a path with a space must not split
    mapfile -t SORTED_EXES < <(printf '%s\n' "${!EXE_SESSIONS[@]}" | sort)
    for exe in "${SORTED_EXES[@]}"; do
        [ -n "$exe" ] || continue
        LIVE_EXES+=("$exe")
        pid="${EXE_FIRSTPID["$exe"]}"
        [ -n "$VERIFY_PID" ] || VERIFY_PID="$pid"
        if [ "${EXE_DELETED["$exe"]:-0}" -eq 1 ] && [ -e "/proc/$pid/exe" ]; then
            # the swap replaced the file: the process still runs the old inode, and
            # /proc/<pid>/exe is the only honest source for its version
            ver="$(timeout 2 "/proc/$pid/exe" --version 2>/dev/null | head -1)"
            ver="$(printf '%s' "$ver" | sed -E 's/^jcode //; s/\(([0-9a-f]{9})[0-9a-f]+\)/(\1)/')"
            [ -n "$ver" ] || ver="(version unavailable)"
            LIVE_EXE_STALE+=("$pid $ver")
            BINARY_LINES+=("binary: live pid $pid $ver <- $(short_home "$exe") (STALE: that file was replaced on disk; only a restart loads the new build)")
        elif [ -x "$exe" ]; then
            ver="$(timeout 2 "$exe" --version 2>/dev/null | head -1)"
            # compress `jcode v0.99.282-dev (79f1...40hex)` -> `v0.99.282-dev (79f115ffd)`
            ver="$(printf '%s' "$ver" | sed -E 's/^jcode //; s/\(([0-9a-f]{9})[0-9a-f]+\)/(\1)/')"
            [ -n "$ver" ] || ver="(version unavailable)"
            BINARY_LINES+=("binary: live pid $pid $ver <- $(short_home "$exe")")
        else
            LIVE_EXE_BAD+=("$exe")
            BINARY_LINES+=("binary: live pid $pid exe MISSING from disk <- $(short_home "$exe")")
        fi
    done
fi

# --- facts: channels ---------------------------------------------------------
# A channel is a DIRECTORY ~/.jcode/builds/<name>/ holding a `jcode` symlink,
# plus a sibling marker file <name>-version naming the version dir. Read the
# link, never exec it.
CH_NAMES=(current stable shared-server)
declare -A CH_TARGET=()
declare -A CH_MARKER=()
for c in "${CH_NAMES[@]}"; do
    link="$BUILDS/$c/jcode"
    if [ -L "$link" ]; then
        t="$(readlink -f "$link" 2>/dev/null)"
        [ -n "$t" ] || t="$(readlink "$link" 2>/dev/null)"
    elif [ -e "$link" ]; then
        t="$link"
    else
        t=""
    fi
    CH_TARGET["$c"]="$t"
    mf="$BUILDS/$c-version"
    if [ -f "$mf" ]; then
        CH_MARKER["$c"]="$(tr -d '[:space:]' < "$mf")"
    else
        CH_MARKER["$c"]=""
    fi
done

# compact display form: strip the ~/.jcode/builds/ prefix
short_path() {
    local p="$1"
    [ -n "$p" ] || { printf '(missing)'; return; }
    printf '%s' "${p/#$BUILDS\//}"
}

CH_TARGETS=()
for c in "${CH_NAMES[@]}"; do
    t="${CH_TARGET["$c"]}"
    [ -n "$t" ] && CH_TARGETS+=("$t")
done
CH_AGREE=1
if [ "${#CH_TARGETS[@]}" -lt "${#CH_NAMES[@]}" ]; then
    CH_AGREE=0
elif [ "$(printf '%s\n' "${CH_TARGETS[@]}" | sort -u | wc -l)" -ne 1 ]; then
    CH_AGREE=0
fi

if [ "$CH_AGREE" -eq 1 ]; then
    CH_LINE="channels: ${CH_NAMES[0]}=${CH_NAMES[1]}=${CH_NAMES[2]} -> $(short_path "${CH_TARGETS[0]}") (agree)"
else
    CH_LINE="channels: DISAGREE"
    for c in "${CH_NAMES[@]}"; do
        CH_LINE="$CH_LINE; $c -> $(short_path "${CH_TARGET["$c"]}")"
    done
fi

# --- facts: faults (derived only from what we already gathered) --------------
FAULTS=()
[ "$DRIFT_STATE" = "unknown" ] && FAULTS+=("drift $DRIFT_LINE")
if [ "$CH_AGREE" -eq 0 ]; then
    FAULTS+=("the three channels do not point at one binary")
fi
for c in "${CH_NAMES[@]}"; do
    t="${CH_TARGET["$c"]}"
    m="${CH_MARKER["$c"]}"
    if [ -z "$t" ]; then
        FAULTS+=("$c channel has no jcode link")
        continue
    fi
    if [ ! -e "$t" ]; then
        FAULTS+=("$c -> $(short_home "$t") does not exist on disk")
    fi
    # the marker must be the versions/<dir> NAME (version_binary_path resolves
    # versions/<marker>/jcode); a version string there silently falls through.
    if [ -n "$m" ] && [ "$(basename "$(dirname "$t")")" != "$m" ]; then
        FAULTS+=("$c marker '$m' != target dir '$(basename "$(dirname "$t")")'")
    fi
done
# Two builds alive at once: the newest process is the one the user just started,
# but an older one is still serving sessions. Say so instead of quietly picking
# one — a reader who sees a single version would not know the machine is mixed.
if [ "${#ALL_LIVE_PIDS[@]}" -gt 1 ]; then
    declare -A SEEN_VERSION=()
    for vp in "${ALL_LIVE_PIDS[@]}"; do
        v="$(timeout 2 "/proc/$vp/exe" --version 2>/dev/null | head -1 | sed -E 's/^jcode //; s/\(([0-9a-f]{9})[0-9a-f]+\)/(\1)/')"
        [ -n "$v" ] || continue
        SEEN_VERSION["$v"]="${SEEN_VERSION["$v"]:-}$vp "
    done
    if [ "${#SEEN_VERSION[@]}" -gt 1 ]; then
        mixed=""
        for v in "${!SEEN_VERSION[@]}"; do
            mixed="$mixed$v (pid ${SEEN_VERSION["$v"]% }); "
        done
        FAULTS+=("two builds are live at once: ${mixed%; }")
    fi
fi
if [ "${#LIVE_EXES[@]}" -gt 0 ] && [ "$CH_AGREE" -eq 1 ]; then
    # The live exe need not be the channel TARGET path: this fork deploys by
    # copying the versioned artifact to ~/.jcode/builds/custom and the user runs
    # that copy. A path mismatch alone is not a fault, so compare CONTENT —
    # same build is same bytes. Size first (cheap) then sha256, so the common
    # identical case still costs one stat per file when the sizes already differ.
    same_build() {
        local a="$1" b="$2"
        [ "$a" = "$b" ] && return 0
        [ -f "$a" ] && [ -f "$b" ] || return 1
        [ "$(stat -c '%s' "$a" 2>/dev/null)" = "$(stat -c '%s' "$b" 2>/dev/null)" ] || return 1
        [ "$(sha256sum "$a" 2>/dev/null | cut -d' ' -f1)" = "$(sha256sum "$b" 2>/dev/null | cut -d' ' -f1)" ]
    }
    live_match=0
    for e in "${LIVE_EXES[@]}"; do
        same_build "$e" "${CH_TARGETS[0]}" && live_match=1
    done
    [ "$live_match" -eq 1 ] || FAULTS+=("live exe is not the channel target (different bytes)")
fi
FAULT_LINE="none"
# a live process whose binary was deleted (rebuild-in-place) is an inconsistency
if [ "${#LIVE_EXE_BAD[@]}" -gt 0 ]; then
    for e in "${LIVE_EXE_BAD[@]}"; do
        FAULTS+=("live exe $(short_home "$e") is missing from disk")
    done
fi
if [ "${#LIVE_EXE_STALE[@]}" -gt 0 ]; then
    for s in "${LIVE_EXE_STALE[@]}"; do
        FAULTS+=("live pid ${s%% *} runs ${s#* } but its file was swapped on disk — restart loads the deployed build")
    done
fi
if [ "${#FAULTS[@]}" -gt 0 ]; then
    FAULT_LINE="$(printf '%s; ' "${FAULTS[@]}" | sed 's/; $//')"
fi

# --- facts: next actions, from docs/STATE.md §NEXT ---------------------------
# Each numbered item is collapsed to one line (the items wrap in the source);
# the first 3 items are used. Absent STATE.md is stated, never invented.
NEXT_LINES=()
STATE_FILE="$DOCS/STATE.md"
if [ -f "$STATE_FILE" ]; then
    mapfile -t NEXT_RAW < <(awk '
        /^## NEXT/ {p=1; next}
        p && /^## / {exit}
        p {print}
    ' "$STATE_FILE")
    cur=""
    for ln in "${NEXT_RAW[@]}"; do
        ln="${ln%$'\r'}"
        [ -n "${ln//[[:space:]]/}" ] || continue
        if [[ "$ln" =~ ^[[:space:]]*[0-9]+\. ]]; then
            [ -n "$cur" ] && NEXT_LINES+=("$cur")
            cur="$(printf '%s' "$ln" | sed -E 's/^[[:space:]]+//')"
        else
            cur="$cur $(printf '%s' "$ln" | sed -E 's/^[[:space:]]+//')"
        fi
        [ "${#NEXT_LINES[@]}" -ge 3 ] && break
    done
    [ -n "$cur" ] && [ "${#NEXT_LINES[@]}" -lt 3 ] && NEXT_LINES+=("$cur")
    # cap each action so one run-on item cannot blow the file budget
    capped=()
    for l in "${NEXT_LINES[@]}"; do
        l="$(printf '%s' "$l" | tr -s '[:space:]' ' ')"
        [ "${#l}" -gt 420 ] && l="${l:0:417}..."
        capped+=("$l")
    done
    NEXT_LINES=("${capped[@]}")
fi

# --- facts: cost of a real re-entry -----------------------------------------
# Tokens = chars/4 measured with wc -c (never estimated). REMAINING §0b only.
COST_NAMES=("STATE" "COMPACT" "POSITION" "INDEX")
COST_FILES=("$DOCS/STATE.md" "$DOCS/COMPACT.md" "$DOCS/POSITION.md" "$DOCS/INDEX.md")
COST_TOK=()
for f in "${COST_FILES[@]}"; do COST_TOK+=("$(tok_of "$f")"); done
R0B_TOK=0
REMAINING_LABEL='REMAINING §0b'
remaining_backlog_tok

# --- the docs map ------------------------------------------------------------
# One line per doc: path — read when <condition>. Existence is derived.
doc_line() { # relpath, condition, label(optional)
    local rel="$1" cond="$2" label="${3:-$1}"
    if [ -f "$DOCS/$(basename "$rel")" ]; then
        printf '  %s — read when %s\n' "$label" "$cond"
    else
        printf '  %s — (MISSING on disk; %s)\n' "$label" "$cond"
    fi
}

# --- render (called with the self token estimate; fixed point on its size) ---
render() {
    local self_tok="$1"
    local bl
    TOTAL_TOK=$(( self_tok + R0B_TOK ))
    for t in "${COST_TOK[@]}"; do TOTAL_TOK=$(( TOTAL_TOK + t )); done
    VERDICT="advisory: within target"
    if [ "$TOTAL_TOK" -gt "$BUDGET_TOK" ]; then
        VERDICT="advisory: over target"
    fi
    if [ "$TOTAL_TOK" -gt "$BUDGET_CEILING" ]; then
        VERDICT="advisory: over ceiling"
    fi

    printf '# ORIENT — jcode fork re-entry (GENERATED by scripts/gen_orient.sh; never hand-edit)\n'
    printf 'generated: %s by sync-wt/scripts/gen_orient.sh\n' "$(date -u +%Y-%m-%dT%H:%MZ)"
    printf 'where: cwd %s (holds docs/ and exec/); the repo is sync-wt/ inside it, so every\n' "$(short_home "$WORK")"
    printf '       command below is relative to that cwd. docs/ is NOT in the repo.\n'
    printf 'verify: (each line re-derives one fact; --check exits 0 current / 1 stale / 2 error)\n'
    vline() { printf '  %-54s # %s\n' "$1" "$2"; }
    vline "git -C sync-wt log -1 --format='%h %s'" 'tip'
    vline 'git -C sync-wt rev-list HEAD..origin/master --count' 'drift'
    vline 'git -C sync-wt status --short' 'tree (sync-wt repo, not docs/)'
    vline 'readlink -f ~/.jcode/builds/current/jcode' 'channel target'
    vline 'readlink -f ~/.jcode/builds/stable/jcode; readlink -f ~/.jcode/builds/shared-server/jcode' 'the other two channels'
    if [ -n "$VERIFY_PID" ]; then
        vline "readlink /proc/$VERIFY_PID/exe" 'live binary'
        vline "\$(readlink /proc/$VERIFY_PID/exe) --version | head -1" 'live binary version'
    else
        vline 'cat ~/.jcode/active_pids/* | sort -u' 'live pids'
    fi
    vline 'bash sync-wt/scripts/check_doc_freshness.sh | grep "re-entry cost"' 'the budget gate itself (chars/4 of these docs)'
    vline 'bash sync-wt/scripts/gen_orient.sh --check' 'is this file current?'
    printf 'position: branch %s @ %s\n' "$BRANCH" "$TIP"
    printf 'drift: %s\n' "$DRIFT_LINE"
    printf 'tree: %s\n' "$TREE_LINE"
    local bl
    for bl in "${BINARY_LINES[@]}"; do printf '%s\n' "$bl"; done
    printf '%s\n' "$CH_LINE"
    printf 'fault: %s\n' "$FAULT_LINE"
    if [ "${#NEXT_LINES[@]}" -eq 0 ]; then
        if [ -f "$STATE_FILE" ]; then
            printf 'next: (docs/STATE.md has no readable ## NEXT section)\n'
        else
            printf 'next: (no docs/STATE.md yet — M9 writes it)\n'
        fi
    else
        printf 'next:\n'
        for bl in "${NEXT_LINES[@]}"; do printf '  %s\n' "$bl"; done
    fi
    printf 're-entry: ORIENT -> STATE -> COMPACT -> one doc by trigger (order owned by docs/COMPACT.md)\n'
    printf 'cost: ORIENT %s + STATE %s + COMPACT %s + POSITION %s + INDEX %s + %s %s = %s tok (target %s, ceiling %s) %s\n' \
        "$(commas "$self_tok")" "$(commas "${COST_TOK[0]}")" "$(commas "${COST_TOK[1]}")" \
        "$(commas "${COST_TOK[2]}")" "$(commas "${COST_TOK[3]}")" "$REMAINING_LABEL" \
        "$(commas "$R0B_TOK")" \
        "$(commas "$TOTAL_TOK")" "$(commas "$BUDGET_TOK")" "$(commas "$BUDGET_CEILING")" "$VERDICT"
    local over="" j
    for j in 0 1 2 3; do
        if [ "${COST_TOK[$j]}" -gt "$PER_FILE_TOK" ]; then
            [ -n "$over" ] && over="$over, "
            over="$over${COST_NAMES[$j]} $(commas "${COST_TOK[$j]}")"
        fi
    done
    if [ -n "$over" ]; then
        printf 'cost-over: advisory over the %s/file target (ceiling %s): %s\n' "$(commas "$PER_FILE_TOK")" "$(commas "$SINGLE_CEILING")" "$over"
    fi
    printf 'docs: (read ONE, chosen by trigger; never the set, never HISTORY whole)\n'
    doc_line "docs/HANDOFF.md"   'you woke up cold and want the 20-line resume note before STATE'
    doc_line "docs/STATE.md"      'resuming after a compact or crash (goal, decisions, files, FAILED, next)'
    doc_line "docs/COMPACT.md"    'you need the entry order, the rules, the constraints block, the stop conditions'
    doc_line "docs/POSITION.md"   'you must check the prose behind a generated fact, or the constraints that must survive a compact'
    doc_line "docs/REMAINING.md"  'you are picking the next piece of work (its top section is the live backlog)'
    doc_line "docs/INDEX.md"      'you need to find a doc by topic or path'
    doc_line "docs/FEATURES.md"   'you are gating a feature flag or asking "does this fork do X"'
    doc_line "docs/DEV-GUIDE.md"  'you are about to build, test, bench, or run the harness'
    doc_line "docs/LIVE-STATE.md" 'you must know which lanes are running and where their reports are'
    printf '  HISTORY docs/EVOLUTION.md, docs/WAVE-LESSONS.md, docs/AUDIT-LOG.md, docs/history/, exec/** — tail -120 or grep -n only, never read whole\n'

    return 0
}

# --- fixed point on our own size (the cost line quotes it) -------------------
self_tok=0
for i in 1 2 3 4 5 6; do
    render "$self_tok" > "$TMPD/ORIENT.md" || exit 2
    bytes="$(wc -c < "$TMPD/ORIENT.md")"
    new_tok=$(( bytes / 4 ))
    [ "$new_tok" = "$self_tok" ] && break
    self_tok="$new_tok"
done
FINAL_BYTES="$(wc -c < "$TMPD/ORIENT.md")"
FINAL_LINES="$(wc -l < "$TMPD/ORIENT.md")"

# Safety: the file must respect its own contract. Refuse to write a violation.
if [ "$FINAL_LINES" -gt "$MAX_LINES" ] || [ "$FINAL_BYTES" -gt "$MAX_BYTES" ]; then
    echo "FAIL: generated ORIENT is $FINAL_LINES lines / $FINAL_BYTES bytes (limit $MAX_LINES / $MAX_BYTES)" >&2
    exit 2
fi

# --- modes -------------------------------------------------------------------
strip_volatile() { # drop the lines --check deliberately ignores
    # `cost:`'s ORIENT field and its total are functions of THIS file's own size,
    # which in turn contains the volatile `tree:` line — compare them and a dirty
    # tree fails the check forever. Everything else in the cost line (per-file doc
    # sizes, the verdict) is still compared.
    if [ "$STRICT" -eq 1 ]; then
        cat
    else
        grep -vE '^(generated|tree):' \
            | sed -E 's/^(cost: ORIENT )[0-9,]+/\1<self>/; s/ = [0-9,]+ tok/ = <total> tok/'
    fi
}

case "$MODE" in
    print)
        cat "$TMPD/ORIENT.md"
        ;;
    write)
        tmpfile="$DOCS/.ORIENT.md.$$"
        cp "$TMPD/ORIENT.md" "$tmpfile" || { echo "FAIL: cannot write $tmpfile" >&2; exit 2; }
        chmod 644 "$tmpfile"
        mv -f "$tmpfile" "$TARGET" || { echo "FAIL: cannot move into $TARGET" >&2; rm -f "$tmpfile"; exit 2; }
        echo "$TARGET"
        ;;
    check)
        if [ ! -f "$TARGET" ]; then
            echo "FAIL: $TARGET does not exist — run: bash sync-wt/scripts/gen_orient.sh"
            exit 1
        fi
        strip_volatile < "$TARGET"        > "$TMPD/on_disk"  || exit 2
        strip_volatile < "$TMPD/ORIENT.md" > "$TMPD/would_be" || exit 2
        if cmp -s "$TMPD/on_disk" "$TMPD/would_be"; then
            exit 0
        fi
        echo "FAIL: docs/ORIENT.md is not what the tree says it should be (regenerate it):"
        echo "      FIX: bash sync-wt/scripts/gen_orient.sh"
        echo "      first differences (on disk  vs  would be generated):"
        diff -u "$TMPD/on_disk" "$TMPD/would_be" 2>/dev/null | sed -n '3,14p' | sed 's/^/      /'
        exit 1
        ;;
esac
