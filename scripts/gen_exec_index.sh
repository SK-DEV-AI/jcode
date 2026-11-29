#!/usr/bin/env bash
# gen_exec_index.sh — one page that answers "which exec report is current?".
#
# WHY: exec/ holds every wave's reports (200+ dirs). Nothing said which one supersedes which, so a
# cold reader re-derived facts from superseded reports or guessed. This index is generated from what
# the reports already declare (YAML frontmatter: status + stale_after, plus the first heading), so it
# never becomes a second source of truth.
#
# Usage: scripts/gen_exec_index.sh [--check]
#   (no flag)  write exec/INDEX.md
#   --check    exit 1 if the file on disk is older than the newest indexed report
#
# Never hand-edit exec/INDEX.md. Fields come from the report, not from this script.

set -uo pipefail

WORK="${JCODE_WORK:-$HOME/session-root/work/jcode}"
EXEC="$WORK/exec"
OUT="$EXEC/INDEX.md"
MODE="${1:-write}"

[ -d "$EXEC" ] || { echo "no exec dir at $EXEC" >&2; exit 2; }

mapfile -t FILES < <(find "$EXEC" -mindepth 2 -maxdepth 3 \( -name 'REPORT.md' -o -name 'SUMMARY.md' \) -type f -print)

if [ "$MODE" = "--check" ]; then
    [ -f "$OUT" ] || { echo "MISSING $OUT"; exit 1; }
    out_mtime="$(stat -c %Y "$OUT")"
    newest=0
    for f in "${FILES[@]}"; do
        m="$(stat -c %Y "$f")"
        [ "$m" -gt "$newest" ] && newest="$m"
    done
    if [ "$newest" -gt "$out_mtime" ]; then
        echo "STALE $OUT (a report is newer than the index; re-run scripts/gen_exec_index.sh)"
        exit 1
    fi
    echo "OK $OUT is current"
    exit 0
fi

field() { # file, key -> first `key:` value in the frontmatter block
    sed -n '1,15p' "$1" | sed -n "s/^[[:space:]]*$2:[[:space:]]*//p" | head -1 | tr -d '"'
}

stale_after_of() { # file -> ISO date, from `stale_after:` or from `generated: {..., at: X}`
    local v; v="$(field "$1" stale_after)"
    if [ -z "$v" ] || [ "$v" = "null" ]; then
        v="$(sed -n '1,15p' "$1" | sed -n 's/.*at:[[:space:]]*\([0-9][0-9-]*\).*/\1/p' | head -1)"
    fi
    printf '%s' "$v"
}

title_of() { sed -n 's/^# //p' "$1" | head -1; }

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT

now_epoch="$(date -u +%s)"
for f in "${FILES[@]}"; do
    rel="${f#"$EXEC"/}"
    dir="${rel%/*}"
    mtime="$(stat -c %Y "$f")"
    day="$(date -u -d "@$mtime" +%Y-%m-%d)"
    status="$(field "$f" status)"; [ -z "$status" ] && status='(none)'
    sa="$(stale_after_of "$f")"
    flag=''
    if [ -n "$sa" ]; then
        sa_epoch="$(date -u -d "${sa%%T*}" +%s 2>/dev/null || echo 0)"
        [ "$sa_epoch" -gt 0 ] && [ "$sa_epoch" -lt "$now_epoch" ] && flag='STALE'
    fi
    title="$(title_of "$f")"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$mtime" "$day" "$dir" "$status" "$flag" "$title" >> "$tmp"
done

count="$(wc -l < "$tmp")"
{
    printf '# EXEC INDEX — every REPORT/SUMMARY, newest first (GENERATED; never hand-edit)\n'
    printf 'generated: %s by sync-wt/scripts/gen_exec_index.sh\n' "$(date -u +%Y-%m-%dT%H:%MZ)"
    printf 'covers: %s files under exec/ (REPORT.md + SUMMARY.md, depth 2-3)\n\n' "$count"
    printf '**How to read this.** `STALE` in the flag column means the report declared a `stale_after`\n'
    printf 'that has passed: still evidence of what was true then, never evidence of what is true now.\n'
    printf 'A newer report in the same dir supersedes an older one by construction.\n'
    printf 'Regenerate with `scripts/gen_exec_index.sh`; `--check` exits 1 when a report is newer than this file.\n\n'
    printf '| date | report | status | flag | title |\n|---|---|---|---|---|\n'
    sort -rn "$tmp" | cut -f2,3,4,5,6 | awk -F'\t' '{
        title=$5; gsub(/\|/,"\\\\|",title);
        printf "| %s | `%s` | %s | %s | %s |\n", $1, $2, $3, ($4==""?"-":$4), title
    }'
} > "$OUT.tmp"

mv "$OUT.tmp" "$OUT"
echo "wrote $OUT ($count reports)"
