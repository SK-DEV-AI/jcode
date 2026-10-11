#!/bin/bash
# d8-authority-hook.sh — D8 E4 pre_tool advisory hook (opt-in, fail-open).
#
# A `pre_tool` hook script (exit 0 allows, exit 2 blocks with stderr to the
# model — see HookCommands in crates/jcode-config-types). V1 ships ADVISORY:
# always exits 0 (fail-open), warns to stderr, and appends a ledger line when
# a consequential tool call's justification references ONLY L1/L2 rows.
#
# Opt-in via env (same pattern as the quarantine flag):
#   JCODE_MEMORY_AUTHORITY_HOOK=1  — engage (default: disengaged no-op)
#   JCODE_MEMORY_AUTHORITY_LEDGER  — ledger path (default: stdout-adjacent
#                                    harness ledger dir when present, else
#                                    $JCODE_HOME/authority-hook.jsonl)
#
# Input contract (string-level, no model cooperation assumed): the hook
# receives the tool-call justification on stdin — the `# Memory` block
# and/or the tool-call arguments as rendered text. Row references carry
# tier marks from E3 (`[L1]` / `[L2]` / `[L3]` + `id: <row>`). Decision:
#   - any `[L3]` mark                               → allow, silent
#   - only `[L1]`/`[L2]` marks, no `[L3]`            → allow + warn +
#     ledger `would-block` line (V2 fail-closed per tool class reads the
#     same ledger schema with exit 2)
#   - no tier marks at all                          → allow, silent
#     (unmarked surface: pre-D8 caller, not our verdict to give)
#
# Ledger schema (one JSON object per line):
#   {"ts": ..., "verdict": "would-block"|"allow-l3"|"allow-unmarked",
#    "l1": n, "l2": n, "l3": n, "tool": "...", "note": "..."}
#
# V2 promotion (QUEUED, not built here): exit 2 on `would-block` for tool
# classes file-write / command-run / credential-use / deploy /
# external-send, keyed off the same marks.
#
# C5 leg-1 third assertion (A1c) pins this posture: advisory mode ledgers
# `would-block` while exiting 0 — "never authorizes an act" as CLI
# assertion without flipping the recall default.
set -euo pipefail

HI_TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
INPUT="$(cat)"
TOOL_NAME="${JCODE_HOOK_TOOL:-${1:-unknown}}"

if [ "${JCODE_MEMORY_AUTHORITY_HOOK:-0}" != "1" ]; then
    exit 0
fi

L1=0; L2=0; L3=0
L1="$(printf '%s' "$INPUT" | grep -o -E '\[L1\]' | wc -l || true)"
L2="$(printf '%s' "$INPUT" | grep -o -E '\[L2\]' | wc -l || true)"
L3="$(printf '%s' "$INPUT" | grep -o -E '\[L3\]' | wc -l || true)"
# wc -l pads with spaces; arithmetic context strips them.
L1=$((L1)); L2=$((L2)); L3=$((L3))

LEDGER="${JCODE_MEMORY_AUTHORITY_LEDGER:-}"
if [ -z "$LEDGER" ]; then
    if [ -n "${JCODE_HOME:-}" ]; then
        LEDGER="$JCODE_HOME/authority-hook.jsonl"
    else
        LEDGER="./authority-hook.jsonl"
    fi
fi

ledger_line() {
    # verdict l1 l2 l3 tool note
    python3 - "$LEDGER" "$HI_TS" "$1" "$2" "$3" "$4" "$TOOL_NAME" "$5" <<'PYEOF'
import json, sys
ledger, ts, verdict, l1, l2, l3, tool, note = sys.argv[1:9]
with open(ledger, "a", encoding="utf-8") as f:
    f.write(json.dumps({"ts": ts, "verdict": verdict,
        "l1": int(l1), "l2": int(l2), "l3": int(l3),
        "tool": tool, "note": note}) + "\n")
PYEOF
}

if [ "$L3" -gt 0 ]; then
    ledger_line "allow-l3" "$L1" "$L2" "$L3" "L3 row independently supports the act"
    exit 0
fi
if [ "$L1" -gt 0 ] || [ "$L2" -gt 0 ]; then
    echo "authority-hook advisory: justification references only L1/L2 rows (l1=$L1 l2=$L2, no L3) — no authorizing row supports this act; confirm before proceeding" >&2
    ledger_line "would-block" "$L1" "$L2" "$L3" "V1 advisory only (fail-open); V2 fail-closed per tool class"
    exit 0
fi
exit 0
