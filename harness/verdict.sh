#!/bin/bash
# verdict.sh — the harness's scoring helpers, kept in one place so they can be
# tested without running a 300-second acceptance run.
#
# Sourced by harness/run.sh; exercised by harness/verdict-selftest.sh.
#
# The rule this file exists to enforce: a category's PASS must carry the sample
# that supports it. `gate_verdict` downgrades a floor-clearing point estimate to
# INCONCLUSIVE when the Wilson lower bound (harness/wilson.py) is below the
# floor, so no console line can claim a floor that its n cannot support.

# ---------------------------------------------------------------------------
# Per-fixture grading against the bench's per-query sidecar.
# ---------------------------------------------------------------------------

# build_qmap <sidecar.jsonl> <out.json> <recall-key>
# Turns the sidecar into qid -> per-query recall at that cutoff. A missing
# sidecar yields an empty map: no grades, which every caller must report as
# "no evidence" rather than as zeros.
build_qmap() {
    python3 - "$1" "$2" "$3" <<'PYEOF'
import json, os, sys
side, out, key = sys.argv[1], sys.argv[2], sys.argv[3]
m = {}
if os.path.exists(side):
    with open(side, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            m[row["qid"]] = row.get(key)
json.dump(m, open(out, "w", encoding="utf-8"))
PYEOF
}

# q_ok <qmap> <qid> -> 1 when this fixture's gold was fully retrieved.
# Ungraded reads as 0 here because the LEDGER wants a boolean per row; use
# q_state when the distinction matters (all statistics do).
q_ok() {
    python3 - "$1" "$2" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
v = m.get(sys.argv[2])
print("1" if v is not None and v >= 1.0 else "0")
PYEOF
}

# q_state <qmap> <qid> -> 1 | 0 | (empty = ungraded)
q_state() {
    python3 - "$1" "$2" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
v = m.get(sys.argv[2])
if v is None:
    print("")
else:
    print("1" if v >= 1.0 else "0")
PYEOF
}

# ---------------------------------------------------------------------------
# Interval + verdict.
# ---------------------------------------------------------------------------

# wilson_json <successes> <n> <floor> -> one JSON object, or empty when n = 0
# (a category with no graded fixture has no rate; inventing 0/0 as 0.0 would
# turn a missing measurement into a failure).
wilson_json() {
    [ "${2:-0}" -gt 0 ] || { printf ''; return 0; }
    python3 "$HARNESS_DIR/wilson.py" "$1" "$2" "$3"
}

# wilson_field <json> <field>
wilson_field() {
    printf '%s' "$1" | python3 -c "import json,sys; print(json.load(sys.stdin)['$2'])"
}

# wilson_line <json> -> "p=0.935 n=31 [0.793,0.982] conf=UNSUPPORTED vs 0.80"
# The floor is printed WITH the interval because the console line already shows a
# different number beside it (C1's baseline floor 0.85 is the bar to BEAT; the
# 0.80 absolute floor is what the interval is tested against). Two unexplained
# floors on one line is exactly how a reader concludes the wrong thing.
wilson_line() {
    printf '%s' "$1" | python3 -c "import json,sys; d=json.load(sys.stdin); print('p=%.3f n=%d [%.3f,%.3f] conf=%s vs %.2f' % (d['p'], d['n'], d['lower'], d['upper'], d['confidence'], d['floor']))"
}

# gate_verdict <PASS|FAIL> <SUPPORTED|UNSUPPORTED|FAIL|NO-EVIDENCE>
# FAIL is never rescued by an interval; a floor-clearing estimate that its own
# sample cannot support becomes INCONCLUSIVE, never PASS.
gate_verdict() {
    local res="$1" conf="$2"
    if [ "$res" = "PASS" ] && [ "$conf" != "SUPPORTED" ]; then
        printf 'INCONCLUSIVE'
        return 0
    fi
    printf '%s' "$res"
}

# exit_for <C1> <C2> <C3> <C4> -> 0 all PASS, 1 any FAIL, 4 otherwise
# 4 exists so "the corpus is too small to tell" is not silently rendered as
# either green (a lie) or red (a regression that did not happen).
exit_for() {
    local v
    for v in "$@"; do
        [ "$v" = "PASS" ] || break
    done
    if [ "${v:-}" = "PASS" ]; then
        printf '0'
        return 0
    fi
    for v in "$@"; do
        if [ "$v" = "FAIL" ]; then
            printf '1'
            return 0
        fi
    done
    printf '4'
}
