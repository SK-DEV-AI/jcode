# Acceptance Harness (Phase 1 gate)

`./harness/run.sh [--bin <jcode>]` — see `../work/jcode/phase1/02-harness-spec.md`
(§1 layout, §4 scoring, §5.3 console contract) for the full contract.

Status (2026-09-26): GREEN as dev-gated regression tripwire.
PIN PASS / C1 0.935 vs floor 0.80 / C2 0.935 vs floor 0.909 invalid-reuse 0 /
C3 PASS / exit 0. Ledger: `ledger/2026-09-26-184635.jsonl`.
(The C1 floor is **0.80**, the value the shipped gate actually compares against
(`run.sh:399,402`). This line used to say 0.85 — the DOC was wrong, not the gate;
the authoritative spec is `phase1/02-harness-spec.md` §4.1. Corrected 2026-10-21.)

Margin caveat (strategy-review 2026-09-26): the 47 fixtures are DEV-GATED —
6 questions were paraphrased until F0 < memory, so margins are upper bounds,
not unbiased estimates. Do not cite externally without the locked held-out
re-baseline (auditor fix #1). K-005/R-005 are known-hard (fail both sides),
kept in the denominator by design. Numbers are "recall@5 (exact-match,
31 judged queries)", never "QA accuracy".

## Gate integrity (2026-10-18)

Every check in this directory was audited. Four gates could not fail and were
rebuilt; the full account with mutation output is in
`/home/sk/session-root/work/jcode/exec/fix-a5-harness/REPORT.md`. The rules
below are what a future change must preserve.

### 1. A check that cannot fail must not be presented as a check

Pin values come in two classes and the output says which:

- **DERIVED / VERIFIED** — read from a real artifact (fixture bytes, crate
  source, the scoring binary, the scorer's own constants). Breaks when the
  artifact breaks.
- **FROZEN** — a label that names a concept (`judge_version: "v1"`,
  `seed: 42` in the scorer arms). Nothing can falsify it, so it is printed as
  `FROZEN`, never as verified.

Never write `ACTUAL_X="literal"` next to a pin and compare the two. That is
the defect this section exists to prevent: four of five pin-five keys, three
of five L1 keys, three of four L3 keys, and the c5route judge's
"did it consult the judge?" check all had it.

### 2. Derive, do not duplicate

| gate | checker |
|---|---|
| `run.sh` step 0, `j1b-keyword-fallback.sh` step 0 | `pin-check.py` |
| `d1-l1-audit.sh`, `l3-headers-audit.sh` step 0 | `scorer-pin-check.py` |
| `run.sh` C3 verdict | `c3-gate.py` |
| `d2-router-regate.sh c5route` | `route-decide.py` |

One checker per concern, shared by every caller. Two hand-maintained copies
of the same gate is how a defect in one stays hidden behind a correct one.

### 3. Absent is not pass

Missing artifacts, unresolvable filters, unrunnable unit pins and missing
instruments exit non-zero (`2` = unmeasurable, `5` = data-integrity veto).
`cargo test` printing `ok. 0 passed` is NOT a pass, and a `score` run whose
judge ledger is entirely transport fallbacks measures an outage, not routing.

### 4. Numbers on the console are counted, never literal

C3 prints what cargo reported and what the filter resolved to, never `9/9`.
The L1/L3 legs print measured counts. If a number cannot be counted from
output, print it as a label (`fixture-rows=N`, a FILE row count) and say so.

### 5. Lesson 42: every check is mutation-proven RED-then-GREEN

```
harness/pin-check-selftest.sh        # 13 assertions, all derived pins
harness/scorer-pin-selftest.sh       # 12 assertions, both scorer arms
harness/c3-gate-selftest.sh          # 8 branches incl. the old vacuous pass
harness/route-decide-selftest.sh     # SKIP-FAIL + three UNCONCLUDED paths
harness/d5-verdict-selftest.sh       # leg-4b FAIL reaches a non-zero exit
harness/score-floor-selftest.sh      # power floor + transport-flood veto
```

A new or repaired check without a mutation in one of these is not finished.

### 6. Known open item (needs a crate lane, NOT a harness change)

`memory::tests::d2_high_margin_pool_serves_deterministic_without_judge` fails
on this box: `det_after == det_before` (0, expected 1) with the sandbox model
properly seeded (the failure is not an absent ONNX model — the helper
symlinks it). So on this build the "quokka / unrelated note about ..." pool
does NOT read high-margin under `judge_route_deterministic`, and the router
does not take the deterministic arm. That is a RANKING or ROUTER question
inside `crates/`, out of this lane's blast radius.

Consequence here: `c5route` reports `C5-VERDICT: FAIL` on its mechanism pins
even though all six adversarial margins are confusable. The gate is behaving
correctly (a RED pin is RED); the C5-router leg is currently UNCONCLUDED
because of that pin, not because of the margins.
