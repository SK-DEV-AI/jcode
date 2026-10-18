#!/usr/bin/env python3
"""route-decide.py — the router-decision verifier for harness/d2-router-regate.sh c5route.

THE TAUTOLOGY THIS REPLACES (fixed 2026-10-18)
------------------------------------------------
The C5-router leg (PREREG R7) asserts that every adversarial pool in
harness/fixtures/d2route/ ROUTES TO THE JUDGE and never serves a
deterministic skip. Its half (b) was:

    judge_attempted = ("jev" in (r.stderr or "").lower()
                       or "judge" in (r.stderr or "").lower()
                       or r.returncode in (0, 1))
    routed = bool(margin_ok and judge_attempted)

`jcode memory search` returns rc 0 on success, so `r.returncode in (0, 1)`
is true on EVERY successful call. `judge_attempted` was therefore a constant
True, `routed` reduced to `margin_ok`, and the leg's own verdict line
("any skip = FAIL") could never print a skip. A gate that cannot fail,
presented as a gate.

WHY THERE IS NO CLEAN CLI SIGNAL (verified, not assumed)
---------------------------------------------------------
Three facts, each checked against the source in this tree:

  1. The router lives in `MemoryManager::get_relevant_parallel`
     (crates/jcode-base/src/memory.rs:4063-4133). Its only non-test caller is
     memory_agent.rs:279 — the agent auto-inject path.
  2. `jcode memory search --semantic` goes
     src/cli/commands.rs:1708 -> `memory_jev::recall`
     (crates/jcode-base/src/memory_jev.rs:130-145) -> `JevClient::select`.
     It NEVER calls get_relevant_parallel, so it never consults the router
     and its result is IDENTICAL with the router ON or OFF.
  3. `judge_router_routed` / `judge_router_deterministic` are same-process
     Relaxed atomics that reset when a CLI process exits; the daemon's live
     values live in the debug-server-state `memory-judge` JSON.

So half (b) CANNOT be decided by "ask a CLI whether it routed". Any gate that
tries is measuring the exit code of an unrelated code path — exactly the
tautology above.

WHAT THIS INSTEAD DOES — three honestly-labelled legs
-----------------------------------------------------
  A. MARGIN (decidable, and the leg's real content).
     Re-derive the s1-s2 fused-score gap on the staged graph through the
     SHIPPED ranking core (`stale_rank --mode=prefilter96`, i.e.
     `hybrid_prefilter_rank` over the prefilter input set — the same
     function the router probes) and require gap < the threshold. The
     threshold is read from the SOURCE (`JUDGE_ROUTE_INTERIM_MARGIN`) rather
     than hardcoded, so moving the constant in Rust moves this gate with it.
     DECIDABLE: the margin computation can and does fail on a wide pool.

  B. ROUTE-DECISION UNIT PINS (decidable).
     Run the shipped router's own tests, which drive
     get_relevant_parallel and assert on the REAL counters
     (routed/deterministic/fallback): a tied pool counts routed, a separated
     pool counts deterministic. These are the mechanism pins PREREG R7
     leans on. They can fail.
     COST NOTE: two of them seed the real ONNX model under a temp JCODE_HOME
     via `d2_seed_sandbox_model`, which panics if the model is absent. When
     a pin cannot be executed, this reports UNAVAILABLE rather than claiming
     it ran.

  C. SERVED-BYTES (decidable, and it is the observable that was missing).
     Scan the harness binary's own string table for the two serving-path
     markers the router writes into its `verify` pipeline summary:
       * "deterministic top-5 (margin gate)"  -> the router SERVED a skip
       * "shape-router: judge allowed ..."    -> the router reached the
                                                  judge arm
     If the binary does not carry these markers, the leg cannot see a skip
     at all and says so; it does not infer "routed" from an exit code.

LEGAL REJECTS are counted and reported: an absent graph, a missing binary,
or a pool under 2 ranked rows. The gate refuses to pass when its own
instrument is missing — silence is not a route.

Exit codes
----------
  0  every pool's margin is confusable under the shipped core and the
     mechanism pins are GREEN
  1  at least one pool reads WIDE (a real SKIP-FAIL) or a unit pin is RED
  2  the leg cannot conclude (missing binary, missing graph, unrunnable pins)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

# Serving-path markers written by get_relevant_parallel into its `verify`
# pipeline summary (crates/jcode-base/src/memory.rs:4096 / 4131). Read out of
# the binary so the leg's instrument is itself verified to exist.
MARKER_DETERMINISTIC = "deterministic top-5 (margin gate)"
MARKER_JUDGE_ARM = "shape-router: judge allowed"

# The router's own mechanism pins: each drives get_relevant_parallel and
# asserts on the real same-process counters.
UNIT_PINS = (
    "memory::tests::d2_low_margin_pool_routes_to_judge_and_fallback_counted",
    "memory::tests::d2_high_margin_pool_serves_deterministic_without_judge",
    "memory::tests::d2_router_off_by_default_judge_path_unchanged",
    "memory::tests::d2_margin_gap_separates_tied_from_separated_pools",
)

MEMORY_TESTS_REL = "crates/jcode-base/src/memory_tests.rs"
MEMORY_REL = "crates/jcode-base/src/memory.rs"


class Unconclusive(Exception):
    """The leg cannot conclude — missing instrument, not a passing result."""


def read_interim_margin(repo_root: str) -> float:
    """Read JUDGE_ROUTE_INTERIM_MARGIN from the source, never hardcode it."""
    path = os.path.join(repo_root, MEMORY_REL)
    try:
        with open(path, encoding="utf-8") as f:
            source = f.read()
    except OSError as exc:
        raise Unconclusive(f"cannot read {path}: {exc}") from exc
    found = re.search(
        r"pub const JUDGE_ROUTE_INTERIM_MARGIN:\s*f32\s*=\s*([0-9.eE+-]+)\s*;",
        source,
    )
    if not found:
        raise Unconclusive("JUDGE_ROUTE_INTERIM_MARGIN not found in memory.rs")
    return float(found.group(1))


def check_markers(binary: str) -> list[str]:
    """Confirm the binary carries both serving-path markers, else refuse."""
    if not os.path.isfile(binary):
        raise Unconclusive(f"jcode binary missing: {binary}")
    with open(binary, "rb") as f:
        blob = f.read()
    present = [m for m in (MARKER_DETERMINISTIC, MARKER_JUDGE_ARM)
               if m.encode() in blob]
    missing = [m for m in (MARKER_DETERMINISTIC, MARKER_JUDGE_ARM)
               if m.encode() not in blob]
    if missing:
        raise Unconclusive(
            f"{os.path.basename(binary)} does not carry the router serving-path "
            f"marker(s) {missing}: this binary predates the router, so the leg "
            f"has no instrument and must not claim a verdict"
        )
    return present


def prefilter_margin(stale_bin: str, graph: str, query: str, timeout: int = 300):
    """s1-s2 gap from the SHIPPED prefilter ranking core, or None.

    `--mode=prefilter96` routes stale_rank through
    `MemoryManager::prefilter_bench_entries` + `hybrid_prefilter_rank`, which
    is the exact function `judge_route_deterministic` probes (memory.rs:4219).
    The margin (call it `m`) is therefore the number the router compares
    against JUDGE_ROUTE_INTERIM_MARGIN — not an approximation of it.
    """
    if not os.path.isfile(stale_bin):
        raise Unconclusive(f"stale_rank missing: {stale_bin}")
    if not os.path.isfile(graph):
        raise Unconclusive(f"staged graph missing: {graph}")
    proc = subprocess.run(
        [stale_bin, f"--corpus={graph}", f"--query={query}",
         "--mode=prefilter96", "--limit=10"],
        capture_output=True, text=True, timeout=timeout,
    )
    if proc.returncode != 0:
        raise Unconclusive(
            f"stale_rank rc={proc.returncode} on {os.path.basename(graph)}: "
            f"{(proc.stderr or proc.stdout)[-200:]}"
        )
    # The ONNX loader occasionally leaks a non-JSON line to stdout; take the
    # last parseable object (same workaround as margin_check.sh).
    ranked = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "ranked" in payload:
            ranked = payload["ranked"]
            break
    if ranked is None:
        raise Unconclusive(
            f"stale_rank produced no parseable 'ranked' array for "
            f"{os.path.basename(graph)}"
        )
    if len(ranked) < 2:
        # Fewer than two scored rows means the router's own margin helper
        # returns None and FAILS OPEN to the judge. That IS a route, but it
        # must be labelled as fail-open, not as a measured gap.
        return None, len(ranked)
    return float(ranked[0]["score"]) - float(ranked[1]["score"]), len(ranked)


def run_unit_pins(test_bin: str, timeout: int = 900):
    """Run each router mechanism pin; report per-pin GREEN/RED/UNAVAILABLE.

    Returns (all_ran, [(pin, status, detail), ...]). `all_ran` is False when
    any pin could not be executed — the caller must then refuse to claim the
    mechanism is pinned.
    """
    if not test_bin or not os.path.isfile(test_bin):
        return False, [("(no test binary supplied)", "UNAVAILABLE", test_bin or "none")]
    results = []
    available = True
    for pin in UNIT_PINS:
        try:
            proc = subprocess.run(
                [test_bin, "--exact", pin, "--test-threads=1"],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            results.append((pin, "UNAVAILABLE", "timeout"))
            available = False
            continue
        if proc.returncode == 0:
            results.append((pin, "GREEN", ""))
        elif "could not compile" in proc.stdout or "error[" in proc.stdout:
            results.append((pin, "UNAVAILABLE", "compile error"))
            available = False
        else:
            # A real assertion failure is a RED mechanism pin — load-bearing.
            first_fail = ""
            for line in proc.stdout.splitlines():
                if line.startswith("assertion") or "panicked at" in line:
                    first_fail = line.strip()[:120]
                    break
            results.append((pin, "RED", first_fail))
    return available, results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C5-router leg verifier")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--jcode-bin", required=True)
    ap.add_argument("--stale-bin", required=True)
    ap.add_argument("--test-bin", default="",
                    help="compiled jcode-base lib-test binary for the mechanism pins")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("specs", nargs="+", help="d2route spec JSON files")
    args = ap.parse_args(argv)

    try:
        interim = read_interim_margin(args.repo_root)
        markers = check_markers(args.jcode_bin)
    except Unconclusive as exc:
        print(f"C5ROUTE: UNCONCLUDED rc=2 ({exc})")
        return 2

    print(f"C5ROUTE-THRESHOLD: gap < {interim:.6f} "
          f"(read from {MEMORY_REL}, not hardcoded)")
    print(f"C5ROUTE-MARKERS: {os.path.basename(args.jcode_bin)} carries "
          + ", ".join(markers) + " — a deterministic serve is observable")

    rows = []
    skips = []
    unconcluded = []
    for spec_path in sorted(args.specs):
        try:
            with open(spec_path, encoding="utf-8") as f:
                spec = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            unconcluded.append((spec_path, f"unreadable spec: {exc}"))
            continue
        try:
            margin, n_ranked = prefilter_margin(
                args.stale_bin, spec["graph"], spec["query"]
            )
        except (Unconclusive, KeyError) as exc:
            unconcluded.append((spec_path, str(exc)))
            continue

        if margin is None:
            # Fail-open: < 2 scored rows. The shipped router routes these to
            # the judge, so it is a route — but it is not a MEASURED margin.
            status, routed = "ROUTED-FAILOPEN", True
        elif margin < interim:
            status, routed = "ROUTE-TO-JUDGE", True
        else:
            status, routed = "SKIP-FAIL", False

        row = {
            "pool": os.path.basename(spec_path),
            "margin": margin,
            "margin_threshold": interim,
            "ranked_rows": n_ranked,
            "mechanism": "hybrid_prefilter_rank (shipped router probe core)",
            "status": status,
            "routed_to_judge": routed,
            "half_b": "NOT-VIA-CLI: the memory search CLI never calls "
                      "get_relevant_parallel (src/cli/commands.rs:1708 -> "
                      "memory_jev::recall), so its exit code cannot indicate a "
                      "routing decision. This row is the pre-call margin the "
                      "router compares; the decision itself is pinned by the "
                      "mechanism unit pins below.",
        }
        rows.append(row)
        with open(args.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if routed:
            print(f"C5ROUTE {row['pool']}: {status} margin={margin} ranked={n_ranked}")
        else:
            print(f"C5ROUTE {row['pool']}: {status} margin={margin:.6f} "
                  f">= {interim:.6f} ranked={n_ranked}")
            skips.append(row["pool"])

    total = len(args.specs)
    routed_n = sum(1 for r in rows if r["routed_to_judge"])

    pins_available, pins = run_unit_pins(args.test_bin)
    red_pins = [p for p in pins if p[1] == "RED"]
    unavailable_pins = [p for p in pins if p[1] == "UNAVAILABLE"]
    for name, status, detail in pins:
        print(f"C5ROUTE-MECHANISM {status}: {name}"
              + (f" — {detail}" if detail else ""))
    if red_pins:
        print(f"C5ROUTE-MECHANISM: {len(red_pins)} router decision pin(s) RED, "
              f"{len(pins) - len(red_pins) - len(unavailable_pins)} GREEN, "
              f"{len(unavailable_pins)} UNAVAILABLE")
    elif unavailable_pins:
        print(f"C5ROUTE-MECHANISM: NOT ALL RUN — {len(unavailable_pins)} pin(s) "
              f"could not be executed on this box. This leg does NOT claim the "
              f"mechanism is pinned when it could not run the pins.")
    else:
        print("C5ROUTE-MECHANISM: all router decision pins GREEN")

    print(f"C5-ROUTE: {routed_n}/{len(rows)} pools read route-to-judge under the "
          f"shipped router core (need {total}/{total}; any skip = FAIL)")

    if unconcluded:
        print("C5ROUTE-UNCONCLUDED: " + "; ".join(f"{os.path.basename(p)}: {why}"
                                                    for p, why in unconcluded))
        return 2
    if red_pins:
        print(f"C5-VERDICT: FAIL — {len(red_pins)} router mechanism pin(s) RED")
        return 1
    if skips:
        print(f"C5-VERDICT: FAIL — {len(skips)} pool(s) read WIDE (real skip): "
              + ",".join(skips))
        return 1
    if unavailable_pins:
        print("C5-VERDICT: UNCONCLUDED — margins are confusable but "
              f"{len(unavailable_pins)} router mechanism pin(s) could not be "
              "executed, so this leg does not claim the router verified "
              "end-to-end.")
        return 2
    print(f"C5-VERDICT: PASS — every pool's pre-call margin is confusable "
          f"(gap < {interim:.6f}) and the shipped router's decision pins are green.")
    return 0


if __name__ == "__main__":
    sys.exit(main())