#!/usr/bin/env python3
"""c3-gate.py — the C3 verdict for harness/run.sh, in one testable place.

GATE INTEGRITY (fixed 2026-10-18)
---------------------------------
The C3 gate used to be:

    C3_OUT="$(cargo test -p jcode-base --lib harness_compaction 2>&1 || true)"
    if printf '%s' "$C3_OUT" | grep -q "test result: ok"; then
        C3_RES="PASS"; FID="9/9"; ABS="3/3"

Two defects, both fatal to the gate's meaning:

  1. VACUOUS PASS. `cargo test` with a filter that matches ZERO tests still
     prints `test result: ok. 0 passed; 0 failed; ...`. The grep therefore
     matched on a run that tested nothing, and a renamed or deleted
     `harness_compaction_protected_and_cue_ref` left the gate green.

  2. INVENTED NUMBERS. `FID="9/9"` and `ABS="3/3"` were literals on the PASS
     branch, counted from nowhere. The console read
     `C3: PASS fidelity=9/9 abstention=3/3`, which reads as "12 assertions
     were checked". Nothing counted them. (For the record the real filter
     resolves to exactly ONE test.)

The verdict is now decidable in both directions:

  * The filter is resolved FIRST with `--list`. A filter matching nothing is
    NOT a pass — run.sh must treat it as MALFORMED.
  * PASS requires cargo's `ok` AND passed > 0 AND failed == 0.
  * Every printed number is parsed out of cargo's own output. Nothing is a
    literal. run.sh prints `fixture-rows=` separately, which is a fixture
    FILE row count, not an assertion count.

Exit codes
----------
  0  PASS  (>= 1 test resolved, >= 1 passed, 0 failed, cargo said ok)
  1  FAIL  (tests ran and at least one failed)
  2  UNDECIDABLE (filter resolved to 0 tests, or cargo never printed a
     result line) — run.sh turns this into MALFORMED, never into a pass

Usage:
    harness/c3-gate.py --run-output <file> --list-output <file> [--filter NAME]
Prints a single `C3-VERDICT:` line of key=value pairs plus one human line.
"""

from __future__ import annotations

import argparse
import re
import sys

# `test result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 2190 filtered out`
RESULT_RE = re.compile(
    r"test result:\s*(?P<status>ok|FAILED)\.\s+"
    r"(?P<passed>\d+)\s+passed;\s+(?P<failed>\d+)\s+failed;",
    re.IGNORECASE,
)


def parse_run_output(text: str) -> dict | None:
    matches = RESULT_RE.findall(text)
    if not matches:
        return None
    status, passed, failed = matches[-1]
    return {"status": status.lower(), "passed": int(passed), "failed": int(failed)}


def parse_list_output(text: str) -> int:
    """How many tests the filter resolved to, per cargo's --list output."""
    return sum(1 for line in text.splitlines() if line.rstrip().endswith(": test"))


def verdict(run_output: str, list_output: str) -> tuple[str, int, dict]:
    listed = parse_list_output(list_output)
    ran = parse_run_output(run_output)
    info = {"resolved": listed, "passed": None, "failed": None, "status": None}

    if ran is None:
        info["reason"] = "cargo printed no 'test result:' line"
        return "UNDECIDABLE", 2, info
    info["passed"] = ran["passed"]
    info["failed"] = ran["failed"]
    info["status"] = ran["status"]

    if listed == 0:
        info["reason"] = (
            f"the filter resolved to 0 tests (run.sh will report MALFORMED; "
            f"a 0-test 'ok' is NOT a pass)"
        )
        return "UNDECIDABLE", 2, info
    if ran["status"] != "ok":
        return "FAIL", 1, info
    if ran["failed"] > 0:
        return "FAIL", 1, info
    if ran["passed"] == 0:
        info["reason"] = "0 passed with tests resolved: refusing to call it a pass"
        return "UNDECIDABLE", 2, info
    return "PASS", 0, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="harness C3 verdict")
    ap.add_argument("--run-output", required=True,
                    help="file holding cargo test stdout+stderr")
    ap.add_argument("--list-output", required=True,
                    help="file holding cargo test -- --list stdout")
    ap.add_argument("--filter", default="", help="the cargo filter string, for the message")
    args = ap.parse_args(argv)

    run_text = _read(args.run_output)
    list_text = _read(args.list_output)

    result, code, info = verdict(run_text, list_text)
    fields = [
        ("verdict", result),
        ("resolved", str(info["resolved"])),
        ("passed", "none" if info["passed"] is None else str(info["passed"])),
        ("failed", "none" if info["failed"] is None else str(info["failed"])),
        ("status", info["status"] or "none"),
        ("filter", args.filter or "none"),
    ]
    if "reason" in info:
        fields.append(("reason", info["reason"]))
    print("C3-VERDICT: " + " ".join(f"{k}={v}" for k, v in fields))
    if result == "PASS":
        print(f"C3: PASS passed={info['passed']} failed=0 filter-resolved={info['resolved']}")
    elif result == "FAIL":
        print(f"C3: FAIL passed={info['passed']} failed={info['failed']} "
              f"filter-resolved={info['resolved']}")
    else:
        print(f"C3: UNDECIDABLE ({info.get('reason', 'cannot conclude')})")
    return code


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


if __name__ == "__main__":
    sys.exit(main())