#!/usr/bin/env python3
"""Wilson score interval for a pass rate, plus the harness's confidence verdict.

WHY THIS EXISTS
---------------
The harness used to decide PASS from the point estimate alone: C4 at 6 of 6
fixtures (p = 1.000) printed PASS against a 0.80 floor, and C1 at 29 of 31
(p = 0.935) printed PASS against the same floor. Neither claim survives its own
sample size: the 95% Wilson lower bound is 0.610 for 6/6 and 0.793 for 29/31.
A number that cannot be supported by its n is exactly the kind of claim the doc
gates exist to kill, so the harness now carries the interval with the estimate.

A perfect score needs n = 16 before its lower bound clears 0.80, so small n is
not a bug to patch with a lower floor: it is a corpus to grow. That policy call
is deliberately NOT made here.

USAGE
-----
  wilson.py <successes> <n> [floor] [z]
      success : int, count of graded successes
      n       : int, count of graded fixtures (must be > 0)
      floor   : float, the category's pass floor (default 0.80)
      z       : float, two-sided normal quantile (default 1.96 = 95%)

  Prints one JSON object on stdout:
      {"n":31,"successes":29,"p":0.935484,"lower":0.792831,"upper":0.982256,
       "floor":0.8,"confidence":"UNSUPPORTED"}

  confidence is one of:
      FAIL         p < floor                      (the estimate itself misses)
      UNSUPPORTED  p >= floor but lower < floor   (cannot claim the floor yet)
      SUPPORTED    lower >= floor                 (the floor is cleared at 95%)

  wilson.py --selftest   re-derives the two published figures and exits 0/1.

Exit status: 0 computed, 2 malformed input.

This file is stdlib-only on purpose: the harness runs it inside a scratch
JCODE_HOME with no third-party packages.
"""

import json
import math
import sys


def wilson(successes, n, z=1.96):
    """Two-sided Wilson score interval for successes/n.

    Returns (p, lower, upper). Wilson rather than the normal approximation
    because it stays inside [0, 1] and stays useful at p = 0 or p = 1, which is
    exactly where a 6-fixture category lives.
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    if successes < 0 or successes > n:
        raise ValueError("successes must be within [0, n]")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))) / denom
    lower = max(0.0, centre - half)
    upper = min(1.0, centre + half)
    return p, lower, upper


def verdict(successes, n, floor):
    p, lower, upper = wilson(successes, n)
    if p < floor:
        confidence = "FAIL"
    elif lower < floor:
        confidence = "UNSUPPORTED"
    else:
        confidence = "SUPPORTED"
    return {
        "n": n,
        "successes": successes,
        "p": round(p, 6),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "floor": floor,
        "confidence": confidence,
    }


def selftest():
    """The two figures REMAIING/audit quoted, re-derived from the formula."""
    ok = True
    cases = [(6, 6, 0.800, 0.6097, "UNSUPPORTED"), (29, 31, 0.800, 0.7928, "UNSUPPORTED")]
    for successes, n, floor, want_lower, want_conf in cases:
        got = verdict(successes, n, floor)
        lower_ok = abs(got["lower"] - want_lower) <= 0.001
        conf_ok = got["confidence"] == want_conf
        ok = ok and lower_ok and conf_ok
        print(
            f"{successes}/{n}: p={got['p']:.4f} lower={got['lower']:.4f} "
            f"(want {want_lower}) confidence={got['confidence']} "
            f"(want {want_conf}) {'ok' if lower_ok and conf_ok else 'MISMATCH'}"
        )
    # shape checks that catch a degenerate implementation
    p, lower, upper = wilson(0, 5)
    ok = ok and p == 0.0 and lower == 0.0 and upper > 0.0
    p, lower, upper = wilson(5, 5)
    ok = ok and p == 1.0 and upper == 1.0 and lower < 1.0
    # a supported claim: 16/16 clears 0.80, 15/16 does not
    ok = ok and verdict(16, 16, 0.80)["confidence"] == "SUPPORTED"
    ok = ok and verdict(15, 16, 0.80)["confidence"] != "SUPPORTED"
    # the estimate itself missing the floor is a FAIL regardless of n
    ok = ok and verdict(0, 40, 0.80)["confidence"] == "FAIL"
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv):
    if len(argv) == 2 and argv[1] == "--selftest":
        return selftest()
    if len(argv) < 3:
        print(__doc__.strip().splitlines()[0], file=sys.stderr)
        return 2
    try:
        successes = int(argv[1])
        n = int(argv[2])
        floor = float(argv[3]) if len(argv) > 3 else 0.80
        z = float(argv[4]) if len(argv) > 4 else 1.96
    except ValueError:
        print("malformed: successes/n must be ints, floor/z floats", file=sys.stderr)
        return 2
    if n <= 0:
        print("malformed: n must be > 0 (a category with no graded fixture has no rate)",
              file=sys.stderr)
        return 2
    if successes < 0 or successes > n:
        print(f"malformed: successes {successes} outside [0, {n}]", file=sys.stderr)
        return 2
    p, lower, upper = wilson(successes, n, z)
    if p < floor:
        confidence = "FAIL"
    elif lower < floor:
        confidence = "UNSUPPORTED"
    else:
        confidence = "SUPPORTED"
    print(json.dumps({
        "n": n,
        "successes": successes,
        "p": round(p, 6),
        "lower": round(lower, 6),
        "upper": round(upper, 6),
        "floor": floor,
        "confidence": confidence,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
