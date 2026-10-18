#!/usr/bin/env python3
"""scorer-pin-check.py — pin gate for the L1 / L3 scorer arms.

Same class of defect as the pin-five gate fixed 2026-10-18 (see
harness/pin-check.py for the full account). d1-l1-audit.sh and
l3-headers-audit.sh each built their ACTUAL_* values as literals in the
shell script and compared them against the pin file:

    ACTUAL_SCORER="d1-l1-score.py:deterministic-v4"   # literal
    ACTUAL_DUP="0.5"                                  # literal
    ACTUAL_SUP="2"                                    # literal
    ACTUAL_KINDS="4"                                  # literal
    check_pin dup_bar "$PIN_DUP" "$ACTUAL_DUP"        # literal vs literal

The bars the scorers actually apply ARE real (d1-l1-score.py:56-57 defines
DUP_BAR = 0.5 and SUPPORT_MIN_ANCHORS = 2, and both are used in the
scoring branches), so this checker reads them back OUT of the scorer source
and compares. If someone changes the scorer's bar without updating the pin,
the gate goes RED. That is the whole point of the previous gate's name.

`scorer` (the "<file>:<version>" label) and `seed` are FROZEN labels in both
arms — no artifact declares either — so they are reported as labels, never
as verified. The scorer's own version string IS declared (it appears in the
scorer's summary output), so that half is derived.

Usage:
    harness/scorer-pin-check.py --pin <pin.json> --scorer <path> \
        [--constants DUP_BAR=0.5,SUPPORT_MIN_ANCHORS=2] [--fixtures a,b,c ...]

Exit codes: 0 pass, 3 mismatch/structure, 2 unmeasurable.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from typing import Any

# Structural keys every scorer pin file must carry (the two label keys vary).
LABEL_KEYS = ("scorer", "seed")


class PinFail(Exception):
    pass


class Unmeasurable(Exception):
    pass


def values_equal(pinned: Any, derived: Any) -> bool:
    if pinned == derived:
        return True
    # Numeric strings: the pin stores "0.5", the scorer source says 0.5.
    try:
        return float(pinned) == float(derived)
    except (TypeError, ValueError):
        pass
    try:
        return int(pinned) == int(derived)
    except (TypeError, ValueError):
        return False


def read_pin(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            pin = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise PinFail(f"pin file unreadable: {exc}") from exc
    if not isinstance(pin, dict):
        raise PinFail("pin file shape: expected a JSON object")
    return pin


def extract_scorer_version(source: str) -> str:
    """The scorer's self-declared version, from the summary it emits."""
    found = re.search(r'"scorer"\s*:\s*"([^"]+)"', source)
    if not found:
        raise Unmeasurable("scorer declares no \"scorer\" field in its output")
    label = found.group(1)
    if ":" not in label:
        raise Unmeasurable(f"scorer label has no version: {label!r}")
    return label.split(":", 1)[1]


def extract_constant(source: str, name: str) -> str:
    """The scorer's constant value, with any trailing comment stripped.

    `DUP_BAR = 0.5 (Dice token overlap, stopwords removed)` must read as
    "0.5", not as the whole comment-bearing expression.

    The definition must start at column 0. The module docstring ALSO mentions
    these constants (`  DUP_BAR = 0.5 (...)`, indented), and a permissive
    `^\\s*NAME` pattern matches the docstring FIRST — so a mutation of the
    real definition would be invisible and the gate would silently report
    the docstring's number. That was caught by the M1/M2 mutations in
    scorer-pin-selftest.sh.
    """
    found = re.search(rf"^{re.escape(name)}\s*=\s*(.+?)\s*$", source, re.MULTILINE)
    if not found:
        raise Unmeasurable(
            f"module-level constant {name} not found in the scorer source "
            "(must be defined at column 0)"
        )
    value = found.group(1).split("#", 1)[0].strip()
    # A trailing parenthesised gloss is documentation, not part of the value.
    match = re.match(r"^([A-Za-z0-9_.\"']+)\s*(?:#.*|\(.*)?$", value)
    if match:
        return match.group(1).strip("\"'")
    return value


def derive_fixture_sha(paths: list[str]) -> str:
    blobs = []
    for p in paths:
        if not os.path.isfile(p):
            raise Unmeasurable(f"pinned fixture missing: {p}")
        with open(p, "rb") as f:
            blobs.append(f.read())
    return hashlib.sha256(b"".join(blobs)).hexdigest()


def check(pin_path: str, scorer_path: str, constants: dict[str, str],
         fixture_paths: list[str]) -> list[dict]:
    # `constants` maps PIN KEY -> the constant's NAME in the scorer source,
    # e.g. {"dup_bar": "DUP_BAR"}. The pin key and the source name differ
    # (snake_case vs UPPER_CASE), which is why this is a mapping and not a
    # bare list.
    pin = read_pin(pin_path)
    try:
        with open(scorer_path, encoding="utf-8") as f:
            source = f.read()
    except OSError as exc:
        raise Unmeasurable(f"cannot read scorer {scorer_path}: {exc}") from exc

    records: list[dict] = []

    def record(key: str, derived: Any, klass: str, basis: str = "",
               pin_key: str | None = None) -> None:
        # `pin_key` lets a derived record be compared against a differently
        # named pin field (e.g. the scorer's own version vs the pin's
        # "<file>:<version>" label). Records that are not DERIVED never
        # compare: a frozen label cannot be verified.
        verified = values_equal(pin[pin_key or key], derived) if klass == "DERIVED" else None
        records.append({"key": key, "pinned": pin[pin_key or key], "derived": derived,
                        "class": klass, "basis": basis, "verified": verified})

    # The scorer's VERSION is derived from the scorer's own output field. The
    # FILE half of the label is NOT checked: the checker cannot discover which
    # scorer the shell driver intends to run, so asserting
    # `pin_file == basename(scorer_path)` is the same self-comparison this
    # whole lane exists to remove (it compares a literal to the literal it was
    # compared against). It is reported as a FROZEN label instead.
    version = extract_scorer_version(source)
    pinned_scorer = str(pin["scorer"])
    if ":" not in pinned_scorer:
        raise PinFail(f"scorer pin shape: expected '<file>:<version>', got {pinned_scorer!r}")
    record("scorer", f"{os.path.basename(scorer_path)}:{version}", "DERIVED",
           f"version {version!r} read from the scorer's own summary output",
           pin_key="scorer")
    record("scorer_file", pinned_scorer.split(":", 1)[0], "FROZEN",
           "which scorer file this arm names; a label, not a measurement",
           pin_key="scorer")

    # The numeric bars the scorer actually applies.
    for pin_key, source_name in constants.items():
        record(pin_key, extract_constant(source, source_name), "DERIVED",
               f"read from {os.path.basename(scorer_path)} as {source_name} "
               f"(the value it applies)")

    if fixture_paths:
        record("fixture_set_sha256", derive_fixture_sha(fixture_paths), "DERIVED",
               "sha256 over the fixture set, explicit order")

    # Frozen labels.
    record("seed", pin["seed"], "FROZEN",
           "no artifact declares a seed for this arm; the scorer is deterministic")

    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="L1/L3 scorer pin gate")
    ap.add_argument("--pin", required=True)
    ap.add_argument("--scorer", required=True)
    ap.add_argument("--constants", default="",
                    help="comma-separated NAME pairs to derive from the scorer, e.g. DUP_BAR=0.5,SUPPORT_MIN_ANCHORS=2")
    ap.add_argument("--fixtures", nargs="*", default=[],
                    help="fixture files hashed in the given order")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    constants: dict[str, str] = {}
    for pair in filter(None, args.constants.split(",")):
        if "=" not in pair:
            print(f"PIN-MISMATCH: --constants entry {pair!r} is not NAME=EXPECTED")
            return 3
        name, expected = pair.split("=", 1)
        constants[name.strip()] = expected.strip()

    try:
        records = check(args.pin, args.scorer, constants, args.fixtures)
    except PinFail as exc:
        print(f"PIN-MISMATCH: {exc}")
        return 3
    except Unmeasurable as exc:
        print(f"PIN-UNMEASURABLE: {exc}")
        return 2

    failures = [r for r in records if r["verified"] is False]
    if not args.quiet:
        for r in records:
            if r["class"] == "DERIVED":
                status = "VERIFIED" if r["verified"] else "MISMATCH"
                print(f"PIN-CHECK {status:8s} {r['key']}: derived={r['derived']} "
                      f"pinned={r['pinned']} basis={r['basis']}")
            else:
                print(f"PIN-CHECK FROZEN   {r['key']}: label={r['pinned']} ({r['basis']})")
    if failures:
        print("PIN-MISMATCH: " + ",".join(r["key"] for r in failures) + " did not match the scorer")
        return 3
    if not args.quiet:
        n_derived = sum(1 for r in records if r["class"] == "DERIVED")
        print(f"PIN: PASS — {n_derived} pins VERIFIED against the scorer and its "
              f"fixtures; the rest are FROZEN labels.")
    return 0


if __name__ == "__main__":
    sys.exit(main())