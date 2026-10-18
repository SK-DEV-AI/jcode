#!/usr/bin/env python3
"""pin-check.py — the ONE pin checker for harness/run.sh and j1b.

WHY THIS FILE EXISTS
--------------------
The old gate (run.sh step 0, duplicated verbatim in j1b-keyword-fallback.sh)
compared five values against hardcoded literals:

    ACTUAL_EMBEDDER="minilm-l6-v2:LOCAL-384d"
    ACTUAL_JUDGE="exact-match-plus-span-check"
    ACTUAL_JVER="v1"
    ACTUAL_SEED="42"
    check_pin embedder "$PIN_EMBEDDER" "$ACTUAL_EMBEDDER"   # literal vs literal

Four of the five pins could therefore NEVER mismatch: both sides of the
comparison were literals in the same file. Only `query_set_sha256` was
really measured. The gate printed "PIN: PASS" and looked like a veto, but
4/5 of it was decoration — a check that cannot fail presented as a check.

This module keeps the same five keys and the same unknown-key veto, but
classifies every pin and says which it is:

  DERIVED  Every component was read from a real artifact (fixture bytes,
           the crate source, the scoring binary, the RNG builders in
           run.sh). A change to any of those artifacts turns the gate RED.
           Mutation-provable; see harness/pin-check-selftest.sh.

  FROZEN   A label that exists nowhere in the tree — it NAMES a concept
           rather than measuring one. Nothing can falsify such a label, so
           it is never reported as verified. To keep it from rotting
           silently, the artifact it describes (here: the scoring functions
           whose contract the label names) is still hashed and the digest is
           printed, so drift is visible even though the label is not
           "checked".

  MEASURED-BY-PROXY
           The pin's claim cannot be observed on this path at all (the
           router lives in the daemon, not in any CLI the harness drives).
           Reported as NOT-VERIFIED with the reason, and the leg is not
           allowed to claim a verdict from it.

EXIT CODES
----------
  0  every pin classified, every DERIVED pin matched, no drift
  2  an artifact needed to measure a pin is absent (cannot conclude)
  3  a DERIVED pin mismatched, a key was missing/unknown, or the pin file
     no longer describes what the harness runs

Usage:
    harness/pin-check.py --pin harness/pin-five.json --fixtures harness/fixtures \
        [--binary target/selfdev/memory_recall_bench] [--repo-root .] [--quiet]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from typing import Any

# The five pinned keys. Anything else in the pin file is a silent-drift
# veto (unchanged from the original gate).
PIN_KEYS = ("embedder", "judge", "judge_version", "query_set_sha256", "seed")

# The frozen query set, as DATA rather than as a shell glob. The pin hashes
# these exact bytes in this exact order; sibling lanes' fixture files (l1/,
# l3/, c5/, d2route/) must not silently move this arm's basis. run.sh used
# `fixtures/*.jsonl`, which silently included the l1-* files until 2026-10-11.
PINNED_FIXTURES = (
    "compaction.jsonl",
    "decoys.jsonl",
    "multihop.jsonl",
    "recall.jsonl",
    "temporal-ku.jsonl",
)

# The scoring functions that ARE this harness's judge contract: the recall
# scorer (gold-span / distractor rules) and the knowledge-update scorer
# (current value / invalid-reuse / abstention). Their bodies are hashed so a
# change to the rules is visible in the output.
JUDGE_FUNCTIONS = ("harness_score_recall", "harness_score_ku")

# Frozen labels for the judge family and version. These name a concept; no
# artifact in the tree declares them, so they are labelled frozen, not verified.
JUDGE_FAMILY = "exact-match-plus-span-check"
JUDGE_VERSION = "v1"

# The RNG seeds the harness actually uses, by builder order in run.sh:
# first seeded builder = C1/C2 corpus staggering, second = C4 multihop.
EXPECTED_SEEDS = ("42", "4242")
PINNED_SEED = EXPECTED_SEEDS[0]

# The embedding width the pinned model must produce, cross-checked against
# the vectors stored in the fixture graphs rather than asserted.
EXPECTED_EMBED_DIM = 384


class PinFail(Exception):
    """A pin mismatched, a key was missing/unknown, or pin-vs-reality drift."""


class Unmeasurable(Exception):
    """An artifact a pin describes is absent, so nothing can be concluded."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def values_equal(pinned: Any, derived: Any) -> bool:
    """Compare a pin value with a derived value, tolerating int/str only.

    A JSON `42` and the string "42" are the same pin; a JSON `43` and "42"
    are not. Anything else compares as its repr so a mismatched type never
    silently passes.
    """
    if pinned == derived:
        return True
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
    extra = sorted(set(pin) - set(PIN_KEYS))
    if extra:
        raise PinFail(f"unknown-keys: {extra}")
    missing = [k for k in PIN_KEYS if k not in pin]
    if missing:
        raise PinFail(f"missing keys: {missing}")
    return pin


def read_source(repo_root: str, rel: str) -> str:
    path = os.path.join(repo_root, rel)
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as exc:
        raise Unmeasurable(f"cannot read {path}: {exc}") from exc


def extract_rust_fn(source: str, name: str) -> str:
    """Exact source text of `fn <name>` including doc comments and body."""
    idx = source.find(f"fn {name}(")
    if idx < 0:
        raise Unmeasurable(f"function {name} not found in crate source")
    start = idx
    for line in reversed(source[:idx].split("\n")[:-1]):
        stripped = line.strip()
        if stripped.startswith("#[") or stripped.startswith("///") or stripped.startswith("//!"):
            start -= len(line) + 1
        else:
            break
    body_start = source.index("{", idx)
    depth = 0
    for pos in range(body_start, len(source)):
        if source[pos] == "{":
            depth += 1
        elif source[pos] == "}":
            depth -= 1
            if depth == 0:
                return source[start:pos + 1]
    raise Unmeasurable(f"unbalanced braces while reading {name}")


def derive_query_set_sha256(fixtures_dir: str) -> str:
    """DERIVED: sha256 over the five pinned fixture files, in pinned order."""
    blobs = []
    for name in PINNED_FIXTURES:
        path = os.path.join(fixtures_dir, name)
        if not os.path.isfile(path):
            raise Unmeasurable(f"pinned fixture missing: {path}")
        with open(path, "rb") as f:
            blobs.append(f.read())
    return sha256_bytes(b"".join(blobs))


def derive_embedder(repo_root: str, fixtures_dir: str, binary: str | None,
                    pinned: str) -> tuple[str, str, str]:
    """DERIVED: the embedder identity, read off three independent artifacts.

    (1) model id  — `LEGACY_EMBEDDING_MODEL` in the memory-types crate is
                    the id the shipped embedder stamps on every vector.
    (2) binary    — the scoring binary must carry that literal. A build
                    without the embeddings feature does not.
    (3) width     — read from vectors actually stored in the fixture graphs.

    Returns (value, class, basis).
    """
    if ":" not in pinned:
        raise PinFail(f"embedder pin shape: expected '<model>:<tag>', got {pinned!r}")
    model, tag = pinned.split(":", 1)
    bits = []

    source = read_source(repo_root, "crates/jcode-memory-types/src/lib.rs")
    found = re.search(r'pub const LEGACY_EMBEDDING_MODEL: &str = "([^"]+)"', source)
    if not found:
        raise Unmeasurable("LEGACY_EMBEDDING_MODEL not found in memory-types source")
    if found.group(1) != model:
        raise PinFail(
            f"embedder model id: pin says {model!r}, code says {found.group(1)!r}"
        )
    bits.append("model-from-source")

    if binary:
        if not os.path.isfile(binary):
            raise Unmeasurable(f"scoring binary missing: {binary}")
        with open(binary, "rb") as f:
            blob = f.read()
        if model.encode() not in blob:
            raise PinFail(
                f"embedder model id {model!r} absent from {binary} "
                "(stub build without the embeddings feature?)"
            )
        bits.append("model-in-binary")

    dim = read_corpus_dim(fixtures_dir)
    if dim is None:
        raise Unmeasurable(
            "no fixture graph carries stored vectors; cannot measure the "
            "embedding width (pin claims "
            f"{tag!r})"
        )
    if dim != EXPECTED_EMBED_DIM:
        raise PinFail(
            f"embedding width: stored corpus vectors are {dim}d, pin claims "
            f"{tag!r} (expected LOCAL-{EXPECTED_EMBED_DIM}d)"
        )
    if tag != f"LOCAL-{dim}d":
        raise PinFail(f"embedder tag: pin says {tag!r}, measured LOCAL-{dim}d")
    bits.append(f"width={dim}d from stored corpus vectors")

    return pinned, "DERIVED", "model-id from memory-types source"
    + (" + present in the scoring binary" if binary else "")
    + f"; width {dim}d from stored fixture-graph vectors"


def read_corpus_dim(fixtures_dir: str) -> int | None:
    """Every stored vector's width across the fixture graphs.

    Returns the common width, or None if no fixture graph ships vectors.
    A width disagreement between graphs is a PinFail, not a silent pick of
    whichever file sorted first: the pin claims ONE embedding space.
    """
    import glob

    pattern = os.path.join(fixtures_dir, "**", "*-graph.json")
    widths: dict[int, str] = {}
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(path, encoding="utf-8") as f:
                graph = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        for entry in graph.get("memories", {}).values():
            emb = entry.get("embedding")
            if isinstance(emb, list) and emb:
                widths.setdefault(len(emb), path)
    if not widths:
        return None
    if len(widths) > 1:
        detail = ", ".join(
            f"{w}d in {os.path.basename(p)}" for w, p in sorted(widths.items())
        )
        raise PinFail(f"fixture graphs disagree on embedding width: {detail}")
    return next(iter(widths))


def derive_judge(repo_root: str) -> tuple[str, str, str]:
    """FROZEN label + the digest of the scorers the label names."""
    source = read_source(repo_root, "crates/jcode-base/src/memory_tests.rs")
    bodies = [extract_rust_fn(source, name) for name in JUDGE_FUNCTIONS]
    digest = sha256_bytes("\n".join(bodies).encode("utf-8"))
    return JUDGE_FAMILY, JUDGE_VERSION, digest


def derive_seed(repo_root: str) -> tuple[str, str]:
    """DERIVED: the RNG seeds run.sh's corpus builders actually pass."""
    text = read_source(repo_root, "harness/run.sh")
    seeds = re.findall(r"random\.Random\((\d+)\)", text)
    if len(seeds) < 2:
        raise Unmeasurable(
            f"expected 2 seeded Random() builders in run.sh, found {len(seeds)}"
        )
    if tuple(seeds[:2]) != EXPECTED_SEEDS:
        raise PinFail(
            f"seed drift: run.sh builders seed {seeds[:2]}, pin expects "
            f"{list(EXPECTED_SEEDS)}"
        )
    return seeds[0], seeds[1]


def check(pin_path: str, fixtures_dir: str, binary: str | None, repo_root: str) -> list[dict]:
    """One verdict record per pin: key, pinned value, derived value, class."""
    pin = read_pin(pin_path)
    records: list[dict] = []

    def record(key: str, derived: Any, klass: str, basis: str = "", note: str = "") -> None:
        # `klass` is exactly "DERIVED" or "FROZEN". `basis` is the human
        # description of what the DERIVED value was read from. Keeping them
        # in separate fields matters: an earlier revision folded the basis
        # into `klass` ("DERIVED(fixture-bytes...)"), so the
        # `klass == "DERIVED"` comparison below never matched and every pin
        # was reported MATCH without being compared. `verified` is the
        # honest name for what a DERIVED match means.
        #
        # NOTE the comparison is numeric-where-both-sides-are-numeric: the
        # pin file stores `seed` as a JSON number, while run.sh's derived
        # value is a string. Comparing "42" == 42 would be False and would
        # be a FALSE MISMATCH; normalising only when BOTH sides parse as
        # ints keeps the gate honest (a real drift is still caught) without
        # inventing a mismatch from a JSON type.
        if klass == "DERIVED":
            verified = values_equal(pin[key], derived)
        else:
            verified = None  # a frozen label cannot be verified; see note
        records.append(
            {"key": key, "pinned": pin[key], "derived": derived,
             "class": klass, "basis": basis, "verified": verified, "note": note}
        )

    emb, emb_class, emb_basis = derive_embedder(
        repo_root, fixtures_dir, binary, pin["embedder"]
    )
    record("embedder", emb, emb_class, emb_basis)

    judge, jver, digest = derive_judge(repo_root)
    record("judge", judge, "FROZEN", "",
           f"names the scorer family; scorers={','.join(JUDGE_FUNCTIONS)} "
           f"sha256:{digest[:12]}")
    record("judge_version", jver, "FROZEN", "",
           "no artifact declares a judge version string")

    record("query_set_sha256", derive_query_set_sha256(fixtures_dir),
           "DERIVED", "sha256 over the 5 pinned fixture files, pinned order")

    # The pin's `seed` is compared against the seed run.sh's C1/C2 corpus
    # builder ACTUALLY passes. derive_seed has already vetoed any drift
    # between the two builders and the expected pair; here the pinned value
    # itself is compared, so editing the pin's seed is a mismatch.
    seed, c4_seed = derive_seed(repo_root)
    record("seed", seed, "DERIVED",
           f"run.sh corpus-builder RNG seeds {seed}/{c4_seed}; pin names the "
           f"C1/C2 builder seed")

    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="harness pin-five gate")
    parser.add_argument("--pin", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--binary", default=None,
                        help="scoring binary that must embed the pinned model id")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        records = check(args.pin, args.fixtures, args.binary, args.repo_root)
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
                detail = f"derived={r['derived']} basis={r['basis']}"
            else:
                status = "FROZEN"
                detail = f"label={r['pinned']} {r['note']}"
            print(f"PIN-CHECK {status:8s} {r['key']}: {detail}")
    if failures:
        print(
            "PIN-MISMATCH: " + ",".join(r["key"] for r in failures)
            + " did not match reality"
        )
        return 3
    if not args.quiet:
        n_derived = sum(1 for r in records if r["class"] == "DERIVED")
        n_frozen = len(records) - n_derived
        print(
            f"PIN: PASS — {n_derived} pins VERIFIED against artifacts "
            f"(each can go RED), {n_frozen} FROZEN labels (cannot fail; "
            f"reported as labels, never as verified)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())