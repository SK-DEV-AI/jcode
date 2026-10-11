#!/usr/bin/env python3
"""T-R1 repomap usage measurement: does the repomap earn its keep?

Ship bar (docs/QUEUED.md T-R1, audit2-trimming REPORT section 7): ship iff
read-avoided > map-spent, on real sessions. Default stays 0 till then.

What this script does (read-only; changes nothing, enables nothing):
  1. MAP-SPENT: faithfully replays the render path of
     crates/jcode-base/src/repomap.rs (walk + regex grammars + reference
     graph + real co-change pairs from `git log` + seeded PageRank +
     budget truncation) and reports actual map bytes/tokens at each budget.
  2. READ-SIDE: measures what a map call would have to replace: `read`-tool
     output bytes per file (line-numbered, same format as tool/read.rs) and
     grep-path bytes per symbol-locate query (rg proxy for agentgrep).
  3. BREAK-EVEN: files-avoided-to-break-even per budget + observed live
     usage (zero: default 0, no tool calls in sessions).
  4. LATENCY: wall-clock of the per-call `git log` subprocess (T-R2 cost).

Fidelity notes (verified against source 2026-10-11 @ 1c80f3d67):
  - CHARS_PER_TOKEN=4, block cost = len//4+1, FIRST over-budget block ends
    rendering (break, not skip: T-R3), MAX_SYMBOLS_PER_FILE=50.
  - Grammars: rs/ts/js/py line-anchored patterns, first capture = name.
    Python `re.MULTILINE` ports are exact (no look-around in any pattern).
  - PageRank: damping 0.85, 50 iterations, seed-personalized teleport.
  - Co-change: last 200 commits, bulk cap 50 files/commit, pairs needing
    >=2 shared commits, bidirectional edges. Parsed from NUL-delimited log.
  - Walk: listed extensions only, skips dot-dirs + target/node_modules/
    dist/build/__pycache__/.venv/venv, never follows symlinks.

Usage:
  python3 scripts/measure-repomap.py [--root PATH] [--budgets 250,500,1000,2000]
      [--sample-files 30] [--sample-symbols 20] [--seeds seeds...] [--json-out PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git", ".hg", ".svn", "target", "node_modules", "dist", "build",
    "__pycache__", ".venv", "venv",
}
LISTED_EXTS = {"rs", "ts", "js", "py"}
CHARS_PER_TOKEN = 4
MAX_SYMBOLS_PER_FILE = 50
DAMPING = 0.85
MAX_ITERATIONS = 50
MAX_COCOMMIT_FILES = 50
MAX_FILE_BYTES = 2 * 1024 * 1024

GRAMMARS: dict[str, list[tuple[str, str]]] = {
    "rs": [
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)", "fn"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)", "struct"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)", "enum"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)", "trait"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)", "mod"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)", "type"),
        (r"^\s*(?:pub(?:\([^)]*\))?\s+)?const\s+([A-Za-z_][A-Za-z0-9_]*)", "const"),
    ],
    "ts": [
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)", "fn"),
        (r"^\s*export\s+(?:default\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)", "class"),
        (r"^\s*export\s+interface\s+([A-Za-z_][A-Za-z0-9_]*)", "interface"),
        (r"^\s*export\s+type\s+([A-Za-z_][A-Za-z0-9_]*)", "type"),
        (r"^\s*export\s+enum\s+([A-Za-z_][A-Za-z0-9_]*)", "enum"),
    ],
    "js": [
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)", "fn"),
        (r"^\s*export\s+(?:default\s+)?class\s+([A-Za-z_][A-Za-z0-9_]*)", "class"),
    ],
    "py": [
        (r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)", "def"),
        (r"^class\s+([A-Za-z_][A-Za-z0-9_]*)", "class"),
    ],
}
COMPILED = {
    ext: [(re.compile(p, re.MULTILINE), kind) for p, kind in pats]
    for ext, pats in GRAMMARS.items()
}
WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def walk_files(root: Path) -> list[Path]:
    out: list[Path] = []
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in SKIP_DIRS
            and not os.path.islink(os.path.join(dirpath, d))
        ]
        for fn in filenames:
            p = Path(dirpath) / fn
            if os.path.islink(p):
                continue
            ext = p.suffix.lstrip(".")
            if ext in LISTED_EXTS:
                try:
                    if p.resolve().is_relative_to(root):
                        out.append(p)
                except OSError:
                    continue
    return out


def extract_symbols(text: str, ext: str) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    for rx, kind in COMPILED[ext]:
        for m in rx.finditer(text):
            line = text.count("\n", 0, m.start(1)) + 1
            out.append((kind, m.group(1), line))
    out.sort(key=lambda s: s[2])
    return out


def read_capped(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None


def cochange_pairs(root: Path, files: list[str]) -> tuple[list[tuple[int, int]], float]:
    """Real `git log -z -n 200` parse. Returns (pairs, wall_seconds)."""
    index = {f: i for i, f in enumerate(files)}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "log", "-z", "-n", "200",
             "--name-only", "--pretty=format:COMMIT:%H", "--"],
            capture_output=True, timeout=120,
        )
        if proc.returncode != 0:
            return [], time.monotonic() - t0
        text = proc.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return [], time.monotonic() - t0
    wall = time.monotonic() - t0
    commits: list[list[int]] = []
    current: list[int] = []
    in_commit = False
    for record in text.split("\0"):
        rec = record
        if rec.startswith("COMMIT:"):
            after = rec[len("COMMIT:"):]
            if "\n" in after:
                hashpart, rest = after.split("\n", 1)
                if len(hashpart) in (40, 64) and all(
                    c in "0123456789abcdefABCDEF" for c in hashpart
                ):
                    if in_commit and current:
                        commits.append(current)
                        current = []
                    in_commit = True
                    rec = rest
        if not in_commit or not rec:
            continue
        if rec in index and index[rec] not in current:
            current.append(index[rec])
    if in_commit and current:
        commits.append(current)
    commits = [m for m in commits if len(m) <= MAX_COCOMMIT_FILES]
    counts: dict[tuple[int, int], int] = {}
    for members in commits:
        for x, m in enumerate(members):
            for n in members[x + 1:]:
                pair = (m, n) if m < n else (n, m)
                counts[pair] = counts.get(pair, 0) + 1
    return [p for p, c in counts.items() if c >= 2], wall


def pagerank(adjacency: list[list[int]], seeds: list[int]) -> list[float]:
    n = len(adjacency)
    if n == 0:
        return []
    teleport = [0.0] * n
    if not seeds:
        teleport = [1.0 / n] * n
    else:
        for s in seeds:
            if s < n:
                teleport[s] += 1.0
        total = sum(teleport)
        teleport = [t / total for t in teleport] if total > 0 else [1.0 / n] * n
    rank = list(teleport)
    for _ in range(max(MAX_ITERATIONS, 1)):
        nxt = [(1.0 - DAMPING) * t for t in teleport]
        for i, outs in enumerate(adjacency):
            if not outs:
                share = DAMPING * rank[i] / n
                for j in range(n):
                    nxt[j] += share
            else:
                share = DAMPING * rank[i] / len(outs)
                for j in outs:
                    nxt[j] += share
        rank = nxt
    return rank


def render_map(files, symbols, ranks, budget) -> tuple[str | None, int, int]:
    """Returns (text_or_None, files_rendered, tokens_used)."""
    if budget == 0:
        return None, 0, 0
    order = sorted(range(len(files)), key=lambda i: ranks[i], reverse=True)
    out = ""
    used = 0
    rendered = 0
    for i in order:
        syms = symbols.get(files[i], [])
        if not syms:
            continue
        block = files[i] + ":\n"
        for kind, name, line in syms[:MAX_SYMBOLS_PER_FILE]:
            block += f"  {kind} {name}:{line}\n"
        cost = len(block) // CHARS_PER_TOKEN + 1
        if used + cost > budget:
            break
        used += cost
        out += block
        rendered += 1
    return (out if out else None), rendered, used


def read_tool_bytes(path: Path) -> int | None:
    """Byte size of ReadTool full-file output (`{:>5}\\t{line}\\n` per line)."""
    try:
        content = path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeDecodeError):
        return None
    if "\0" in content[:8000]:
        return None
    total = 0
    # Rust content.lines(): no trailing empty element; \r stripped. splitlines matches.
    for i, line in enumerate(content.splitlines() if content else []):
        rendered = line
        # Rust checks byte length; truncate_str cuts at byte 2000 on a char boundary.
        if len(line.encode("utf-8")) > 2000:
            rendered = line.encode("utf-8")[:2000].decode("utf-8", errors="ignore") + "..."
        total += len(f"{i + 1:>5}\t{rendered}\n".encode("utf-8"))
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description="T-R1 repomap measurement")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--budgets", default="250,500,1000,2000")
    ap.add_argument("--sample-files", type=int, default=30)
    ap.add_argument("--sample-symbols", type=int, default=20)
    ap.add_argument("--seeds", nargs="*", default=[])
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--seed", type=int, default=20261011)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    root = Path(args.root).resolve()
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]

    t_all = time.monotonic()
    paths = walk_files(root)
    paths.sort()
    rels = [str(p.relative_to(root)) for p in paths]

    texts: dict[str, str] = {}
    symbols: dict[str, list] = {}
    for p, rel in zip(paths, rels):
        text = read_capped(p)
        syms = extract_symbols(text, p.suffix.lstrip(".")) if text is not None else []
        symbols[rel] = syms
        if syms and text is not None:
            texts[rel] = text

    files_with_syms = sum(1 for s in symbols.values() if s)
    total_syms = sum(len(s) for s in symbols.values())

    pairs, git_wall = cochange_pairs(root, rels)

    index = {f: i for i, f in enumerate(rels)}
    owners: dict[str, str] = {}
    ambiguous: set[str] = set()
    for f, syms in symbols.items():
        for _, name, _ in syms:
            if name in ambiguous:
                continue
            if name not in owners:
                owners[name] = f
            elif owners[name] != f:
                del owners[name]
                ambiguous.add(name)
    edges: list[set[int]] = [set() for _ in rels]
    for i, f in enumerate(rels):
        text = texts.get(f)
        if text is None:
            continue
        seen: set[str] = set()
        for m in WORD_RE.finditer(text):
            name = m.group(0)
            if name in seen:
                continue
            seen.add(name)
            owner = owners.get(name)
            if owner is not None and owner != f:
                edges[i].add(index[owner])
    for a, b in pairs:
        edges[a].add(b)
        edges[b].add(a)
    adjacency = [sorted(e) for e in edges]

    lowered = [s.lower() for s in args.seeds]
    seed_idx = [
        i for i, f in enumerate(rels)
        if any(f.startswith(s) for s in args.seeds)
        or any(s in name.lower() for _, name, _ in symbols.get(f, []) for s in lowered)
    ] if args.seeds else []
    ranks = pagerank(adjacency, seed_idx)

    map_rows = []
    for b in budgets:
        text, n_files, used = render_map(rels, symbols, ranks, b)
        map_rows.append({
            "budget": b,
            "map_bytes": len(text.encode()) if text else 0,
            "map_tokens_est": (len(text.encode()) + 3) // 4 if text else 0,
            "tokens_used_by_blocks": used,
            "files_rendered": n_files,
            "files_with_symbols": files_with_syms,
            "coverage": round(n_files / files_with_syms, 4) if files_with_syms else 0,
        })

    candidates = [p for p in paths if symbols.get(str(p.relative_to(root)))]
    sampled = rng.sample(candidates, min(args.sample_files, len(candidates)))
    read_bytes = [b for p in sampled if (b := read_tool_bytes(p)) is not None]
    avg_read = sum(read_bytes) / len(read_bytes) if read_bytes else 0

    all_names = sorted({name for syms in symbols.values() for _, name, _ in syms})
    sym_sample = rng.sample(all_names, min(args.sample_symbols, len(all_names)))
    grep_bytes = []
    for sym in sym_sample:
        try:
            proc = subprocess.run(
                ["rg", "-n", "--no-heading", "-w", sym, str(root)],
                capture_output=True, timeout=60,
            )
            grep_bytes.append(len(proc.stdout))
        except (OSError, subprocess.TimeoutExpired):
            pass
    avg_grep = sum(grep_bytes) / len(grep_bytes) if grep_bytes else 0

    breakeven = []
    for row in map_rows:
        m = row["map_bytes"]
        breakeven.append({
            "budget": row["budget"],
            "map_bytes": m,
            "avg_read_bytes": round(avg_read, 1),
            "avg_grep_bytes": round(avg_grep, 1),
            "files_avoided_to_break_even": round(m / avg_read, 2) if avg_read else None,
        })

    result = {
        "root": str(root),
        "files_walked": len(paths),
        "files_with_symbols": files_with_syms,
        "total_symbols": total_syms,
        "cochange_pairs": len(pairs),
        "git_log_wall_seconds": round(git_wall, 3),
        "build_wall_seconds": round(time.monotonic() - t_all, 1),
        "map_spent": map_rows,
        "read_side": {
            "files_sampled": len(read_bytes),
            "avg_read_bytes": round(avg_read, 1),
            "avg_read_tokens_est": round(avg_read / 4, 1),
            "symbols_sampled": len(grep_bytes),
            "avg_grep_bytes": round(avg_grep, 1),
        },
        "breakeven_vs_full_reads": breakeven,
        "seeds": args.seeds,
    }
    text_out = json.dumps(result, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text_out + "\n")
    print(text_out)
    print("\n== T-R1 SUMMARY ==")
    print(f"tree: {len(paths)} listed files, {files_with_syms} with symbols, "
          f"{total_syms} symbols; co-change pairs: {len(pairs)}; "
          f"git-log wall: {git_wall:.2f}s")
    for row in map_rows:
        be = next(r for r in breakeven if r["budget"] == row["budget"])
        print(f"budget {row['budget']:>5}: map {row['map_bytes']:>7}B "
              f"(~{row['map_tokens_est']} tok), files {row['files_rendered']}/"
              f"{files_with_syms} (coverage {row['coverage']:.2f}) -> "
              f"break-even: avoid ~{be['files_avoided_to_break_even']} full reads")
    print(f"avg read-tool output: {avg_read:.0f}B; avg locate-grep: {avg_grep:.0f}B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
