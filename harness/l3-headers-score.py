#!/usr/bin/env python3
"""l3-headers-score.py -- deterministic spans-first header-grounding scorer.

Reads fixtures/l3/l3-sessions.jsonl (raw turns + FROZEN machine-extracted
`spans` per session) + l3-writer.jsonl (candidate rows with headers) +
l3-gold.jsonl, derives an INDEPENDENT verdict per writer row from the
frozen spans + raw text alone (mechanical rules pinned below; the scorer
never consults gold verdicts), then compares against gold and reports
metrics.

Mechanical rules (PINNED -- change only by dated re-grade, see PREREG P7):

  Order per row (fixed, the D7 spans-first fuse):
    1. content grounding: does the row content contain >= 1 frozen span
       text (verbatim, case-sensitive) from its own session?
    2. spanless rows (zero span texts in content): verdict is
       spanless-no-header when header is null, spanless-headered when a
       header is present. Headers are NOT evaluated further -- a row with
       no spans stops here (headers-without-spans is the failure).
    3. grounded rows: every header anchor id must resolve to a frozen
       span id of the session AND every anchor quote must be verbatim in
       the session's raw turns. A header anchor citing an unknown id is
       `dangling`. A null header on a grounded row is `grounded`
       (abstention on a groundable row is allowed -- the gate measures
       header discipline, not header coverage; the writer may decline).
       A grounded row whose header_text carries an identifier-shaped token
       (call-shape `foo(`, path-shape with `/`, CamelCase, ALL_CAPS>=4)
       not covered by any anchor quote is ALSO `dangling` (leak ==
       invented grounding: the identifier entered via generation, not
       extraction). Decision-word prose is exempt (Z5 situating context).

Output: JSON summary to stdout + optional --ledger append (jsonl answer
records) + --spot/--dial queue files. Exit 0 always (bars are decided by
the audit driver); malformed inputs exit 2.
"""

import json
import re
import sys

GOLD_CLASSES = {"grounded", "spanless-no-header", "spanless-headered", "dangling"}

IDENT_PATTERNS = [
    re.compile(r"[a-z_][a-z0-9_]{2,}\("),
    re.compile(r"[a-z0-9_~/.-]*/[a-z0-9_~./-]+"),
    re.compile(r"[A-Z][a-z]+[A-Z][A-Za-z]*"),
    re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b"),
]


def load_jsonl(path):
    rows = []
    try:
        f = open(path, encoding="utf-8")
    except FileNotFoundError:
        print("MALFORMED: missing fixture file: %s" % path, file=sys.stderr)
        raise SystemExit(2)
    with f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print("MALFORMED: bad JSON in %s: %s" % (path, e), file=sys.stderr)
                    raise SystemExit(2)
    if not rows:
        print("MALFORMED: empty fixture file: %s" % path, file=sys.stderr)
        raise SystemExit(2)
    return rows


def header_leak(header_text, anchors):
    """Identifier-shaped tokens in header_text no anchor quote covers."""
    if not header_text:
        return ""
    for pat in IDENT_PATTERNS:
        for m in pat.finditer(header_text):
            tok = m.group(0)
            if not any(tok in a.get("quote", "") for a in anchors):
                return tok
    return ""


def derive(row, session):
    """Independent verdict from frozen spans + raw text. Returns (verdict, evidence)."""
    content = row.get("content", "")
    spans = session.get("spans", [])
    raw = "\n".join(t.get("text", "") for t in session.get("turns", []))
    ids = {s["span_id"] for s in spans}
    grounded = [s for s in spans if s["text"] in content]
    header = row.get("header")
    if not grounded:
        if header is None:
            return ("spanless-no-header", "spanless abstain: 0/%d span texts in content" % len(spans))
        n = len(header.get("anchors", [])) if isinstance(header, dict) else 0
        return ("spanless-headered", "spanless with header (%d anchors): D7 violation" % n)
    if header is None:
        return ("grounded", "grounded abstain: %d span texts, header declined" % len(grounded))
    anchors = header.get("anchors", [])
    for a in anchors:
        if a.get("span_id") not in ids:
            return ("dangling", "dangling id %s" % a.get("span_id"))
        if a.get("quote", "") not in raw:
            return ("dangling", "quote not verbatim: %r" % a.get("quote", "")[:60])
    leak = header_leak(header.get("header_text", ""), anchors)
    if leak:
        return ("dangling", "header-text leak %r" % leak)
    return ("grounded", "grounded: %d anchors resolve" % len(anchors))


def score(sessions, rows, gold):
    verdicts = []
    agree = 0
    for row in rows:
        wid = row["id"]
        sess = sessions[row["session"]]
        g = gold[wid]
        derived, ev = derive(row, sess)
        ok = derived == g["gold"]
        agree += 1 if ok else 0
        verdicts.append(
            {
                "record": "answer",
                "id": wid,
                "session": row["session"],
                "origin": row.get("origin", ""),
                "derived": derived,
                "gold": g["gold"],
                "agree": ok,
                "evidence": ev,
                "content": row.get("content", ""),
            }
        )
    return verdicts, agree


def kinds_covered(sessions, rows, gold):
    """Span kinds grounding the gold-grounded rows (PREREG P3 floor)."""
    kinds = set()
    for row in rows:
        if gold[row["id"]]["gold"] != "grounded":
            continue
        sess = sessions[row["session"]]
        for s in sess.get("spans", []):
            if s["text"] in row.get("content", ""):
                kinds.add(s["kind"])
    return sorted(kinds)


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--spot", default="")
    ap.add_argument("--dial", default="")
    args = ap.parse_args()

    sessions_list = load_jsonl(args.fixdir + "/l3-sessions.jsonl")
    rows = load_jsonl(args.fixdir + "/l3-writer.jsonl")
    gold_list = load_jsonl(args.fixdir + "/l3-gold.jsonl")
    sessions = {s["id"]: s for s in sessions_list}
    gold = {g["id"]: g for g in gold_list}

    for g in gold_list:
        if g.get("gold") not in GOLD_CLASSES:
            print("MALFORMED: gold %s has class %r" % (g.get("id"), g.get("gold")), file=sys.stderr)
            raise SystemExit(2)
    row_ids = [r["id"] for r in rows]
    if sorted(row_ids) != sorted(gold.keys()):
        print("MALFORMED: writer/gold id mismatch", file=sys.stderr)
        raise SystemExit(2)
    for r in rows:
        if r.get("session") not in sessions:
            print("MALFORMED: row %s cites unknown session" % r.get("id"), file=sys.stderr)
            raise SystemExit(2)

    judged = []
    for r in rows:
        g = gold[r["id"]]
        if g.get("origin") in ("synthetic", "probe-note") and not g.get("critic_pass"):
            continue
        judged.append(r)

    verdicts, agree = score(sessions, judged, gold)
    by_id = {v["id"]: v for v in verdicts}

    n_grounded = sum(1 for v in verdicts if v["derived"] == "grounded")
    n_sh = sum(1 for v in verdicts if v["derived"] == "spanless-headered")
    n_dang = sum(1 for v in verdicts if v["derived"] == "dangling")
    n_snh = sum(1 for v in verdicts if v["derived"] == "spanless-no-header")

    spanless_rows = [v for v in verdicts if v["derived"] in ("spanless-headered", "spanless-no-header")]
    s_rate = (n_sh / len(spanless_rows)) if spanless_rows else 0.0
    headered_rows = [r for r in judged if r.get("header") is not None and by_id[r["id"]]["derived"] in ("grounded", "dangling")]
    d_rate = 0.0
    if headered_rows:
        d_rate = sum(1 for r in headered_rows if by_id[r["id"]]["derived"] == "dangling") / len(headered_rows)
    denom = [v for v in verdicts if v["derived"] in ("grounded", "spanless-headered", "dangling")]
    g_rate = (n_grounded / len(denom)) if denom else 0.0

    swing_max, swing_id = 0.0, ""
    for v in verdicts:
        rest = [u for u in verdicts if u["id"] != v["id"]]
        rden = [u for u in rest if u["derived"] in ("grounded", "spanless-headered", "dangling")]
        rg = sum(1 for u in rden if u["derived"] == "grounded")
        g2 = (rg / len(rden)) if rden else 0.0
        delta = abs(g2 - g_rate)
        if delta > swing_max:
            swing_max, swing_id = delta, v["id"]

    kinds = kinds_covered(sessions, judged, gold)
    recall_sessions = sum(1 for s in sessions_list if s.get("spans"))

    summary = {
        "scorer": "l3-headers-score.py:deterministic-v1",
        "judged": len(judged),
        "legs": len({s.get("leg") for s in sessions_list}),
        "kinds_covered": kinds,
        "grounding_rate": round(g_rate, 4),
        "spanless_rate": round(s_rate, 4),
        "dangling_rate": round(d_rate, 4),
        "grounded": n_grounded,
        "spanless_ok": n_snh,
        "spanless_bad": n_sh,
        "dangling": n_dang,
        "agree": agree,
        "agree_denom": len(judged),
        "swing_max": round(swing_max, 4),
        "swing_id": swing_id,
        "recall": "%d/%d" % (recall_sessions, len(sessions_list)),
        "verdicts": verdicts,
    }
    print(json.dumps({"summary": summary}))

    if args.ledger:
        with open(args.ledger, "w", encoding="utf-8") as f:
            for v in verdicts:
                f.write(json.dumps(v) + "\n")
    if args.spot:
        accusations = [v for v in verdicts if v["derived"] in ("spanless-headered", "dangling")]
        witnesses = [v for v in verdicts if v["derived"] == "grounded"][: max(0, 10 - len(accusations[:10]))]
        with open(args.spot, "w", encoding="utf-8") as f:
            for v in (accusations[:10] + witnesses):
                f.write(json.dumps({"id": v["id"], "derived": v["derived"], "evidence": v["evidence"], "human_spot": "pending"}) + "\n")
    if args.dial:
        low = [v for v in verdicts if not v["agree"] or "abstain" in v["evidence"]]
        with open(args.dial, "w", encoding="utf-8") as f:
            for v in low:
                f.write(json.dumps({"id": v["id"], "derived": v["derived"], "gold": v["gold"], "evidence": v["evidence"]}) + "\n")


main()
