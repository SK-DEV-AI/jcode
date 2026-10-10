#!/bin/bash
# d2-select-compare.sh — D2 judge-gating experiment driver (2026-10-10).
# Compares A-det (prod_hybrid bench arm, $0 local) vs A-judge (real Jev
# select via the shipped CLI surface) on the frozen blinds, per query class
# (clean vs confusable by deterministic margin terciles).
#
# Pre-registration: exec/fixwave4-d2/PREREG.md (read it first; the decision
# rule, fallback rule, margin rule, and spend bound are pinned there).
# Scope: harness/ experiment files only. No crates/ changes.
#
# Usage:
#   harness/d2-select-compare.sh adet     # A-det re-score both blinds ($0)
#   harness/d2-select-compare.sh ajudge   # A-judge pass (<=20 Jev calls)
#   harness/d2-select-compare.sh score    # stratify + score from ledgers
# Env: JCODE_BIN (default target/selfdev/jcode),
#      BENCH_BIN (default target/selfdev/memory_recall_bench),
#      JCODE_MEMORY_JEV_PROVIDER (default proxy), OUT (default exec/fixwave4-d2).
set -u
HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$HARNESS_DIR/.."
REPO_ROOT="$(pwd)"
WORK=/home/sk/session-root/work/jcode
OUT="${OUT:-$WORK/exec/fixwave4-d2}"
JCODE_BIN="${JCODE_BIN:-$REPO_ROOT/target/selfdev/jcode}"
BENCH_BIN="${BENCH_BIN:-$REPO_ROOT/target/selfdev/memory_recall_bench}"
export JCODE_MEMORY_JEV_PROVIDER="${JCODE_MEMORY_JEV_PROVIDER:-proxy}"

cmd="${1:-}"
case "$cmd" in
  adet)
    for set in 03-heldout 04-multihop; do
      echo "== A-det $set =="
      MEMORY_BENCH_DIR="$WORK/phase3/$set/blind" "$BENCH_BIN" metrics \
        --corpus="$WORK/phase3/$set/blind/corpus-graph.json" \
        --config=prod_hybrid 2>"$OUT/adet-$set.stderr" | tee "$OUT/adet-$set.json"
    done
    ;;
  ajudge)
    # Per-query REAL Jev select on the frozen blind corpora.
    # One isolated JCODE_HOME + isolated CWD per blind set. The CLI resolves
    # the project graph from the process cwd (run_memory_command_for_dir
    # (current_dir)), so the driver cds into the probe dir (the SAME dir for
    # import and search => same DefaultHasher slot => import and search share
    # one graph file). Seed = overwrite that slot file with the frozen blind
    # corpus graph. Pool = full active set (11/19 rows: well under the 72-cap,
    # so the judge sees exactly what prod would hand it, no truncation).
    # Scoring: memory search --semantic prints kept ids (id: <memid>);
    # recall@5 = gold ids present in kept set (kept <= 5 by the select limit).
    python3 - "$WORK" "$OUT" "$JCODE_BIN" <<'PYEOF'
import json, os, subprocess, sys, glob
work, out, bin = sys.argv[1:4]
sets = ("03-heldout", "04-multihop")
ledger_path = os.path.join(out, "ajudge-ledger.jsonl")
if os.path.exists(ledger_path):
    os.remove(ledger_path)
calls = 0
for s in sets:
    scratch = os.path.join(out, f"ajudge-home-{s}")
    probe = os.path.join(out, f"ajudge-probe-{s}")
    os.makedirs(scratch + "/memory/projects", exist_ok=True)
    os.makedirs(probe, exist_ok=True)
    # Credentials live under app_config_dir() = $JCODE_HOME/config/jcode
    # when JCODE_HOME is set. Copy the proxy key file into the scratch
    # config dir so the isolated run resolves the SAME credential without
    # touching the real home (read-only copy of one key file).
    cfgd = os.path.join(scratch, "config", "jcode")
    os.makedirs(cfgd, exist_ok=True)
    key_src = os.path.expanduser("~/.config/jcode/opencode-proxy.env")
    key_dst = os.path.join(cfgd, "opencode-proxy.env")
    if os.path.exists(key_src):
        with open(key_src, "rb") as f:
            data = f.read()
        with open(os.open(key_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(data)
    # Seed: import ONE row with cwd=probe to reveal the slot file, then
    # overwrite that slot with the frozen corpus graph (byte-identical to
    # what the A-det bench arm reads: same ids, same embeddings).
    one = [{"id": "d2probe", "category": "fact", "content": "probe",
            "tags": ["d2"], "search_text": "probe",
            "created_at": "2026-10-01T00:00:00Z",
            "updated_at": "2026-10-01T00:00:00Z",
            "access_count": 0, "source": "d2", "trust": "high",
            "strength": 1, "confidence": 1.0, "reinforcements": []}]
    oj = os.path.join(out, "ajudge-one.json")
    json.dump(one, open(oj, "w"))
    env = dict(os.environ, JCODE_HOME=scratch)
    subprocess.run([bin, "memory", "import", oj, "--scope", "project"],
                   env=env, cwd=probe, capture_output=True, text=True)
    slots = glob.glob(scratch + "/memory/projects/*.json")
    assert len(slots) == 1, slots
    frozen = work + f"/phase3/{s}/blind/corpus-graph.json"
    data = open(frozen, encoding="utf-8").read()
    open(slots[0], "w", encoding="utf-8").write(data)
    # Per-query Jev calls.
    labels = work + f"/phase3/{s}/blind/labels"
    queries = [json.loads(l) for l in open(labels + "/queries.jsonl") if l.strip()]
    gold = {g["qid"]: g["relevant_ids"]
            for g in (json.loads(l) for l in open(labels + "/gold.jsonl") if l.strip())}
    for q in queries:
        qid = q["qid"]
        env2 = dict(os.environ, JCODE_HOME=scratch)
        r = subprocess.run([bin, "memory", "search", "--semantic", q["query"]],
                           env=env2, cwd=probe, capture_output=True, text=True, timeout=300)
        calls += 1
        kept, err = [], None
        if r.returncode == 0:
            for line in r.stdout.splitlines():
                line = line.strip()
                if line.startswith("id:"):
                    kept.append(line.split("id:")[1].split()[0])
        else:
            err = (r.stderr or r.stdout)[-500:]
        rel = set(gold.get(qid, []))
        row = {"qid": qid, "set": s, "arm": "ajudge" if err is None else "jfallback",
               "kept": kept, "gold": sorted(rel),
               "hit": sorted(rel & set(kept)), "error": err,
               "query_chars": len(q["query"])}
        open(ledger_path, "a", encoding="utf-8").write(json.dumps(row) + "\n")
        print(f"{qid}: arm={row['arm']} kept={len(kept)} hit={len(row['hit'])}/{len(rel)}")
print(f"JUDGE-CALLS: {calls}")
PYEOF
    ;;
  score)
    # Stratify by A-det margin terciles + score both arms. A-det per-query
    # ranks come from adet margins (d2-margins.json); paired cells per PREREG P4.
    python3 - "$OUT" <<'PYEOF'
import json, os
out = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUT", ".")
m = json.load(open(os.path.join(out, "d2-margins.json")))
led = [json.loads(l) for l in open(os.path.join(out, "ajudge-ledger.jsonl")) if l.strip()]
margins = sorted(m["queries"], key=lambda r: r["margin"])
n = len(margins)
cut = max(1, n // 3)
conf = set(r["qid"] for r in margins[:cut])
terc = margins[cut - 1]["margin"] if margins else 0.0
print(f"MARGIN-TERCILE: bottom-{cut}/{n} confusable, boundary={terc:.6f}")
cells = {"beneficial-route": 0, "harmful-route": 0, "both-correct": 0, "both-wrong": 0}
strata = {"confusable": dict(cells), "clean": dict(cells)}
for row in led:
    qid = row["qid"]
    det = next((r for r in margins if r["qid"] == qid), None)
    if det is None:
        continue
    s = "confusable" if qid in conf else "clean"
    # A-det correct = gold covered by det top-5 (from adet per-query run);
    # A-judge correct = gold covered by kept set. Multi-gold: recall==1.0.
    d_ok = det["det_r5"] >= 1.0 - 1e-9
    j_ok = (len(row["hit"]) == len(row["gold"])) if row["gold"] else True
    if d_ok and not j_ok:
        cells["beneficial-route"] += 1; strata[s]["beneficial-route"] += 1
    elif j_ok and not d_ok:
        cells["harmful-route"] += 1; strata[s]["harmful-route"] += 1
    elif j_ok and d_ok:
        cells["both-correct"] += 1; strata[s]["both-correct"] += 1
    else:
        cells["both-wrong"] += 1; strata[s]["both-wrong"] += 1
print("PAIRED-CELLS-ALL: " + json.dumps(cells))
for s in ("confusable", "clean"):
    print(f"PAIRED-CELLS-{s.upper()}: " + json.dumps(strata[s]))
PYEOF
    ;;
  *)
    echo "usage: d2-select-compare.sh {adet|ajudge|score}" >&2
    exit 2
    ;;
esac
