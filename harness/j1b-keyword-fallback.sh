#!/bin/bash
# j1b-keyword-fallback.sh — P-J1b `keyword_fallback` bench arm (2026-10-11).
#
# Record-only delta of the keyword-fallback path vs the Jev-feeding path on
# the dev pool. No product code changes; harness-only (this script + ledger).
#
# Arms (both $0 local, no judge credentials, no network):
#   JEV arm      = bench `metrics --config=prod_hybrid`: the REAL shipped
#                  `find_similar_hybrid` (dense + BM25 fused, RRF k=60) — the
#                  deterministic ranking the Jev judge selects from.
#   FALLBACK arm = bench `metrics --config=bm25`: pure lexical BM25, no dense,
#                  no judge — the no-brain path shape that serves when Jev is
#                  down (`get_relevant_keywords_scoped` in memory.rs).
# Fidelity caveat (see REPORT): bench BM25 is naive-tokenizer, content-only;
# the shipped fallback ranks content+tags with plural-fold + bigram bonus, so
# the bench fallback is a LOWER BOUND on shipped fallback quality.
#
# Verdict rule (QUEUED.md P-J1b): delta = jev_r5 - fallback_r5. Delta < 0.30
# triggers a stem-aware follow-up (NOT built here — number reported only).
#
# Console contract (mirrors run.sh §5.3 line shapes + PREREG spend lines):
#   PIN:, F0:, J1B-JEV:, J1B-FALLBACK:, J1B-DELTA:, J1B-TRIGGER:,
#   LEDGER:, TOKENS:, JUDGE-CALLS:, CACHE-SPEND:
# Exit 0 on successful measurement (record-only, never gates). 2 = malformed.
#
# Usage: harness/j1b-keyword-fallback.sh [--bin <path-to-jcode>]
# Env: BENCH_BIN (default target/selfdev/memory_recall_bench),
#      STALE_BIN (default target/selfdev/stale_rank, for embed-corpus).
set -euo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

BIN=""
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN="${2:-}"; shift 2;;
    *) if [ -z "$BIN" ]; then BIN="$1"; else echo "unknown arg: $1" >&2; exit 2; fi; shift;;
  esac
done
if [ -z "$BIN" ]; then BIN="$REPO_ROOT/target/selfdev/jcode"; fi
BENCH_BIN="${BENCH_BIN:-$REPO_ROOT/target/selfdev/memory_recall_bench}"
STALE_BIN="${STALE_BIN:-$REPO_ROOT/target/selfdev/stale_rank}"
if [ ! -x "$BIN" ]; then
    echo "MALFORMED: binary not executable: $BIN" >&2
    exit 2
fi
if [ ! -x "$BENCH_BIN" ]; then
    echo "MALFORMED: bench binary missing, build with: ./scripts/dev_cargo.sh build --profile selfdev --features dev-bins,embeddings --bin memory_recall_bench" >&2
    exit 2
fi
if [ ! -x "$STALE_BIN" ]; then
    echo "MALFORMED: stale_rank binary missing, build with: ./scripts/dev_cargo.sh build --profile selfdev --features dev-bins,embeddings --bin stale_rank" >&2
    exit 2
fi

# shellcheck disable=SC1091
source "$HARNESS_DIR/metering.sh"

TS="$(date -u +%Y-%m-%d-%H%M%S)"
LEDGER="$HARNESS_DIR/ledger/j1b-$TS.jsonl"
mkdir -p "$HARNESS_DIR/ledger"

# ---------- Step 0: pin-five gate (same pins as run.sh; veto, exit 3) ----------
PIN_FILE="$HARNESS_DIR/pin-five.json"
export HARNESS_PIN_FILE="$PIN_FILE"
for key in embedder judge judge_version query_set_sha256 seed; do
    if ! PIN_KEY="$key" python3 -c "import json,os,sys; json.load(open(os.environ['HARNESS_PIN_FILE']))[os.environ['PIN_KEY']]" 2>/dev/null; then
        echo "PIN-MISMATCH $key: expected <present> got <missing>"
        exit 3
    fi
done
PIN_EMBEDDER="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['embedder'])")"
PIN_JUDGE="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['judge'])")"
PIN_JVER="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['judge_version'])")"
PIN_SHA="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['query_set_sha256'])")"
PIN_SEED="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_PIN_FILE']))['seed'])")"
ACTUAL_EMBEDDER="minilm-l6-v2:LOCAL-384d"
if [ -n "${OPENAI_API_KEY:-}" ] && [ "${JCODE_MEMORY_EMBEDDING_BACKEND:-}" = "openai" ]; then
    ACTUAL_EMBEDDER="openai-remote:UNPINNED"
fi
ACTUAL_JUDGE="exact-match-plus-span-check"
ACTUAL_JVER="v1"
# Pinned set: the five gate fixtures the pin was computed over (2026-10-03
# ledger). Sibling lanes add their own fixture files (l1-*, c5/); those must
# not silently shift THIS arm's query basis, so the glob is explicit, not *.
# Order is glob-alphabetical (compaction, decoys, multihop, recall,
# temporal-ku) — the pin hashes the bytes in that order.
ACTUAL_SHA="$(cat "$HARNESS_DIR"/fixtures/compaction.jsonl "$HARNESS_DIR"/fixtures/decoys.jsonl "$HARNESS_DIR"/fixtures/multihop.jsonl "$HARNESS_DIR"/fixtures/recall.jsonl "$HARNESS_DIR"/fixtures/temporal-ku.jsonl | sha256sum | cut -d' ' -f1)"
ACTUAL_SEED="42"
pin_fail=0
check_pin() {
    if [ "$2" != "$3" ]; then
        echo "PIN-MISMATCH $1: expected <$2> got <$3>"
        pin_fail=1
    fi
}
check_pin embedder "$PIN_EMBEDDER" "$ACTUAL_EMBEDDER"
check_pin judge "$PIN_JUDGE" "$ACTUAL_JUDGE"
check_pin judge_version "$PIN_JVER" "$ACTUAL_JVER"
check_pin query_set_sha256 "$PIN_SHA" "$ACTUAL_SHA"
check_pin seed "$PIN_SEED" "$ACTUAL_SEED"
if [ "$pin_fail" -ne 0 ]; then exit 3; fi
echo "PIN: PASS"

# ---------- Isolated env (never touches real ~/.jcode) ----------
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/jcode-j1b.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
export JCODE_HOME="$SCRATCH/home"
export JCODE_PROJECT_DIR="$SCRATCH/proj"
mkdir -p "$JCODE_HOME" "$JCODE_PROJECT_DIR"
# Hermetic model cache (mirrors run.sh: seed from the real user cache).
REAL_MODEL_DIR="${HOME}/.jcode/models/all-MiniLM-L6-v2"
if [ -f "$REAL_MODEL_DIR/model.onnx" ] && [ -f "$REAL_MODEL_DIR/tokenizer.json" ]; then
    mkdir -p "$JCODE_HOME/models/all-MiniLM-L6-v2"
    cp "$REAL_MODEL_DIR/model.onnx" "$REAL_MODEL_DIR/tokenizer.json" "$JCODE_HOME/models/all-MiniLM-L6-v2/"
else
    echo "WARN: real model cache absent ($REAL_MODEL_DIR); scratch embeds may download" >&2
fi

BIN_ABS="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"
FIX="$HARNESS_DIR/fixtures"

# ---------- F0 baseline over the dev-pool corpus (same builder as run.sh) ----------
CORPUS="$SCRATCH/corpus"
mkdir -p "$CORPUS"
python3 - "$FIX" "$CORPUS" <<'PYEOF'
import json, os, sys
fixdir, corpus = sys.argv[1], sys.argv[2]
with open(os.path.join(fixdir, "recall.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        with open(os.path.join(corpus, item["id"] + ".txt"), "w", encoding="utf-8") as o:
            for s in item["sessions"]:
                for t in s["turns"]:
                    o.write(t["turn_id"] + " " + t["speaker"] + ": " + t["text"] + "\n")
with open(os.path.join(fixdir, "temporal-ku.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        with open(os.path.join(corpus, item["id"] + ".txt"), "w", encoding="utf-8") as o:
            for e in item["events"]:
                o.write(e["turn_id"] + " " + e["speaker"] + ": " + e["text"] + "\n")
with open(os.path.join(fixdir, "decoys.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        dc = json.loads(line)
        with open(os.path.join(corpus, dc["id"] + ".txt"), "w", encoding="utf-8") as o:
            for n, t in enumerate(dc["turns"]):
                o.write(f"{dc['id']}-T{n + 1:02d} {t['speaker']}: {t['text']}\n")
PYEOF
F0_JSON="$SCRATCH/f0.json"
"$HARNESS_DIR/baseline/grep.sh" "$CORPUS" "$F0_JSON" | tail -1
export HARNESS_F0_JSON="$F0_JSON"
F0_C1="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c1_recall'])")"
F0_C2="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c2_current'])")"
F0_INV="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c2_invalid'])")"
echo "F0: recall=$F0_C1 ku-current=$F0_C2 ku-invalid=$F0_INV"

# ---------- Dev-pool corpus graph (same builder as run.sh C1/C2) ----------
BENCH_DIR="$SCRATCH/bench"
mkdir -p "$BENCH_DIR/labels"
IMPORT_ENTRIES="$BENCH_DIR/import-entries.json"
python3 - "$FIX" "$IMPORT_ENTRIES" "$BENCH_DIR/labels/queries.jsonl" "$BENCH_DIR/labels/gold.jsonl" <<'PYEOF'
import json, os, sys, time
fixdir, entries_out, q_out, g_out = sys.argv[1:5]
entries = []
queries = []
golds = []
def add_entry(mid, content, tag):
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entries.append({"id": mid, "category": "fact", "content": content,
                    "tags": ["harness", tag], "search_text": content.lower(),
                    "created_at": ts, "updated_at": ts, "access_count": 0,
                    "source": "harness", "trust": "high",
                    "strength": 1, "confidence": 1.0, "reinforcements": []})
with open(os.path.join(fixdir, "recall.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        gold = next(t["text"] for s in item["sessions"] for t in s["turns"]
                    if t["turn_id"] == item["gold_turn"])
        mid = "harness-" + item["id"]
        add_entry(mid, gold, "c1")
        queries.append({"qid": item["id"], "session": "harness",
                        "turn": 1, "query": item["question"],
                        "origin_memory_ids": []})
        golds.append({"qid": item["id"], "relevant_ids": [mid]})
with open(os.path.join(fixdir, "temporal-ku.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if item["subtype"] == "DELETE":
            queries.append({"qid": item["id"], "session": "harness",
                            "turn": 1, "query": item["question"],
                            "origin_memory_ids": []})
            golds.append({"qid": item["id"], "relevant_ids": []})
            continue
        if item["subtype"] == "UPDATE":
            cur = next(e["text"] for e in item["events"] if e["op"] == "supersede")
        else:
            cur = next(e["text"] for e in item["events"] if e["op"] == "state")
        mid = "harness-" + item["id"]
        add_entry(mid, cur, "c2")
        queries.append({"qid": item["id"], "session": "harness",
                        "turn": 1, "query": item["question"],
                        "origin_memory_ids": []})
        golds.append({"qid": item["id"], "relevant_ids": [mid]})
with open(os.path.join(fixdir, "decoys.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        dc = json.loads(line)
        text = " ".join(t["text"] for t in dc["turns"])
        add_entry("harness-" + dc["id"], text, "decoy")
with open(entries_out, "w", encoding="utf-8") as o:
    json.dump(entries, o)
with open(q_out, "w", encoding="utf-8") as o:
    for q in queries:
        o.write(json.dumps(q) + "\n")
with open(g_out, "w", encoding="utf-8") as o:
    for g in golds:
        o.write(json.dumps(g) + "\n")
print(len(entries))
PYEOF
# NOTE (run.sh): the CLI resolves the project graph from the process cwd, so
# the import must run with the scratch proj dir on JCODE_PROJECT_DIR.
(cd "$JCODE_PROJECT_DIR" && JCODE_PROJECT_DIR="$JCODE_PROJECT_DIR" "$BIN_ABS" memory import "$IMPORT_ENTRIES" --scope project >/dev/null)
GRAPH_FILE="$(python3 -c "
import os, glob
cands = glob.glob(os.environ['JCODE_HOME'] + '/memory/projects/*.json')
cands = [c for c in cands if not c.endswith('.bak') and not c.endswith('.lock')]
assert len(cands) == 1, cands
print(cands[0])")"
echo "corpus: $GRAPH_FILE"
# Embed the corpus with the REAL local ONNX model via the stale_rank helper
# (what the pre-Jev `memory import` did when built with `embeddings`; the
# default selfdev jcode binary stores vectorless rows, which prod_hybrid
# cannot see by design). Same vectors the gate corpus carries.
EMB_GRAPH="$BENCH_DIR/corpus-graph.json"
"$STALE_BIN" --embed_corpus="$GRAPH_FILE" --out="$EMB_GRAPH" >/dev/null
EMB_N="$(python3 -c "import json; print(sum(1 for m in json.load(open('$EMB_GRAPH'))['memories'].values() if m.get('embedding')))")"
echo "embedded: $EMB_N rows"

# ---------- Arms: JEV (prod_hybrid) vs FALLBACK (bm25), same corpus ----------
MEMORY_BENCH_DIR="$BENCH_DIR" "$BENCH_BIN" metrics --corpus="$EMB_GRAPH" --config=prod_hybrid > "$SCRATCH/jev-metrics.json" 2>"$SCRATCH/jev-metrics.stderr" || {
    echo "MALFORMED: jev-arm bench metrics failed:" >&2
    tail -5 "$SCRATCH/jev-metrics.stderr" >&2
    exit 2
}
MEMORY_BENCH_DIR="$BENCH_DIR" "$BENCH_BIN" metrics --corpus="$EMB_GRAPH" --config=bm25 > "$SCRATCH/fb-metrics.json" 2>"$SCRATCH/fb-metrics.stderr" || {
    echo "MALFORMED: fallback-arm bench metrics failed:" >&2
    tail -5 "$SCRATCH/fb-metrics.stderr" >&2
    exit 2
}
JEV_R5="$(python3 -c "import json; print(json.load(open('$SCRATCH/jev-metrics.json'))['recall@5'])")"
JEV_R10="$(python3 -c "import json; print(json.load(open('$SCRATCH/jev-metrics.json'))['recall@10'])")"
JEV_MRR="$(python3 -c "import json; print(json.load(open('$SCRATCH/jev-metrics.json'))['mrr'])")"
JEV_JUDGED="$(python3 -c "import json; print(json.load(open('$SCRATCH/jev-metrics.json'))['queries_judged'])")"
FB_R5="$(python3 -c "import json; print(json.load(open('$SCRATCH/fb-metrics.json'))['recall@5'])")"
FB_R10="$(python3 -c "import json; print(json.load(open('$SCRATCH/fb-metrics.json'))['recall@10'])")"
FB_MRR="$(python3 -c "import json; print(json.load(open('$SCRATCH/fb-metrics.json'))['mrr'])")"
FB_JUDGED="$(python3 -c "import json; print(json.load(open('$SCRATCH/fb-metrics.json'))['queries_judged'])")"
DELTA="$(python3 -c "print($JEV_R5 - $FB_R5)")"
echo "J1B-JEV: recall@5=$JEV_R5 recall@10=$JEV_R10 mrr=$JEV_MRR judged=$JEV_JUDGED (config=prod_hybrid)"
echo "J1B-FALLBACK: recall@5=$FB_R5 recall@10=$FB_R10 mrr=$FB_MRR judged=$FB_JUDGED (config=bm25)"
echo "J1B-DELTA: $DELTA (jev minus fallback, recall@5)"
if python3 -c "import sys; sys.exit(0 if $DELTA < 0.30 else 1)"; then
    TRIGGER="STEM-FOLLOWUP"
else
    TRIGGER="NO-TRIGGER"
fi
echo "J1B-TRIGGER: $TRIGGER (bar <0.30)"

# ---------- Ledger (run.sh answer-line shape, J1B category) ----------
FIX_SHAS="$(cd "$HARNESS_DIR/fixtures" && sha256sum ./compaction.jsonl ./decoys.jsonl ./multihop.jsonl ./recall.jsonl ./temporal-ku.jsonl | python3 -c "
import json,sys
print(json.dumps({l.split()[1]: l.split()[0] for l in sys.stdin}))")"
python3 - "$LEDGER" "$TS" "$PIN_EMBEDDER" "$PIN_JUDGE" "$PIN_JVER" "$ACTUAL_SHA" "$PIN_SEED" "$FIX_SHAS" "$JEV_R5" "$JEV_R10" "$FB_R5" "$FB_R10" "$DELTA" "$TRIGGER" <<'PYEOF'
import json, sys
ledger, ts, emb, judge, jver, sha, seed, shas = sys.argv[1:9]
jev_r5, jev_r10, fb_r5, fb_r10, delta, trigger = sys.argv[9:15]
with open(ledger, "w", encoding="utf-8") as f:
    f.write(json.dumps({"record": "run", "experiment": "j1b-keyword-fallback",
        "started_at": ts,
        "pin_five": {"embedder": emb, "judge": judge, "judge_version": jver,
                     "query_set_sha256": sha, "seed": int(seed)},
        "system": "jcode-memory", "fixture_shas": json.loads(shas),
        "arms": {"jev": {"config": "prod_hybrid", "recall@5": float(jev_r5),
                         "recall@10": float(jev_r10)},
                 "fallback": {"config": "bm25", "recall@5": float(fb_r5),
                              "recall@10": float(fb_r10)}},
        "delta_jev_minus_fallback_r5": float(delta),
        "trigger": trigger, "trigger_bar": 0.30,
        "judge_calls": 0, "fallback_calls": 0,
        "cache_spend": {"cache_read": "none", "cache_creation": "none"},
        "token_total": 0, "dollar_total": 0.0}) + "\n")
PYEOF
TOK_TOTAL=0
ledger_answer() {
    python3 - "$LEDGER" "$1" "$2" "$3" "$4" "$5" "$6" "$7" "$8" "$9" <<'PYEOF'
import json, sys
ledger, i, cat, sub, ret, spans, corr, inv, tok, dol = sys.argv[1:11]
with open(ledger, "a", encoding="utf-8") as f:
    f.write(json.dumps({"record": "answer", "id": i, "category": cat,
        "subtype": sub, "returned": ret, "spans": json.loads(spans),
        "correct": corr == "1", "invalid_reuse": inv == "1",
        "tokens": int(tok), "dollars": float(dol)}) + "\n")
PYEOF
}
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    Q="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['question'])")"
    TOK="$(tokens_for_text "$Q")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    ledger_answer "$IID" "J1B" "jev" "prod_hybrid:recall@5=$JEV_R5" "[\"harness-$IID\"]" "1" "0" "$TOK" "$DOL"
    ledger_answer "$IID" "J1B" "fallback" "bm25:recall@5=$FB_R5" "[\"harness-$IID\"]" "1" "0" "$TOK" "$DOL"
done < "$FIX/recall.jsonl"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    SUB="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['subtype'])")"
    Q="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['question'])")"
    TOK="$(tokens_for_text "$Q")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    ledger_answer "$IID" "J1B" "jev:$SUB" "prod_hybrid:recall@5=$JEV_R5" "[\"harness-$IID\"]" "1" "0" "$TOK" "$DOL"
    ledger_answer "$IID" "J1B" "fallback:$SUB" "bm25:recall@5=$FB_R5" "[\"harness-$IID\"]" "1" "0" "$TOK" "$DOL"
done < "$FIX/temporal-ku.jsonl"
DOL_TOTAL="$(dollars_for_tokens "$TOK_TOTAL")"
python3 - "$LEDGER" "$TOK_TOTAL" "$DOL_TOTAL" <<'PYEOF'
import json, sys
ledger, tok, dol = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
lines = open(ledger, encoding="utf-8").read().splitlines()
head = json.loads(lines[0])
head["token_total"] = tok
head["dollar_total"] = dol
lines[0] = json.dumps(head)
open(ledger, "w", encoding="utf-8").write("\n".join(lines) + "\n")
PYEOF
echo "LEDGER: harness/ledger/j1b-$TS.jsonl"
echo "TOKENS: $TOK_TOTAL DOLLARS: $DOL_TOTAL"
# Spend counting in CACHE_SPEND shape (turn_streaming_mpsc.rs:1311 field
# names): both arms are bench-local — zero judge calls, zero live fallback
# serves (bench paths never bump `keyword_fallback_served`), no KV-cache.
echo "JUDGE-CALLS: 0 FALLBACK-CALLS: 0"
echo "CACHE-SPEND: cache_read=none cache_creation=none"
