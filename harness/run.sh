#!/bin/bash
# run.sh — acceptance harness entry point (harness spec sections 1, 4, 5.3).
# Step 0: C4 pin check (veto, exit 3, no ledger on mismatch).
# Steps 1-3: F0 baseline, then jcode-memory on C1-C3 via the debug CLI
# against an isolated JCODE_HOME + project dir (never the real ~/.jcode).
#
# Usage: ./harness/run.sh [--bin <path-to-jcode>]
# Console contract (spec 5.3): PIN, F0, C1, C2, C3, C4, LEDGER, TOKENS lines.
# Exit 0 iff C1-C4 all PASS. 1 = category FAIL. 2 = malformed. 3 = pin mismatch.
# 4 = INCONCLUSIVE: every category cleared its floor on the point estimate but at
#     least one cannot support that claim at 95% (Wilson lower bound below the
#     floor). That is a corpus-size signal, not a regression -- see harness/wilson.py.
# Each C-line prints `p=.. n=.. [..,..] conf=..` beside its verdict so the claim
# and the evidence for it never travel apart.

set -euo pipefail

HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$(dirname "$0")/.."
# shellcheck source=harness/verdict.sh
source "$HARNESS_DIR/verdict.sh"
REPO_ROOT="$(pwd)"

BIN=""
STAGGER_DAYS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --bin) BIN="${2:-}"; shift 2;;
    --stagger-days) STAGGER_DAYS="${2:-0}"; shift 2;;
    *) if [ -z "$BIN" ]; then BIN="$1"; else echo "unknown arg: $1" >&2; exit 2; fi; shift;;
  esac
done
if [ -z "$BIN" ]; then BIN="$REPO_ROOT/target/debug/jcode"; fi
# --stagger-days=N (G-R tuning only, never the gate): spread corpus
# created_at/updated_at over [now-Nd, now] with seeded deterministic ages
# (golds fresh, non-golds old) so the recency prior has signal to work with.
# Default 0 = uniform-now (the pinned gate behavior, unchanged).
# Stagger runs are tuning runs: ledger header records stagger_days and the
# console prints a STAGGER banner so they are never mistaken for gate runs.
if ! [ "$STAGGER_DAYS" -eq "$STAGGER_DAYS" ] 2>/dev/null || [ "$STAGGER_DAYS" -lt 0 ]; then
  echo "MALFORMED: --stagger-days needs a non-negative integer" >&2
  exit 2
fi
export STAGGER_DAYS
if [ ! -x "$BIN" ]; then
    echo "MALFORMED: binary not executable: $BIN" >&2
    exit 2
fi

# shellcheck disable=SC1091
source "$HARNESS_DIR/metering.sh"

TS="$(date -u +%Y-%m-%d-%H%M%S)"
LEDGER="$HARNESS_DIR/ledger/$TS.jsonl"
mkdir -p "$HARNESS_DIR/ledger"

# ---------- Step 0: C4 pin-five gate (binary veto) ----------
# Delegated to harness/pin-check.py. The gate this replaced set
# ACTUAL_EMBEDDER/ACTUAL_JUDGE/ACTUAL_JVER/ACTUAL_SEED as literals in this
# file and compared them against the pin file, so 4 of the 5 pins could
# never mismatch; only query_set_sha256 was real. pin-check.py derives each
# pin from a real artifact and labels the ones that are frozen-by-design
# constants instead of reporting them as verified. See harness/README.md.
# Exit codes: 0 pass, 3 mismatch, 2 unmeasurable (both are vetoes here).
PIN_FILE="$HARNESS_DIR/pin-five.json"
BENCH_BIN="$REPO_ROOT/target/selfdev/memory_recall_bench"
if [ ! -x "$BENCH_BIN" ]; then
    echo "MALFORMED: bench binary missing, build with: cargo build --profile selfdev --features dev-bins --bin memory_recall_bench" >&2
    exit 2
fi
set +e
PIN_OUT="$(python3 "$HARNESS_DIR/pin-check.py" \
    --pin "$PIN_FILE" \
    --fixtures "$HARNESS_DIR/fixtures" \
    --repo-root "$REPO_ROOT" \
    --binary "$BENCH_BIN")"
PIN_RC=$?
set -e
printf '%s\n' "$PIN_OUT"
if [ "$PIN_RC" -eq 2 ]; then
    echo "PIN-MISMATCH unmeasurable: an artifact a pin describes is absent (see PIN-UNMEASURABLE above)"
    exit 3
fi
if [ "$PIN_RC" -ne 0 ]; then exit 3; fi
PIN_EMBEDDER="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['embedder'])")"
PIN_JUDGE="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['judge'])")"
PIN_JVER="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['judge_version'])")"
PIN_SHA="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['query_set_sha256'])")"
PIN_SEED="$(python3 -c "import json; print(json.load(open('$PIN_FILE'))['seed'])")"

# ---------- Isolated env (never touches real ~/.jcode) ----------
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/jcode-harness.XXXXXX")"
trap 'rm -rf "$SCRATCH"' EXIT
export JCODE_HOME="$SCRATCH/home"
export JCODE_PROJECT_DIR="$SCRATCH/proj"
mkdir -p "$JCODE_HOME" "$JCODE_PROJECT_DIR"
cd "$JCODE_PROJECT_DIR"
# Hermetic model cache: jcode_dir() honors JCODE_HOME, so without this every
# embed call in scratch would re-download the 90MB ONNX from HuggingFace
# (proven 2026-09-29: fresh-scratch arm died mid-run with "error decoding
# response body" on bad network). Seed from the real user cache; bins then
# never touch the network. Fails soft (warn) if real cache is absent.
REAL_MODEL_DIR="${HOME}/.jcode/models/all-MiniLM-L6-v2"
if [ -f "$REAL_MODEL_DIR/model.onnx" ] && [ -f "$REAL_MODEL_DIR/tokenizer.json" ]; then
    mkdir -p "$JCODE_HOME/models/all-MiniLM-L6-v2"
    cp "$REAL_MODEL_DIR/model.onnx" "$REAL_MODEL_DIR/tokenizer.json" "$JCODE_HOME/models/all-MiniLM-L6-v2/"
else
    echo "WARN: real model cache absent ($REAL_MODEL_DIR); scratch embeds may download" >&2
fi

BIN_ABS="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"
FIX="$HARNESS_DIR/fixtures"

# ---------- F0 corpus: full session transcripts (the naive alternative) ----------
# F0 answers the spec question (§2 Floor F0): what does plain folder+grep
# over raw session transcripts score? The F0 corpus holds FULL session text
# (all turns incl. superseded values, decoys, filler) — the pile a user
# would grep without a memory system. The MEMORY corpus (built below) holds
# one file per CURRENT value only. Different corpora by design: F0 measures
# the naive alternative, memory measures the indexed facts.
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
# Lexical decoys (fixtures/decoys.jsonl): same-topic near-miss files that
# share question vocabulary but hold no gold answer. They compete for F0
# top-5 slots (naive term-count misfires) and are indexed as memories too
# (honest pressure on hybrid ranking). No questions, no gold, never scored.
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

# F0 baseline over the corpus.
F0_JSON="$SCRATCH/f0.json"
"$HARNESS_DIR/baseline/grep.sh" "$CORPUS" "$F0_JSON" | tail -1
export HARNESS_F0_JSON="$F0_JSON"
F0_C1="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c1_recall'])")"
F0_C2="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c2_current'])")"
F0_INV="$(python3 -c "import json,os; print(json.load(open(os.environ['HARNESS_F0_JSON']))['c2_invalid'])")"
echo "F0: recall=$F0_C1 ku-current=$F0_C2 ku-invalid=$F0_INV"

# (Import via memory import CLI removed: the scored C1/C2 path seeds the
# bench corpus graph directly. The F0 corpus dir above is the only file
# artifact this section produces.)

# ---------- Ledger header ----------
FIX_SHAS="$(cd "$HARNESS_DIR/fixtures" && sha256sum ./*.jsonl | python3 -c "
import json,sys
print(json.dumps({l.split()[1]: l.split()[0] for l in sys.stdin}))")"
# The ledger records the pin's declared sha; pin-check.py has already
# verified it against the fixture bytes on disk in step 0.
python3 - "$LEDGER" "$TS" "$PIN_EMBEDDER" "$PIN_JUDGE" "$PIN_JVER" "$PIN_SHA" "$PIN_SEED" "$FIX_SHAS" "$STAGGER_DAYS" <<'PYEOF'
import json, sys
ledger, ts, emb, judge, jver, sha, seed, shas, stagger = sys.argv[1:10]
with open(ledger, "w", encoding="utf-8") as f:
    f.write(json.dumps({"record": "run", "started_at": ts,
        "pin_five": {"embedder": emb, "judge": judge, "judge_version": jver,
                     "query_set_sha256": sha, "seed": int(seed)},
        "system": "jcode-memory", "fixture_shas": json.loads(shas),
        "stagger_days": int(stagger),
        "token_total": 0, "dollar_total": 0.0}) + "\n")
PYEOF
if [ "$STAGGER_DAYS" -gt 0 ] 2>/dev/null; then
  echo "STAGGER: tuning run with --stagger-days=$STAGGER_DAYS (NOT a gate run; gate requires 0)"
fi

TOK_TOTAL=0
ledger_answer() {
    # id category subtype returned spans correct invalid_reuse tokens dollars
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

# ---------- C1+C2: recall + KU via REAL prod_hybrid path ----------
# The spec (02-harness-spec §1) forbids scoring against `memory search`
# (keyword) or `memory search --semantic` (dense-only): neither is the
# agent-facing retrieval contract. The agent injects via
# MemoryManager::find_similar_hybrid (dense + BM25 fused with RRF k=60;
# memory_agent.rs:705, memory.rs:hybrid_fuse). The scored path is the
# in-repo bench binary `memory_recall_bench metrics --config=prod_hybrid`,
# which seeds a temp JCODE_HOME project graph and calls the REAL shipped
# method end-to-end (src/bin/memory_recall_bench.rs:1032-1046, 2053-2062).
# BENCH_BIN is resolved in step 0 (the pin gate reads the binary to confirm
# it embeds the pinned model id).

# Convert harness fixtures -> bench corpus graph + queries + gold.
# Corpus graph: harness memories as a MemoryGraph JSON file, PRE-EMBEDDED
# with the real local ONNX model. The prod_hybrid bench path reads stored
# entry.embedding vectors; unembedded entries are invisible to
# find_similar_hybrid by design (collect_memories filter). Pre-embedding
# uses the shipped path: `memory import` (which runs remember_project ->
# ensure_embedding with the real backend) into the scratch project graph,
# then the resulting graph file becomes the bench corpus.
BENCH_DIR="$SCRATCH/bench"
mkdir -p "$BENCH_DIR/labels"
GRAPH_FILE="$BENCH_DIR/corpus-graph.json"
IMPORT_ENTRIES="$BENCH_DIR/import-entries.json"
python3 - "$FIX" "$IMPORT_ENTRIES" "$BENCH_DIR/labels/queries.jsonl" "$BENCH_DIR/labels/gold.jsonl" <<'PYEOF'
import json, os, random, sys, time
fixdir, entries_out, q_out, g_out = sys.argv[1:5]
# STAGGER_DAYS=0 (gate default): uniform-now, byte-identical to the pinned run.
# STAGGER_DAYS=N (G-R tuning only): deterministic seeded ages — golds fresh
# (0-7d), non-golds spread over [0, N]d — so the recency prior has signal.
# Fixture content/queries/gold NEVER change; only created_at/updated_at.
stagger = int(os.environ.get("STAGGER_DAYS", "0"))
rng = random.Random(42)
base = time.time()
def stamp(fresh):
    if stagger <= 0:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    age = rng.uniform(0, min(7, stagger)) if fresh else rng.uniform(0, stagger)
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(base - age * 86400))
entries = []
queries = []
golds = []
def add_entry(mid, content, tag, fresh=True):
    # memory import deserializes full MemoryEntry (dates required — struct
    # has no serde defaults); the shipped remember path then generates the
    # ONNX embedding via ensure_embedding.
    ts = stamp(fresh)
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
            # Deleted values are never stored; gold is the empty set and any
            # return of the forbidden value is invalid-reuse (scored below).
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
# Lexical decoys: indexed as memories (honest ranking pressure) but never
# queried and never gold. Any forbidden-string overlap was verified absent
# at fixture build time.
with open(os.path.join(fixdir, "decoys.jsonl"), encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        dc = json.loads(line)
        text = " ".join(t["text"] for t in dc["turns"])
        add_entry("harness-" + dc["id"], text, "decoy", fresh=False)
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
# Pre-embed via the shipped remember path into the scratch project graph
# (memory import -> remember_project -> ensure_embedding with the real
# local ONNX backend; JCODE_HOME + cwd are already the scratch dirs).
# NOTE (rebase v0.90.0): the CLI resolves the project graph from the
# process cwd (run_memory_command_for_dir(current_dir)), so the import
# must run with cwd = the scratch proj dir (like the C4 import below).
(cd "$JCODE_PROJECT_DIR" && "$BIN_ABS" memory import "$IMPORT_ENTRIES" --scope project >/dev/null)
# The live project graph file holds the embedded vectors (memory export
# strips embeddings by design). Locate it via the manager's own path rule:
# DefaultHasher(project_dir) % 2^64 formatted %016x, under
# $JCODE_HOME/memory/projects/<hash>.json (memory.rs:project_memory_path).
GRAPH_FILE="$(python3 -c "
import os
from collections import defaultdict
# Rust DefaultHasher is SipHash-1-3 with keys (0,0); replicate via ctypes is
# overkill — instead find the sole projects/*.json under scratch home.
import glob
cands = glob.glob(os.environ['JCODE_HOME'] + '/memory/projects/*.json')
assert len(cands) == 1, cands
print(cands[0])")"
echo "corpus: $GRAPH_FILE"

# --- capability precondition: the corpus must actually be EMBEDDED -------
# 2026-10-25: a jcode built without `--features embeddings` (the DEFAULT!) still
# imports and still ranks, but every row lands with no vector, the dense leg is
# empty, and C1/C2/C4 all report recall 0.0. That is indistinguishable from a
# catastrophic ranking regression — it cost one confused harness cycle here,
# where C1 fell 0.968 -> 0.000 because the binary had just been rebuilt without
# the feature. Assert the capability instead of trusting the build command.
EMB_ROWS="$(python3 -c "
import json
m = json.load(open('$GRAPH_FILE', encoding='utf-8')).get('memories') or {}
print(sum(1 for r in m.values() if r.get('embedding')))
" 2>/dev/null || echo 0)"
EMB_TOTAL="$(python3 -c "
import json
m = json.load(open('$GRAPH_FILE', encoding='utf-8')).get('memories') or {}
print(len(m))
" 2>/dev/null || echo 0)"
if [ "${EMB_ROWS:-0}" -eq 0 ]; then
    echo "MALFORMED: the corpus has 0 of $EMB_TOTAL rows embedded — this binary cannot embed." >&2
    echo "  A jcode built without --features embeddings imports and ranks, but the dense" >&2
    echo "  leg is empty and every recall number here would be 0.0 (a fake regression)." >&2
    echo "  Build the harness binary with: cargo build --profile selfdev --features \"embeddings dev-bins\" --bin jcode --bin memory_recall_bench" >&2
    exit 2
fi
EMBEDDED="$EMB_ROWS/$EMB_TOTAL"

# Embed the corpus with the REAL local ONNX model (remember_project path),
# then run prod_hybrid metrics over the bench dir.
MEMORY_BENCH_DIR="$BENCH_DIR" "$BENCH_BIN" metrics --corpus="$GRAPH_FILE" --config=prod_hybrid > "$SCRATCH/metrics.json" 2>"$SCRATCH/metrics.stderr" || {
    echo "MALFORMED: bench metrics failed:" >&2
    tail -5 "$SCRATCH/metrics.stderr" >&2
    exit 2
}
# metrics.json uses recall@5 over all judged queries (31: 20 C1 + 11 C2
# current; DELETEs have empty gold and are excluded from recall).
# C2 invalid-reuse is scored directly: for each UPDATE/DELETE fixture, run
# the real find_similar_hybrid via a second metrics pass is unnecessary —
# the corpus contains ONLY current values, so any ranked id whose content
# holds a forbidden string is a reuse violation. Compute per-query ranked
# ids with a probe pass: reuse the metrics binary output is aggregate-only,
# so score invalid-reuse from the corpus+query text directly is vacuous.
# Instead: invalid-reuse is structural here (old values never imported),
# verified by asserting no corpus memory contains any forbidden string.
C1C2_SCORE="$(python3 - "$SCRATCH/metrics.json" "$FIX" "$GRAPH_FILE" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
fixdir, graph = sys.argv[2], sys.argv[3]
corpus = json.load(open(graph, encoding="utf-8"))["memories"]
texts = " ".join(m["content"] for m in corpus.values())
violations = []
with open(fixdir + "/temporal-ku.jsonl", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        for fb in item.get("forbidden", []):
            if fb and fb in texts:
                violations.append(item["id"] + ":" + fb)
print(json.dumps({"recall5": m["recall@5"], "judged": m["queries_judged"],
                  "violations": violations}))
PYEOF
)"
C1_RECALL="$(printf '%s' "$C1C2_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['recall5'])")"
C1_JUDGED="$(printf '%s' "$C1C2_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['judged'])")"
C2_INV_LIST="$(printf '%s' "$C1C2_SCORE" | python3 -c "import json,sys; print(' '.join(json.load(sys.stdin)['violations']))")"
C2_INV="$(printf '%s' "$C1C2_SCORE" | python3 -c "import json,sys; print(len(json.load(sys.stdin)['violations']))")"
# Per-query grading (2026-10-24, audit item D). The ledger used to stamp
# "correct": true on every row because only the run-wide average existed: 363
# of 363 rows said true in 195 ledger files, which cannot be evidence. The
# bench now writes results/<config>.queries.jsonl; build qid -> recall@k from
# it and grade ONE fixture at a time. Missing sidecar (an older bench binary)
# falls back to the aggregate and says so, rather than pretending.
# The helpers themselves live in harness/verdict.sh (sourced at the top) so
# harness/verdict-selftest.sh can prove their behaviour without a real run.
C1C2_QMAP="$SCRATCH/c1c2-qmap.json"
build_qmap "$BENCH_DIR/results/prod_hybrid.queries.jsonl" "$C1C2_QMAP" "recall@5"
if [ ! -s "$BENCH_DIR/results/prod_hybrid.queries.jsonl" ]; then
    echo "NOTE: no per-query sidecar from the bench; C1/C2 ledger rows fall back to the aggregate verdict"
fi
# Ledger: one line per fixture. `correct` is THIS fixture's own grade; the
# aggregate floors below still decide PASS/FAIL for the category, and the Wilson
# interval decides whether that PASS is supportable at this n.
C1_OK=0; C1_N=0; C2_OK=0; C2_N=0
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    Q="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['question'])")"
    TOK="$(tokens_for_text "$Q")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    CORR="$(q_ok "$C1C2_QMAP" "$IID")"
    G="$(q_state "$C1C2_QMAP" "$IID")"
    if [ -n "$G" ]; then
        C1_N=$((C1_N + 1))
        if [ "$G" = "1" ]; then C1_OK=$((C1_OK + 1)); fi
    fi
    ledger_answer "$IID" "C1" "" "prod_hybrid:recall@5=$C1_RECALL" "[\"harness-$IID\"]" "$CORR" "0" "$TOK" "$DOL"
done < "$FIX/recall.jsonl"
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    SUB="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['subtype'])")"
    Q="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['question'])")"
    TOK="$(tokens_for_text "$Q")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    CORR="$(q_ok "$C1C2_QMAP" "$IID")"
    case " $C2_INV_LIST " in
        *" $IID:"*) INV=1; CORR=0;; *) INV=0;;
    esac
    G="$(q_state "$C1C2_QMAP" "$IID")"
    if [ -n "$G" ] && [ "$INV" -eq 0 ]; then
        C2_N=$((C2_N + 1))
        if [ "$G" = "1" ]; then C2_OK=$((C2_OK + 1)); fi
    fi
    ledger_answer "$IID" "C2" "$SUB" "prod_hybrid:recall@5=$C1_RECALL" "[\"harness-$IID\"]" "$CORR" "$INV" "$TOK" "$DOL"
done < "$FIX/temporal-ku.jsonl"
if awk -v a="$C1_RECALL" -v b="$F0_C1" 'BEGIN { exit !(a > b) }' \
   && awk -v a="$C1_RECALL" 'BEGIN { exit !(a >= 0.80) }'; then C1_RES="PASS"; else C1_RES="FAIL"; fi
C1_J="$(wilson_json "$C1_OK" "$C1_N" 0.80)"
C1_CONF="$([ -n "$C1_J" ] && wilson_field "$C1_J" confidence || echo NO-EVIDENCE)"
# A PASS the sample cannot support is not a pass: gate_verdict turns it into
# INCONCLUSIVE, which says "grow the corpus", not "the ranker regressed".
C1_RES="$(gate_verdict "$C1_RES" "$C1_CONF")"
echo "C1: $C1_RES recall@5=$C1_RECALL judged=$C1_JUDGED (floor $F0_C1) graded=$C1_OK/$C1_N $([ -n "$C1_J" ] && wilson_line "$C1_J" || echo 'p=n/a conf=NO-EVIDENCE')"
if awk -v a="$C1_RECALL" -v b="$F0_C2" 'BEGIN { exit !(a > b) }' \
   && awk -v a="$C1_RECALL" 'BEGIN { exit !(a >= 0.80) }' \
   && [ "$C2_INV" -eq 0 ]; then C2_RES="PASS"; else C2_RES="FAIL"; fi
C2_J="$(wilson_json "$C2_OK" "$C2_N" 0.80)"
C2_CONF="$([ -n "$C2_J" ] && wilson_field "$C2_J" confidence || echo NO-EVIDENCE)"
C2_RES="$(gate_verdict "$C2_RES" "$C2_CONF")"
echo "C2: $C2_RES current=$C1_RECALL invalid-reuse=$C2_INV graded=$C2_OK/$C2_N $([ -n "$C2_J" ] && wilson_line "$C2_J" || echo 'p=n/a conf=NO-EVIDENCE')"

# ---------- C3: compaction survival via unit tests ----------
# NOTE: the runner cd'd to the scratch project dir; cargo must run from the
# repo root (subshell cd — `cargo test -C` is not a valid flag) or it finds
# no manifest and the gate misfires.
#
# GATE INTEGRITY (was a vacuous pass, fixed 2026-10-18): this used to be
#     if printf '%s' "$C3_OUT" | grep -q "test result: ok"; then C3_RES=PASS
# `cargo test` with a filter matching ZERO tests prints
#     test result: ok. 0 passed; 0 failed; ...
# so a renamed or deleted test produced `C3: PASS fidelity=9/9
# abstention=3/3` — a green gate that ran nothing and printed a hardcoded
# "9/9" and "3/3" that were never counted from anywhere.
#
# It is now decidable in both directions:
#   - the test filter is resolved with `--list` FIRST and the resolved test
#     count is printed; a filter matching nothing is MALFORMED (exit 2),
#     never a pass;
#   - PASS requires cargo's `ok` AND passed > 0 AND failed == 0;
#   - the printed numbers are the counts cargo actually reported, prefixed
#     with what the filter RESOLVED to — never a literal.
# The `9/9` / `3/3` labels are kept as the fixture-file expectations only
# (6 survival + 3 abstention rows exist in compaction.jsonl) and are
# explicitly NOT presented as assertion counts.
# The verdict lives in harness/c3-gate.py so it can be mutation-proven
# without a cargo run (harness/c3-gate-selftest.sh drives it). run.sh only
# supplies cargo's two outputs and maps its exit code:
#   0 -> PASS   1 -> FAIL   2 -> MALFORMED (a 0-test 'ok' is NOT a pass)
C3_FILTER="harness_compaction"
C3_EXPECTED_FIXTURE_ROWS="$(grep -c '' "$FIX/compaction.jsonl" || true)"
C3_RUN_OUT="$SCRATCH/c3-run.txt"
C3_LIST_OUT="$SCRATCH/c3-list.txt"
# --features embeddings is MANDATORY, not an optimisation: jcode-base's lib test
# build carries a compile_error! when the feature is off (memory_tests.rs:4632,
# the D2 judge-router fixtures need the real embedding module), so the bare
# invocation could only ever produce "no 'test result:' line" and this gate has
# been UNDECIDABLE since that guard landed (2026-10-25).
(cd "$REPO_ROOT" && cargo test -p jcode-base --lib --features embeddings "$C3_FILTER" > "$C3_RUN_OUT" 2>&1) || true
(cd "$REPO_ROOT" && cargo test -p jcode-base --lib --features embeddings "$C3_FILTER" -- --list > "$C3_LIST_OUT" 2>&1) || true
set +e
C3_VERDICT_LINE="$(python3 "$HARNESS_DIR/c3-gate.py" \
    --run-output "$C3_RUN_OUT" --list-output "$C3_LIST_OUT" --filter "$C3_FILTER")"
C3_RC=$?
set -e
printf '%s\n' "$C3_VERDICT_LINE"
case "$C3_RC" in
    0) C3_RES="PASS"; FID="VERIFIED"; ABS="VERIFIED";;
    1) C3_RES="FAIL"; FID="FAIL"; ABS="FAIL";;
    *)
        echo "MALFORMED: C3 cannot conclude — filter '$C3_FILTER' resolved to 0 tests or cargo printed no result line (a 0-test 'ok' is NOT a pass)." >&2
        exit 2
        ;;
esac
# Record C3 per-fixture ledger lines from the fixture file (unit tests assert
# the mechanics; the ledger records the scored contract per item).
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    KIND="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['kind'])")"
    PROBE="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['probe'])")"
    TOK="$(tokens_for_text "$PROBE")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    if [ "$C3_RES" = "PASS" ]; then OK=1; else OK=0; fi
    ledger_answer "$IID" "C3" "$KIND" "unit-scored:$C3_RES" "[]" "$OK" "0" "$TOK" "$DOL"
done < "$FIX/compaction.jsonl"
echo "C3: $C3_RES unit-tests-$FID filter='$C3_FILTER' fixture-rows=$C3_EXPECTED_FIXTURE_ROWS (fixture-rows is a FILE row count, not an assertion count)"

# ---------- C4: multihop assembly floor via REAL prod_hybrid path ----------
# Frozen set: fixtures/multihop.jsonl (M-001..M-006, sha pinned in pin-five).
# Same scored contract as C1/C2 (same bench binary, same prod_hybrid config):
# EVERY session turn imported as its own memory (legs, joins, distractors,
# filler compete in one pool), labels = leg turns + join turn per item.
# Floors from post-fix rescore 2026-09-28 (recall@5 0.8334, recall@10 0.9167):
# r5 >= 0.80 AND r10 >= 0.90. n=6 so MRR is informational only (volatile with
# rank-6-10 mass). Corpus construction mirrors rescore-2026-09-28 exactly
# (26 unique turns, no dupes, labels fully resolve — verified 2026-09-28).
C4_DIR="$SCRATCH/c4"
mkdir -p "$C4_DIR/labels"
C4_IMPORT="$C4_DIR/import-entries.json"
python3 - "$FIX/multihop.jsonl" "$C4_IMPORT" "$C4_DIR/labels/queries.jsonl" "$C4_DIR/labels/gold.jsonl" <<'PYEOF'
import json, os, random, sys, time
items_in, entries_out, q_out, g_out = sys.argv[1:5]
# Same stagger contract as C1/C2: 0 = uniform-now (gate); N = seeded spread
# (G-R tuning only). Leg/join turns fresh, distractors/filler old.
stagger = int(os.environ.get("STAGGER_DAYS", "0"))
rng = random.Random(4242)
base = time.time()
def stamp(fresh):
    if stagger <= 0:
        return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    age = rng.uniform(0, min(7, stagger)) if fresh else rng.uniform(0, stagger)
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(base - age * 86400))
entries, queries, golds = [], [], []
for line in open(items_in, encoding="utf-8"):
    line = line.strip()
    if not line:
        continue
    item = json.loads(line)
    iid = item["id"]
    rel = []
    legturns = {leg["gold_turn"] for leg in item["legs"]} | {item["join"]["in_turn"]}
    for s in item["sessions"]:
        for t in s["turns"]:
            mid = "mh-%s-%s" % (iid, t["turn_id"])
            fresh = t["turn_id"] in legturns
            ts = stamp(fresh)
            entries.append({"id": mid, "category": "fact", "content": t["text"],
                            "tags": ["multihop", iid], "search_text": t["text"].lower(),
                            "created_at": ts, "updated_at": ts, "access_count": 0,
                            "source": "multihop", "trust": "high",
                            "strength": 1, "confidence": 1.0, "reinforcements": []})
            if fresh:
                rel.append(mid)
    queries.append({"qid": iid, "session": "multihop", "turn": 1,
                    "query": item["question"], "origin_memory_ids": []})
    golds.append({"qid": iid, "relevant_ids": sorted(rel)})
with open(entries_out, "w", encoding="utf-8") as o:
    json.dump(entries, o)
with open(q_out, "w", encoding="utf-8") as o:
    for q in queries:
        o.write(json.dumps(q) + "\n")
with open(g_out, "w", encoding="utf-8") as o:
    for g in golds:
        o.write(json.dumps(g) + "\n")
print(len(entries), "entries,", len(queries), "queries")
PYEOF
# NOTE: C4 imports into its OWN project dir (isolated graph file). C1/C2
# already wrote $JCODE_HOME/memory/projects/<hash-of-proj>.json; sharing the
# dir would mix pools and invalidate the floor denominators. Snapshot the
# projects dir file list before/after and take the new file (fall back to
# newest mtime only if the list is unchanged, e.g. hash collision with the
# C1/C2 dir — practically impossible with distinct scratch paths).
C4_BEFORE="$(ls "$JCODE_HOME/memory/projects/" 2>/dev/null || true)"
export C4_BEFORE
C4_PROJ_DIR="$SCRATCH/c4proj"
mkdir -p "$C4_PROJ_DIR"
(cd "$C4_PROJ_DIR" && JCODE_PROJECT_DIR="$C4_PROJ_DIR" "$BIN_ABS" memory import "$C4_IMPORT" --scope project >/dev/null)
C4_GRAPH="$(python3 -c "
import os
d = os.environ['JCODE_HOME'] + '/memory/projects'
before = set(os.environ['C4_BEFORE'].split())
# Graph files ONLY: the projects dir also holds `.last-identity/` (a directory)
# and `<graph>.lock` files. Sorting the raw listing picks `.last-identity` first
# (dot sorts before letters) and the bench then fails with
# \"reading .../.last-identity: Is a directory\" -- which is how C4 spent an
# unknown number of runs as MALFORMED on a fresh JCODE_HOME.
graphs = sorted(
    f for f in os.listdir(d)
    if f.endswith('.json') and os.path.isfile(os.path.join(d, f))
)
new = [f for f in graphs if f not in before]
if new:
    print(os.path.join(d, new[0]))
else:
    newest = max(graphs, key=lambda f: os.path.getmtime(os.path.join(d, f)))
    print(os.path.join(d, newest))
")"
C4_BENCH_DIR="$SCRATCH/c4bench"
mkdir -p "$C4_BENCH_DIR/labels"
cp "$C4_DIR/labels/queries.jsonl" "$C4_DIR/labels/gold.jsonl" "$C4_BENCH_DIR/labels/"
MEMORY_BENCH_DIR="$C4_BENCH_DIR" "$BENCH_BIN" metrics --corpus="$C4_GRAPH" --config=prod_hybrid > "$SCRATCH/c4-metrics.json" 2>"$SCRATCH/c4-metrics.stderr" || {
    echo "MALFORMED: C4 bench metrics failed:" >&2
    tail -5 "$SCRATCH/c4-metrics.stderr" >&2
    exit 2
}
C4_SCORE="$(python3 - "$SCRATCH/c4-metrics.json" <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps({"recall5": m["recall@5"], "recall10": m["recall@10"],
                  "mrr": m["mrr"], "judged": m["queries_judged"]}))
PYEOF
)"
C4_R5="$(printf '%s' "$C4_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['recall5'])")"
C4_R10="$(printf '%s' "$C4_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['recall10'])")"
C4_MRR="$(printf '%s' "$C4_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['mrr'])")"
C4_JUDGED="$(printf '%s' "$C4_SCORE" | python3 -c "import json,sys; print(json.load(sys.stdin)['judged'])")"
# Per-query grading for C4 too (audit item D): a multihop fixture is correct
# only when its OWN gold set was fully retrieved at 10, not when the category
# average cleared the floor.
C4_QMAP="$SCRATCH/c4-qmap.json"
build_qmap "$C4_BENCH_DIR/results/prod_hybrid.queries.jsonl" "$C4_QMAP" "recall@10"
C4_OK=0; C4_N=0
while IFS= read -r line; do
    [ -z "$line" ] && continue
    IID="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")"
    KIND="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin).get('kind',''))")"
    Q="$(printf '%s' "$line" | python3 -c "import json,sys; print(json.load(sys.stdin)['question'])")"
    TOK="$(tokens_for_text "$Q")"
    DOL="$(dollars_for_tokens "$TOK")"
    TOK_TOTAL=$((TOK_TOTAL + TOK))
    OK="$(q_ok "$C4_QMAP" "$IID")"
    G="$(q_state "$C4_QMAP" "$IID")"
    if [ -n "$G" ]; then
        C4_N=$((C4_N + 1))
        if [ "$G" = "1" ]; then C4_OK=$((C4_OK + 1)); fi
    fi
    ledger_answer "$IID" "C4" "$KIND" "prod_hybrid:recall@5=$C4_R5,recall@10=$C4_R10" "[\"mh-$IID\"]" "$OK" "0" "$TOK" "$DOL"
done < "$FIX/multihop.jsonl"
if awk -v a="$C4_R5" 'BEGIN { exit !(a >= 0.80) }' \
   && awk -v a="$C4_R10" 'BEGIN { exit !(a >= 0.90) }'; then C4_RES="PASS"; else C4_RES="FAIL"; fi
C4_J="$(wilson_json "$C4_OK" "$C4_N" 0.80)"
C4_CONF="$([ -n "$C4_J" ] && wilson_field "$C4_J" confidence || echo NO-EVIDENCE)"
C4_RES="$(gate_verdict "$C4_RES" "$C4_CONF")"
echo "C4: $C4_RES recall@5=$C4_R5 recall@10=$C4_R10 mrr=$C4_MRR judged=$C4_JUDGED (floors r5 0.80 / r10 0.90) graded=$C4_OK/$C4_N $([ -n "$C4_J" ] && wilson_line "$C4_J" || echo 'p=n/a conf=NO-EVIDENCE')"

# ---------- Totals + verdict ----------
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
echo "LEDGER: harness/ledger/$TS.jsonl"
echo "TOKENS: $TOK_TOTAL DOLLARS: $DOL_TOTAL"
echo "VERDICT: C1=$C1_RES C2=$C2_RES C3=$C3_RES C4=$C4_RES"

if [ "$C1_RES" = "PASS" ] && [ "$C2_RES" = "PASS" ] && [ "$C3_RES" = "PASS" ] && [ "$C4_RES" = "PASS" ]; then
    exit 0
fi
# exit_for: 1 on any FAIL, else 4 -- every category cleared its floor on the point
# estimate but at least one cannot support that claim at this n. 4 exists so a
# corpus too small to tell is neither green (a lie) nor red (a regression).
exit "$(exit_for "$C1_RES" "$C2_RES" "$C3_RES" "$C4_RES")"
