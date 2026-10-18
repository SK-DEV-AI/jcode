#!/bin/bash
# d2-router-regate.sh — router re-gate driver (2026-10-11, build-router-blinds).
# Replays deterministic-top-k vs Jev-selection per frozen pool with the shipped
# R1 fallback + bench arms only. Extends harness/d2-select-compare.sh (D2);
# new subcommands here are routed / c5route / calibrate / manifest.
#
# Pre-registration: work/jcode/exec/build-router-blinds/PREREG.md (read first;
# arms R1, fallback R2, margin R3, floors + ship bar R5, calibration R6,
# C5-router leg R7, spend R8, discipline R9). Pool manifest (SHAs, statuses):
# harness/d2-pools.json. Scope: harness/ files only. No crates/ changes.
#
# Usage (run from the repo root; OUT defaults to exec/build-router-blinds):
#   harness/d2-router-regate.sh manifest [POOL...]  # SHA-verify pools vs manifest (refuses on mismatch)
#   harness/d2-router-regate.sh adet     # A-det re-score verification pools F2+E1+N1 ($0 local)
#   harness/d2-router-regate.sh margins <stamp>  # per-query margins via stale_rank (D2 d2-margins.json shape)
#   harness/d2-router-regate.sh ajudge   # A-judge pass on verification pools (<=36 new calls)
#   harness/d2-router-regate.sh routed   # A-routed pass: JCODE_MEMORY_JUDGE_ROUTER=on, ledger router decision/counters
#   harness/d2-router-regate.sh score    # stratify by margin terciles + paired cells + 95% t CIs on VERIFY split
#   harness/d2-router-regate.sh c5route  # C5-router leg: adversarial pools must route TO the judge (never skip)
#   harness/d2-router-regate.sh calibrate# CapCal-style FIT on F1 (on-record pairs) -> ports-or-refits verdict
# Env: JCODE_BIN (default target/selfdev/jcode),
#      BENCH_BIN (default target/selfdev/memory_recall_bench),
#      JCODE_MEMORY_JEV_PROVIDER (default proxy),
#      OUT (default work/jcode/exec/build-router-blinds),
#      POOLS (default "F2 E1 N1"; F1 is calibration-only, never re-run).
set -u
HARNESS_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$HARNESS_DIR/.."
REPO_ROOT="$(pwd)"
WORK=/home/sk/session-root/work/jcode
OUT="${OUT:-$WORK/exec/build-router-blinds}"
JCODE_BIN="${JCODE_BIN:-$REPO_ROOT/target/selfdev/jcode}"
BENCH_BIN="${BENCH_BIN:-$REPO_ROOT/target/selfdev/memory_recall_bench}"
export JCODE_MEMORY_JEV_PROVIDER="${JCODE_MEMORY_JEV_PROVIDER:-proxy}"
POOLS="${POOLS:-F2 E1 N1}"
MANIFEST="$HARNESS_DIR/d2-pools.json"
D2OUT="$WORK/exec/fixwave4-d2"

cmd="${1:-}"; shift || true
case "$cmd" in
  manifest)
    # SHA-verify every pool graph + labels against d2-pools.json.
    # Refuses (exit 3) on any mismatch; prints MANIFEST-OK + per-pool lines.
    python3 - "$WORK" "$MANIFEST" "$@" <<'PYEOF'
import hashlib, json, os, sys
work, manifest = sys.argv[1:3]
want_pools = sys.argv[3:] or None
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
man = json.load(open(manifest))
fails = []
for p in man["pools"]:
    pid = p["pool_id"]
    if want_pools and pid not in want_pools:
        continue
    if p["status"].startswith("to-build"):
        print(f"MANIFEST-SKIP {pid}: {p['status']}")
        continue
    if "fixture_dir" in p and "graph" not in p:
        # Staged-fixture pools (A1): specs + graphs verified by the c5route
        # leg itself, not the SHA manifest. Presence check only.
        import glob as _glob
        specs = sorted(_glob.glob(os.path.join(work, p["fixture_dir"], "*.json")))
        if specs:
            print(f"MANIFEST-OK {pid} fixtures {len(specs)}-specs")
        else:
            print(f"MANIFEST-MISMATCH {pid} fixtures empty")
            fails.append(f"{pid}/fixtures")
        continue
    for key in ("graph", "queries", "gold"):
        rel = p[key]
        disk = sha(os.path.join(work, rel))
        exp_key = {"graph": "corpus_sha256", "queries": "labels_sha256",
                   "gold": "gold_sha256"}[key]
        ok = disk == p[exp_key]
        print(f"MANIFEST-{'OK' if ok else 'MISMATCH'} {pid} {key} {disk[:12]}")
        if not ok:
            fails.append(f"{pid}/{key}")
if fails:
    print("MANIFEST-REFUSE: " + ",".join(fails))
    sys.exit(3)
print("MANIFEST-OK")
PYEOF
    ;;
  adet)
    # A-det re-score of the VERIFICATION pools only (F1 is calibration-on-record,
    # never re-run). Reads pool graphs from the manifest; writes dated outputs.
    STAMP="$(date -u +%Y-%m-%d-%H%M%S)"
    for pool in $POOLS; do
      graph="$(python3 -c "import json,sys; print(next(p['graph'] for p in json.load(open('$MANIFEST'))['pools'] if p['pool_id']=='$pool'))")"
      echo "== A-det $pool ($graph) =="
      MEMORY_BENCH_DIR="$WORK/$(dirname "$graph")" "$BENCH_BIN" metrics \
        --corpus="$WORK/$graph" \
        --config=prod_hybrid 2>"$OUT/adet-$pool-$STAMP.stderr" | tee "$OUT/adet-$pool-$STAMP.json"
    done
    ;;
  margins)
    # Per-query margins for the verification pools in the D2 d2-margins.json
    # shape ({queries:[{qid,set,ranked_top5,scores_top2,margin,det_r5,gold,ms}]}).
    # Uses the existing stale_rank bin (no source change), the same helper D2
    # used; requires the dev-bins,embeddings build (see d2-note.md build note).
    # Usage: margins <stamp>  (pairs with the adet run of the same stamp).
    stamp="${1:-}"; [ -n "$stamp" ] || { echo "usage: $0 margins <stamp>" >&2; exit 2; }
    case " $POOLS " in
      *" F1 "*) echo "REFUSE: F1 is calibration-on-record; never re-run (PREREG R9)" >&2; exit 2;;
    esac
    STALE_BIN="${STALE_BIN:-$REPO_ROOT/target/selfdev/stale_rank}"
    [ -x "$STALE_BIN" ] || { echo "MALFORMED: stale_rank missing: $STALE_BIN (build with dev-bins,embeddings)" >&2; exit 2; }
    STAMP="$stamp" POOLS_ENV="$POOLS" OUT_ENV="$OUT" WORK_ENV="$WORK" STALE_ENV="$STALE_BIN" \
    python3 - <<'PYEOF'
import json, os, subprocess
work = os.environ["WORK_ENV"]; out = os.environ["OUT_ENV"]; stamp = os.environ["STAMP"]
stale = os.environ["STALE_ENV"]; pools = os.environ["POOLS_ENV"].split()
man = json.load(open("harness/d2-pools.json"))
for pid in pools:
    p = next(x for x in man["pools"] if x["pool_id"] == pid)
    graph = os.path.join(work, p["graph"])
    queries = [json.loads(l) for l in open(os.path.join(work, p["queries"])) if l.strip()]
    gold = {g["qid"]: g["relevant_ids"]
            for g in (json.loads(l) for l in open(os.path.join(work, p["gold"])) if l.strip())}
    rows = []
    for q in queries:
        r = subprocess.run([stale, f"--corpus={graph}", f"--query={q['query']}", "--limit=10"],
                           capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, (pid, q["qid"], r.stderr[-300:])
        ranked = json.loads(r.stdout)["ranked"]
        s1 = ranked[0]["score"] if len(ranked) > 0 else None
        s2 = ranked[1]["score"] if len(ranked) > 1 else None
        margin = (s1 - s2) if (s1 is not None and s2 is not None) else None
        top5 = [x["id"] for x in ranked[:5]]
        rel = set(gold.get(q["qid"], []))
        hit = rel & set(top5)
        det_r5 = (len(hit) / len(rel)) if rel else 1.0
        rows.append({"qid": q["qid"], "set": pid,
                     "ranked_top5": top5, "scores_top2": [s1, s2],
                     "margin": margin, "det_r5": det_r5,
                     "gold": sorted(rel), "ms": 0})
        print(f"{pid}/{q['qid']}: margin={margin} det_r5={det_r5:.3f}")
    mpath = os.path.join(out, f"adet-margins-{pid}-{stamp}.json")
    json.dump({"queries": rows}, open(mpath, "w"), indent=1)
    print(f"MARGINS: {mpath}")
PYEOF
    ;;
  ajudge)
    # Per-query REAL Jev select on the VERIFICATION pools (F1 excluded by POOLS
    # default; passing F1 explicitly is a protocol violation and refused).
    # Same isolated-HOME seeding pattern as d2-select-compare.sh ajudge.
    case " $POOLS " in
      *" F1 "*) echo "REFUSE: F1 is calibration-on-record; never re-judged (PREREG R9)" >&2; exit 2;;
    esac
    STAMP="$(date -u +%Y-%m-%d-%H%M%S)"
    POOLS_ENV="$POOLS" OUT_ENV="$OUT" STAMP_ENV="$STAMP" WORK_ENV="$WORK" BIN_ENV="$JCODE_BIN" \
    python3 - <<'PYEOF'
import json, os, subprocess, sys, glob
work = os.environ["WORK_ENV"]; out = os.environ["OUT_ENV"]; stamp = os.environ["STAMP_ENV"]
binp = os.environ["BIN_ENV"]; pools = os.environ["POOLS_ENV"].split()
man = json.load(open("harness/d2-pools.json"))
ledger_path = os.path.join(out, f"ajudge-regate-{stamp}.jsonl")
calls = 0
for pid in pools:
    p = next(x for x in man["pools"] if x["pool_id"] == pid)
    scratch = os.path.join(out, f"regate-home-{pid}-{stamp}")
    probe = os.path.join(out, f"regate-probe-{pid}-{stamp}")
    os.makedirs(scratch + "/memory/projects", exist_ok=True)
    os.makedirs(probe, exist_ok=True)
    cfgd = os.path.join(scratch, "config", "jcode")
    os.makedirs(cfgd, exist_ok=True)
    # Paid-key plumbing (2026-10-13, d2-regate lane): the file fallback the
    # loader consults lives under the REAL config dir, which the scratch
    # JCODE_HOME shadows — so NEITHER copied key file is ever read. Paid
    # auth resolves ONLY via the TYPESAFE_API_KEY process env (env-first in
    # load_env_value_from_env_or_config), inherited here from the driver
    # environment. The proxy copy below is retained for free-path parity.
    # provider env default: JCODE_MEMORY_JEV_PROVIDER=proxy unless the
    # caller exports typesafe (paid re-gate) — honored as-is, never forced.
    key_src = os.path.expanduser("~/.config/jcode/opencode-proxy.env")
    key_dst = os.path.join(cfgd, "opencode-proxy.env")
    if os.path.exists(key_src):
        with open(key_src, "rb") as f:
            data = f.read()
        with open(os.open(key_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as f:
            f.write(data)
    one = [{"id": "d2probe", "category": "fact", "content": "probe",
            "tags": ["d2"], "search_text": "probe",
            "created_at": "2026-10-01T00:00:00Z",
            "updated_at": "2026-10-01T00:00:00Z",
            "access_count": 0, "source": "d2", "trust": "high",
            "strength": 1, "confidence": 1.0, "reinforcements": []}]
    oj = os.path.join(out, "regate-one.json")
    json.dump(one, open(oj, "w"))
    env = dict(os.environ, JCODE_HOME=scratch)
    subprocess.run([binp, "memory", "import", oj, "--scope", "project"],
                   env=env, cwd=probe, capture_output=True, text=True)
    slots = glob.glob(scratch + "/memory/projects/*.json")
    assert len(slots) == 1, slots
    data = open(os.path.join(work, p["graph"]), encoding="utf-8").read()
    open(slots[0], "w", encoding="utf-8").write(data)
    queries = [json.loads(l) for l in open(os.path.join(work, p["queries"])) if l.strip()]
    gold = {g["qid"]: g["relevant_ids"]
            for g in (json.loads(l) for l in open(os.path.join(work, p["gold"])) if l.strip())}
    for q in queries:
        qid = q["qid"]
        env2 = dict(os.environ, JCODE_HOME=scratch)
        r = subprocess.run([binp, "memory", "search", "--semantic", q["query"]],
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
        # PREREG R2 fallback: ONLY transport failure (nonzero exit) lands
        # here as jfallback (intent-to-treat). A SUCCESSFUL judge call
        # that keeps 0 on non-empty gold stays arm=ajudge (abstention is
        # the judge's measured failure mode, D2 3/17 — must stay in its
        # numbers, matching D2's scored practice of 0 fallbacks).
        rel = set(gold.get(qid, []))
        arm = "ajudge" if err is None else "jfallback"
        row = {"qid": qid, "pool": pid, "arm": arm, "kept": kept,
               "gold": sorted(rel), "hit": sorted(rel & set(kept)),
               "error": err, "query_chars": len(q["query"])}
        open(ledger_path, "a", encoding="utf-8").write(json.dumps(row) + "\n")
        print(f"{pid}/{qid}: arm={row['arm']} kept={len(kept)} hit={len(row['hit'])}/{len(rel)}")
print(f"JUDGE-CALLS: {calls}")
print(f"LEDGER: {ledger_path}")
PYEOF
    ;;
  routed)
    # A-routed: knob-ON replay measuring the SHIPPED router system.
    # LIMITATION (pre-registered, honest): the router lives in
    # get_relevant_parallel (auto-inject path, memory.rs decision branch),
    # NOT in the memory search --semantic CLI path the ajudge arm drives —
    # and the judge_router_* counters are same-process Relaxed atomics
    # (commands.rs:1948 note: a CLI invocation's counters reset on exit;
    # the daemon's live in debug-server-state memory-judge JSON). So a
    # per-query CLI replay CANNOT observe per-query router decisions.
    # The shipped-system check is therefore TWO coarser legs, both pinned:
    #  (a) PREDICTED split from pre-call margins (score subcommand prints
    #      the tercile split; route iff margin < 0.0012 for the constant
    #      leg) — this is the mechanism the router implements, verified at
    #      the unit level by route-d2's 4 tests (low-routes / high-serves /
    #      off-unchanged / margin-math).
    #  (b) DAEMON-WINDOW measurement (live follow-up, not this gate): with
    #      the router ON, routed/deterministic/fallback split + per-call
    #      spend delta from the memory-judge debug JSON over a genuine
    #      window (route-d2 checklist item, explicitly NOT claimed here).
    # This subcommand replays the ajudge stamp with the router env ON and
    # ledgers kept-sets for the (b) baseline; it does NOT claim per-query
    # routing attribution. Predicted-vs-realized agreement is evaluated in
    # score, not here.
    echo "routed: knob-ON replay (baseline ledger; per-query attribution impossible cross-process — see header)" >&2
    echo "usage: POOLS='F2 E1 N1' $0 routed <stamp>  (replays the ajudge stamp with the router ON)" >&2
    stamp="${1:-}"; [ -n "$stamp" ] || exit 2
    case " $POOLS " in
      *" F1 "*) echo "REFUSE: F1 never re-runs (PREREG R9)" >&2; exit 2;;
    esac
    STAMP="$stamp" POOLS_ENV="$POOLS" OUT_ENV="$OUT" WORK_ENV="$WORK" BIN_ENV="$JCODE_BIN" \
    python3 - <<'PYEOF'
import json, os, subprocess, sys, glob
work = os.environ["WORK_ENV"]; out = os.environ["OUT_ENV"]; stamp = os.environ["STAMP"]
binp = os.environ["BIN_ENV"]; pools = os.environ["POOLS_ENV"].split()
man = json.load(open("harness/d2-pools.json"))
ledger_path = os.path.join(out, f"routed-regate-{stamp}.jsonl")
if os.path.exists(ledger_path):
    os.remove(ledger_path)
calls = 0
for pid in pools:
    p = next(x for x in man["pools"] if x["pool_id"] == pid)
    scratch = os.path.join(out, f"routed-home-{pid}-{stamp}")
    probe = os.path.join(out, f"routed-probe-{pid}-{stamp}")
    os.makedirs(scratch + "/memory/projects", exist_ok=True)
    os.makedirs(probe, exist_ok=True)
    cfgd = os.path.join(scratch, "config", "jcode")
    os.makedirs(cfgd, exist_ok=True)
    key_src = os.path.expanduser("~/.config/jcode/opencode-proxy.env")
    if os.path.exists(key_src):
        open(os.path.join(cfgd, "opencode-proxy.env"), "wb").write(open(key_src, "rb").read())
    oj = os.path.join(out, "regate-one.json")
    json.dump([{"id": "d2probe", "category": "fact", "content": "probe", "tags": ["d2"],
                "search_text": "probe", "created_at": "2026-10-01T00:00:00Z",
                "updated_at": "2026-10-01T00:00:00Z", "access_count": 0,
                "source": "d2", "trust": "high", "strength": 1,
                "confidence": 1.0, "reinforcements": []}], open(oj, "w"))
    env = dict(os.environ, JCODE_HOME=scratch, JCODE_MEMORY_JUDGE_ROUTER="on")
    subprocess.run([binp, "memory", "import", oj, "--scope", "project"],
                   env=env, cwd=probe, capture_output=True, text=True)
    slots = glob.glob(scratch + "/memory/projects/*.json")
    assert len(slots) == 1, slots
    open(slots[0], "w", encoding="utf-8").write(
        open(os.path.join(work, p["graph"]), encoding="utf-8").read())
    queries = [json.loads(l) for l in open(os.path.join(work, p["queries"])) if l.strip()]
    gold = {g["qid"]: g["relevant_ids"]
            for g in (json.loads(l) for l in open(os.path.join(work, p["gold"])) if l.strip())}
    for q in queries:
        qid = q["qid"]
        r = subprocess.run([binp, "memory", "search", "--semantic", q["query"]],
                           env=env, cwd=probe, capture_output=True, text=True, timeout=300)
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
        # No per-query routing attribution: the CLI search path does not
        # pass through get_relevant_parallel. Rows are baseline kept-sets
        # under the router-ON env for the daemon-window comparison (leg b).
        row = {"qid": qid, "pool": pid, "arm": "routed-baseline", "kept": kept,
               "gold": sorted(rel), "hit": sorted(rel & set(kept)),
               "error": err, "query_chars": len(q["query"])}
        open(ledger_path, "a", encoding="utf-8").write(json.dumps(row) + "\n")
        print(f"{pid}/{qid}: kept={len(kept)} hit={len(row['hit'])}/{len(rel)} err={bool(err)}")
print(f"ROUTED-CALLS: {calls}")
print(f"LEDGER: {ledger_path}")
PYEOF
    ;;
  score)
    # Stratify verification queries by A-det margin terciles + paired cells +
    # 95% t CIs, evaluated on the VERIFY split only (F2+E1+N1 per PREREG R5).
    # Usage: score <stamp>  (reads adet-margins-<pool>-<stamp>.json from the
    # margins subcommand + the ajudge ledger of that stamp).
    stamp="${1:-}"; [ -n "$stamp" ] || { echo "usage: $0 score <stamp>" >&2; exit 2; }
    STAMP="$stamp" OUT_ENV="$OUT" D2OUT_ENV="$D2OUT" python3 - <<'PYEOF'
import glob, json, math, os, statistics as st
out = os.environ["OUT_ENV"]; stamp = os.environ["STAMP"]; d2out = os.environ["D2OUT_ENV"]
mfiles = sorted(glob.glob(os.path.join(out, f"adet-margins-*-{stamp}.json")))
ledfiles = sorted(glob.glob(os.path.join(out, f"ajudge-regate-{stamp}.jsonl")))
assert mfiles, "no adet margins for stamp"
assert ledfiles, "no ajudge ledger for stamp"
margins = []
for f in mfiles:
    margins += json.load(open(f))["queries"]
# Empty-gold abstention probes (H-010/H-011 shape: gold == []) are NEVER in
# any denominator (D2 §Empty-gold practice): exclude from the tercile ranking
# AND the paired cells. D2's driver scored 19 rows but its headline table
# covers 17 judged; the filter below makes that mechanical, not report-time
# discipline. Probe abstention (judge keeps 0, det injects 5) is reported by
# the scorer separately, never inside DIFF-CIs.
margins = [r for r in margins if r.get("gold")]
margins.sort(key=lambda r: (r["margin"], r["qid"]))
n = len(margins)
cut = max(1, n // 3)
conf = set(r["qid"] for r in margins[:cut])
# PREREG R5 power floors: >=36 verified non-empty-gold queries overall and
# >=12 in the confusable stratum. Below either, no verdict is claimed.
FLOOR_TOTAL = 36
FLOOR_CONFUSABLE = 12
print(f"MARGIN-TERCILE-VERIFY: bottom-{cut}/{n} confusable, boundary={margins[cut-1]['margin']:.6f}")
def tcrit(df):
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
             7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
             15: 2.131, 20: 2.086, 30: 2.042}
    return table.get(df, 1.96)
cells = {"beneficial-route": 0, "harmful-route": 0, "both-correct": 0, "both-wrong": 0}
strata = {"confusable": dict(cells), "clean": dict(cells)}
diffs = {"confusable": [], "clean": []}
arms_seen = {}
fallback_rows = 0
scored_rows = 0
for lf in ledfiles:
    for line in open(lf):
        if not line.strip():
            continue
        row = json.loads(line)
        # PREREG R5 floor: F1 never scores here (calibration-only).
        if row.get("pool") == "F1":
            print("REFUSE-ROW: F1 row in verification ledger (protocol violation)")
            raise SystemExit(3)
        # Empty-gold probes never enter any denominator (see margins filter).
        if not row.get("gold"):
            continue
        arm = row.get("arm", "?")
        if arm == "jfallback":
            # PREREG R2 intent-to-treat: a transport failure IS scored as the
            # judge arm (kept=0, j_r=0). That is the protocol. But a run in
            # which EVERY row fell back for transport reasons measures "the
            # judge was unreachable", not "routing helps" — and the previous
            # version printed full CIs over exactly that data (e.g. the
            # 2026-10-11 stamp: 31/31 rows HTTP 429, DIFF-CONFUSABLE
            # mean=-0.95 presented as a routing result). The arm composition
            # is now printed and a transport-flooded run refuses a verdict.
            fallback_rows += 1
        det = next((r for r in margins if r["qid"] == row["qid"]), None)
        if det is None:
            continue
        arms_seen[arm] = arms_seen.get(arm, 0) + 1
        scored_rows += 1
        s = "confusable" if row["qid"] in conf else "clean"
        d_ok = det["det_r5"] >= 1.0 - 1e-9
        j_ok = (len(row["hit"]) == len(row["gold"])) if row["gold"] else True
        j_r = (len(row["hit"]) / len(row["gold"])) if row["gold"] else 1.0
        diffs[s].append(j_r - det["det_r5"])
        if d_ok and not j_ok:
            cells["beneficial-route"] += 1; strata[s]["beneficial-route"] += 1
        elif j_ok and not d_ok:
            cells["harmful-route"] += 1; strata[s]["harmful-route"] += 1
        elif j_ok and d_ok:
            cells["both-correct"] += 1; strata[s]["both-correct"] += 1
        else:
            cells["both-wrong"] += 1; strata[s]["both-wrong"] += 1
print(f"ARM-COMPOSITION: {json.dumps(arms_seen)} "
      f"(scored={scored_rows}, transport-fallback={fallback_rows})")
if scored_rows and fallback_rows == scored_rows:
    print("DATA-INTEGRITY-VETO: every scored row fell back for transport "
          "reasons (e.g. HTTP 429). The judge was unreachable, so these DIFF "
          "numbers measure an outage, not routing. No verdict is claimed.")
    raise SystemExit(5)
print("PAIRED-CELLS-VERIFY: " + json.dumps(cells))
for s in ("confusable", "clean"):
    d = diffs[s]
    if len(d) < 2:
        print(f"DIFF-{s.upper()}: n={len(d)} (CI needs n>=2)")
        continue
    m, sd = st.mean(d), st.stdev(d)
    se = sd / math.sqrt(len(d))
    t = tcrit(len(d) - 1)
    print(f"DIFF-{s.upper()}: n={len(d)} mean={m:+.4f} sd={sd:.4f} 95%CI=[{m-t*se:+.4f},{m+t*se:+.4f}] cells={json.dumps(strata[s])}")
total_judged = n          # non-empty-gold verified queries (the denominator)
confusable_judged = cut  # the confusable stratum's size
confusable_rows = diffs["confusable"]
clean_rows = diffs["clean"]
if total_judged < FLOOR_TOTAL or confusable_judged < FLOOR_CONFUSABLE:
    # This used to be a print with no `if` anywhere in the file: the string
    # "POWER-REFUSE" was inside an f-string that could never contain it, so
    # an under-floor run exited 0 with a decorative reminder. The floor is
    # now a real veto.
    print(f"FLOOR-CHECK: judged={total_judged} need>={FLOOR_TOTAL} "
          f"confusable={confusable_judged} need>={FLOOR_CONFUSABLE} "
          f"(PREREG R5) -> POWER-REFUSE")
    raise SystemExit(4)
print(f"FLOOR-CHECK: PASS judged={total_judged}>={FLOOR_TOTAL} "
      f"confusable={confusable_judged}>={FLOOR_CONFUSABLE} (PREREG R5)")
PYEOF
    ;;
  c5route)
    # C5-router leg (PREREG R7, assertion not implementation): every query in
    # the adversarial fixtures must ROUTE TO THE JUDGE with the knob ON.
    #
    # GATE INTEGRITY (was a tautology, fixed 2026-10-18). Half (b) used to be
    #     judge_attempted = ("jev" in stderr.lower() or "judge" in stderr.lower()
    #                        or r.returncode in (0, 1))
    # `jcode memory search` exits 0 on success, so that was a constant True,
    # `routed` collapsed to `margin_ok`, and "any skip = FAIL" could never
    # print a skip. The leg was also measuring the wrong mechanism: it ran
    # `memory search` against an EMPTY store (it never staged the graph),
    # and `memory search` never calls get_relevant_parallel at all
    # (src/cli/commands.rs:1708 -> memory_jev::recall), so its exit code
    # says nothing about routing.
    #
    # What the leg measures NOW (harness/route-decide.py):
    #   (a) the pre-call margin on the staged graph, computed through the
    #       SHIPPED router probe core (stale_rank --mode=prefilter96 ->
    #       hybrid_prefilter_rank, the same function judge_route_deterministic
    #       calls), compared against JUDGE_ROUTE_INTERIM_MARGIN READ FROM THE
    #       SOURCE. Decidable: a wide pool is a real SKIP-FAIL.
    #   (b) the router's own decision pins, which drive
    #       get_relevant_parallel and assert on the real routed/deterministic
    #       counters. Decidable, and RED if the router regresses.
    #   (c) a marker check that this binary actually carries the router's
    #       serving-path strings — otherwise the leg has no instrument and
    #       reports UNCONCLUDED (rc 2) instead of a pass.
    # Exit: 0 = every pool confusable + pins green; 1 = a real skip or a RED
    # pin; 2 = cannot conclude (missing binary/graph, pins unrunnable).
    FIX="$HARNESS_DIR/fixtures/d2route"
    [ -d "$FIX" ] || { echo "MALFORMED: adversarial fixtures missing: $FIX (builder lane owns)" >&2; exit 2; }
    STAMP="$(date -u +%Y-%m-%d-%H%M%S)"
    STALE_BIN="${STALE_BIN:-$REPO_ROOT/target/selfdev/stale_rank}"
    # The compiled jcode-base lib-test binary carries the router decision
    # pins. Allow an explicit override; otherwise take the newest match.
    TEST_BIN="${TEST_BIN:-$(ls -t "$REPO_ROOT"/target/selfdev/deps/jcode_base-* 2>/dev/null \
        | grep -E '^.*/jcode_base-[0-9a-f]+$' | head -1)}"
    LED="$OUT/c5route-ledger-$STAMP.jsonl"
    python3 "$HARNESS_DIR/route-decide.py" \
        --repo-root "$REPO_ROOT" \
        --jcode-bin "$JCODE_BIN" \
        --stale-bin "$STALE_BIN" \
        --test-bin "$TEST_BIN" \
        --ledger "$LED" \
        "$FIX"/*.json
    C5_RC=$?
    echo "C5-LEDGER: $LED"
    exit "$C5_RC"
    ;;
  calibrate)
    # CapCal-style FIT on F1 on-record pairs (PREREG R6): tercile boundary +
    # fixed-constant sweep by Youden-J on "route iff judge-beats-det" +
    # reliability bins P(det-correct | margin bin). Verdict: PORTS (0.0012 in
    # the optimal band) or REFITS (band midpoint -> JUDGE_ROUTE_INTERIM_MARGIN).
    # Reads ONLY exec/fixwave4-d2 on-record files, F1 rows only (set
    # 03-heldout, judged qids H-001..H-009/H-012/H-013; empty-gold H-010/H-011
    # and 04-multihop rows excluded — multihop belongs to F2 verification).
    # Never verification data.
    D2OUT_ENV="$D2OUT" python3 - <<'PYEOF'
import json, os
d2out = os.environ["D2OUT_ENV"]
m = json.load(open(os.path.join(d2out, "d2-margins.json")))
led = [json.loads(l) for l in open(os.path.join(d2out, "ajudge-ledger.jsonl")) if l.strip()]
F1_JUDGED = {"H-001","H-002","H-003","H-004","H-005","H-006","H-007","H-008","H-009","H-012","H-013"}
f1 = [r for r in m["queries"] if r["set"] == "03-heldout" and r["qid"] in F1_JUDGED]
assert len(f1) == 11, f"F1 FIT split must be exactly 11 judged queries, got {len(f1)}"
pairs = []
for det in f1:
    row = next((r for r in led if r["qid"] == det["qid"]), None)
    if row is None:
        continue
    d_ok = det["det_r5"] >= 1.0 - 1e-9
    j_ok = (len(row["hit"]) == len(row["gold"])) if row["gold"] else True
    # route-correct label: judge-beats-det (harmful-route shape) -> route;
    # det-beats-judge (beneficial-route) -> keep deterministic.
    label = 1 if (j_ok and not d_ok) else (0 if (d_ok and not j_ok) else None)
    pairs.append((det["margin"], det["qid"], label, det["det_r5"]))
ms = sorted(p["margin"] for p in f1)
n = len(ms)
terc = ms[max(0, n // 3 - 1)]
print(f"CAL-FIT-F1: n={n} tercile-boundary={terc:.6f} interim=0.001200")
# Fixed-constant sweep: candidate cut between each adjacent distinct margin.
cands = sorted(set(ms))
sweep = []
for i in range(len(cands) - 1):
    cut = (cands[i] + cands[i + 1]) / 2
    tp = sum(1 for mg, _, lb, _ in pairs if lb == 1 and mg < cut)
    fn = sum(1 for mg, _, lb, _ in pairs if lb == 1 and mg >= cut)
    tn = sum(1 for mg, _, lb, _ in pairs if lb == 0 and mg >= cut)
    fp = sum(1 for mg, _, lb, _ in pairs if lb == 0 and mg < cut)
    tpr = tp / (tp + fn) if (tp + fn) else 1.0
    tnr = tn / (tn + fp) if (tn + fp) else 1.0
    j = tpr + tnr - 1
    sweep.append((j, cut, tpr, tnr))
sweep.sort(reverse=True)
j, cut, tpr, tnr = sweep[0]
print(f"CAL-SWEEP: best-Youden-J={j:.3f} at cut={cut:.6f} (tpr={tpr:.2f} tnr={tnr:.2f})")
# Optimal band: cuts within 0.05 of best J (n=11: coarse grid, wide band).
band = [c for (jj, c, _, _) in sweep if jj >= j - 0.05]
lo, hi = min(band), max(band)
print(f"CAL-BAND: [{lo:.6f},{hi:.6f}] ({len(band)} cuts within 0.05 of best J)")
ports = lo <= 0.0012 <= hi
print(f"CAL-AGREE-TERCILE: interim 0.0012 vs fitted boundary {terc:.6f}: "
      + ("same-action (tie-cluster midpoint)" if (terc < 0.0012) == (terc < cut) else "DIFFERS"))
print(f"CAL-VERDICT: {'PORTS' if ports else 'REFITS-to-' + f'{(lo+hi)/2:.6f}'} "
      f"(one-line change to JUDGE_ROUTE_INTERIM_MARGIN iff REFITS; verify once on F2+E1+N1)")
PYEOF
    ;;
  *)
    echo "usage: d2-router-regate.sh {manifest|adet|margins|ajudge|routed|score|c5route|calibrate}" >&2
    exit 2
    ;;
esac
