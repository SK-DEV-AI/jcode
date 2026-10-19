#!/usr/bin/env python3
"""Test suite for scripts/recover_lost_session_messages.py.

Pure Python, no pytest, no third-party imports.  Run it directly::

    python3 scripts/test_recover_lost_session_messages.py

Every case prints PASS/FAIL.  The process exits non-zero if any case fails.
All fixtures are SYNTHETIC and live under ``scripts/fixtures/recovery/``.
The tests copy the fixtures into a temporary directory before touching them,
so the committed fixtures are never modified.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL_PATH = os.path.join(HERE, "recover_lost_session_messages.py")
FIXTURES = os.path.join(HERE, "fixtures", "recovery")

E0 = 1700000000000

# --------------------------------------------------------------------------
# load the tool under test
# --------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location("recover_lost_session_messages", TOOL_PATH)
assert _spec and _spec.loader, "cannot load the tool module"
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


# --------------------------------------------------------------------------
# tiny test harness
# --------------------------------------------------------------------------
_CASES = []


def case(fn):
    _CASES.append(fn)
    return fn


class Ctx:
    """A disposable copy of the fixtures."""

    def __init__(self, only=None):
        self.dir = tempfile.mkdtemp(prefix="recover-test-")
        for name in sorted(os.listdir(FIXTURES)):
            if only and not any(k in name for k in only):
                continue
            shutil.copy2(os.path.join(FIXTURES, name), os.path.join(self.dir, name))

    def path(self, name):
        return os.path.join(self.dir, name)

    def snapshot(self, sid):
        return self.path(sid + ".json")

    def read_snapshot(self, sid):
        with open(self.snapshot(sid), "r", encoding="utf-8") as fh:
            return json.load(fh)

    def ids(self, sid):
        return [m.get("id") for m in self.read_snapshot(sid)["messages"]]

    def cleanup(self):
        shutil.rmtree(self.dir, ignore_errors=True)


def run_tool(args, cwd=None):
    """Run the tool as a subprocess (exercises the real CLI + exit codes)."""
    proc = subprocess.run(
        [sys.executable, TOOL_PATH] + args,
        capture_output=True,
        text=True,
        cwd=cwd or HERE,
    )
    return proc


def plan_for(ctx, sid):
    return tool.build_plan(ctx.dir, sid)


def merged_ids(ctx, sid):
    plan = plan_for(ctx, sid)
    return [m.get("id") for m in plan.merged]


def epoch_of(mid):
    return tool.id_epoch(mid)


def assert_eq(got, want, what):
    if got != want:
        raise AssertionError("%s: got %r, want %r" % (what, got, want))


def assert_true(cond, what):
    if not cond:
        raise AssertionError(what)


def assert_in(needle, hay, what):
    if needle not in hay:
        raise AssertionError("%s: %r not found in %r" % (what, needle, hay))


# --------------------------------------------------------------------------
# fixture ids
# --------------------------------------------------------------------------
SID_DUP = "session_fixdup_1700000000000_ddddddddddddddd"
SID_COL = "session_fixcol_1700000000000_cccccccccccccccc"
SID_MULTI = "session_fixmulti_1700000000000_eeeeeeeeeeeeeeee"
SID_BAD = "session_fixbad_1700000000000_ffffffffffffffff"
SID_ACTIVE = "session_fixactive_1700000000000_aaaaaaaaaaaaaaaa"
SID_TOOL = "session_fixtool_1700000000000_dddddddddddddddd"


# --------------------------------------------------------------------------
# 1. a message present in both the snapshot and a journal backup is added
#    exactly once
# --------------------------------------------------------------------------
@case
def test_01_duplicate_id_added_exactly_once():
    ctx = Ctx()
    try:
        plan = plan_for(ctx, SID_DUP)
        ids = merged_ids(ctx, SID_DUP)
        dup_id = "message_%d_a3" % (E0 + 2)
        assert_eq(ids.count(dup_id), 1, "duplicate id count in merged list")
        assert_eq(len(ids), len(set(ids)), "merged list has duplicate ids")
        assert_eq(len(ids), 5 + 2, "merged message count")
        assert_eq(plan.already_present, 1, "already-present counter")
        assert_eq(sum(r.count for r in plan.runs), 2, "recoverable count")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 2. two backups carrying the same id -> first by (mtime, line order) wins,
#    and the collision is reported
# --------------------------------------------------------------------------
@case
def test_02_backup_id_collision_first_by_mtime_wins():
    ctx = Ctx()
    try:
        plan = plan_for(ctx, SID_COL)
        assert_eq(plan.collisions, 1, "collision count")
        shared = "message_%d_shared1" % (E0 + 3)
        ids = merged_ids(ctx, SID_COL)
        assert_eq(ids.count(shared), 1, "shared id added once")
        # the OLDER backup (mtime 1700000400) must win
        winner = [c for c in plan.runs[0].items if c.message_id == shared][0]
        assert_in("1700000400000", winner.backup, "winning backup name")
        body = winner.message["content"][0]["text"]
        assert_eq(body, "FROM-OLDER-BACKUP", "winning message body")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 3. the insertion index comes from the embedded epoch, not from file order
#    (the journal line order is REVERSED relative to epoch order)
# --------------------------------------------------------------------------
@case
def test_03_insertion_index_from_epoch_not_file_order():
    ctx = Ctx()
    try:
        plan = plan_for(ctx, SID_DUP)
        assert_eq(len(plan.runs), 1, "run count")
        run = plan.runs[0]
        # snapshot epochs are E0+0,1,2,5,6 -> epochs 3 and 4 both land at index 3
        assert_eq(run.index, 3, "insertion index")
        run_epochs = [epoch_of(c.message_id) for c in run.items]
        assert_eq(run_epochs, sorted(run_epochs), "run is epoch-ordered")
        # the journal file order was: epoch+2(dup), epoch+4, epoch+3
        assert_eq(run_epochs, [E0 + 3, E0 + 4], "recovered epochs in epoch order")
        # and the merged list must place them at index 3, in epoch order
        ids = merged_ids(ctx, SID_DUP)
        assert_eq(ids[3], "message_%d_b1" % (E0 + 3), "merged[3]")
        assert_eq(ids[4], "message_%d_b2" % (E0 + 4), "merged[4]")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 4. multiple runs sharing one insertion index are inserted in epoch order
#    (and: two runs at DIFFERENT indices keep their indices -- the
#    highest-index-first insertion order)
# --------------------------------------------------------------------------
@case
def test_04_shared_and_distinct_indices():
    ctx = Ctx()
    try:
        # --- shared index: fixdup has two candidates at the SAME index -----
        plan = plan_for(ctx, SID_DUP)
        assert_eq(len(plan.runs), 1, "fixdup run count")
        run = plan.runs[0]
        assert_eq(run.count, 2, "fixdup run size")
        eps = [epoch_of(c.message_id) for c in run.items]
        assert_eq(eps, sorted(eps), "shared-index run is epoch-ordered")
        assert_eq(eps, [E0 + 3, E0 + 4], "shared-index run epochs")

        # --- two distinct indices: fixmulti -------------------------------
        ctx2 = Ctx(only=["fixmulti"])
        try:
            plan2 = plan_for(ctx2, SID_MULTI)
            assert_eq(len(plan2.runs), 2, "fixmulti run count")
            assert_eq([r.index for r in plan2.runs], [1, 3], "fixmulti run indices")
            ids = merged_ids(ctx2, SID_MULTI)
            # snapshot: m0 m10 m20 m30 ; recovered: g5 (idx 1), g6 (idx 3)
            assert_eq(
                ids,
                [
                    "message_%d_g1" % (E0 + 0),
                    "message_%d_g5" % (E0 + 5),
                    "message_%d_g2" % (E0 + 10),
                    "message_%d_g3" % (E0 + 20),
                    "message_%d_g6" % (E0 + 25),
                    "message_%d_g4" % (E0 + 30),
                ],
                "fixmulti merged order",
            )
        finally:
            ctx2.cleanup()
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 5. inserting from the highest index downwards leaves the earlier indices
#    correct
# --------------------------------------------------------------------------
@case
def test_05_highest_index_first_keeps_earlier_indices_valid():
    ctx = Ctx(only=["fixmulti"])
    try:
        plan = plan_for(ctx, SID_MULTI)
        assert_eq([r.index for r in plan.runs], [1, 3], "planned indices")
        ids = merged_ids(ctx, SID_MULTI)
        # If the runs had been inserted in ASCENDING index order, the run at
        # index 3 would have landed at index 4 (after the index-1 insertion
        # shifted everything right).  Assert the correct placement.
        assert_eq(ids.index("message_%d_g6" % (E0 + 25)), 4, "g6 position")
        assert_eq(ids.index("message_%d_g5" % (E0 + 5)), 1, "g5 position")
        # each run is epoch-sorted internally
        for run in plan.runs:
            eps = [epoch_of(c.message_id) for c in run.items]
            assert_eq(eps, sorted(eps), "run epoch order")
        # the pre-existing messages keep their relative order
        originals = [i for i in ctx.ids(SID_MULTI)]
        positions = [ids.index(o) for o in originals]
        assert_eq(positions, sorted(positions), "original relative order preserved")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 6. the orphan count after the splice equals the count before, for a
#    tool_use/tool_result pair straddling the insertion point AND for a pair
#    entirely inside the run
# --------------------------------------------------------------------------
@case
def test_06_orphan_count_preserved():
    ctx = Ctx(only=["fixtool"])
    try:
        plan = plan_for(ctx, SID_TOOL)
        # the fixture has a straddling pair (call_straddle) and the run
        # carries its own complete pair (call_inside)
        assert_eq(plan.orphan_before, 0, "orphan count before")
        assert_eq(plan.orphan_after, 0, "orphan count after")
        assert_eq(plan.orphan_after, plan.orphan_before, "orphan count preserved")
        # both pairs are intact in the merged list
        ids = merged_ids(ctx, SID_TOOL)
        assert_eq(len(ids), 4 + 2, "merged count")
        merged = plan.merged
        uses = set()
        results = set()
        for m in merged:
            for b in m.get("content") or []:
                if b.get("type") == "tool_use":
                    uses.add(b["id"])
                elif b.get("type") == "tool_result":
                    results.add(b["tool_use_id"])
        assert_true("call_straddle" in uses, "straddling tool_use present")
        assert_true("call_straddle" in results, "straddling tool_result present")
        assert_true("call_inside" in uses, "inner tool_use present")
        assert_true("call_inside" in results, "inner tool_result present")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 7. a malformed id is reported as un-placeable, not dropped silently and
#    not guessed
# --------------------------------------------------------------------------
@case
def test_07_malformed_id_reported_not_guessed():
    ctx = Ctx(only=["fixbad"])
    try:
        plan = plan_for(ctx, SID_BAD)
        assert_eq(len(plan.unplaceable), 1, "unplaceable count")
        assert_eq(plan.unplaceable[0].message_id, "not-a-valid-message-id", "unplaceable id")
        ids = merged_ids(ctx, SID_BAD)
        assert_true("not-a-valid-message-id" not in ids, "malformed id must not be spliced")
        # the well-formed sibling IS recovered
        assert_in("message_%d_f3" % (E0 + 4), ids, "well-formed sibling recovered")
        # and the plan text reports it
        buf = io.StringIO()
        tool.format_plan(plan, buf)
        text = buf.getvalue()
        assert_in("UNPLACEABLE", text, "plan reports unplaceable ids")
        assert_in("not-a-valid-message-id", text, "plan names the unplaceable id")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 8. compacted_count is unchanged after the apply
# --------------------------------------------------------------------------
@case
def test_08_compacted_count_unchanged():
    ctx = Ctx(only=["fixmulti"])
    try:
        before = ctx.read_snapshot(SID_MULTI)["compaction"]["compacted_count"]
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--apply"])
        assert_eq(proc.returncode, 0, "apply exit code")
        after = ctx.read_snapshot(SID_MULTI)["compaction"]["compacted_count"]
        assert_eq(after, before, "compacted_count after apply")
        assert_in("compacted_count unchanged", proc.stdout, "verification line")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 9. --apply with a deliberately unwritable backup path ABORTS and does not
#    modify the target
# --------------------------------------------------------------------------
@case
def test_09_unwritable_backup_path_aborts():
    ctx = Ctx(only=["fixmulti"])
    try:
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            original = fh.read()
        # a path whose parent is a regular file -> makedirs/copy must fail
        blocker = ctx.path("not-a-dir")
        with open(blocker, "w", encoding="utf-8") as fh:
            fh.write("x")
        proc = run_tool(
            [
                "--sessions",
                SID_MULTI,
                "--sessions-dir",
                ctx.dir,
                "--backup-dir",
                os.path.join(blocker, "sub"),
                "--apply",
            ]
        )
        assert_true(proc.returncode != 0, "apply must fail (rc=%d)" % proc.returncode)
        assert_in("ABORT", proc.stdout, "abort message")
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            assert_eq(fh.read(), original, "target must be untouched")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 10. the atomic write leaves no temp file behind on success
# --------------------------------------------------------------------------
@case
def test_10_no_temp_file_left_behind():
    ctx = Ctx(only=["fixmulti"])
    try:
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--apply"])
        assert_eq(proc.returncode, 0, "apply exit code")
        leftovers = [
            n
            for n in os.listdir(ctx.dir)
            if ".recover-" in n or n.endswith(".tmp") or n.startswith(".tmp")
        ]
        assert_eq(leftovers, [], "temp files left behind")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 11. a refused --apply on an Active session with a live journal exits
#     non-zero and does not modify the target
# --------------------------------------------------------------------------
@case
def test_11_refused_active_live_session():
    ctx = Ctx(only=["fixactive"])
    try:
        with open(ctx.snapshot(SID_ACTIVE), "rb") as fh:
            original = fh.read()
        proc = run_tool(["--sessions", SID_ACTIVE, "--sessions-dir", ctx.dir, "--apply"])
        assert_true(proc.returncode != 0, "apply must be refused (rc=%d)" % proc.returncode)
        assert_in("REFUSED", proc.stdout, "refusal message")
        assert_in("Active", proc.stdout, "refusal names the status")
        with open(ctx.snapshot(SID_ACTIVE), "rb") as fh:
            assert_eq(fh.read(), original, "target must be untouched")

        # --force-live overrides the refusal (and then still succeeds)
        proc2 = run_tool(
            ["--sessions", SID_ACTIVE, "--sessions-dir", ctx.dir, "--apply", "--force-live"]
        )
        assert_eq(proc2.returncode, 0, "forced apply exit code")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 12. round-trip: after the apply, every ORIGINAL snapshot message is still
#     present, in the same relative order
# --------------------------------------------------------------------------
@case
def test_12_roundtrip_originals_preserved():
    ctx = Ctx(only=["fixmulti"])
    try:
        before = ctx.ids(SID_MULTI)
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--apply"])
        assert_eq(proc.returncode, 0, "apply exit code")
        after = ctx.ids(SID_MULTI)
        assert_eq(len(after), len(before) + 2, "message count grew by 2")
        pos = 0
        for oid in before:
            pos = after.index(oid, pos) + 1
        assert_true(True, "originals present in the same relative order")
        assert_in(
            "all %d original messages present in the same relative order" % len(before),
            proc.stdout,
            "verification line",
        )
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 13. every field other than `messages` is preserved byte-for-byte
# --------------------------------------------------------------------------
@case
def test_13_non_message_bytes_preserved():
    ctx = Ctx(only=["fixmulti"])
    try:
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            original = fh.read()
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--apply"])
        assert_eq(proc.returncode, 0, "apply exit code")
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            merged = fh.read()
        o_span = tool.find_messages_span(original)
        n_span = tool.find_messages_span(merged)
        assert_true(o_span is not None and n_span is not None, "messages span found")
        assert_eq(original[: o_span[0]], merged[: n_span[0]], "prefix bytes preserved")
        assert_eq(original[o_span[1] :], merged[n_span[1] :], "suffix bytes preserved")
        # the compaction block, the status, the model, ... are all identical
        o_doc = json.loads(original.decode("utf-8"))
        n_doc = json.loads(merged.decode("utf-8"))
        for key in o_doc:
            if key == "messages":
                continue
            assert_eq(n_doc.get(key), o_doc.get(key), "field %s preserved" % key)
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 14. a dry run writes nothing at all
# --------------------------------------------------------------------------
@case
def test_14_dry_run_writes_nothing():
    ctx = Ctx(only=["fixmulti"])
    try:
        before_files = sorted(os.listdir(ctx.dir))
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            original = fh.read()
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir])
        assert_eq(proc.returncode, 0, "dry-run exit code")
        assert_eq(sorted(os.listdir(ctx.dir)), before_files, "no files created")
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            assert_eq(fh.read(), original, "target untouched")
        assert_in("DRY-RUN", proc.stdout, "dry-run banner")
        assert_in("nothing was written", proc.stdout, "dry-run statement")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 15. the tool contains no shell escape hatch
# --------------------------------------------------------------------------
@case
def test_15_no_subprocess_or_shell_in_the_tool():
    with open(TOOL_PATH, "r", encoding="utf-8") as fh:
        src = fh.read()
    code = "\n".join(
        line for line in src.splitlines() if not line.strip().startswith("#")
    )
    for banned in (
        "import subprocess",
        "import os\nimport subprocess",
        "os.system(",
        "shell=True",
        "os.popen(",
        "commands.",
        "popen2",
        "check_output(",
    ):
        assert_true(banned not in code, "tool must not contain %r" % banned)
    # and it must not import anything outside the standard library
    import ast

    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.split(".")[0])
    allowed = {
        "argparse",
        "bisect",
        "json",
        "os",
        "re",
        "shutil",
        "sys",
        "tempfile",
        "datetime",
        "__future__",
    }
    assert_true(imported <= allowed, "unexpected imports: %s" % (imported - allowed))


# --------------------------------------------------------------------------
# 16. --verify-only writes nothing and reports the same plan
# --------------------------------------------------------------------------
@case
def test_16_verify_only_mode():
    ctx = Ctx(only=["fixmulti"])
    try:
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            original = fh.read()
        before = sorted(os.listdir(ctx.dir))
        proc = run_tool(
            ["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--verify-only"]
        )
        assert_eq(proc.returncode, 0, "verify-only exit code")
        assert_eq(sorted(os.listdir(ctx.dir)), before, "no files created")
        with open(ctx.snapshot(SID_MULTI), "rb") as fh:
            assert_eq(fh.read(), original, "target untouched")
        assert_in("run 1: index=1", proc.stdout, "verify-only prints the plan")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# 17. the atomic write preserves the original file mode
# --------------------------------------------------------------------------
@case
def test_17_file_mode_preserved():
    ctx = Ctx(only=["fixmulti"])
    try:
        os.chmod(ctx.snapshot(SID_MULTI), 0o644)
        before = os.stat(ctx.snapshot(SID_MULTI)).st_mode & 0o7777
        proc = run_tool(["--sessions", SID_MULTI, "--sessions-dir", ctx.dir, "--apply"])
        assert_eq(proc.returncode, 0, "apply exit code")
        after = os.stat(ctx.snapshot(SID_MULTI)).st_mode & 0o7777
        assert_eq(after, before, "file mode preserved across the atomic write")
    finally:
        ctx.cleanup()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    print("test_recover_lost_session_messages: %d cases\n" % len(_CASES))
    passed = 0
    failed = []
    for fn in _CASES:
        name = fn.__name__
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed.append((name, exc))
            print("FAIL  %-60s %s" % (name, exc))
        else:
            passed += 1
            print("PASS  %s" % name)
    print("")
    print("%d passed, %d failed, %d total" % (passed, len(failed), len(_CASES)))
    if failed:
        print("")
        for name, exc in failed:
            print("FAILED: %s" % name)
            print("        %s" % exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
