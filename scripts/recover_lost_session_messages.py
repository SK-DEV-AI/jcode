#!/usr/bin/env python3
"""Recover messages lost to the jcode journal-ordering bug.

Background
----------
A jcode bug (fixed in 23690ea5f / 3c403ab9f, "journal ORDERING") destroyed
messages across a number of sessions.  Some of the lost messages survive in
journal pre-wipe backups named::

    <session>.journal.jsonl.pre-wipe-<ts>.bak

Each such backup is a JSONL file; every line is a journal entry of the shape::

    {"meta": {...}, "append_messages": [ <stored message>, ... ]}

This tool locates the messages that exist in those backups but NOT in the
current session snapshot, orders them by the creation epoch embedded in their
id (``message_<epoch_ms>_<rand>``), and splices them back into the snapshot at
the position they originally occupied -- never appended to the tail.

Safety model
------------
* Dry-run by default.  Nothing is written unless ``--apply`` is passed.
* ``--apply`` requires ``--sessions`` to name the target explicitly.
* Every apply first writes a full backup of the snapshot and of every
  contributing journal backup.  A failed backup aborts the whole operation.
* The merged snapshot is written to a temp file in the SAME directory,
  fsync'ed, and then ``os.replace()``d over the target.  Never in-place.
* Hard gates refuse the apply (non-zero exit, target untouched) when the
  session is live, when the orphan ``tool_use`` count would grow, when the
  merged message count would shrink, or when a backup cannot be written.
* Every field of the session JSON other than ``messages`` is preserved
  byte-for-byte: the merge is performed as a byte-level splice into the
  original file, not a re-serialisation of the document.

Standard library only.  No shell escapes, no external process calls.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone

__version__ = "1.0.0"

#: ``message_<13 digits>_<random>`` -- the epoch is the millisecond timestamp.
ID_RE = re.compile(r"^message_(\d{13})_")

#: Journal pre-wipe backup files for a session.
JOURNAL_BACKUP_SUFFIX = ".journal.jsonl.pre-wipe-"
JOURNAL_BACKUP_END = ".bak"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def utc_stamp() -> str:
    """Compact, filename-safe UTC timestamp, e.g. ``20261019T175521Z``."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def iso_ms(epoch_ms: int) -> str:
    """Format epoch milliseconds as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.fromtimestamp(epoch_ms / 1000.0, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def id_epoch(message_id: str):
    """Return the creation epoch (ms) encoded in a message id, or ``None``.

    The id format is ``message_<epoch_ms>_<random>``.  An id that does not
    match is UN-PLACEABLE: we refuse to guess its position.
    """
    if not isinstance(message_id, str):
        return None
    m = ID_RE.match(message_id)
    if not m:
        return None
    return int(m.group(1))


def compact_json(value) -> str:
    """Serialise exactly the way jcode writes session snapshots."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def count_orphan_tool_uses(messages) -> int:
    """Count ``tool_use`` blocks with no matching ``tool_result``.

    A dangling ``tool_use`` makes Anthropic reject every later request, so
    this number must never grow.
    """
    uses = {}
    results = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_use":
                bid = block.get("id")
                uses[bid] = uses.get(bid, 0) + 1
            elif btype == "tool_result":
                results.add(block.get("tool_use_id"))
    return sum(1 for bid, n in uses.items() if bid not in results)


# --------------------------------------------------------------------------
# byte-level JSON surgery: preserve every non-message byte exactly
# --------------------------------------------------------------------------
def _skip_ws(buf: bytes, i: int) -> int:
    while i < len(buf) and buf[i] in (0x20, 0x09, 0x0A, 0x0D):
        i += 1
    return i


def _scan_string(buf: bytes, i: int) -> int:
    """``i`` points at the opening quote; return the index after the closing one."""
    i += 1
    n = len(buf)
    while i < n:
        c = buf[i]
        if c == 0x5C:  # backslash
            i += 2
            continue
        if c == 0x22:  # closing quote
            return i + 1
        i += 1
    raise ValueError("unterminated JSON string")


def _scan_value(buf: bytes, i: int) -> int:
    """Return the index just past the JSON value starting at ``i``."""
    i = _skip_ws(buf, i)
    if i >= len(buf):
        raise ValueError("unexpected end of JSON")
    c = buf[i]
    if c == 0x22:  # string
        return _scan_string(buf, i)
    if c in (0x7B, 0x5B):  # object / array
        close = 0x7D if c == 0x7B else 0x5D
        depth = 0
        n = len(buf)
        while i < n:
            ch = buf[i]
            if ch == 0x22:
                i = _scan_string(buf, i)
                continue
            if ch == c:
                depth += 1
            elif ch == close:
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise ValueError("unterminated JSON container")
    # number / true / false / null
    j = i
    n = len(buf)
    while j < n and buf[j] not in (0x2C, 0x7D, 0x5D, 0x20, 0x09, 0x0A, 0x0D):
        j += 1
    return j


def find_messages_span(buf: bytes):
    """Locate the byte span of the top-level ``messages`` array.

    Returns ``(start, end)`` where ``buf[start] == '['`` and
    ``buf[end - 1] == ']'``, or ``None`` when the key is absent.
    """
    i = _skip_ws(buf, 0)
    if i >= len(buf) or buf[i] != 0x7B:
        return None
    i += 1
    n = len(buf)
    while i < n:
        i = _skip_ws(buf, i)
        if i < n and buf[i] == 0x7D:
            return None
        if buf[i] != 0x22:
            raise ValueError("expected object key")
        key_end = _scan_string(buf, i)
        key = json.loads(buf[i:key_end].decode("utf-8"))
        i = _skip_ws(buf, key_end)
        if i >= n or buf[i] != 0x3A:  # ':'
            raise ValueError("expected ':' after object key")
        i = _skip_ws(buf, i + 1)
        val_start = i
        val_end = _scan_value(buf, i)
        if key == "messages":
            if buf[val_start] != 0x5B:
                return None
            return val_start, val_end
        i = _skip_ws(buf, val_end)
        if i < n and buf[i] == 0x2C:
            i += 1
            continue
        if i < n and buf[i] == 0x7D:
            return None
        raise ValueError("malformed JSON object")
    return None


def splice_messages(raw: bytes, merged_messages) -> bytes:
    """Return ``raw`` with its ``messages`` array replaced by ``merged_messages``.

    Every byte outside the messages array is preserved exactly.  If the
    original array was not written in jcode's canonical compact form the
    merged array is still written canonically (the difference is confined to
    the messages array itself) and the caller is told via the return flag.
    """
    span = find_messages_span(raw)
    if span is None:
        raise ValueError("session JSON has no top-level 'messages' array")
    start, end = span
    body = ",".join(compact_json(m) for m in merged_messages)
    new_array = ("[" + body + "]").encode("utf-8")
    return raw[:start] + new_array + raw[end:]


# --------------------------------------------------------------------------
# collection
# --------------------------------------------------------------------------
class Candidate:
    """A message found in a journal backup that is absent from the snapshot."""

    __slots__ = ("message", "message_id", "epoch", "role", "backup", "line_no")

    def __init__(self, message, message_id, epoch, role, backup, line_no):
        self.message = message
        self.message_id = message_id
        self.epoch = epoch
        self.role = role
        self.backup = backup
        self.line_no = line_no


def journal_backups(sessions_dir: str, session_id: str):
    """Journal pre-wipe backups for a session, ordered by (mtime, name)."""
    if not os.path.isdir(sessions_dir):
        return []
    out = []
    prefix = session_id + JOURNAL_BACKUP_SUFFIX
    for name in os.listdir(sessions_dir):
        if not name.startswith(prefix) or not name.endswith(JOURNAL_BACKUP_END):
            continue
        path = os.path.join(sessions_dir, name)
        if not os.path.isfile(path):
            continue
        out.append(path)
    out.sort(key=lambda p: (os.path.getmtime(p), os.path.basename(p)))
    return out


def collect_candidates(backups, snapshot_ids):
    """Collect candidate messages from journal backups.

    Deduplication rules:
      * a message whose id is already in the snapshot is never re-added;
      * if two journal backups carry the same id, the FIRST by
        (backup mtime, then line order) wins and the collision is counted.
    """
    candidates = []
    seen = set()
    collisions = 0
    already_present = 0
    per_backup = {}
    backup_order = []
    for path in backups:
        name = os.path.basename(path)
        backup_order.append(name)
        count = 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except Exception:
                    continue
                if not isinstance(entry, dict):
                    continue
                for msg in entry.get("append_messages") or []:
                    if not isinstance(msg, dict):
                        continue
                    mid = msg.get("id")
                    if not mid:
                        continue
                    count += 1
                    if mid in snapshot_ids:
                        already_present += 1
                        continue
                    if mid in seen:
                        collisions += 1
                        continue
                    seen.add(mid)
                    candidates.append(
                        Candidate(
                            message=msg,
                            message_id=mid,
                            epoch=id_epoch(mid),
                            role=msg.get("role"),
                            backup=name,
                            line_no=line_no,
                        )
                    )
        per_backup[name] = count
    return candidates, collisions, already_present, per_backup, backup_order


class Run:
    """A contiguous group of recovered messages sharing one insertion index."""

    def __init__(self, index):
        self.index = index
        self.items = []

    def add(self, cand):
        self.items.append(cand)

    @property
    def count(self):
        return len(self.items)

    @property
    def min_epoch(self):
        return min(c.epoch for c in self.items)

    @property
    def max_epoch(self):
        return max(c.epoch for c in self.items)

    def roles(self):
        out = {}
        for c in self.items:
            out[c.role] = out.get(c.role, 0) + 1
        return out

    def sources(self):
        out = {}
        for c in self.items:
            out[c.backup] = out.get(c.backup, 0) + 1
        return out


# --------------------------------------------------------------------------
# planning
# --------------------------------------------------------------------------
class Plan:
    def __init__(self):
        self.session_id = None
        self.snapshot_path = None
        self.journal_path = None
        self.status = None
        self.messages_before = 0
        self.compacted_count = None
        self.orphan_before = 0
        self.orphan_after = 0
        self.runs = []
        self.unplaceable = []
        self.collisions = 0
        self.already_present = 0
        self.per_backup = {}
        self.backup_order = []
        self.contributing_backups = []
        self.merged_count = 0
        self.merged = None
        self.notes = []
        self.refusals = []


def build_plan(sessions_dir: str, session_id: str) -> Plan:
    """Compute the recovery plan for one session.  Strictly read-only."""
    plan = Plan()
    plan.session_id = session_id
    snap_path = os.path.join(sessions_dir, session_id + ".json")
    plan.snapshot_path = snap_path
    if not os.path.isfile(snap_path):
        plan.refusals.append("snapshot not found: %s" % snap_path)
        return plan

    with open(snap_path, "rb") as fh:
        raw = fh.read()
    doc = json.loads(raw.decode("utf-8"))
    messages = doc.get("messages") or []
    plan.status = doc.get("status")
    plan.messages_before = len(messages)
    compaction = doc.get("compaction") or {}
    plan.compacted_count = compaction.get("compacted_count")
    plan.orphan_before = count_orphan_tool_uses(messages)

    journal_path = os.path.join(sessions_dir, session_id + ".journal.jsonl")
    plan.journal_path = journal_path
    plan.live_journal = os.path.isfile(journal_path) and os.path.getsize(journal_path) > 0
    plan.live_journal_size = os.path.getsize(journal_path) if os.path.isfile(journal_path) else 0

    snapshot_ids = set()
    snapshot_epochs = []
    for m in messages:
        if isinstance(m, dict):
            snapshot_ids.add(m.get("id"))
            e = id_epoch(m.get("id"))
            if e is not None:
                snapshot_epochs.append(e)
    sorted_epochs = sorted(snapshot_epochs)

    backups = journal_backups(sessions_dir, session_id)
    plan.backup_order = [os.path.basename(p) for p in backups]
    candidates, collisions, already_present, per_backup, order = collect_candidates(
        backups, snapshot_ids
    )
    plan.collisions = collisions
    plan.already_present = already_present
    plan.per_backup = per_backup

    placeable = []
    for c in candidates:
        if c.epoch is None:
            plan.unplaceable.append(c)
        else:
            placeable.append(c)

    # insertion index = number of snapshot messages whose epoch is strictly
    # less than this candidate's epoch.  NOT file order, NOT journal order.
    rows = []
    for c in placeable:
        idx = bisect.bisect_left(sorted_epochs, c.epoch)
        rows.append((idx, c.epoch, c))
    rows.sort(key=lambda r: (r[0], r[1], r[2].backup, r[2].line_no))

    runs = []
    run_by_index = {}
    for idx, _epoch, cand in rows:
        run = run_by_index.get(idx)
        if run is None:
            run = Run(idx)
            run_by_index[idx] = run
            runs.append(run)
        run.add(cand)
    plan.runs = runs

    contributing = set()
    for run in runs:
        for c in run.items:
            contributing.add(c.backup)
    plan.contributing_backups = [n for n in order if n in contributing]

    # Splice: insert each run's messages (epoch-ordered) at its index,
    # processing runs from the HIGHEST index downwards so that the earlier
    # indices stay valid.
    merged = list(messages)
    for run in sorted(runs, key=lambda r: -r.index):
        block = [c.message for c in sorted(run.items, key=lambda c: c.epoch)]
        merged[run.index : run.index] = block
    plan.merged = merged
    plan.merged_count = len(merged)
    plan.orphan_after = count_orphan_tool_uses(merged)

    # Visibility relative to the compaction boundary.
    cc = plan.compacted_count
    if cc:
        for run in runs:
            end = run.index + run.count
            if end <= cc:
                run.visibility = "hidden"
            elif run.index >= cc:
                run.visibility = "visible"
            else:
                run.visibility = "partial"
    else:
        for run in runs:
            run.visibility = "visible"

    return plan


# --------------------------------------------------------------------------
# safety gates
# --------------------------------------------------------------------------
def check_gates(plan: Plan, args, for_apply: bool = False) -> list:
    """Return the list of refusals.

    ``for_apply=False`` (plan/dry-run mode) only reports things that make the
    plan meaningless.  ``for_apply=True`` adds the gates that must hold
    before the merged snapshot may be written over the original.
    """
    refusals = []
    if plan.snapshot_path is None or not os.path.isfile(plan.snapshot_path):
        refusals.append("snapshot not found: %s" % plan.snapshot_path)
        return refusals
    if not for_apply:
        return refusals

    if not args.sessions:
        refusals.append("--apply requires --sessions to name the target explicitly")
    if plan.status == "Active" and getattr(plan, "live_journal", False):
        if not args.force_live:
            refusals.append(
                "session status is 'Active' AND a live journal exists "
                "(%s, %d bytes): a running jcode will overwrite this merge. "
                "Quit/detach the session, or pass --force-live to override."
                % (plan.journal_path, getattr(plan, "live_journal_size", 0))
            )
    if plan.orphan_after > plan.orphan_before:
        refusals.append(
            "orphan tool_use count would grow: %d -> %d. A dangling tool_use "
            "makes the provider reject every later request."
            % (plan.orphan_before, plan.orphan_after)
        )
    if plan.merged_count < plan.messages_before:
        refusals.append(
            "merged message count %d is smaller than the original %d"
            % (plan.merged_count, plan.messages_before)
        )
    if not plan.runs:
        refusals.append("no recoverable messages found for this session")
    return refusals


# --------------------------------------------------------------------------
# backup + atomic write
# --------------------------------------------------------------------------
def backup_snapshot(plan: Plan, backup_dir: str, stamp: str):
    """Copy the original snapshot aside.  Raises on failure.

    The copy is itself written atomically (temp + fsync + replace) so a
    crash never leaves a half-written backup.
    """
    os.makedirs(backup_dir, exist_ok=True)
    dest = os.path.join(backup_dir, plan.session_id + ".json.pre-recovery-" + stamp + ".bak")
    _copy_atomic(plan.snapshot_path, dest)
    return dest


def backup_journal(plan: Plan, backup_dir: str, stamp: str):
    """Copy every contributing journal backup aside.  Raises on failure."""
    out = []
    os.makedirs(backup_dir, exist_ok=True)
    for name in plan.contributing_backups:
        src = os.path.join(os.path.dirname(plan.snapshot_path), name)
        if not os.path.isfile(src):
            raise OSError("journal backup vanished before backup: %s" % src)
        dest = os.path.join(backup_dir, name + ".pre-recovery-" + stamp + ".bak")
        _copy_atomic(src, dest)
        out.append(dest)
    return out


def _copy_atomic(src: str, dest: str):
    """Copy ``src`` to ``dest`` atomically, with an fsync before the rename."""
    directory = os.path.dirname(os.path.abspath(dest))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix="." + os.path.basename(dest) + ".bk-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out, length=1 << 20)
            out.flush()
            os.fsync(out.fileno())
        shutil.copystat(src, tmp)
        os.replace(tmp, dest)
        tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write(target: str, payload: bytes):
    """Write ``payload`` to ``target`` atomically (temp + fsync + replace).

    The original file mode is preserved: ``tempfile.mkstemp`` creates the
    temp file 0600, and an unconditional ``os.replace`` would silently
    tighten the permissions of the session snapshot.
    """
    directory = os.path.dirname(os.path.abspath(target))
    try:
        mode = os.stat(target).st_mode & 0o7777
    except OSError:
        mode = 0o644
    fd, tmp = tempfile.mkstemp(
        dir=directory, prefix="." + os.path.basename(target) + ".recover-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, target)
        tmp = None
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


# --------------------------------------------------------------------------
# reporting
# --------------------------------------------------------------------------
def format_plan(plan: Plan, out) -> None:
    w = out.write
    w("=" * 78 + "\n")
    w("SESSION %s\n" % plan.session_id)
    if plan.refusals:
        for r in plan.refusals:
            w("  ERROR: %s\n" % r)
        w("\n")
        return
    w("  snapshot          : %s\n" % plan.snapshot_path)
    w("  status            : %s\n" % plan.status)
    if getattr(plan, "live_journal", False):
        w(
            "  live journal      : YES (%s, %d bytes) -- session is live\n"
            % (plan.journal_path, getattr(plan, "live_journal_size", 0))
        )
    else:
        w("  live journal      : none\n")
    w("  messages before   : %d\n" % plan.messages_before)
    w(
        "  compacted_count   : %s\n"
        % ("absent" if plan.compacted_count is None else plan.compacted_count)
    )
    w("  orphan tool_use   : before %d\n" % plan.orphan_before)
    w("  journal backups   : %d scanned\n" % len(plan.backup_order))
    for name in plan.backup_order:
        w("      %-78s msgs=%d\n" % (name, plan.per_backup.get(name, 0)))
    w(
        "  candidates        : %d recoverable (ids already in snapshot skipped: %d)\n"
        % (sum(r.count for r in plan.runs), plan.already_present)
    )
    w("  id collisions     : %d (first by backup mtime, then line order, wins)\n" % plan.collisions)
    if plan.unplaceable:
        w(
            "  UNPLACEABLE ids  : %d -- id does not match message_<13 digits>_; "
            "NOT recovered, NOT guessed\n" % len(plan.unplaceable)
        )
        for c in plan.unplaceable:
            w("      %-40s backup=%s line=%d\n" % (c.message_id, c.backup, c.line_no))
    roles = {}
    for run in plan.runs:
        for role, n in run.roles().items():
            roles[role] = roles.get(role, 0) + n
    if roles:
        w(
            "  role mix          : %s\n"
            % ", ".join("%s=%d" % (k, roles[k]) for k in sorted(roles))
        )
    if plan.runs:
        all_epochs = [c.epoch for run in plan.runs for c in run.items]
        w(
            "  epoch range       : %s .. %s\n"
            % (iso_ms(min(all_epochs)), iso_ms(max(all_epochs)))
        )
    w("  RUNS (insertion index = count of snapshot msgs with a strictly smaller epoch):\n")
    for i, run in enumerate(plan.runs, start=1):
        w(
            "    run %d: index=%-6d count=%-4d epochs %s .. %s\n"
            % (i, run.index, run.count, iso_ms(run.min_epoch), iso_ms(run.max_epoch))
        )
        w(
            "            roles: %s\n"
            % ", ".join("%s=%d" % (k, v) for k, v in sorted(run.roles().items()))
        )
        w("            sources: %s\n" % ", ".join(
            "%s(%d)" % (k, v) for k, v in sorted(run.sources().items())
        ))
        w("            position after splice: [%d, %d)  -> %s\n" % (
            run.index, run.index + run.count,
            "HIDDEN from the live model context (below compacted_count)"
            if run.visibility == "hidden"
            else ("VISIBLE to the live model context" if run.visibility == "visible"
                  else "PARTIALLY visible (straddles compacted_count)"),
        ))
    w("  orphan tool_use   : after  %d\n" % plan.orphan_after)
    w(
        "  merged messages   : %d (was %d, +%d)\n"
        % (plan.merged_count, plan.messages_before, plan.merged_count - plan.messages_before)
    )
    w("  compacted_count   : %s (unchanged by design)\n" % (
        "absent" if plan.compacted_count is None else plan.compacted_count
    ))

    hidden = [r for r in plan.runs if r.visibility == "hidden"]
    visible = [r for r in plan.runs if r.visibility == "visible"]
    if hidden:
        n = sum(r.count for r in hidden)
        w(
            "\n  NOTE: %d of the %d recovered messages fall BELOW compacted_count=%s.\n"
            % (n, plan.merged_count - plan.messages_before, plan.compacted_count)
        )
        w(
            "        The model will NOT see them: they sit inside the already-summarised\n"
            "        prefix.  They restore the human/tool-readable RECORD and make the\n"
            "        messages findable by session_search.  The model context is unchanged.\n"
        )
    if visible:
        n = sum(r.count for r in visible)
        w(
            "\n  NOTE: %d recovered messages are at or ABOVE compacted_count, so the model\n"
            % n
        )
        w("        WILL see them on the next turn of this session.\n")
    w("\n")


# --------------------------------------------------------------------------
# apply
# --------------------------------------------------------------------------
def apply_plan(plan: Plan, args, out) -> bool:
    """Apply the plan.  Returns True on success."""
    w = out.write
    stamp = utc_stamp()
    backup_dir = args.backup_dir or os.path.dirname(os.path.abspath(plan.snapshot_path))

    w("APPLY %s\n" % plan.session_id)
    w("  backup dir        : %s\n" % backup_dir)

    # ---- backups FIRST: a failed backup aborts everything -----------------
    try:
        snap_backup = backup_snapshot(plan, backup_dir, stamp)
    except Exception as exc:
        w("  BACKUP FAILED (snapshot): %s\n" % exc)
        w("  ABORT: refusing to modify the target without a backup.\n")
        return False
    w("  backup (snapshot) : %s\n" % snap_backup)
    try:
        jb_backups = backup_journal(plan, backup_dir, stamp)
    except Exception as exc:
        w("  BACKUP FAILED (journal): %s\n" % exc)
        w("  ABORT: refusing to modify the target without a backup.\n")
        return False
    for p in jb_backups:
        w("  backup (journal)  : %s\n" % p)
    if not jb_backups:
        w("  backup (journal)  : (no contributing journal backups)\n")

    # ---- build the merged payload ----------------------------------------
    with open(plan.snapshot_path, "rb") as fh:
        raw = fh.read()
    try:
        payload = splice_messages(raw, plan.merged)
    except Exception as exc:
        w("  SPLICE FAILED: %s\n" % exc)
        w("  ABORT: target left untouched.\n")
        return False

    # Prove that every byte OUTSIDE the messages array is unchanged.
    try:
        o_span = find_messages_span(raw)
        n_span = find_messages_span(payload)
        bytes_preserved = (
            o_span is not None
            and n_span is not None
            and raw[: o_span[0]] == payload[: n_span[0]]
            and raw[o_span[1] :] == payload[n_span[1] :]
        )
    except Exception:
        bytes_preserved = False
    if not bytes_preserved:
        w("  SPLICE FAILED: non-messages bytes would change.\n")
        w("  ABORT: target left untouched.\n")
        return False

    # ---- atomic write ----------------------------------------------------
    try:
        atomic_write(plan.snapshot_path, payload)
    except Exception as exc:
        w("  WRITE FAILED: %s\n" % exc)
        w("  ABORT: target left untouched (rollback with the backup above).\n")
        return False
    w("  wrote             : %s (%d bytes)\n" % (plan.snapshot_path, len(payload)))

    # ---- post-apply verification -----------------------------------------
    checks = []
    try:
        with open(plan.snapshot_path, "rb") as fh:
            written = fh.read()
        doc = json.loads(written.decode("utf-8"))
        checks.append(("file parses as JSON", True, ""))
    except Exception as exc:
        checks.append(("file parses as JSON", False, str(exc)))
        doc = None

    msgs = (doc or {}).get("messages") or []
    checks.append(
        (
            "message count == %d" % plan.merged_count,
            len(msgs) == plan.merged_count,
            "got %d" % len(msgs),
        )
    )
    orphans = count_orphan_tool_uses(msgs)
    checks.append(
        (
            "orphan tool_use count == %d (not greater than before)" % plan.orphan_before,
            orphans <= plan.orphan_before,
            "got %d (before %d)" % (orphans, plan.orphan_before),
        )
    )
    comp_after = ((doc or {}).get("compaction") or {}).get("compacted_count")
    checks.append(
        (
            "compacted_count unchanged (%s)" % plan.compacted_count,
            comp_after == plan.compacted_count,
            "got %s" % comp_after,
        )
    )
    if doc is not None:
        new_ids = [m.get("id") for m in msgs]
        # rebuild original id sequence from the pre-merge snapshot copy
        try:
            with open(snap_backup, "rb") as fh:
                orig_doc = json.loads(fh.read().decode("utf-8"))
            orig_ids = [m.get("id") for m in (orig_doc.get("messages") or [])]
        except Exception:
            orig_ids = []
        pos = 0
        ok_order = True
        for oid in orig_ids:
            try:
                pos = new_ids.index(oid, pos) + 1
            except ValueError:
                ok_order = False
                break
        checks.append(
            (
                "all %d original messages present in the same relative order" % len(orig_ids),
                ok_order and len(set(orig_ids) & set(new_ids)) == len(orig_ids),
                "",
            )
        )
        checks.append(
            (
                "no duplicate message ids",
                len(set(new_ids)) == len(new_ids),
                "%d unique of %d" % (len(set(new_ids)), len(new_ids)),
            )
        )
    else:
        checks.append(("all original messages present in the same relative order", False, "unreadable"))

    checks.append(("all non-messages bytes preserved exactly", bytes_preserved, ""))
    w("  VERIFICATION:\n")
    ok = True
    for name, passed, detail in checks:
        w("    %-4s %s%s\n" % ("PASS" if passed else "FAIL", name, ("  [%s]" % detail) if detail else ""))
        ok = ok and passed
    w("  RESULT: %s\n" % ("PASS" if ok else "FAIL"))
    w("\n")
    return ok


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        prog="recover_lost_session_messages.py",
        description=(
            "Recover messages lost to the jcode journal-ordering bug by splicing "
            "journal pre-wipe backups back into the session snapshot. "
            "Dry-run by default; --apply writes atomically after a full backup."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Example (read-only plan):\n"
            "  python3 scripts/recover_lost_session_messages.py \\\n"
            "      --sessions session_ant_... session_pig_...\n\n"
            "Example (apply, closed session):\n"
            "  python3 scripts/recover_lost_session_messages.py \\\n"
            "      --sessions session_pig_... --apply\n"
        ),
    )
    p.add_argument(
        "--sessions",
        nargs="+",
        default=[],
        metavar="ID",
        help="Session ids to plan/apply. Required for --apply.",
    )
    p.add_argument(
        "--sessions-dir",
        default=os.path.join(os.path.expanduser("~"), ".jcode", "sessions"),
        metavar="DIR",
        help="Directory holding the session snapshots (default: ~/.jcode/sessions).",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="Actually write the merged snapshot. Without it nothing is written.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicitly request a dry run. This is the default.",
    )
    p.add_argument(
        "--verify-only",
        action="store_true",
        help="Recompute and print the plan without writing anything (same as dry-run).",
    )
    p.add_argument(
        "--force-live",
        action="store_true",
        help=(
            "Allow --apply on an Active session that has a live journal. "
            "Without it the apply is REFUSED (the running jcode would overwrite "
            "the merge)."
        ),
    )
    p.add_argument(
        "--backup-dir",
        default=None,
        metavar="DIR",
        help=(
            "Where to write the .pre-recovery-<ts>.bak backups "
            "(default: alongside the target snapshot)."
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit the plan as JSON instead of human-readable text.",
    )
    p.add_argument("--version", action="version", version="%(prog)s " + __version__)
    return p


def plan_as_dict(plan: Plan):
    return {
        "session_id": plan.session_id,
        "snapshot_path": plan.snapshot_path,
        "status": plan.status,
        "live_journal": getattr(plan, "live_journal", False),
        "messages_before": plan.messages_before,
        "compacted_count": plan.compacted_count,
        "orphan_before": plan.orphan_before,
        "orphan_after": plan.orphan_after,
        "merged_count": plan.merged_count,
        "collisions": plan.collisions,
        "already_present": plan.already_present,
        "unplaceable": [c.message_id for c in plan.unplaceable],
        "runs": [
            {
                "index": r.index,
                "count": r.count,
                "min_epoch": r.min_epoch,
                "max_epoch": r.max_epoch,
                "roles": r.roles(),
                "sources": r.sources(),
                "visibility": getattr(r, "visibility", "visible"),
            }
            for r in plan.runs
        ],
        "refusals": plan.refusals,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout

    if not args.sessions:
        out.write("No --sessions given. Nothing to do.\n")
        return 0

    plans = []
    for sid in args.sessions:
        plans.append(build_plan(args.sessions_dir, sid))

    if args.as_json:
        out.write(json.dumps([plan_as_dict(p) for p in plans], indent=2) + "\n")
    else:
        out.write(
            "recover_lost_session_messages %s  mode=%s\n"
            % (__version__, "APPLY" if args.apply else "DRY-RUN")
        )
        out.write("sessions-dir: %s\n" % args.sessions_dir)
        out.write("\n")
        for plan in plans:
            format_plan(plan, out)

    # ---- plan-level problems (the session could not even be read) --------
    plan_errors = 0
    for plan in plans:
        if plan.refusals:
            plan_errors += 1
            if not args.as_json:
                out.write("GATES for %s:\n" % plan.session_id)
                for r in plan.refusals:
                    out.write("  REFUSED: %s\n" % r)
                out.write("  RESULT: REFUSED -- nothing was written.\n\n")

    if not args.apply:
        if not args.as_json:
            out.write("DRY-RUN: nothing was written. Re-run with --apply to write.\n")
        return 1 if plan_errors else 0

    # ---- apply -----------------------------------------------------------
    all_ok = True
    for plan in plans:
        if plan.refusals:
            all_ok = False
            continue
        refusals = check_gates(plan, args, for_apply=True)
        if refusals:
            all_ok = False
            if not args.as_json:
                out.write("GATES for %s:\n" % plan.session_id)
                for r in refusals:
                    out.write("  REFUSED: %s\n" % r)
                out.write("  RESULT: REFUSED -- nothing was written.\n\n")
            continue
        if not apply_plan(plan, args, out):
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
