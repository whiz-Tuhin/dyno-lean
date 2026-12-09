"""Replay Lean's Guard notification schedules against KVCR and Linux eventfd."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import islice
import json
import os
from pathlib import Path
from select import select
import subprocess
import sys

from .generated_kvcr_journal import DEFAULT_KVCR_SOURCE, DEFAULT_LEAN, write_json
from .kvcr_journal_bench import JOURNAL_BYTES, STOCK_REVISION, attach, fixture, provenance


FRAME_NAMES = ("seed", "gap", "a", "b", "old", "new")


def capture(plan: dict) -> dict:
    from kvcr.service import recovery_journal as journal
    from kvcr.service.guard import _RecoveryState

    frames = dict(zip(FRAME_NAMES, islice(fixture(journal), len(FRAME_NAMES)), strict=True))
    names = {frame: name for name, frame in frames.items()}
    policy = plan["notificationPolicy"]
    events = []
    applied = []
    drains = []
    writes = drops = polls = writer_snapshot = publish_before = 0

    fd = os.memfd_create("dyno-lean-kvcr-guard-wake", os.MFD_CLOEXEC)
    os.ftruncate(fd, max(2 * JOURNAL_BYTES, os.sysconf("SC_PAGE_SIZE")))
    os.fchmod(fd, 0o600)
    reader_pool = attach(journal, os.dup(fd))
    writer_pool = attach(journal, fd)
    event_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC)
    try:
        writer = journal.RecoveryJournal(writer_pool)
        guard = object.__new__(_RecoveryState)
        guard._journal = journal.RecoveryJournal(reader_pool)

        class CapturedMirror(journal._RecoveryMirror):
            def apply(self, record_type, key, payload):
                super().apply(record_type, key, payload)
                applied.append(names[(record_type, key, payload)])

        mirror = CapturedMirror(("pool0",))
        guard.mirror = mirror
        for action in plan["actions"]:
            prior_count = len(applied)
            wait_result = "none"
            if action == "reset-journal":
                actor = "resetter"
                writer.reset()
                guard._journal = journal.RecoveryJournal(reader_pool)
            elif action.startswith("publish-"):
                actor = "writer"
                publish_before = writer._published.load_acquire()
                if action != "publish-gap":
                    writer_snapshot = writer._consumed.load_acquire()
                if not writer.publish(*frames[action.removeprefix("publish-")]):
                    raise ValueError(f"KVCR rejected {action}")
            elif action == "set-writer-consumed-snapshot-stale":
                # The initial publication already observed this earlier cursor.
                # Deliberately retain it through the reader's intervening drain.
                actor = "writer"
                if writer_snapshot >= writer._consumed.load_acquire():
                    raise ValueError("The reader has not advanced past the writer's snapshot")
            elif action.startswith("notify-") or action == "inject-stale-notification":
                actor = "writer"
                os.eventfd_write(event_fd, 1)
                writes += 1
            elif action.startswith("policy-notify-"):
                actor = "writer"
                if policy == "dropped-hint-timeout":
                    drops += 1
                elif policy == "unconditional-notify" or writer_snapshot == publish_before:
                    os.eventfd_write(event_fd, 1)
                    writes += 1
            elif action == "drain-eventfd-before-poll":
                actor = "guard"
                try:
                    drains.append(os.eventfd_read(event_fd))
                except BlockingIOError:
                    drains.append(0)
            elif action.startswith("guard-poll-") or action == "guard-final-drain-empty":
                actor = "guard"
                polls += 1
                guard.poll()
                if guard.mirror is not mirror:
                    raise ValueError("KVCR discarded the recovery mirror")
            elif action == "wait-probe":
                actor = "guard"
                timeout = 0.001 if policy == "dropped-hint-timeout" else 0
                if select([event_fd], [], [], timeout)[0]:
                    wait_result = "eventfd"
                else:
                    wait_result = "timeout" if timeout else "would_block"
            else:
                raise ValueError(f"Unknown generated action {action}")

            fd_info = Path(f"/proc/self/fdinfo/{event_fd}").read_text().splitlines()
            counter = next(int(line.split()[1], 16) for line in fd_info if line.startswith("eventfd-count:"))
            events.append({"actor": actor, "event": action, "published": writer._published.load_acquire(),
                           "consumed": writer._consumed.load_acquire(), "eventfdCounter": counter,
                           "waitResult": wait_result, "appliedRecords": applied[prior_count:]})

        counts = Counter(applied)
        return {"plan": plan, "events": events, "notificationWrites": writes, "notificationDrops": drops,
                "eventfdDrains": drains, "finalPublished": events[-1]["published"],
                "finalConsumed": events[-1]["consumed"], "finalEventfdCounter": events[-1]["eventfdCounter"],
                "appliedRecords": applied, "duplicateApplications": sum(count - 1 for count in counts.values()),
                "pollCount": polls}
    finally:
        os.close(event_fd)
        writer_pool.close()
        reader_pool.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kvcr-source", type=Path, default=DEFAULT_KVCR_SOURCE)
    parser.add_argument("--lean", type=Path, default=DEFAULT_LEAN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.kvcr_source.resolve()
    identity = provenance(source)
    if identity["revision"] != STOCK_REVISION or subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain"]).strip():
        raise ValueError("Use the clean, pinned KVCR checkout")
    sys.path.insert(0, str(source / "src"))
    result = subprocess.check_output([args.lean, "generate-kvcr-guard-wake-tests"], text=True, timeout=15)
    plans = [json.loads(line) for line in result.splitlines()]
    if len({plan["caseId"] for plan in plans}) != 9 or len(plans) != 9:
        raise ValueError("Expected all nine distinct Lean plans")
    rows = [capture(plan) for plan in plans]
    write_json(args.output, {"schemaVersion": 1, "kind": "kvcr-guard-wake-captures", "source": identity, "rows": rows})
    if identity != provenance(source):
        raise ValueError("KVCR changed during replay")
    subprocess.run([args.lean, "check-generated-kvcr-guard-wake-tests", args.output], check=True, timeout=15)


if __name__ == "__main__":
    main()
