"""Compare KVCR Guard mailbox polling over real, cross-process journals."""

from __future__ import annotations

import argparse
from itertools import islice
import json
import math
import os
from pathlib import Path
import platform
import queue
from select import select
from statistics import median
import subprocess
import sys
from time import monotonic_ns, sleep, thread_time_ns

from .kvcr_journal_bench import GUARD_FILE, JOURNAL_BYTES, STOCK_REVISION, attach, fixture, provenance, read_worker_line


PROFILES = {"single": (32, 1, 0), "train": (24, 12, 175_000), "burst": (16, 64, 0)}
IDLE_NS = 60_000_000


class SampleComplete(Exception):
    """Stop the production actor once it applies the expected records."""


class JournalWakeQueue(queue.Queue):
    """Use a real eventfd to screen journal wakeups in the command-free fixture."""

    def __init__(self, event_fd: int) -> None:
        super().__init__()
        self.event_fd = event_fd

    def get(self, block=True, timeout=None):
        if not block:
            return super().get(block=False)
        if select([self.event_fd], [], [], timeout)[0]:
            os.eventfd_read(self.event_fd)
        # The production Guard catches Empty and polls the shared journal.
        raise queue.Empty


def consume(checkout: Path, fd: int, cpu: int, count: int, event_fd: int) -> None:
    os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.service import guard as actor, recovery_journal as journal

    pool = attach(journal, fd)
    try:
        guard = actor._Guard(pool._spec, compatibility_digest="", pool_sizes_bytes=(4096,))
        reader = journal.RecoveryJournal(pool)
        start = first_cpu = poll_count = idle_polls = 0
        observations = []

        class TimedMirror(journal._RecoveryMirror):
            def apply(self, record_type, key, payload):
                nonlocal first_cpu, idle_polls
                super().apply(record_type, key, payload)
                applied = monotonic_ns()
                if not observations:
                    first_cpu = thread_time_ns() - start_cpu
                    idle_polls = poll_count - 1
                observations.append((int.from_bytes(key, "little"), applied))

        guard._recovery._journal = reader
        mirror = TimedMirror(("pool0",))
        guard._recovery.mirror = mirror
        guard._control = object()  # Exercise the claimed Guard's normal mailbox timeout.
        if event_fd >= 0:
            guard._commands = JournalWakeQueue(event_fd)
        poll = guard._poll

        def timed_poll():
            nonlocal poll_count
            poll_count += 1
            if monotonic_ns() - start > 10_000_000_000:
                raise TimeoutError("Guard did not mirror all scheduled records")
            more = poll()
            if guard._recovery.mirror is not mirror or guard._failure is not None:
                raise RuntimeError("Guard dropped recovery")
            if len(observations) == count:
                raise SampleComplete
            return more

        guard._poll = timed_poll
        print(type(pool._require_mapping()).__name__, flush=True)
        start = int(sys.stdin.buffer.readline())
        start_cpu = thread_time_ns()
        try:
            guard._serve_commands()
        except SampleComplete:
            end_cpu = thread_time_ns() - start_cpu
        if list(journal._recovery_frames(mirror.take_records())) != list(islice(fixture(journal), count)):
            raise ValueError("Guard recovery changed one or more records")
        consumed = reader._consumed.load_acquire()
        if not consumed or consumed != reader._published.load_acquire():
            raise ValueError("journal did not fully drain")
        print(json.dumps({"observations": observations, "pollCount": poll_count, "idlePolls": idle_polls,
                          "idleCpuNs": first_cpu, "activeCpuNs": end_cpu - first_cpu,
                          "finalCursor": consumed}), flush=True)
    finally:
        pool.close()


def sample(checkout: Path, cpus: tuple[int, int], profile: str, pair: int, notify: bool) -> dict:
    os.sched_setaffinity(0, {cpus[0]})
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.service import recovery_journal as journal

    groups, width, spacing = PROFILES[profile]
    frames = list(islice(fixture(journal), groups * width))
    fd = os.memfd_create("dyno-lean-kvcr-guard-poll")
    os.ftruncate(fd, max(2 * JOURNAL_BYTES, os.sysconf("SC_PAGE_SIZE")))
    os.fchmod(fd, 0o600)
    pool = attach(journal, fd)
    event_fd = os.eventfd(0, os.EFD_NONBLOCK | os.EFD_CLOEXEC) if notify else -1
    try:
        writer = journal.RecoveryJournal(pool)
        writer.reset()
        command = [sys.executable, "-B", "-m", "experiments.kvcr_guard_poll", str(checkout),
                   "--consume", str(fd), str(cpus[1]), str(len(frames)), str(event_fd)]
        inherited = (fd, event_fd) if notify else (fd,)
        with subprocess.Popen(command, pass_fds=inherited, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            try:
                mapping = read_worker_line(child, 10).decode().strip()
                if mapping != type(pool._require_mapping()).__name__:
                    raise ValueError("writer and reader used different KVCR mappings")
                start = monotonic_ns()
                child.stdin.write(f"{start}\n".encode())
                child.stdin.flush()
                submitted = []
                publish_costs = []
                late_by = []
                scheduled_group = start + IDLE_NS
                for group in range(groups):
                    for offset in range(width):
                        planned_time = scheduled_group + offset * spacing
                        remaining = planned_time - monotonic_ns()
                        if remaining > 0:
                            sleep(remaining / 1e9)
                        entered = monotonic_ns()
                        if not writer.publish(*frames[group * width + offset]):
                            raise ValueError("writer refused to publish a frame")
                        if notify:
                            os.eventfd_write(event_fd, 1)
                        submitted.append(entered)
                        publish_costs.append(monotonic_ns() - entered)
                        if spacing or not offset:
                            late_by.append(entered - planned_time)
                    # Vary arrival phase while offering identical schedules within each pair.
                    scheduled_group += 3_000_000 + width * spacing + ((pair + group * 173) % 7) * 79_000
                raw = read_worker_line(child, 10)
                if not raw or child.wait(timeout=10):
                    raise RuntimeError("Guard subprocess failed")
            finally:
                if child.poll() is None:
                    child.kill()
        result = json.loads(raw)
        if result["finalCursor"] <= writer._capacity and profile != "single":
            raise ValueError("clustered workload did not wrap the journal")
        if result["finalCursor"] != writer._published.load_acquire():
            raise ValueError("writer and reader disagree on the final published cursor")
        if [index for index, _ in result["observations"]] != list(range(len(frames))):
            raise ValueError("Guard did not apply each frame in order exactly once")
        delays = [applied - sent for (_, applied), sent in zip(result.pop("observations"), submitted, strict=True)]
        if min(delays) < 0:
            raise ValueError("Guard reported a mirror application before publish")

        def p95(values):
            return sorted(values)[math.ceil(len(values) * 0.95) - 1]

        return {"frames": len(frames), "mapping": mapping, "publishToMirrorP50Ns": median(delays),
                "publishToMirrorP95Ns": p95(delays), "groupFirstP95Ns": p95(delays[::width]),
                "publishCostP50Ns": median(publish_costs), "scheduleLatenessP95Ns": p95(late_by),
                **result, "delaysNs": delays}
    finally:
        if notify:
            os.close(event_fd)
        pool.close()


def compare(baseline: Path, candidate: Path, cpus: tuple[int, int], pairs: int, use_eventfd: bool) -> dict:
    before = {"stock": provenance(baseline), "candidate": provenance(candidate)}
    if before["stock"]["revision"] != STOCK_REVISION:
        raise ValueError(f"Use pinned stock revision {STOCK_REVISION}")
    if use_eventfd and before["candidate"] != before["stock"]:
        raise ValueError("The eventfd screen needs stock against the same stock source")
    for checkout in (baseline, candidate):
        if subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain"]).strip():
            raise ValueError(f"Use a clean KVCR checkout: {checkout}")
    if not use_eventfd:
        changed = subprocess.check_output(["git", "-C", str(candidate), "diff", "--name-only",
                                           STOCK_REVISION, "HEAD"], text=True).splitlines()
        if changed != [GUARD_FILE]:
            raise ValueError("The short-wait candidate must change only the Guard implementation")
    results = {}
    for profile in PROFILES:
        raw = {"AB": [], "AA": []}
        for pair in range(pairs):
            comparisons = ("AB", "AA") if pair % 2 == 0 else ("AA", "AB")
            for comparison in comparisons:
                arms = {"stock": baseline, "other": candidate if comparison == "AB" else baseline}
                order = list(arms)[::1 if pair % 2 == 0 else -1]
                result = {}
                for arm in order:
                    args = [sys.executable, "-B", "-m", "experiments.kvcr_guard_poll", str(arms[arm]),
                            "--cpus", *map(str, cpus), "--sample", profile, str(pair)]
                    if use_eventfd and comparison == "AB" and arm == "other":
                        args.append("--eventfd")
                    result[arm] = json.loads(subprocess.check_output(args, timeout=30))
                for field in ("frames", "mapping", "finalCursor"):
                    if result["stock"][field] != result["other"][field]:
                        raise ValueError(f"Benchmark arms disagree on {field}")
                raw[comparison].append({"order": order, **result})
        fields = ("publishToMirrorP50Ns", "publishToMirrorP95Ns", "groupFirstP95Ns", "idleCpuNs", "activeCpuNs",
                  "publishCostP50Ns", "scheduleLatenessP95Ns")
        results[profile] = {"comparisons": raw, "summary": {
            comparison: {field: {
                "stockMedian": median(row["stock"][field] for row in entries),
                "otherMedian": median(row["other"][field] for row in entries),
                "medianPairedPct": median((row["other"][field] / row["stock"][field] - 1) * 100 for row in entries),
                "fasterPairs": sum(row["other"][field] < row["stock"][field] for row in entries),
            } for field in fields} for comparison, entries in raw.items()}}
    if before != {"stock": provenance(baseline), "candidate": provenance(candidate)}:
        raise ValueError("KVCR source changed during the experiment")
    kind = "kvcr-guard-poll-eventfd" if use_eventfd else "kvcr-guard-poll-short-wait"
    return {"kind": kind, "verified": True, "pairs": pairs, "cpus": cpus,
            "platform": platform.platform(), "source": before, "workloads": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--cpus", type=int, nargs=2, default=(18, 19))
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--eventfd", action="store_true", help="compare an eventfd wakeup fixture against stock")
    parser.add_argument("--consume", type=int, nargs=4, help=argparse.SUPPRESS)
    parser.add_argument("--sample", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.consume:
        consume(args.baseline.resolve(), *args.consume)
        return
    if len(set(args.cpus)) != 2 or not set(args.cpus) <= os.sched_getaffinity(0):
        parser.error("choose two distinct allowed CPUs")
    if args.sample:
        print(json.dumps(sample(args.baseline.resolve(), tuple(args.cpus), args.sample[0],
                                int(args.sample[1]), args.eventfd)))
        return
    if args.pairs < 2 or args.pairs % 2 or args.candidate is None:
        parser.error("provide a candidate and an even number of paired trials")
    print(json.dumps(compare(args.baseline.resolve(), args.candidate.resolve(), tuple(args.cpus),
                             args.pairs, args.eventfd)))


if __name__ == "__main__":
    main()
