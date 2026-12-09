"""Compare KVCR checkouts using exact recovery records in a wrapping journal."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from select import select
from statistics import median
import subprocess
import sys
from time import monotonic, perf_counter_ns, sleep


STOCK_REVISION = "4efd043359cfa6971125f105cb4a8604c7a28479"
JOURNAL_FILE = "src/kvcr/service/recovery_journal.py"
GUARD_FILE = "src/kvcr/service/guard.py"
FRAMES = 8192
JOURNAL_BYTES = 16384


def fixture(source):
    for index in range(FRAMES):
        record = source._BlockRecord(
            local_dram=source._LocalDramResidency([("pool0", index)], source._LocalDramState.READY),
            g3=source._G3Residency(("pool0",), (index,)),
        )
        payload = source._RECOVERY_ENCODER.encode(source._project_recovery_record(record))
        yield source._RECORD_BLOCK, index.to_bytes(16, "little"), payload


def chunks_for(source, frames, burst):
    for start in range(0, len(frames), burst):
        chunk = frames[start:start + burst]
        total = 0
        for _, key, payload in chunk:
            width = source._FRAME_HEADER.size + len(key) + len(payload)
            total += width + (-width % source._ALIGNMENT)
        yield chunk, total


def attach(source, fd):
    stat = os.fstat(fd)
    generation = "e" * 32
    spec = source.KVCRPoolSpec(
        pool_id="pool0", path=f"/tmp/kvcr-pool0-{generation}", generation=generation,
        device=stat.st_dev, inode=stat.st_ino, mapping_bytes=stat.st_size,
        journal_bytes=JOURNAL_BYTES,
    )
    return source.KVCRPoolAttachment.attach_fd(fd, spec)


def consume(checkout: Path, burst: int, fd: int, cpu: int) -> None:
    os.sched_setaffinity(0, {cpu})
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.service import recovery_journal as source
    from kvcr.service.guard import _RecoveryState

    frames = list(fixture(source))
    target = sum(size for _, size in chunks_for(source, frames, burst))
    pool = attach(source, fd)
    try:
        reader = source.RecoveryJournal(pool)
        guard = object.__new__(_RecoveryState)
        guard._journal = reader
        guard.mirror = source._RecoveryMirror(("pool0",))
        print(type(pool._require_mapping()).__name__, flush=True)
        assert sys.stdin.buffer.read(1) == b"s"
        deadline = monotonic() + 15
        while reader._consumed_local != target:
            guard.poll()
            assert guard.mirror is not None
            if monotonic() >= deadline:
                raise TimeoutError("KVCR consumer did not reach the target cursor")
            if reader._consumed_local == reader._published.load_acquire():
                os.sched_yield()
        print(perf_counter_ns(), flush=True)
        assert list(source._recovery_frames(guard.mirror.take_records())) == frames
    finally:
        pool.close()


def read_worker_line(child: subprocess.Popen, timeout: float) -> bytes:
    if not select([child.stdout], [], [], timeout)[0]:
        raise TimeoutError("KVCR consumer did not respond")
    return child.stdout.readline()


def sample(checkout: Path, burst: int, cpus: tuple[int, int], base_pages: bool) -> dict:
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.service import recovery_journal as source
    from kvcr.service.memmap import thp_page_size

    chunks = list(chunks_for(source, list(fixture(source)), burst))
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    mapping_bytes = max(2 * JOURNAL_BYTES, page_bytes) if base_pages else thp_page_size()
    fd = os.memfd_create("dyno-lean-kvcr-journal")
    os.ftruncate(fd, mapping_bytes)
    os.fchmod(fd, 0o600)
    pool = attach(source, fd)
    try:
        writer = source.RecoveryJournal(pool)
        writer.reset()
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(checkout),
                   "--consume", str(burst), str(fd), "--cpus", *map(str, cpus)]
        with subprocess.Popen(command, pass_fds=(fd,), stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as child:
            try:
                os.sched_setaffinity(0, {cpus[0]})
                mapping = type(pool._require_mapping()).__name__
                assert read_worker_line(child, 10).decode().strip() == mapping
                begin = perf_counter_ns()
                deadline = monotonic() + 15
                child.stdin.write(b"s")
                child.stdin.flush()
                published = 0
                for records, size in chunks:
                    while True:
                        consumed = writer._consumed.load_acquire()
                        available = writer._capacity - (published - consumed)
                        if available >= size and (burst > 1 or consumed == published):
                            break
                        if monotonic() >= deadline:
                            raise TimeoutError("KVCR producer did not acquire free space")
                        if burst == 1:
                            os.sched_yield()
                        else:
                            sleep(0.000005)
                    for record in records:
                        assert writer.publish(*record)
                    published += size
                timestamp = read_worker_line(child, 10)
                if child.wait(timeout=10) or not timestamp:
                    raise RuntimeError("KVCR consumer failed the exact mirror check")
                assert published > writer._capacity
                assert writer._consumed.load_acquire() == writer._published.load_acquire() == published
                return {"nsPerFrame": (int(timestamp) - begin) / FRAMES, "mapping": mapping,
                        "mappingBytes": mapping_bytes}
            finally:
                if child.poll() is None:
                    child.kill()
    finally:
        pool.close()


def provenance(checkout: Path) -> dict:
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    return {"revision": revision, "sources": {
        path: hashlib.sha256((checkout / path).read_bytes()).hexdigest()
        for path in (JOURNAL_FILE, GUARD_FILE)
    }}


def compare(baseline: Path, candidate: Path, pairs: int, cpus: tuple[int, int], base_pages: bool) -> dict:
    mappings = set()

    def run(checkout: Path, burst: int) -> float:
        command = [sys.executable, "-B", str(Path(__file__).resolve()), str(checkout),
                   "--sample", str(burst), "--cpus", *map(str, cpus)]
        if base_pages:
            command.append("--base-pages")
        result = json.loads(subprocess.check_output(command, text=True, timeout=40))
        mappings.add((result["mapping"], result["mappingBytes"]))
        if len(mappings) > 1:
            raise ValueError("Both arms must use the same KVCR mapping implementation")
        return result["nsPerFrame"]

    stock = provenance(baseline)
    patched = provenance(candidate)
    if stock["revision"] != STOCK_REVISION:
        raise ValueError(f"Use stock revision {STOCK_REVISION}")
    subprocess.run(["git", "-C", str(candidate), "merge-base", "--is-ancestor",
                    STOCK_REVISION, patched["revision"]], check=True)
    changed = subprocess.check_output(
        ["git", "-C", str(candidate), "diff", "--name-only", STOCK_REVISION, "--", "src"],
        text=True,
    ).splitlines()
    if set(changed) - {JOURNAL_FILE, GUARD_FILE}:
        raise ValueError("The candidate changed unrelated KVCR source")
    for path, digest in stock["sources"].items():
        committed = subprocess.check_output(["git", "-C", str(baseline), "show", f"HEAD:{path}"])
        if hashlib.sha256(committed).hexdigest() != digest:
            raise ValueError(f"Stock checkout must match the committed {path}")
    result = {}
    for burst, name in ((64, "burstsOf64"), (1, "oneFrameAtATime")):
        run(baseline, burst)
        run(candidate, burst)
        measurements = []
        for pair in range(pairs):
            order = (("stock", baseline), ("candidate", candidate))
            if pair % 2:
                order = tuple(reversed(order))
            timing = {arm: run(checkout, burst) for arm, checkout in order}
            measurements.append((timing["stock"], timing["candidate"]))
        result[name] = {
            "stockMedianNsPerFrame": round(median(a for a, _ in measurements), 2),
            "candidateMedianNsPerFrame": round(median(b for _, b in measurements), 2),
            "medianPairedPercent": round(median((b / a - 1) * 100 for a, b in measurements), 2),
            "pairsNsPerFrame": [[round(a, 2), round(b, 2)] for a, b in measurements],
        }
    if stock != provenance(baseline) or patched != provenance(candidate):
        raise ValueError("KVCR journal source changed during the benchmark")
    mapping, mapping_bytes = mappings.pop()
    return {"schemaVersion": 1, "baseline": stock, "candidate": patched, "cpus": cpus,
            "frames": FRAMES, "journalBytes": JOURNAL_BYTES, "mapping": mapping,
            "mappingBytes": mapping_bytes, "systemPageBytes": os.sysconf("SC_PAGE_SIZE"),
            "pairCount": pairs, **result}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--cpus", type=int, nargs=2, default=sorted(os.sched_getaffinity(0))[:2])
    parser.add_argument("--base-pages", action="store_true", help="use a pool smaller than a huge page")
    parser.add_argument("--sample", type=int, choices=(1, 64), help=argparse.SUPPRESS)
    parser.add_argument("--consume", nargs=2, type=int, metavar=("BURST", "FD"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    cpus = tuple(args.cpus)
    if len(set(cpus)) != 2 or not set(cpus) <= os.sched_getaffinity(0):
        parser.error("select two distinct allowed CPUs")
    if args.consume:
        burst, fd = args.consume
        consume(args.baseline.resolve(), burst, fd, cpus[1])
    elif args.sample:
        print(json.dumps(sample(args.baseline.resolve(), args.sample, cpus, args.base_pages)))
    else:
        if args.candidate is None or args.pairs < 2 or args.pairs % 2:
            parser.error("supply a candidate checkout and a positive even number of pairs")
        result = compare(args.baseline.resolve(), args.candidate.resolve(), args.pairs, cpus, args.base_pages)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
