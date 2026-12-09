"""Read an exact KVCR source tree against a differential ring and buffer lifetime corpus."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import logging
import mmap
import os
from pathlib import Path
import platform
import subprocess
import sys


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkout", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
checkout = args.checkout.resolve()
sys.path.insert(0, str(checkout / "src"))
from kvcr.service import memmap, recovery_journal as j
from kvcr.service.guard import _RecoveryState
from kvcr.service.memory import KVCRPoolAttachment, KVCRPoolSpec

source = (checkout / "src/kvcr/service/recovery_journal.py").resolve()
assert Path(j.__file__).resolve() == source
logging.getLogger("kvcr.service.recovery_journal").setLevel(logging.ERROR)


@contextmanager
def pool_for(mapping_type):
    length = 3 << 20
    fd = os.memfd_create("kvcr-frame-review")
    os.ftruncate(fd, length)
    mapping = (mmap.mmap(fd, length) if mapping_type == "plain"
               else memmap.AlignedSharedMapping(fd, length, memmap.thp_page_size()))
    generation = "a" * 32
    pool = object.__new__(KVCRPoolAttachment)
    pool._file_descriptor = fd
    pool._mapping = mapping
    pool._spec = KVCRPoolSpec(pool_id="pool0", path=f"/tmp/kvcr-pool0-{generation}",
                              generation=generation, device=0, inode=0, mapping_bytes=length,
                              journal_bytes=8192)
    try:
        yield pool, mapping
    finally:
        pool.close()


def put(pool, mapping, pos, key, payload, fault):
    writer = j.RecoveryJournal(pool)
    writer.reset()
    writer._published_local = pos
    writer._published.store_release(pos)
    writer._consumed.store_release(pos)
    assert writer.publish(1, key, payload)
    size = 6 + len(key) + len(payload)
    stored = (size + 7) // 8 * 8
    if fault == "bad-key":
        writer._write_ring(mapping, (pos + 4) % writer._capacity, (65535).to_bytes(2, "little"))
    if fault == "bad-kind":
        writer._write_ring(mapping, (pos + 2) % writer._capacity, (2).to_bytes(2, "little"))
    if fault == "bad-size":
        writer._write_ring(mapping, pos, (65535).to_bytes(2, "little"))
    if fault == "pad":
        mapping[j._JOURNAL_HEADER_BYTES + (pos + size) % writer._capacity] = 1
    return writer, stored


def exercise_bytes(mapping_type):
    digest = hashlib.sha256()
    tested = 0
    with pool_for(mapping_type) as (pool, mapping):
        for offset in (0, 8, 24, 4032, 4072, 4080, 4088):
            for keylen in (0, 1, 2, 7, 8, 15, 127):
                for plen in (0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 23, 24, 61, 79, 255):
                    key, payload = bytes([11]) * keylen, bytes([12]) * plen
                    for fault in ("ok", "bad-key", "bad-kind", "bad-size", "pad"):
                        if fault == "pad" and (6 + keylen + plen) % 8 == 0:
                            continue
                        writer, stored = put(pool, mapping, offset, key, payload, fault)
                        reader = j.RecoveryJournal(pool)
                        if fault == "ok":
                            release = reader._consumed.store_release

                            def release_and_reclaim(position):
                                release(position)
                                writer._write_ring(mapping, offset, b"Z" * stored)

                            reader._consumed.store_release = release_and_reclaim
                        try:
                            frame = reader.read_next()
                            assert fault == "ok" and frame == (1, key, payload)
                            assert type(frame[1]) is bytes and type(frame[2]) is bytes
                            result = "pass"
                        except j.RecoveryJournalError as error:
                            assert fault != "ok"
                            result = str(error)
                        end = reader._consumed.load_acquire()
                        assert end == (offset + stored if fault == "ok" else offset)
                        assert writer.is_invalid() == (fault != "ok")
                        digest.update(repr((fault, offset, keylen, plen, result, end)).encode())
                        tested += 1
    return {"cases": tested, "sha256": digest.hexdigest()}


def exercise_lifetime(mapping_type):
    checks = []
    for position in (0, 4088):
        for fault in ("ok", "bad-key", "bad-kind", "bad-size", "pad"):
            with pool_for(mapping_type) as (pool, mapping):
                key, payload = b"width7!", b"uneven-length"
                put(pool, mapping, position, key, payload, fault)
                reader = j.RecoveryJournal(pool)
                if fault == "ok":
                    release = reader._consumed.store_release

                    def close_at_release(pos):
                        release(pos)
                        pool.close()

                    reader._consumed.store_release = close_at_release
                    frame = reader.read_next()
                    assert frame == (1, key, payload)
                    assert type(frame[1]) is bytes and type(frame[2]) is bytes
                else:
                    try:
                        reader.read_next()
                    except j.RecoveryJournalError as error:
                        # Keep the traceback alive throughout close so leaked exports raise BufferError.
                        retained = error
                    else:
                        raise AssertionError(f"accepted {fault}")
                    assert retained.__traceback__ is not None
                    pool.close()
                assert pool._mapping is None
                checks.append(f"{position}/{fault}")
    with pool_for(mapping_type) as (pool, mapping):
        view = memoryview(mapping)
        try:
            pool.close()
        except BufferError:
            assert pool._mapping is mapping
        else:
            raise AssertionError("negative control lost a live export")
        view.release()
        pool.close()
        assert pool._mapping is None
        checks.append("external_export_blocks_and_retries")
    return checks


def exercise_epochs(mapping_type):
    checks = []
    for scenario in ("retained", "fresh", "same", "overshoot"):
        with pool_for(mapping_type) as (pool, mapping):
            writer, reader = j.RecoveryJournal(pool), j.RecoveryJournal(pool)
            writer.reset()
            if scenario == "overshoot":
                for _ in range(writer._capacity // 8):
                    assert writer.publish(1, b"X", b"v")
                writer.reset()
            for key in (b"A", b"B"):
                assert writer.publish(1, key, b"v")
            assert reader.read_next() == (1, b"A", b"v")
            if scenario == "overshoot":
                writer._published.store_release(writer._capacity + 16)
            else:
                writer.reset()
            if scenario in ("same", "fresh"):
                if scenario == "same":
                    reader.reset()
                else:
                    reader = j.RecoveryJournal(pool)
                assert j.RecoveryJournal(pool).publish(1, b"N", b"v")
                assert list(reader.drain()) == [(1, b"N", b"v")]
                assert not writer.is_invalid() and writer._consumed.load_acquire() == 8
            else:
                try:
                    reader.read_next()
                except j.RecoveryJournalError as error:
                    assert str(error) == "recovery journal cursor is invalid"
                else:
                    raise AssertionError(f"{scenario}: consumed stale ring bytes")
                assert writer.is_invalid()
                assert writer._consumed.load_acquire() == (8 if scenario == "overshoot" else 0)
            checks.append(scenario)
    return checks


def exercise_guard_corruption(mapping_type):
    with pool_for(mapping_type) as (pool, _):
        writer = j.RecoveryJournal(pool)
        writer.reset()
        record = j._BlockRecord(
            local_dram=j._LocalDramResidency([("pool0", i) for i in range(3)], j._LocalDramState.READY),
            g3=j._G3Residency(("pool0",), (0,)),
        )
        payload = j._RECOVERY_ENCODER.encode(j._project_recovery_record(record))
        width = 64
        older_keys = [index.to_bytes(16, "little") for index in range(writer._capacity // width)]
        for key in older_keys:
            assert writer.publish(j._RECORD_BLOCK, key, payload)
        assert writer._published.load_acquire() == writer._capacity
        writer.reset()
        first, second = b"a" * 16, b"b" * 16
        for key in (first, second):
            assert writer.publish(j._RECORD_BLOCK, key, payload)
        assert writer._published.load_acquire() == 2 * width

        class FaultAfterFirstRecord(j._RecoveryMirror):
            def __init__(self):
                super().__init__(("pool0",))
                self.applied = []

            def apply(self, record_type, key, frame):
                super().apply(record_type, key, frame)
                self.applied.append(key)
                if len(self.applied) == 1:
                    writer._published.store_release(writer._capacity + 2 * width)

        guard = object.__new__(_RecoveryState)
        guard._journal = j.RecoveryJournal(pool)
        guard.mirror = mirror = FaultAfterFirstRecord()
        guard.poll()
        if guard.mirror is not None:
            guard.poll()
        if mirror.applied != [first] or guard.mirror is not None or not writer.is_invalid():
            stale = sum(key in older_keys for key in mirror.applied)
            raise AssertionError(f"guard accepted invalid cursor: applied {len(mirror.applied)} frames ({stale} stale)")
        assert writer._consumed.load_acquire() == width
        return "guard_rejects_cursor_corruption_before_stale_replay"


report = {
    "kind": "kvcr-frame-edge-witness", "schemaVersion": 1,
    "checkout": str(checkout), "sourceSha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "checkoutCommit": subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip(),
    "python": sys.version.split()[0], "architecture": platform.machine(), "mappings": {},
}
for mapping_type in ("plain", "aligned"):
    report["mappings"][mapping_type] = {
        "bytes": exercise_bytes(mapping_type),
        "lifetimeChecks": exercise_lifetime(mapping_type),
        "epochChecks": exercise_epochs(mapping_type),
        "guardCheck": exercise_guard_corruption(mapping_type),
    }
with args.out.open("x") as out:
    json.dump(report, out, indent=2)
    out.write("\n")
print(json.dumps(report, separators=(",", ":")))
