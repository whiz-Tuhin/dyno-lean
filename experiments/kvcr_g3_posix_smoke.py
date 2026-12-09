"""Verify public G3 sparse delivery with real NIXL POSIX reads from three temporary files."""

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
checkout, out = args.checkout.resolve(), args.output
sys.path[:0] = [str(checkout / "src"), str(checkout / "tests/unit")]
from kvcr import KVCR, KVCRBindings
from kvcr.config import KVCRConfig, KVCRBackendConfigs, LocalDramOptions, G3Options
from kvcr.types import RegionDescriptor, BlockKey, MemoryRef, QueryStatus, CacheTier
from kvcr.backends.local_disk import _G3Residency
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from _kvcr_test_utils import _poll_until
import importlib.metadata

assert (
    Path(sys.modules["kvcr.backends.local_disk"].__file__).resolve()
    == checkout / "src/kvcr/backends/local_disk.py"
)
assert (
    Path(sys.modules["_kvcr_test_utils"].__file__).resolve()
    == checkout / "tests/unit/_kvcr_test_utils.py"
)
page = os.sysconf("SC_PAGE_SIZE")
layers = 64
keys = tuple(BlockKey(bytes([i + 1])) for i in range(3))
layout = tuple(f"p:l{i}" for i in range(layers))


def word(i, j):
    return struct.pack("<Q", 1 + i * layers + j) * (page // 8)


with (
    TemporaryDirectory() as tmp,
    mmap.mmap(-1, page * len(keys)) as host,
    mmap.mmap(-1, page) as local,
):
    paths = [Path(tmp) / f"{i}.data" for i in range(3)]
    runner = KVCR(
        KVCRConfig(
            nixl_agent_name="g3-native-smoke",
            pool_layouts=[("p", page)],
            nixl_listen_port=0,
        ),
        KVCRBindings(
            key_adapter=SimpleNamespace(
                encode_to_router=lambda key: int.from_bytes(key, "big")
            )
        ),
        KVCRBackendConfigs(
            framework_regions=[
                RegionDescriptor(
                    addr=ctypes.addressof(ctypes.c_char.from_buffer(host)),
                    size=page,
                    label="p:*",
                    count=len(keys),
                )
            ],
            local_dram=LocalDramOptions(
                [("p", ctypes.addressof(ctypes.c_char.from_buffer(local)), page)]
            ),
            g3=G3Options(
                paths=tuple(paths), capacity_bytes_per_file=64 * page, backend="POSIX"
            ),
        ),
    )
    try:
        core = runner._core
        g3 = core._g3
        records = {}
        probes = []
        for i, key in enumerate(keys):
            slots = tuple(
                (i * layers + j) * 53 % (layers * len(keys)) for j in range(layers)
            )
            records[key] = _BlockRecord(g3=_G3Residency(layout, slots))
            for j, slot in enumerate(slots):
                stripe = slot % len(paths)
                offset = (slot // len(paths)) * page
                assert os.pwrite(g3._owner_fds[stripe], word(i, j), offset) == page
        for fd in g3._owner_fds:
            os.fsync(fd)
        install_recovery_records(core, records)
        assert runner.query(keys) == [(QueryStatus.FETCHABLE, CacheTier.G3)] * len(keys)
        for j in (0, 35, 63):
            host[:] = b"\xff" * len(host)
            handle = runner.deliver(
                {
                    key: [
                        MemoryRef(
                            end_point_name="g3-native-smoke",
                            label=layout[j],
                            element_index=i,
                        )
                    ]
                    for i, key in enumerate(keys)
                }
            )
            results = dict(_poll_until(runner, bool, timeout=5))[handle]
            assert set(results) == set(keys) and all(
                v.success for v in results.values()
            )
            expected = b"".join(word(i, j) for i in range(len(keys)))
            assert host[:] == expected
            assert all(r.g3.claim_count == 0 for r in records.values())
            probes.append(
                {
                    "layer": j,
                    "bytes": len(host),
                    "sha256": hashlib.sha256(host[:]).hexdigest(),
                }
            )
        out.write_text(
            json.dumps(
                {
                    "sourceSha256": hashlib.sha256(
                        (checkout / "src/kvcr/backends/local_disk.py").read_bytes()
                    ).hexdigest(),
                    "backend": g3._config.backend,
                    "nixlVersion": importlib.metadata.version("nixl"),
                    "preparedBy": "pwrite known patterns into three real striped temporary files, then admit recovered slots",
                    "options": g3._config.backend_options,
                    "pageBytes": page,
                    "keys": len(keys),
                    "layers": layers,
                    "probes": probes,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        runner.close()
