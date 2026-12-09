"""Reproduce wrong G3 bytes after a real KVCR Guard handback on a pinned checkout."""

import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess

import pytest
import test_guard_integration as upstream
from test_guard_integration import _zmq_context, live_service  # noqa: F401
from test_g3 import _deposit, _new_g3_kvcr
from _kvcr_test_utils import _buffer_region
from kvcr.policy import G3FIFOPolicy
from kvcr.types import BlockKey

REVISION = "4efd043359cfa6971125f105cb4a8604c7a28479"
PAGE = os.sysconf("SC_PAGE_SIZE")


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def overwrite_disk(directory):
    host = ctypes.create_string_buffer(b"X" * PAGE + b"Y" * PAGE + b"?" * PAGE, 3 * PAGE)
    local = ctypes.create_string_buffer(PAGE)
    agent = upstream._FileBackedNixlAgent()
    agent.state = "DONE"
    agent.name = "intervening"
    client = _new_g3_kvcr(directory, local, agent=agent, policy=G3FIFOPolicy(), g3_slot_count=1,
                          framework_regions=[_buffer_region(host, PAGE)])
    try:
        assert _deposit(client, BlockKey(b"foreign-disk-key"), 0).success
        assert _deposit(client, BlockKey(b"foreign-host-key"), 1).success
    finally:
        client.close()


@pytest.mark.parametrize("overwrite", [False, True])
def test_guard_disk_generation(tmp_path, monkeypatch, live_service, overwrite):
    fixture = Path(upstream.__file__).resolve()
    source = fixture.parents[2]
    assert subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() == REVISION
    subprocess.run(["git", "-C", source, "diff", "--exit-code", REVISION, "--", "src", "tests/unit"], check=True)
    row = {"interveningKVCR": overwrite, "deliveries": []}
    disk = tmp_path / "g3.data"

    def intervene():
        before = disk.stat()
        if overwrite:
            overwrite_disk(tmp_path)
        after = disk.stat()
        assert before.st_dev == after.st_dev
        row.update(device=before.st_dev, inodeBefore=before.st_ino, inodeAfter=after.st_ino,
                   sizeBefore=before.st_size, sizeAfter=after.st_size)

    def record(key, data, success):
        row["deliveries"].append({"key": key.decode(), "success": success, "sha256": sha256(data), "bytes": len(data)})

    body = inspect.getsource(upstream.test_replacement_primary_takes_the_cache_back_from_a_guard)
    marker = "    replacement_agent = _FileBackedNixlAgent()"
    old_payload = '(BlockKey(b"spilled-b"), b"A" * page_size)'
    check_bytes = "            assert destination.raw == payload, key"
    for location in (marker, old_payload, check_bytes):
        assert body.count(location) == 1
    body = body.replace(marker, "    intervene()\n" + marker)
    body = body.replace(old_payload, '(BlockKey(b"spilled-b"), (b"X" if overwrite else b"A") * page_size)')
    body = body.replace(check_bytes, "            record(key, destination.raw, result.success)\n" + check_bytes)
    context = {**vars(upstream), "intervene": intervene, "overwrite": overwrite, "record": record}
    exec(compile(body, str(fixture), "exec"), context)
    context["test_replacement_primary_takes_the_cache_back_from_a_guard"](tmp_path, monkeypatch, live_service)
    assert row["inodeBefore"] == row["inodeAfter"] and row["sizeBefore"] == row["sizeAfter"] == PAGE
    target = Path(os.environ["DYNO_LEAN_GUARD_CAPTURE"]) / ("overwrite.json" if overwrite else "unchanged.json")
    target.write_text(json.dumps({"revision": REVISION, "inputFixtureSha256": sha256(fixture.read_bytes()),
                                  "pageBytes": PAGE, **row}, indent=2) + "\n")
