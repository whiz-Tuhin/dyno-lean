"""Screen G3 read planning and verify sparse public deliveries against stock KVCR."""

import argparse
import ast
import ctypes
import hashlib
import json
import os
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stock", type=Path)
parser.add_argument("candidate", type=Path)
parser.add_argument("--cpu", type=int, required=True)
parser.add_argument("--comparison", choices=("AA", "AB"), default="AB")
parser.add_argument("--batched-holdouts", action="store_true")
parser.add_argument("--baseline-revision", default="4efd043359cfa6971125f105cb4a8604c7a28479")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
STOCK, CANDIDATE = args.stock.resolve(), args.candidate.resolve()
FILE = Path("src/kvcr/backends/local_disk.py")
BASE = args.baseline_revision
if (
    subprocess.check_output(
        ["git", "-C", STOCK, "rev-parse", "HEAD"], text=True
    ).strip()
    != BASE
):
    raise ValueError(f"Stock checkout must be {BASE}")
subprocess.run(
    [
        "git",
        "-C",
        STOCK,
        "diff",
        "--quiet",
        BASE,
        "--",
        "src",
        "tests/unit",
        "pyproject.toml",
        "uv.lock",
    ],
    check=True,
)
sys.path[:0] = [str(STOCK / "src"), str(STOCK / "tests/unit")]
import kvcr.backends.local_disk as disk
from kvcr.runtime.core import _BlockRecord
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.config import G3Options, KVCRConfig, LocalDramOptions
from kvcr.types import BlockKey
from test_g3 import _FakeG3Agent
from _kvcr_test_utils import (
    _new_kvcr,
    FakeBytesControl,
    FakePrimaryPinning,
    _buffer_region,
    _mem_descriptor,
    _poll_until,
)


def read_method(path):
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "_G3"
    )
    func = next(fn for fn in cls.body if getattr(fn, "name", None) == "_start_read")
    cls.body.remove(func)
    return func, ast.dump(tree)


def candidate_method(path):
    func, remainder = read_method(path)
    if remainder != read_method(STOCK / FILE)[1]:
        raise ValueError("Candidate must change only _G3._start_read")
    ns = dict(vars(disk))
    exec(compile(ast.Module([func], type_ignores=[]), str(path), "exec"), ns)
    return ns["_start_read"]


assert Path(disk.__file__).resolve() == STOCK / FILE
assert (
    Path(sys.modules["test_g3"].__file__).resolve() == STOCK / "tests/unit/test_g3.py"
)
assert (
    Path(sys.modules["_kvcr_test_utils"].__file__).resolve()
    == STOCK / "tests/unit/_kvcr_test_utils.py"
)
A = disk._G3._start_read
B = candidate_method(CANDIDATE / FILE)
assert Path(A.__code__.co_filename).resolve() == STOCK / FILE
assert Path(B.__code__.co_filename).resolve() == CANDIDATE / FILE
PAGE = os.sysconf("SC_PAGE_SIZE")
PAGES, PIECES = 31, 64
LABELS = tuple(f"p:l{i}" for i in range(PIECES))
DUP = ("p", "p") + LABELS[2:]
keys = tuple(BlockKey(i.to_bytes(4, "big")) for i in range(PAGES))
repeated_key = BlockKey(b"dup")


def pattern(page, piece):
    return struct.pack("<Q", (page + 1) * 1024 + piece) * (PAGE // 8)


def main():
    cpu, mode = args.cpu, args.comparison
    os.sched_setaffinity(0, {cpu})
    count = PAGES * PIECES
    target = ctypes.create_string_buffer(count * PAGE)
    bare = ctypes.create_string_buffer(count * PAGE)
    local = ctypes.create_string_buffer(PAGE)
    agent = _FakeG3Agent()
    with TemporaryDirectory() as td:
        root = Path(td)
        runner = _new_kvcr(
            agent,
            FakePrimaryPinning(),
            FakeBytesControl(),
            config=KVCRConfig(nixl_agent_name="target", pool_layouts=[("p", PAGE)]),
            framework_regions=[
                _buffer_region(target, PAGE, "p:*"),
                _buffer_region(bare, PAGE, "p"),
            ],
            local_dram=LocalDramOptions([("p", ctypes.addressof(local), PAGE)]),
            g3=G3Options(
                paths=tuple(root / f"{i}.dat" for i in range(3)),
                capacity_bytes_per_file=PAGE * 700,
                backend="MOCK",
            ),
        )
        try:
            core = runner._core
            g3 = core._g3
            records = {}
            for i, key in enumerate((*keys, repeated_key)):
                layout = DUP if key == repeated_key else LABELS
                slots = tuple((i * PIECES + j) * 53 % 2048 for j in range(PIECES))
                records[key] = _BlockRecord(g3=disk._G3Residency(layout, slots))
                for j, slot in enumerate(slots):
                    desc = g3._descriptor(slot)
                    agent._file_data[desc.device_Id, desc.addr] = pattern(i, j)
            install_recovery_records(core, records)
            good = {}

            def request(chosen, label_idx):
                return {
                    key: [
                        _mem_descriptor(i * PIECES + out, label)
                        for out, label in enumerate(label_idx)
                    ]
                    for i, key in enumerate(chosen)
                }

            shapes = {
                "layer35-of64-31keys": request(keys, [LABELS[35]]),
                "whole64-31keys": request(keys, LABELS),
                "reordered2-31keys": request(keys, [LABELS[-1], LABELS[0]]),
                "repeated-bare-complete": request([repeated_key], ["p", "p"]),
                "repeated-bare-single-miss": request([repeated_key], ["p"]),
                "mixed-hit-ambiguous": {
                    **request(keys[:1], [LABELS[3]]),
                    **request([repeated_key], ["p"]),
                },
            }
            if args.batched_holdouts:
                shapes = {
                    **{name: shapes[name] for name in ("layer35-of64-31keys", "whole64-31keys", "reordered2-31keys")},
                    "batched-tail63-31keys": request(keys, LABELS[1:]),
                    "batched-tail15-8keys": request(keys[:8], LABELS[1:16]),
                    **{name: shapes[name] for name in ("repeated-bare-complete", "repeated-bare-single-miss", "mixed-hit-ambiguous")},
                }
            for shape, batch in shapes.items():
                for tag, impl in [("stock", A), ("candidate", B)]:
                    ctypes.memset(ctypes.addressof(target), 0xFF, len(target))
                    ctypes.memset(ctypes.addressof(bare), 0xFF, len(bare))
                    with patch.object(disk._G3, "_start_read", impl):
                        handle = runner.deliver(batch)
                        results = dict(_poll_until(runner, bool))[handle]
                    assert set(results) == set(batch)
                    for key, refs in batch.items():
                        miss = key == repeated_key and len(refs) == 1
                        assert results[key].success == (not miss)
                        assert records[key].g3.claim_count == 0
                        layout = records[key].g3.layout
                        idx = PAGES if key == repeated_key else keys.index(key)
                        for out, ref in enumerate(refs):
                            part = out if ref.label == "p" else layout.index(ref.label)
                            buf = bare if ref.label == "p" else target
                            actual = ctypes.string_at(
                                ctypes.addressof(buf) + ref.element_index * PAGE, PAGE
                            )
                            assert actual == (
                                b"\xff" * PAGE if miss else pattern(idx, part)
                            ), (shape, tag, key, out)
                    good[f"{shape}/{tag}"] = len(batch)
            raw = {}
            timed_shapes = [name for name in shapes if name not in ("repeated-bare-single-miss", "mixed-hit-ambiguous")]
            for shape in timed_shapes:
                batch = {
                    key: core._normalize_descriptors(refs)
                    for key, refs in shapes[shape].items()
                }
                # 64-piece workload submits 1,984 descriptors, hence fewer calls per pair.
                samples = 12 if max(map(len, batch.values())) > 16 else 96
                captured = []

                def sample(impl, n):
                    times = []
                    for _ in range(n):
                        t = perf_counter_ns()
                        success = impl(g3, "deliver", 100000, batch, float("inf"))
                        times.append(perf_counter_ns() - t)
                        assert success and len(captured) == 1
                        op = captured.pop()
                        assert tuple(batch) == op.ordered_keys
                        g3._release_claims(op.claims)
                    return times

                with patch.object(g3, "_submit", captured.append):
                    if args.batched_holdouts:
                        descriptors = []
                        for impl in (A, B):
                            assert impl(g3, "deliver", 100000, batch, float("inf"))
                            op = captured.pop()
                            descriptors.append((op.memory_descriptors, op.file_descriptors))
                            g3._release_claims(op.claims)
                        assert descriptors[0] == descriptors[1], shape
                    sample(A, 3)
                    sample(B, 3)
                    rows = []
                    for pair in range(10):
                        order = (
                            ("stock", "candidate")
                            if pair % 2 == 0
                            else ("candidate", "stock")
                        )
                        row = {"pair": pair, "order": order}
                        for arm in order:
                            row[arm] = sample(
                                A if arm == "stock" or mode == "AA" else B, samples
                            )
                        rows.append(row)
                raw[shape] = rows
            summary = {}
            for shape, rows in raw.items():
                medians = [
                    (
                        statistics.median(row["stock"]),
                        statistics.median(row["candidate"]),
                    )
                    for row in rows
                ]
                delta = [100 * (c / s - 1) for s, c in medians]
                summary[shape] = {
                    "stockMedianNs": statistics.median(s for s, c in medians),
                    "candidateMedianNs": statistics.median(c for s, c in medians),
                    "pairedMedianPct": statistics.median(delta),
                    "pairedRangePct": [min(delta), max(delta)],
                }
            result = {
                "base": BASE,
                "sourceSha256": {
                    tag: hashlib.sha256((path / FILE).read_bytes()).hexdigest()
                    for tag, path in [("stock", STOCK), ("candidate", CANDIDATE)]
                },
                "cpu": cpu,
                "comparison": mode,
                "pageBytes": PAGE,
                "boundary": "real _G3._start_read through operation construction, intercepted at _submit, claim release outside timer",
                "transport": "upstream byte-copy fake G3 backend for public correctness only",
                "verifiedPublicDeliver": good,
                "identicalDescriptorPlans": timed_shapes if args.batched_holdouts else [],
                "summary": summary,
                "rawNs": raw,
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(summary, indent=2))
        finally:
            runner.close()


if __name__ == "__main__":
    main()
