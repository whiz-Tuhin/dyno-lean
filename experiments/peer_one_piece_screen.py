"""Compare stock and single-piece source claims on the same CPU and fixtures."""

import argparse
import ast
import ctypes
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
import os

from kvcr.backends import local_dram_pools as source
from kvcr.runtime.core import _BlockRecord
from kvcr.runtime.progress import _TransferRef

PIECE_BYTES = 16
FILE = "src/kvcr/backends/local_dram_pools.py"
STOCK = source._LocalDramPools.acquire_readers


def compile_candidate(path):
    tree = ast.parse(path.read_bytes())
    owner, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_LocalDramPools")
    method, = (node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "acquire_readers")
    layout_indices, = (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_layout_indices")
    scope = dict(vars(source))
    exec(compile(ast.Module(body=[layout_indices, method], type_ignores=[]), str(path), "exec"), scope)
    return scope["acquire_readers"]


class Fixture:
    def __init__(self, layouts, *, preindexed=True):
        self.pool = object.__new__(source._LocalDramPools)
        self.pool._source_state = source._SourceState()
        self.pool._draining_source_completions = False
        self.pool._after_last_claim = lambda _key, _residency: False
        self.active_reads = []
        self.records = {}
        self.pool._kvcr = SimpleNamespace(_block_record_map=self.records, framework_control=True,
                                         _record_access=lambda keys: self.active_reads.append(keys))
        self.memory = ctypes.create_string_buffer(sum(len(layout) for layout in layouts) * PIECE_BYTES)
        self.keys = tuple(index.to_bytes(4, "little") for index, _ in enumerate(layouts))
        slot = 0
        for key, layout in zip(self.keys, layouts, strict=True):
            pool_slots = tuple((label, slot + index) for index, label in enumerate(layout))
            refs = tuple(_TransferRef("source", position, label, framework=False) for label, position in pool_slots)
            residency = source._LocalDramResidency(pool_slots, source._LocalDramState.READY)
            self.records[key] = _BlockRecord(local_dram=residency)
            if preindexed:
                residency.prepare_label_index()
            self.pool._publish_source(key, residency, refs)
            for _, position in pool_slots:
                block = (position + 1).to_bytes(4, "little") * (PIECE_BYTES // 4)
                ctypes.memmove(ctypes.addressof(self.memory) + position * PIECE_BYTES, block, PIECE_BYTES)
            slot += len(layout)

    def snapshot(self):
        state = self.pool._source_state
        return {"operations": state.operations, "active": [key.hex() for key in state.active],
                "readerCounts": [record.local_dram.source_readers for record in self.records.values()]}

    def claim(self, method, keys, requests, *, allow_missing, key_layout=()):
        misses = {}
        result = method(self.pool, keys, requests, key_layout, allow_missing=allow_missing, unserved=misses)
        held = self.snapshot()
        entries = []
        if result:
            for index, _, refs in result:
                pieces = []
                for ref in refs:
                    offset = ctypes.addressof(self.memory) + ref.element_index * PIECE_BYTES
                    pieces.append({"slot": ref.element_index, "label": ref.label,
                                   "data": ctypes.string_at(offset, PIECE_BYTES).hex(), "owner": ref.end_point_name})
                entries.append({"index": index, "pieces": pieces})
            self.finish(result, keys)
        assert not self.snapshot()["operations"] and not any(self.snapshot()["readerCounts"])
        return {"kind": "claims" if result else "fallback" if result is False else "retry" if result is None else "miss",
                "held": held, "entries": entries, "unserved": misses,
                "recordedAccess": [[key.hex() for key in row] for row in self.active_reads]}

    def finish(self, result, keys):
        self.pool.release_readers(tuple(keys[index] for index, _, _ in result),
                                  tuple(residency for _, residency, _ in result), success=True)
        self.pool._drain_source_completions()


def destination(layouts):
    return tuple(tuple(_TransferRef("target", index, label) for index, label in enumerate(layout))
                 for layout in layouts)


def differential(candidate):
    requests = [labels for n in range(4) for labels in product(("", ":A", ":B", ":absent"), repeat=n)]
    compared = 0
    for layout in (("",), ("", ""), (":A", ":B"), (":B", ":A"), (":A", ":A")):
        for labels, indexed, allow_missing in product(requests, (False, True), (False, True)):
            args = {"allow_missing": allow_missing}
            stock_fixture, new_fixture = (Fixture((layout,), preindexed=indexed) for _ in range(2))
            planned = destination((labels,))
            stock = stock_fixture.claim(STOCK, stock_fixture.keys, planned, **args)
            observed = new_fixture.claim(candidate, new_fixture.keys, planned, **args)
            assert stock == observed, (layout, labels, indexed, allow_missing, stock, observed)
            compared += 1

    controls = {}
    for name, allow_missing, second_state, key_layout in (
        ("mixed-layout-fallback", False, "malformed", ()),
        ("mixed-layout-miss", True, "malformed", ()),
        ("mixed-nonresident-miss", True, "missing", ()),
        ("mixed-pending-fallback", True, "pending", ()),
        ("expected-layout-fallback", False, "malformed", (":A", ":B")),
    ):
        results = []
        for method in (STOCK, candidate):
            fixture = Fixture(((":A", ":B"), (":A", ":A")))
            if second_state == "missing":
                fixture.pool._source_state.index.pop(fixture.keys[1])
            if second_state == "pending":
                fixture.pool._source_state.index[fixture.keys[1]] = None
            result = fixture.claim(method, fixture.keys, destination(((":B",), (":A",))),
                                   allow_missing=allow_missing, key_layout=key_layout)
            results.append(result)
        assert results[0] == results[1]
        observed = results[1]
        if name.endswith("-fallback"):
            assert observed["kind"] == "fallback" and observed["held"]["readerCounts"] == [0, 0]
        else:
            assert observed["held"]["readerCounts"] == [1, 0]
            assert observed["entries"][0]["pieces"][0]["slot"] == 1
            assert observed["entries"][0]["pieces"][0]["data"] == "02000000" * 4
            expected = "layout_mismatch" if second_state == "malformed" else "not_resident"
            assert observed["unserved"] == {expected: [1]}
        controls[name] = observed
        compared += 1
    return {"cases": compared, "mixedControls": controls}


def trial(method, fixture, planned, count):
    times = []
    begin = perf_counter_ns
    pool, keys = fixture.pool, fixture.keys
    acquire = method.__get__(pool)
    for _ in range(count):
        started = begin()
        result = acquire(keys, planned, ())
        times.append(begin() - started)
        assert result and len(result) == len(keys)
        fixture.finish(result, keys)
    fixture.active_reads.clear()
    assert fixture.snapshot()["operations"] == 0
    assert not any(fixture.snapshot()["readerCounts"])
    return {"p50": median(times), "p95": sorted(times)[int(.95 * len(times)) - 1]}


def measure(shape, variants, rounds, measurements):
    pages, source_layout, requested_layout = shape
    fixture = Fixture((source_layout,) * pages)
    planned = destination((requested_layout,) * pages)
    for method in variants:
        trial(method, fixture, planned, measurements)
    pairs = []
    for index in range(rounds):
        order = [0, 1] if index % 2 == 0 else [1, 0]
        results = {variant: trial(variants[variant], fixture, planned, measurements) for variant in order}
        pairs.append({"order": order, "stock": results[0], "other": results[1]})
    summary = {}
    rng = random.Random(41)
    for metric in ("p50", "p95"):
        a = [pair["stock"][metric] for pair in pairs]
        b = [pair["other"][metric] for pair in pairs]
        paired = [(other/stock - 1) * 100 for stock, other in zip(a, b, strict=True)]
        boot = sorted(median(rng.choices(paired, k=len(paired))) for _ in range(5000))
        summary[metric] = {"stockNs": median(a), "otherNs": median(b), "pairedMedianPercent": median(paired),
                           "pairedRangePercent": [min(paired), max(paired)],
                           "pairedBootstrap95Percent": [boot[125], boot[4875]]}
    return {"pairs": pairs, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=22)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--measurements", type=int, default=256)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    candidate_path = args.candidate.resolve() / FILE
    candidate = compile_candidate(candidate_path)
    report = {"schemaVersion": 1, "revision": "4efd043359cfa6971125f105cb4a8604c7a28479",
              "cpu": args.cpu, "pairCount": args.pairs, "callsPerTrial": args.measurements,
              "timedBoundary": "actual _LocalDramPools.acquire_readers through lock release",
              "stockSha256": sha256(Path(source.__file__).read_bytes()).hexdigest(),
              "candidateSha256": sha256(candidate_path.read_bytes()).hexdigest(),
              "differential": differential(candidate), "shapes": {}}
    for name, shape in (
        ("31-page-single-layer-64-piece-source", (31, tuple(f":layer{i}" for i in range(64)), (":layer35",))),
        ("41-page-complete-single-piece", (41, ("",), ("",))),
        ("31-page-two-piece-control", (31, (":A", ":B"), (":A", ":B"))),
        ("31-page-two-piece-subset", (31, (":A", ":B", ":C"), (":C", ":A"))),
    ):
        report["shapes"][name] = {
            "pages": shape[0], "sourcePieces": len(shape[1]), "requestedPieces": len(shape[2]),
            "A_A": measure(shape, (STOCK, STOCK), args.pairs, args.measurements),
            "A_B": measure(shape, (STOCK, candidate), args.pairs, args.measurements),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
