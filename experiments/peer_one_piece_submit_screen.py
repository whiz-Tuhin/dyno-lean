"""Time actual KVCR peer handling from decoded request through fake NIXL submit."""

import argparse
import ctypes
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import msgspec
from _kvcr_test_utils import (FakeBytesControl, FakeNixlAgent, FakePrimaryPinning, _decode_notif,
                            _has_outstanding_operations, _new_kvcr, _poll_until, _recovered_record,
                            _start_write_message, _wait_until)
from kvcr.backends.local_dram_pools import _LocalDramPools
from kvcr.config import LocalDramOptions
from kvcr.runtime.progress import _TransferRef
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, RegionDescriptor

from peer_one_piece_screen import FILE, STOCK, compile_candidate


class TimedNixl(FakeNixlAgent):
    def __init__(self):
        super().__init__()
        self.started = 0
        self.observations = []
        self.state = "DONE"

    def transfer(self, handle):
        result = super().transfer(handle)
        self.observations.append(perf_counter_ns() - self.started)
        return result


def make_fixture(pages, pieces, wanted):
    byte_width = 16
    local = ctypes.create_string_buffer(pages * len(pieces) * byte_width)
    target = ctypes.create_string_buffer(pages * byte_width)
    agent, pinning, control = TimedNixl(), FakePrimaryPinning(), FakeBytesControl()
    pinning.request_pin = pinning.poll_pin_results = pinning.release_pin = pinning.cancel_pin_request = None
    runner = _new_kvcr(agent, pinning, control, name="source",
                       local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]))
    dead = _has_outstanding_operations
    keys = [BlockKey(index.to_bytes(4, "little")) for index in range(pages)]
    offsets = [index * len(pieces) for index in range(pages)]
    records = {key: _recovered_record(g2=[(label, offset + index) for index, label in enumerate(pieces)])
               for key, offset in zip(keys, offsets, strict=True)}
    install_recovery_records(runner._core, records)
    backend = runner._core._remote_fw_dram
    interested_slots = [offset + pieces.index(wanted) for offset in offsets]
    expected_source = [(ctypes.addressof(local) + slot * byte_width, byte_width, 0) for slot in interested_slots]
    expected_target = [(ctypes.addressof(target) + index * byte_width, byte_width, 0) for index in range(pages)]
    handle_start_write = backend._handle_start_write

    def time_start(*args):
        agent.started = perf_counter_ns()
        return handle_start_write(*args)

    backend._handle_start_write = time_start
    next_handle = 1

    def trial(method, length):
        nonlocal next_handle
        template = msgspec.msgpack.decode(_start_write_message(1, keys[0], target_agent="target"))
        label = ":*" if wanted.startswith(":") else ""
        region = RegionDescriptor(addr=ctypes.addressof(target), size=byte_width, count=pages, label=label)
        template.update(keys=keys,
                        dst_descriptors=[[_TransferRef("target", index, wanted)] for index in range(pages)])
        requests = []
        for handle in range(next_handle, next_handle + length):
            req = {**template, "op_handle": handle}
            if handle == 1:
                req["target_regions"] = ({label: region}, {})
            else:
                req["target_agent_metadata"] = None
                req.pop("target_regions")
            requests.append(msgspec.msgpack.encode(req))
        start = len(agent.observations)
        next_handle += length
        with patch.object(_LocalDramPools, "acquire_readers", method):
            control.incoming.extend(requests)
            _wait_until(lambda: len(agent.observations) >= start + length or runner._core._progress._failure)
            runner._core._progress.raise_if_failed()
            _poll_until(runner, lambda _: not dead(runner))
            assert not _has_outstanding_operations(runner)
        for request in agent.xfers[start:start + length]:
            assert request[1] == expected_source and request[3] == expected_target
            assert _decode_notif(request[5])["completed_indices"] == list(range(pages))
        times = sorted(agent.observations[start:start + length])
        return {"p50": median(times), "p95": times[int(.95 * length) - 1]}

    return runner, trial


def measure(pages, pieces, wanted, candidate, pairs, length):
    runner, trial = make_fixture(pages, pieces, wanted)
    try:
        trial(STOCK, length)
        trial(candidate, length)
        results = {}
        for name, variants in (("A_A", [STOCK, STOCK]), ("A_B", [STOCK, candidate])):
            measured = []
            for i in range(pairs):
                order = (0, 1) if i % 2 == 0 else (1, 0)
                calls = {variant: trial(variants[variant], length) for variant in order}
                measured.append({"order": list(order), "stock": calls[0], "other": calls[1]})
            aggregates = {}
            for pct in ("p50", "p95"):
                a, b = ([trial[v][pct] for trial in measured] for v in ("stock", "other"))
                delta = [(other / stock - 1) * 100 for stock, other in zip(a, b, strict=True)]
                aggregates[pct] = {"stockNs": median(a), "otherNs": median(b),
                                   "pairedMedianPercent": median(delta),
                                   "pairedRangePercent": [min(delta), max(delta)]}
            results[name] = {"pairs": measured, "summary": aggregates}
        return results
    finally:
        runner.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--pairs", default=10, type=int)
    parser.add_argument("--calls-per-trial", default=32, type=int)
    args = parser.parse_args()
    os.sched_setaffinity(0, {22})
    candidate = compile_candidate(args.candidate / FILE)
    lengths = (args.pairs, args.calls_per_trial)
    print(json.dumps({"schemaVersion": 1, "cpu": 22, "pairs": args.pairs, "callsPerTrial": args.calls_per_trial,
                      "timedBoundary": "actual _handle_start_write entry to NIXL transfer call with transport fixture",
                      "31-page-layer": measure(31, tuple(f":layer{i}" for i in range(64)), ":layer35",
                                              candidate, *lengths),
                      "41-page-complete": measure(41, ("",), "", candidate, *lengths)}, indent=2))


if __name__ == "__main__":
    main()
