"""Exercise the stock NIXL transfer observer and pool join with deterministic CPU stand-ins."""

import argparse
from copy import deepcopy
from itertools import count
import os
from pathlib import Path
from types import SimpleNamespace as NS

from dynosim.capture import json_bytes
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_trace import join, verify
from .qualify_glm_nixl_descriptor_drain import Ranges, TransferFailed, native_method
from .qualify_glm_prefill_trace import build_adapter, drive, probe_module
from .stage_glm_prefill_trace import ADAPTER, MOVER, PROBE, TRANSFER_ENV


def exercise(overlay, np, observe):
    os.environ.update(DYNO_LEAN_GLM_TRACE_SCOPE="glm-stock-transfer-rehearsal", DYNO_LEAN_GLM_PREFILL_TRACE="1",
                      DYNO_LEAN_GLM_PREFILL_NVTX="0")
    os.environ[TRANSFER_ENV] = "1" if observe else "0"
    ticks, calls, events = count(1_000_000_000, 100_000), [], []
    clock = NS(monotonic_ns=lambda: next(ticks), monotonic=lambda: next(ticks) / 1e9,
               perf_counter=lambda: next(ticks) / 1e9, sleep=lambda _: next(ticks))
    mover_source = (overlay / MOVER).read_bytes()
    native = native_method(mover_source, "NixlMover", "move", {
        "READ": "read", "VRAM": "gpu", "TransferFailed": TransferFailed, "time": clock,
        "pieces": lambda *_: (Ranges([0, 8192]), Ranges([16384, 24576]), Ranges([2048, 2048])),
        "cut": lambda src, dst, sizes, _cap: (src, dst, sizes),
    })
    submissions = count()

    def submit(_request):
        ordinal, polls = next(submissions), count()
        calls.append(("submit", ordinal))

        def wait(timeout):
            calls.append(("wait", ordinal, timeout))
            return "in-progress" if ordinal % 2 == 0 and next(polls) == 0 else "success"

        return NS(wait=wait)

    mover = NS(max_range=0, max_ranges=1, poll_s=0.0002, peers={"peer-1", "peer-2"}, name="worker",
               _type=lambda kind: kind, _import_delay=None, _first_touch=lambda *_: 0,
               _b=NS(TransferOp=NS(READ="read"), TransferState=NS(SUCCESS="success", IN_PROGRESS="in-progress"),
                     MemoryDescs=lambda *_: None, TransferRequest=lambda *args: args),
               agent=NS(submit_transfer_requests=submit),
               stats=dict.fromkeys(("requests", "ranges", "first_touch", "import_wait_s", "reads", "bytes_read", "read_s"), 0))

    def move(op, _gpu, dst, location, slots, *, info):
        peer, tier = location
        local = NS(kind="gpu", device=0)
        remote = NS(kind="gpu" if tier == 1 else "host", device=0, owner=f"peer-{peer}")
        return native(mover, op, local, dst, remote, slots, info=info)

    worker = probe_module(overlay / PROBE, "glm_native_transfer_worker", 701, clock, events)
    rpc = probe_module(overlay / PROBE, "glm_native_transfer_rpc", 702, clock, events)
    pool = build_adapter(overlay / ADAPTER, worker, clock, np)
    selected = next(identifier for identifier in count(1) if worker.selected(identifier))
    drive(pool, worker, rpc, clock, np, selected, 42, native_move=move)
    return calls, join(events, {"server-42"})[0]


def qualify(overlay, lean):
    import numpy as np

    plain_calls, plain_rows = exercise(overlay, np, False)
    observed_calls, rows = exercise(overlay, np, True)
    plain = verify(lean, plain_rows)
    checked = verify(lean, rows)
    groups = rows[0]["peerReads"]["groups"]
    details = checked["details"]
    if (plain_calls != observed_calls or len(observed_calls) != 15
            or plain["details"].get("observedNativeTransfers")
            or details.get("remoteGroupsWithNativeTransferWindows") != 3
            or details.get("observedNativeTransfers") != 6
            or groups[0].get("observedTransfers") is not None):
        raise ValueError("the trace changed the stock transfer call sequence or lost a peer group")
    expected_union = [group["observedTransfers"][-1]["terminalObservedNs"] - group["observedTransfers"][0]["submitBeforeNs"]
                      for group in groups[1:]]
    if (details["observedOutstandingUnionPerPeerGroupNs"]["p90Ns"] != max(expected_union)
            or any(group["observedTransfers"][1].get("lastPendingBeforeNs") is not None for group in groups[1:])):
        raise ValueError("overlapping outstanding intervals or already-complete handles were misclassified")
    controls = {}
    for case, update in (("byteCountChanged", {"bytes": 4096}), ("terminalOutsideRead", {"terminalObservedNs": 9 * 10**9}),
                         ("pendingBeforeSubmit", {"lastPendingBeforeNs": 1})):
        malformed = deepcopy(rows)
        malformed[0]["peerReads"]["groups"][1]["observedTransfers"][0].update(update)
        controls[case] = verify(lean, malformed, "rejected")["reason"]
    return {"scope": "staged stock NIXL mover and pool adapter with CPU stand-in handles",
            "nativeCallsIdenticalWithObservation": len(observed_calls), "leanVerdict": checked, "controls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.overlay, args.lean)))


if __name__ == "__main__":
    main()
