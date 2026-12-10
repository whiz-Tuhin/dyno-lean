"""Exercise the stock NIXL transfer observer and pool join with deterministic CPU stand-ins."""

import argparse
from copy import deepcopy
from itertools import count
import os
from pathlib import Path
from types import SimpleNamespace as NS

from dynosim.capture import json_bytes
from . import trtllm_glm_peer_pair
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_trace import join, verify
from .qualify_glm_nixl_descriptor_drain import Ranges, TransferFailed, native_method
from .qualify_glm_prefill_trace import build_adapter, drive, probe_module
from .stage_glm_prefill_trace import ADAPTER, MOVER, PROBE, TRANSFER_ENV


def exercise(overlay, np, observe, shape="splitDescriptor"):
    os.environ.update(DYNO_LEAN_GLM_TRACE_SCOPE="glm-stock-transfer-rehearsal", DYNO_LEAN_GLM_PREFILL_TRACE="1",
                      DYNO_LEAN_GLM_PREFILL_NVTX="0")
    os.environ[TRANSFER_ENV] = "1" if observe else "0"
    ticks, calls, events = count(1_000_000_000, 100_000), [], []
    clock = NS(monotonic_ns=lambda: next(ticks), monotonic=lambda: next(ticks) / 1e9,
               perf_counter=lambda: next(ticks) / 1e9, sleep=lambda _: next(ticks))

    def pieces(_local, slots, _remote, _sources):
        if shape == "splitDescriptor":
            return Ranges([0, 8192]), Ranges([16384, 24576]), Ranges([2048, 2048])
        start = 0 if shape == "aliasedDestinations" else int(slots[0]) * 4096
        return Ranges([start]), Ranges([16384]), Ranges([4096])

    def cut(src, dst, sizes, _cap):
        return src, dst, sizes

    mover_source = (overlay / MOVER).read_bytes()
    native = native_method(mover_source, "NixlMover", "move", {
        "READ": "read", "VRAM": "gpu", "TransferFailed": TransferFailed, "time": clock,
        "pieces": pieces, "cut": cut,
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
               _type=lambda kind: kind, _import_delay=(0, 0, 0) if shape == "importDelay" else None,
               _first_touch=lambda *_: 0,
               _b=NS(TransferOp=NS(READ="read"), TransferState=NS(SUCCESS="success", IN_PROGRESS="in-progress"),
                     MemoryDescs=lambda *_: None, TransferRequest=lambda *args: args),
               agent=NS(submit_transfer_requests=submit),
               stats=dict.fromkeys(("requests", "ranges", "first_touch", "import_wait_s", "reads", "bytes_read", "read_s"), 0))

    def remote_layout(location):
        peer, tier = location
        owner = "peer-1" if shape == "sharedTransportOwner" else f"peer-{peer}"
        return NS(kind="gpu" if tier == 1 else "host", device=0, owner=owner)

    local = NS(kind="gpu", device=0)

    def move(op, _gpu, dst, location, slots, *, info):
        return native(mover, op, local, dst, remote_layout(location), slots, info=info)

    worker = probe_module(overlay / PROBE, "glm_native_transfer_worker", 701, clock, events)
    rpc = probe_module(overlay / PROBE, "glm_native_transfer_rpc", 702, clock, events)
    pool = build_adapter(overlay / ADAPTER, worker, clock, np)
    selected = next(identifier for identifier in count(1) if worker.selected(identifier))
    drive(pool, worker, rpc, clock, np, selected, 42, native_move=move)
    stock_calls = list(calls)
    groups = [(remote_layout(location), np.asarray([index]), np.asarray([index]))
              for index, location in ((2, (1, 2)), (3, (2, 1)))]
    # The staged candidate method is the reference for descriptor and alias eligibility.
    scope = {"cut": cut, "pieces": pieces, "time": clock, "VRAM": "gpu", "TransferFailed": TransferFailed}
    exec(compile(Path(trtllm_glm_peer_pair.__file__).read_bytes(), trtllm_glm_peer_pair.__file__, "exec"), scope)
    candidate = scope["read_peer_pair"](mover, local, groups, info={})
    return stock_calls, join(events, {"server-42"})[0], candidate is not None


def qualify(overlay, lean):
    import numpy as np

    plain_calls, plain_rows, _ = exercise(overlay, np, False)
    observed_calls, rows, _ = exercise(overlay, np, True)
    native_call_count = len(observed_calls)
    plain = verify(lean, plain_rows)
    checked = verify(lean, rows)
    groups = rows[0]["peerReads"]["groups"]
    details = checked["details"]
    if (plain_calls != observed_calls or native_call_count != 15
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
    geometry = {}
    for shape in ("splitDescriptor", "disjointDestinations", "aliasedDestinations", "sharedTransportOwner", "importDelay"):
        plain_calls, _, _ = exercise(overlay, np, False, shape)
        observed_calls, observed, candidate_eligible = exercise(overlay, np, True, shape)
        verify(lean, observed)
        row, = observed
        flags = [group["nextPairEligible"] for group in row["peerReads"]["groups"]]
        if (plain_calls != observed_calls or flags != [False, False, candidate_eligible, False]
                or candidate_eligible != (shape == "disjointDestinations")):
            raise ValueError(f"stock geometry and the staged mover differ for {shape}")
        geometry[shape] = {"stockCallsUnchanged": len(observed_calls), "eligibleWithNext": flags,
                           "candidatePaired": candidate_eligible, "leaseDeadlineNs": row["leaseDeadlineNs"]}
    malformed = deepcopy(rows)
    malformed[0]["leaseDeadlineNs"] = malformed[0]["readFinishedNs"]
    controls["readAtLeaseExpiry"] = verify(lean, malformed, "rejected")["reason"]
    malformed = deepcopy(rows)
    malformed[0]["peerReads"]["groups"][2]["nextPairEligible"] = True
    controls["splitDescriptorMarkedEligible"] = verify(lean, malformed, "rejected")["reason"]
    return {"scope": "staged stock NIXL mover and pool adapter with CPU stand-in handles",
            "nativeCallsIdenticalWithObservation": native_call_count,
            "leanVerdict": checked, "controls": controls, "pairEligibilityCases": geometry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.overlay, args.lean)))


if __name__ == "__main__":
    main()
