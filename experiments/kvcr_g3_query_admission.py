"""Drive Lean-generated lookup scenarios through the KVCR Python API."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

from .generated_kvcr_journal import DEFAULT_KVCR_SOURCE, DEFAULT_LEAN, sha256, write_json

KIND = "kvcr-g3-query-admission"
COMMAND = f"check-{KIND}"


def capture(checkout, scenarios, candidate):
    sys.path[:0] = [str(checkout / "src"), str(checkout / "tests/unit")]
    from _kvcr_test_utils import _ConstantHashAdapter, _buffer_region, _mem_descriptor, _poll_until, _router_hint
    from test_g3 import _deposit, _new_g3_kvcr
    from kvcr.api import KVCR
    from kvcr.backends.local_disk import _G3Residency
    from kvcr.backends.local_dram_pools import _LocalDramResidency, _LocalDramState
    from kvcr.config import RemoteFWDramOptions
    from kvcr.policy import G3FIFOPolicy
    from kvcr.runtime.core import _BlockRecord
    from kvcr.types import BlockKey, CacheTier, QueryStatus

    if Path(sys.modules[KVCR.__module__].__file__).resolve() != checkout / "src/kvcr/api.py":
        raise RuntimeError("KVCR was imported from a different checkout")
    choices = {
        (QueryStatus.MISS, None): "miss",
        (QueryStatus.HIT, CacheTier.LOCAL_G2): "localHit",
        (QueryStatus.FETCHING, CacheTier.LOCAL_G2): "localFilling",
        (QueryStatus.FETCHABLE, CacheTier.G3): "disk",
        (QueryStatus.FETCHABLE, CacheTier.REMOTE_G2): "peer",
    }
    page = os.sysconf("SC_PAGE_SIZE")
    framework = ctypes.create_string_buffer(b"a" * page + b"b" * page + b"?" * page, page * 3)
    local = ctypes.create_string_buffer(page)
    key = BlockKey(b"scenario")
    scoped_request = "matching-request"
    other_request = "different-request"
    rows = []
    peer_lifetime = {}
    with tempfile.TemporaryDirectory(prefix=f"{KIND}-") as tmp:
        runner = _new_g3_kvcr(
            Path(tmp), local, policy=G3FIFOPolicy(), key_adapter=_ConstantHashAdapter(),
            remote_options=RemoteFWDramOptions(eager_ctrl_connect=False, opportunistic_query=False),
            framework_regions=[_buffer_region(framework, page)],
        )
        try:
            core = runner._core
            hint = _router_hint("tcp://source:1")
            runner.submit_hint(hint, other_request)
            for case in scenarios:
                if case["peerEligible"] or case["peerSelected"]:
                    runner.submit_hint(hint, scoped_request)
                if case["peerSelected"]:
                    if choices[runner.query([key], scoped_request)[0]] != "peer":
                        raise RuntimeError("Could not establish a selected peer")
                    if not case["peerEligible"]:
                        core._remote_fw_dram._fail_request_hint(scoped_request)

                record = _BlockRecord(pending_invalidation=case["invalidating"])
                if case["diskResident"]:
                    record.g3 = _G3Residency(("",), (0,))
                local_state = case["localState"]
                if local_state != "absent":
                    state = _LocalDramState.READY if local_state == "ready" else _LocalDramState.FILLING
                    record.local_dram = _LocalDramResidency((("", 0),), state)
                op_id = ("fetch", 0)
                pending = core._local_dram._pending_residency_ops
                if local_state in ("fillingOther", "fillingSame"):
                    request = scoped_request if local_state == "fillingSame" else other_request
                    pending[op_id] = SimpleNamespace(request_id=request, results={})
                    record.add_in_flight_op(op_id)
                core._block_record_map[key] = record
                operations_before = core._next_op_handle
                default = choices[runner.query([key], scoped_request)[0]]
                # The default lookup can select a remote peer for later delivery.
                # Restore the initial selection so both policies see the same state.
                if not case["peerSelected"]:
                    core._remote_delivery_keys.pop(scoped_request, None)
                veto = choices[runner.query([key], scoped_request, allow_g3=False)[0]] if candidate else None
                rows.append({"scenario": case, "default": default, "veto": veto,
                             "operationsAdded": core._next_op_handle - operations_before,
                             "diskClaimsAdded": record.g3.claim_count if record.g3 is not None else 0})
                core._block_record_map.pop(key)
                pending.pop(op_id, None)
                runner.discard_hint(scoped_request)

            first, second = BlockKey(b"first"), BlockKey(b"second")
            if not all(_deposit(runner, block, i).success for i, block in enumerate((first, second))):
                raise RuntimeError("Could not prime the disk-only key using two public deposits")
            [disk] = runner.query([first])
            if choices[disk] != "disk":
                raise RuntimeError("The first key did not spill to disk")
            if candidate and choices[runner.query([first], allow_g3=False)[0]] != "miss":
                raise RuntimeError("The no-hint disk-only key was not vetoed")
            handle = runner.deliver({first: [_mem_descriptor(2)]})
            outcome = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][first]
            if not outcome.success or framework.raw[2 * page:] != b"a" * page:
                raise RuntimeError("Explicit disk delivery did not preserve the exact bytes")
            if candidate:
                runner.submit_hint(hint, scoped_request)
                timeline = [
                    choices[runner.query([first], scoped_request)[0]],
                    choices[runner.query([first], scoped_request, allow_g3=False)[0]],
                    choices[runner.query([first], scoped_request)[0]],
                ]
                core._remote_fw_dram._fail_request_hint(scoped_request)
                timeline.append(choices[runner.query([first], scoped_request)[0]])
                sentinel = b"?" * page
                framework.raw = framework.raw[:2 * page] + sentinel
                handle = runner.deliver({first: [_mem_descriptor(2)]}, scoped_request)
                expired = dict(_poll_until(runner, lambda done: handle in dict(done)))[handle][first]
                runner.discard_hint(scoped_request)
                timeline.append(choices[runner.query([first], scoped_request)[0]])
                peer_lifetime = {
                    "peerLifetime": timeline, "expiredDeliveryFailed": not expired.success,
                    "expiredDestinationUnchanged": framework.raw[2 * page:] == sentinel,
                }
        finally:
            runner.close()
    return {"rows": rows, **peer_lifetime}


def run(choices):
    program = [sys.executable, "-B", "-m", "experiments.kvcr_g3_query_admission"]
    scenarios = subprocess.check_output([DEFAULT_LEAN, f"generate-{KIND}"], text=True, timeout=15)
    stock, candidate = (
        json.loads(subprocess.run(
            [*program, path, "--capture", arm], input=scenarios, check=True, text=True,
            capture_output=True, timeout=30,
        ).stdout)
        for path, arm in ((choices.stock, "stock"), (choices.candidate, "candidate"))
    )
    rows = []
    for before, after in zip(stock["rows"], candidate.pop("rows"), strict=True):
        if before["scenario"] != after["scenario"]:
            raise ValueError("The two checkouts ran different scenarios")
        stock_choice = before["default"]
        rows.append({"scenario": before["scenario"], "stock": stock_choice,
                     "naiveVeto": "miss" if stock_choice == "disk" else stock_choice,
                     "candidateDefault": after["default"], "candidateVeto": after["veto"],
                     "operationsAdded": before["operationsAdded"] + after["operationsAdded"],
                     "diskClaimsAdded": before["diskClaimsAdded"] + after["diskClaimsAdded"]})
    receipt = {"schemaVersion": 1, "kind": KIND, "rows": rows, **candidate, "source": {
        arm: {"revision": subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip(),
              "apiSha256": sha256(path / "src/kvcr/api.py"), "coreSha256": sha256(path / "src/kvcr/runtime/core.py")}
        for arm, path in (("stock", choices.stock), ("candidate", choices.candidate))
    }}
    write_json(choices.output, receipt)
    verdict = json.loads(subprocess.check_output([DEFAULT_LEAN, COMMAND, choices.output], text=True, timeout=15))
    write_json(choices.output, {**receipt, "leanVerdict": verdict})
    print(json.dumps(verdict))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--stock", type=Path, default=DEFAULT_KVCR_SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--capture", choices=("stock", "candidate"), help=argparse.SUPPRESS)
    choices = parser.parse_args()
    choices.candidate = choices.candidate.resolve(strict=True)
    choices.stock = choices.stock.resolve(strict=True)
    if choices.capture is not None:
        print(json.dumps(capture(choices.candidate, json.load(sys.stdin), choices.capture == "candidate")))
    else:
        if choices.output is None:
            parser.error("--output is required")
        run(choices)


if __name__ == "__main__":
    main()
