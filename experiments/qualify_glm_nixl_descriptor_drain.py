"""Run the pinned GLM NIXL mover and KV pool with an injected descriptor-construction failure."""

import argparse
import ast
from hashlib import sha256
from itertools import count
import json
from pathlib import Path
from threading import Lock
from types import SimpleNamespace as NS

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, verify
from .vllm_nixl_receive_probe import patch_source


MOVER_SHA256 = "16dadf34759839374c2e72acb23ece5c3c6ec9ac3090381bdcaca1f707d498ab"
ADAPTER_SHA256 = "a543f231732cfbdc39e499f94e365c486a815ccfc91576e2fb3f668bc1a367be"
RUBIN_SOURCE_REVISION = "e3962ebb5f04581625570c6ded90dace3485919a"
RUBIN_MOVER_SHA256 = "b56c6f5b156d74f2c5264121208f85dae0fe1daed4be0378efde6a0b7a952a20"
RUBIN_ADAPTER_SHA256 = "e05f16e0284000d0a04f61d7bd30294efd756318624b9e743e322e74873d8c83"
DESCRIPTORS = (
    "            # fresh descriptor lists for every request\n"
    "            ldesc = b.MemoryDescs(lt, list(zip(la[i:j].tolist(), n, [ld] * (j - i))))\n"
    "            rdesc = b.MemoryDescs(rt, list(zip(ra[i:j].tolist(), n, [rd] * (j - i))))\n"
    "            try:\n"
)
CANDIDATE = "            try:\n" + "".join("    " + line for line in DESCRIPTORS.splitlines(keepends=True)[:-1])


def native_method(source, cls, method, scope):
    owner, = (node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == cls)
    body, = (node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == method)
    exec(compile(ast.Module(body=[body], type_ignores=[]), f"{cls}.{method}", "exec"), scope)
    return scope[method]


class TransferFailed(RuntimeError):
    pass


class Ranges(list):
    @property
    def size(self):
        return len(self)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return Ranges(value) if isinstance(key, slice) else value

    def tolist(self):
        return list(self)

    def sum(self):
        return sum(self)


def rehearse(mover_source, pool_source, case):
    events = []
    ids, descriptors = count(1), count(1)
    ticks = count(1)
    clock = NS(monotonic=lambda: next(ticks) / 1000, perf_counter=lambda: next(ticks) / 1000,
               sleep=lambda _interval: None)

    def construct(_kind, ranges):
        if next(descriptors) == 3 and case == "descriptor-fails":
            events.append({"event": "submissionFailed"})
            raise ValueError("injected second descriptor construction failure")
        return ranges

    def submit(_request):
        transfer = next(ids)
        if transfer == 2 and case == "submission-fails":
            events.append({"event": "submissionFailed"})
            raise RuntimeError("injected second submit failure")
        events.append({"event": "submitted", "transfer": transfer})
        polls = count()

        def wait(_timeout):
            if not next(polls):
                return "in-progress"
            failed = transfer == 2 and case == "transfer-fails"
            events.append({"event": "terminal", "transfer": transfer, "failed": failed})
            return "failed" if failed else "success"

        return NS(wait=wait)

    mover = NS(max_range=0, max_ranges=1, poll_s=0, peers={"remote"}, name="local",
               _type=lambda kind: kind, _import_delay=None,
               _b=NS(TransferOp=NS(READ="read"), TransferState=NS(SUCCESS="success", IN_PROGRESS="in-progress"),
                     MemoryDescs=construct, TransferRequest=lambda *args: args),
               agent=NS(submit_transfer_requests=submit),
               stats=dict.fromkeys(("requests", "ranges", "first_touch", "import_wait_s",
                                    "reads", "bytes_read", "read_s"), 0))
    move = native_method(mover_source, "NixlMover", "move", {
        "READ": "read", "VRAM": "gpu", "TransferFailed": TransferFailed, "time": clock,
        "pieces": lambda *_: (Ranges([0, 8192]), Ranges([16384, 24576]), Ranges([4096, 4096])),
        "cut": lambda local, remote, length, _cap: (local, remote, length),
    })

    class Published(dict):
        def __setitem__(self, request, failed):
            events.append({"event": "published", "failed": failed})
            super().__setitem__(request, failed)

    tasks = iter(((0, 0, (1, NS(deadline=1, lease=2), [0, 2], NS(synchronize=lambda: None), 0)), (0, 0, None)))
    pool = NS(_device=0, _lock=Lock(), _load_q=NS(get=lambda: next(tasks)), _loads_waiting=1,
              _load_pending={1}, _load_done=Published(), check=False, _views=None,
              _stats=NS(**dict.fromkeys(("loads", "load_failed", "load_bytes", "wait_s", "wait_max",
                                        "read_s", "read_max"), 0)),
              link=NS(read_done=lambda _lease: events.append({"event": "leaseReleased"})),
              _read=lambda _grant, _dst: move(mover, "read", NS(kind="gpu", device=0), [0, 2],
                                             NS(kind="host", device=0, owner="remote"), [4, 6]))
    drain = native_method(pool_source, "KvPoolAdapter", "_drain_loads", {
        "time": clock, "torch": NS(cuda=NS(set_device=lambda _device: None)), "_ParkJob": type("Park", (), {}),
        "_LEASE_MARGIN_S": 0, "logger": NS(warning=lambda _message: None),
    })
    drain(pool)
    expected_bytes = 8192 if case == "success" else 0
    if pool._load_pending or pool._load_done != {1: case != "success"} or pool._stats.load_bytes != expected_bytes:
        raise ValueError("the native pool did not preserve the expected completion and byte accounting")
    return events


def pinned_sources(mover_path, adapter_path, *, rubin=False):
    mover, pool = (path.read_bytes() for path in (mover_path, adapter_path))
    expected = (RUBIN_MOVER_SHA256, RUBIN_ADAPTER_SHA256) if rubin else (MOVER_SHA256, ADAPTER_SHA256)
    if (sha256(mover).hexdigest(), sha256(pool).hexdigest()) != expected:
        raise ValueError("the NIXL mover and KV pool source do not match the selected GLM pin")
    candidate = patch_source(mover.decode(), ((DESCRIPTORS, CANDIDATE),), "NixlMover.move")
    compile(candidate, str(mover_path), "exec")
    return mover, pool, candidate


def qualify(mover_path, adapter_path, lean, output, *, rubin=False):
    mover, pool, candidate = pinned_sources(mover_path, adapter_path, rubin=rubin)
    cases = {}
    for key in ("success", "descriptor-fails", "submission-fails", "transfer-fails"):
        stock = rehearse(mover, pool, key)
        revised = rehearse(candidate, pool, key)
        if key != "descriptor-fails" and stock != revised:
            raise ValueError("candidate changed the observed success or handled-failure order")
        cases[key] = {
            "stock": {"events": stock, "leanVerdict": verify(
                lean, stock, "rejected" if key == "descriptor-fails" else "accepted", kind="kv-read-drain")},
            "candidate": {"events": revised, "leanVerdict": verify(lean, revised, kind="kv-read-drain")},
        }
    output.mkdir(parents=True, exist_ok=False)
    overlay = output / "nixl.py"
    overlay.write_bytes(candidate)
    (output / "qualification.json").write_bytes(json_bytes({
        "kind": "glm-nixl-descriptor-drain-qualification", "schemaVersion": 1,
        "scope": "pinned Python mover and pool methods with a CPU transfer-handle fixture",
        "stockMoverSha256": sha256(mover).hexdigest(), "stockAdapterSha256": sha256(pool).hexdigest(),
        "candidateMoverSha256": sha256(overlay.read_bytes()).hexdigest(), "cases": cases,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mover", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rubin", action="store_true", help="qualify the pinned Rubin AgentX engine source")
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    qualify(args.mover, args.adapter, args.lean, args.output, rubin=args.rubin)


if __name__ == "__main__":
    main()
