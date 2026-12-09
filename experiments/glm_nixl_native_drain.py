"""Run a one-tray NIXL lease-ordering challenge on two actual CUDA devices."""

import argparse
from contextlib import ExitStack
from hashlib import file_digest, sha256
import importlib.metadata
import inspect
import json
from pathlib import Path
import sys
from threading import Lock
import time
from types import ModuleType, SimpleNamespace as NS
from uuid import uuid4

import torch

from dynosim.capture import json_bytes
from .qualify_glm_nixl_descriptor_drain import native_method, pinned_sources


BLOCK = 16 << 20
LOCAL_SLOTS = [0, 2]
REMOTE_SLOTS = [1, 3]


def close_agent(agent, device):
    with torch.cuda.device(device):
        agent.close()


def source_module(raw, name):
    module = ModuleType(name)
    sys.modules[name] = module
    exec(compile(raw, name, "exec"), module.__dict__)
    return module


def one_run(mover, pool_source, *, fail_descriptor):
    events, handles = [], []
    descriptor_count = 0
    local = torch.zeros((4, BLOCK), dtype=torch.uint8, device="cuda:0")
    remote = torch.zeros((4, BLOCK), dtype=torch.uint8, device="cuda:1")
    for slot, value in zip(REMOTE_SLOTS, (41, 73), strict=True):
        remote[slot].fill_(value)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    tag = uuid4().hex
    with ExitStack() as stack:
        agents, layouts = [], []
        for device, tensor in enumerate((local, remote)):
            with torch.cuda.device(device):
                agent = mover.NixlMover(f"dyno-drain-{tag}-{device}", rank=device, world=2, max_ranges=1)
                stack.callback(close_agent, agent, device)
                layout = mover.Layout(mover.VRAM, device, [(tensor.data_ptr(), BLOCK, BLOCK)], 4, agent.name)
                agent.register(layout)
                agents.append(agent)
                layouts.append(layout)
        local_agent, remote_agent = agents
        with torch.cuda.device(1):
            remote_agent.add_peer(local_agent.name, local_agent.desc())
        with torch.cuda.device(0):
            local_agent.add_peer(remote_agent.name, remote_agent.desc())
            binding = local_agent._b
            underlying = local_agent.agent

            def descriptors(*args):
                nonlocal descriptor_count
                descriptor_count += 1
                if fail_descriptor and descriptor_count == 3:
                    events.append({"event": "submissionFailed"})
                    raise ValueError("injected failure creating the second native descriptor batch")
                return binding.MemoryDescs(*args)

            def submit(request):
                handle = underlying.submit_transfer_requests(request)
                handles.append(handle)
                identifier = len(handles)
                events.append({"event": "submitted", "transfer": identifier})

                def wait(timeout):
                    state = handle.wait(timeout)
                    if state != binding.TransferState.IN_PROGRESS:
                        events.append({"event": "terminal", "transfer": identifier,
                                       "failed": state != binding.TransferState.SUCCESS})
                    return state

                return NS(wait=wait)

            local_agent._b = NS(**{name: getattr(binding, name) for name in ("MemoryType", "TransferState", "TransferOp",
                                                                           "TransferRequest")},
                                MemoryDescs=descriptors)
            local_agent.agent = NS(submit_transfer_requests=submit)

            class Publication(dict):
                def __setitem__(self, request, failed):
                    events.append({"event": "published", "failed": failed})
                    super().__setitem__(request, failed)

            read = lambda *_: local_agent.move(mover.READ, layouts[0], LOCAL_SLOTS, layouts[1], REMOTE_SLOTS)
            tasks = iter((
                (0, 0, (1, NS(deadline=time.monotonic() + 60, lease=2), LOCAL_SLOTS,
                        NS(synchronize=lambda: torch.cuda.synchronize(0)), time.monotonic())),
                (0, 0, None),
            ))
            pool = NS(_device=0, _lock=Lock(), _load_q=NS(get=lambda: next(tasks)), _loads_waiting=1,
                      _load_pending={1}, _load_done=Publication(), check=False, _read=read,
                      _stats=NS(**dict.fromkeys(("loads", "load_failed", "load_bytes", "wait_s", "wait_max",
                                                "read_s", "read_max"), 0)),
                      link=NS(read_done=lambda _lease: events.append({"event": "leaseReleased"})))
            drain = native_method(pool_source, "KvPoolAdapter", "_drain_loads", {
                "time": time, "torch": torch, "_ParkJob": type("Park", (), {}), "_LEASE_MARGIN_S": 0,
                "logger": NS(warning=lambda _message: None),
            })
            cleanup = []
            try:
                drain(pool)
            finally:
                # The fixture's lease observer never recycles memory. Drain handles the stock arm leaves outstanding.
                settled = {event["transfer"] for event in events if event["event"] == "terminal"}
                for index, handle in enumerate(handles, 1):
                    if index in settled:
                        continue
                    state = handle.wait(0)
                    was_active = state == binding.TransferState.IN_PROGRESS
                    while state == binding.TransferState.IN_PROGRESS:
                        time.sleep(0.0002)
                        state = handle.wait(0)
                    cleanup.append({"transfer": index, "activeAtCleanup": was_active,
                                    "success": state == binding.TransferState.SUCCESS})
                local_agent._b = binding
                local_agent.agent = underlying
            submitted = [row for row in events if row["event"] == "submitted"]
            if len(submitted) != (1 if fail_descriptor else 2) or pool._load_done != {1: fail_descriptor}:
                raise ValueError("native transport failed before the intended boundary")
            if any(row.get("failed") for row in events if row["event"] == "terminal") or any(
                    not row["success"] for row in cleanup):
                raise ValueError("the actual transfer failed independently of the injected fault")
            torch.cuda.synchronize(0)
            expected_second = 0 if fail_descriptor else 73
            parity = bool(torch.all(local[0] == 41).item() and torch.all(local[2] == expected_second).item())
            if not parity or pool._stats.load_bytes != (0 if fail_descriptor else 2 * BLOCK):
                raise ValueError("native transfer byte pattern or successful byte accounting differs")
            return {"events": events, "cleanup": cleanup, "bytePatternMatches": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mover", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() < 2:
        raise ValueError("this native fixture needs two visible GPUs")
    stock, pool, candidate = pinned_sources(args.mover, args.adapter)
    results = {}
    for name, raw in (("stock", stock), ("candidate", candidate)):
        module = source_module(raw, "dyno_nixl_" + name)
        results[name] = {case: one_run(module, pool, fail_descriptor=(case == "descriptor-fails"))
                         for case in ("success", "descriptor-fails")}
    from tensorrt_llm import tensorrt_llm_transfer_agent_binding as binding

    executable = Path(inspect.getfile(binding))
    with executable.open("rb") as stream:
        binding_sha = file_digest(stream, "sha256").hexdigest()
    args.output.write_bytes(json_bytes({
        "kind": "glm-nixl-native-drain", "schemaVersion": 1,
        "tensorrtLlmVersion": importlib.metadata.version("tensorrt-llm"),
        "torchVersion": torch.__version__, "bindingSha256": binding_sha,
        "stockMoverSha256": sha256(stock).hexdigest(), "candidateMoverSha256": sha256(candidate).hexdigest(),
        "adapterSha256": sha256(pool).hexdigest(), "devices": [torch.cuda.get_device_name(i) for i in (0, 1)],
        "scope": "two GPUs on one host with a fixture lease observer", "results": results,
    }))


if __name__ == "__main__":
    main()
