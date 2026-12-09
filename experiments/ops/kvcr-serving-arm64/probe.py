"""Check the pinned Dynamo worker entry point and a real CUDA operation."""

import argparse
import hashlib
import inspect
import json
import platform
from importlib.metadata import version
from pathlib import Path


def probe(packet, arm, overlay):
    import dynamo._core
    import dynamo.vllm.main
    import torch
    from kvcr.backends import local_dram_pools
    from kvcr.runtime import core
    from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    from vllm.v1.kv_offload.tiering.kvcr import manager

    if platform.machine() != "aarch64":
        raise RuntimeError("Expected the ARM64 serving runtime")
    versions = {name: version(name) for name in ("vllm", "nixl", "ai-dynamo", "ai-dynamo-runtime", "kvcr")}
    expected = {"vllm": packet["vllmVersion"], "nixl": packet["nixlVersion"], "kvcr": "0.3.0",
                "ai-dynamo": packet["dynamoVersion"], "ai-dynamo-runtime": packet["dynamoVersion"]}
    if versions != expected:
        raise RuntimeError(f"Runtime version mismatch: got {versions}, expected {expected}")
    sources = {}
    check = {"allocatorSha256": (local_dram_pools, packet["kvcrWheels"][arm]["allocatorSha256"]),
             "coreSha256": (core, packet["kvcrWheels"][arm]["coreSha256"]),
             "dynamoCoreSha256": (dynamo._core, packet["dynamoCoreSha256"])}
    for name, (module, expected_hash) in check.items():
        path = Path(module.__file__).resolve()
        sources[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if sources[name] != expected_hash or not path.is_relative_to(overlay):
            raise RuntimeError(f"Wrong imported module for {name}: {path}")
    adapter = manager.KVCRSecondaryTierManager
    if (SecondaryTierFactory.get_tier_class({"type": "kvcr"}) is not adapter
            or "abandon_timeout_ms" not in inspect.signature(adapter.__init__).parameters):
        raise RuntimeError("The serving vLLM adapter does not support the pinned KVCR interface")
    result = torch.arange(16, device="cuda", dtype=torch.int32).sum().item()
    if result != 120:
        raise RuntimeError("Unexpected CUDA smoke result")
    props = torch.cuda.get_device_properties(0)
    return {"arm": arm, "architecture": platform.machine(), "versions": versions, "sources": sources,
            "gpu": {"name": props.name, "capability": [props.major, props.minor], "sum": result}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("arm", choices=("stock", "parent", "candidate"))
    parser.add_argument("overlay", type=Path)
    args = parser.parse_args()
    print(json.dumps(probe(json.loads(args.packet.read_bytes()), args.arm, args.overlay.resolve()), indent=2))
