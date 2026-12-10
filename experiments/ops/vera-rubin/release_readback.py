"""Read the installed GLM engine and AgentX identity inside the pinned ARM64 release."""

from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import sys

import torch


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def readback():
    spec = find_spec("tensorrt_llm")
    if spec is None or spec.origin is None:
        raise ValueError("the pinned release does not contain TensorRT-LLM")
    engine = Path(spec.origin).parent
    scheduler = engine / "_torch/pyexecutor/py_executor.py"
    marker = Path("/opt/agentx_aiperf_commit")
    files = {
        "scheduler": file_hash(scheduler),
        "kvPoolAdapter": file_hash(engine / "_torch/pyexecutor/kv_pool_adapter.py"),
    }
    pool = find_spec("kv_pool")
    if pool is not None and pool.origin is not None:
        files["kvPoolMover"] = file_hash(Path(pool.origin).parent / "mover/nixl.py")
    return {"schemaVersion": 1, "architecture": platform.machine(), "cudaCapability": list(torch.cuda.get_device_capability()),
            "sourceSha256": files, "agentxClientRevision": marker.read_text().strip() if marker.is_file() else None,
            "agentxClientPresent": Path("/opt/agentx_aiperf_venv/bin/aiperf").is_file()}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(readback(), sort_keys=True) + "\n")
