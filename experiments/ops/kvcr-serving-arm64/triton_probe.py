"""Compile and execute a new Triton kernel through the serving toolchain."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.nvidia.compiler import get_ptxas


@triton.jit
def fill(output, width: tl.constexpr):
    offset = tl.arange(0, width)
    tl.store(output + offset, 2 * offset + 1)


def main():
    import_module("dynamo.vllm.main")
    flashinfer = import_module("flashinfer")
    capability = torch.cuda.get_device_capability()
    tool = get_ptxas(capability[0] * 10 + capability[1])
    actual = Path(tool.path)
    digest = hashlib.sha256(actual.read_bytes()).hexdigest()
    if digest != hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest():
        raise RuntimeError(f"Dynamo and FlashInfer resolved the wrong Triton assembler: {actual}")
    output = torch.empty(32, device="cuda", dtype=torch.int32)
    fill[(1,)](output, 32, num_warps=1)
    values = output.tolist()
    if values != list(range(1, 64, 2)):
        raise RuntimeError("The compiled Triton probe returned the wrong GPU data")
    print(json.dumps({"tritonVersion": triton.__version__, "flashinferVersion": flashinfer.__version__,
                      "assemblerPath": str(actual), "assemblerSha256": digest, "gpuCapability": capability,
                      "verifiedIntegers": len(values), "sum": sum(values)}))


if __name__ == "__main__":
    main()
