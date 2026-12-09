"""Compile and execute a new Triton kernel through the serving toolchain."""

import json

import torch
import triton
import triton.language as tl


@triton.jit
def fill(output, width: tl.constexpr):
    offset = tl.arange(0, width)
    tl.store(output + offset, 2 * offset + 1)


def main():
    output = torch.empty(32, device="cuda", dtype=torch.int32)
    fill[(1,)](output, 32, num_warps=1)
    values = output.tolist()
    if values != list(range(1, 64, 2)):
        raise RuntimeError("The compiled Triton probe returned the wrong GPU data")
    print(json.dumps({"tritonVersion": triton.__version__, "gpuCapability": torch.cuda.get_device_capability(),
                      "verifiedIntegers": len(values), "sum": sum(values)}))


if __name__ == "__main__":
    main()
