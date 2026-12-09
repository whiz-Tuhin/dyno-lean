"""Measure one versus four concurrent host-to-device copies with verified NUMA placement."""

import glob
import json
import multiprocessing as mp
import os
from pathlib import Path

from h2d_bw import ITERS, REPEATS, SIZE, case, nvml_nodes


def copy_case(name, devices, placement):
    result = case(name, [(device, placement[device], "h2d") for device in devices])
    pages = {worker["gpu"]: worker["mem"]["h2d"]["nodes"] for worker in result["workers"]}
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    if set(pages) != set(devices) or any(
            set(pages[device]) != {placement[device]} or pages[device][placement[device]] * page_bytes < SIZE
            for device in devices):
        raise ValueError(f"{name} lacks full host-buffer page coverage on its expected NUMA nodes")


def main():
    import torch

    mp.set_start_method("spawn")
    devices = list(range(torch.cuda.device_count()))
    cpu_nodes = {int(Path(path).parent.name.removeprefix("node"))
                 for path in glob.glob("/sys/devices/system/node/node*/cpulist") if Path(path).read_text().strip()}
    affinity = [nvml_nodes(device) for device in devices]
    if len(devices) != 4 or len(cpu_nodes) != 2 or any(len(nodes) != 1 for nodes in affinity):
        raise ValueError("expected four Rubin GPUs with unambiguous affinity to two CPU-bearing NUMA nodes")
    local = [nodes[0] for nodes in affinity]
    if set(local) != cpu_nodes or any(local.count(node) != 2 for node in cpu_nodes):
        raise ValueError("expected two GPUs local to each NUMA node")
    opposite = [next(iter(cpu_nodes - {node})) for node in local]
    print(json.dumps({"gpuLocalNuma": local, "gpuOppositeNuma": opposite, "sizeBytes": SIZE,
                      "iterations": ITERS, "repeats": REPEATS, "copyKind": "CUDA copy engine"}), flush=True)
    for node in sorted(cpu_nodes):
        device = local.index(node)
        copy_case(f"one_gpu{device}_opposite", [device], opposite)
    placements = {"local": local, "opposite": opposite}
    for index, mode in enumerate(("local", "opposite", "opposite", "local", "opposite", "local", "local", "opposite"), 1):
        copy_case(f"four_gpu_{index}_{mode}", devices, placements[mode])
    print(json.dumps({"complete": True}), flush=True)


if __name__ == "__main__":
    main()
