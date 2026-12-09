"""Measure one versus four concurrent host-to-device copies with verified NUMA placement."""

import csv
import glob
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import sys

def check_gpu_inventory(path):
    with path.open(newline="", encoding="utf-8") as source:
        rows = [[cell.strip() for cell in row] for row in csv.reader(source)]
    if len(rows) != 4 or any(len(row) != 5 for row in rows):
        raise ValueError("expected four complete nvidia-smi inventory rows")
    indices, names, buses, identities, _ = zip(*rows)
    if (set(indices) != {"0", "1", "2", "3"} or len(set(buses)) != 4 or len(set(identities)) != 4
            or not all(re.fullmatch(r"GPU-[a-f0-9-]{36}", identity, re.IGNORECASE) for identity in identities)
            or not all(re.fullmatch(r"(?:NVIDIA )?(?:VR NVL72|Vera Rubin(?: NVL72)?|VR200(?: NVL72)?)", name)
                       for name in names)):
        raise ValueError("expected four distinct Rubin GPUs, reported names: " + ", ".join(names))


def copy_case(case, size, name, devices, placement):
    result = case(name, [(device, placement[device], "h2d") for device in devices])
    pages = {worker["gpu"]: worker["mem"]["h2d"]["nodes"] for worker in result["workers"]}
    page_bytes = os.sysconf("SC_PAGE_SIZE")
    if set(pages) != set(devices) or any(
            set(pages[device]) != {str(placement[device])} or
            pages[device][str(placement[device])] * page_bytes < size
            for device in devices):
        raise ValueError(f"{name} lacks full host-buffer coverage: placement={placement}, pages={pages}")


def main():
    import torch
    from h2d_bw import ITERS, REPEATS, SIZE, case, nvml_nodes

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
                      "pageSizeBytes": os.sysconf("SC_PAGE_SIZE"),
                      "iterations": ITERS, "repeats": REPEATS, "copyKind": "CUDA copy engine"}), flush=True)
    for node in sorted(cpu_nodes):
        device = local.index(node)
        copy_case(case, SIZE, f"one_gpu{device}_opposite", [device], opposite)
    placements = {"local": local, "opposite": opposite}
    for index, mode in enumerate(("local", "opposite", "opposite", "local", "opposite", "local", "local", "opposite"), 1):
        copy_case(case, SIZE, f"four_gpu_{index}_{mode}", devices, placements[mode])
    print(json.dumps({"complete": True}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check-inventory":
        check_gpu_inventory(Path(sys.argv[2]))
    elif len(sys.argv) == 1:
        main()
    else:
        raise SystemExit("usage: scala_rubin_copy.py [--check-inventory GPU_CSV]")
