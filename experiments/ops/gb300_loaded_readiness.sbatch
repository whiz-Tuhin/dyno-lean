#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime work directory}
inputs=${2:?directory containing the sealed runner, plans, and source receipt}
model=${3:?shared path to the model directory}
probe=${DYNO_LEAN_GB300_PROBE_DIR:-"$inputs/probe"}
build=${DYNO_LEAN_GB300_RUNTIME_BUILD:-4082306}
[[ $build =~ ^[0-9]+$ ]]

image="$runtime_root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"
package="$runtime_root/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
runtime="$runtime_root/work/build-$build/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl"
output="$runtime_root/readiness-loaded-${SLURM_JOB_ID:?expected a Slurm allocation}"
vllm=/usr/local/lib/python3.12/dist-packages/vllm

(cd "$inputs" && sha256sum --strict -c inputs.sha256)
mkdir "$output"
sha256sum "$image" "$package" "$runtime" "$probe/async_llm.py" "$probe/scheduler.py" > "$output/input-sha256.txt"

mounts="$inputs:/inputs:ro,$model:/model:ro,$package:/package.whl:ro,$runtime:/runtime.whl:ro,$output:/output:rw"
mounts+=",$probe:/probe:ro,$probe/async_llm.py:$vllm/v1/engine/async_llm.py:ro,$probe/scheduler.py:$vllm/v1/core/sched/scheduler.py:ro"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/inputs/runner --container-mounts="$mounts" bash -se <<'RUN'
set -euo pipefail
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
python3 -m zipfile -e /package.whl "$overlay"
python3 -m zipfile -e /runtime.whl "$overlay"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > /output/gpus.csv
cp /inputs/inputs.sha256 /probe/probe-receipt.json /output/
export DYNO_LEAN_GB300_PROBE_RECEIPT=/probe/probe-receipt.json

python3 -B - "$overlay" <<'PY'
import csv
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

from dynosim.capture import json_bytes, sha256

root = Path("/output")
inputs = Path("/inputs")
job_id = os.environ["SLURM_JOB_ID"]
node = os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0]
sequence = ["forward", "reverse"]
devices = "0,1"
with (root / "gpus.csv").open() as gpu_file:
    gpu_uuids = [gpu["uuid"] for gpu in csv.DictReader(gpu_file, skipinitialspace=True)]
if len(gpu_uuids) != 4 or len(set(gpu_uuids)) != len(gpu_uuids):
    raise SystemExit("expected four distinct GB300 GPUs on the assigned node")
offsets = Path("/proc/self/timens_offsets").read_text().splitlines()
clock_domain = {
    "clock": "CLOCK_MONOTONIC",
    "bootId": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    "timeNamespace": os.readlink("/proc/self/ns/time"),
    "monotonicOffset": next(" ".join(line.split()[1:]) for line in offsets if line.startswith("monotonic")),
}
probe_digest = sha256((root / "probe-receipt.json").read_bytes())
plans = {phase: json.loads((inputs / f"{phase}.json").read_bytes()) for phase in sequence}
if (plans["forward"]["armOrder"] != ["baseline", "engineOnly", "joint", "routerOnly"]
        or plans["reverse"]["armOrder"] != plans["forward"]["armOrder"][::-1]
        or {k: v for k, v in plans["forward"].items() if k != "armOrder"}
        != {k: v for k, v in plans["reverse"].items() if k != "armOrder"}
        or plans["forward"]["probeReceiptSha256"] != probe_digest):
    raise SystemExit("expected matching sealed plans in opposite orders and the pinned probe receipt")

phases = {}
for phase in sequence:
    parent = root / phase
    parent.mkdir()
    for name in ("gpus.csv", "input-sha256.txt"):
        shutil.copyfile(root / name, parent / name)
    plan_path = parent / "plan.json"
    shutil.copyfile(inputs / f"{phase}.json", plan_path)
    order = plans[phase]["armOrder"]
    started = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    subprocess.run([
        sys.executable, "-B", "-m", "experiments.gb300_engine_codesign", "--plan", str(plan_path),
        "--output", str(parent / "arms"), "--model-dir", "/model", "--overlay", sys.argv[1],
        "--base-budget", "512", "--engine-budget", "1024", "--split-role-budgets",
        "--gpu-devices", devices, "--order", *order,
    ], check=True)
    finished = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    plan_digest = sha256(plan_path.read_bytes())
    launch_bytes = (parent / "arms" / "launch-receipt.json").read_bytes()
    launch = json.loads(launch_bytes)
    allocation_bytes = (parent / "arms" / "allocation.json").read_bytes()
    allocation = json.loads(allocation_bytes)
    allocation_digest = sha256(allocation_bytes)
    if (launch["planSha256"] != plan_digest or launch["allocationSha256"] != allocation_digest
            or allocation["planSha256"] != plan_digest or str(allocation["slurmJobId"]) != job_id
            or allocation["order"] != order or allocation["coreSha256"] != plans[phase]["nativeCoreSha256"]
            or allocation["cudaVisibleDevices"] != devices):
        raise SystemExit(f"{phase} phase did not use the assigned allocation and sealed runtime")
    phases[phase] = {
        "armOrder": order, "planSha256": plan_digest, "launchSha256": sha256(launch_bytes),
        "allocationSha256": allocation_digest, "startMonotonicNs": started, "endMonotonicNs": finished,
    }

(root / "phase-receipt.json").write_bytes(json_bytes({
    "schemaVersion": 1, "kind": "gb300-loaded-readiness-phases", "slurmJobId": job_id, "node": node,
    "sequence": sequence, "phases": phases, "gpuUuids": gpu_uuids, "gpuDevices": devices,
    "gpuInventorySha256": sha256((root / "gpus.csv").read_bytes()),
    "inputSha256": sha256((root / "input-sha256.txt").read_bytes()),
    "inputsManifestSha256": sha256((root / "inputs.sha256").read_bytes()),
    "probeReceiptSha256": probe_digest, "clockDomain": clock_domain,
}))
PY
RUN
