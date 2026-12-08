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
inputs=${2:?directory containing the sealed runner, plans, and probe}
model=${3:?shared path to the model directory}
image="$runtime_root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"
package="$runtime_root/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
runtime="$runtime_root/work/build-4082306/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl"
output="$runtime_root/prefill-probe-crossover-${SLURM_JOB_ID:?expected a Slurm allocation}"

(cd "$inputs" && sha256sum --strict -c inputs.sha256)
mkdir "$output"
sha256sum "$image" "$package" "$runtime" > "$output/input-sha256.txt"
cp "$inputs/inputs.sha256" "$inputs/probe/probe-receipt.json" "$output/"

python3 -B - "$inputs" "$model" "$image" "$package" "$runtime" "$output" <<'HOST'
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

inputs, model, image, package, runtime, output = map(Path, sys.argv[1:])
job_id = os.environ["SLURM_JOB_ID"]
devices = "0,1"
forward = ["joint", "engineOnly", "routerOnly", "baseline"]
sequence = ["forward/on", "forward/off", "reverse/off", "reverse/on"]
arms = [forward[:2], forward[2:], forward[2:][::-1], forward[:2][::-1]]
plans = {phase: json.loads((inputs / f"{phase}.json").read_bytes()) for phase in ("forward", "reverse")}
receipt_path = output / "probe-receipt.json"
probe_bytes = receipt_path.read_bytes()
probe = json.loads(probe_bytes)
input_file = output / "input-sha256.txt"
runtime_hashes = [line.split()[0] for line in input_file.read_text().splitlines()]
runtime_digests = dict(zip(("image", "frontendWheel", "runtimeWheel"), runtime_hashes))
model_digest = sha256((model / "config.json").read_bytes()).hexdigest()
if (plans["forward"]["armOrder"] != forward or plans["reverse"]["armOrder"] != forward[::-1]
        or {key: value for key, value in plans["forward"].items() if key != "armOrder"}
        != {key: value for key, value in plans["reverse"].items() if key != "armOrder"}
        or plans["forward"]["probeReceiptSha256"] != sha256(probe_bytes).hexdigest()
        or plans["forward"]["runtimeInputSha256"] != runtime_digests or plans["forward"]["modelConfigSha256"] != model_digest):
    raise SystemExit("crossover plans, probe, runtime or checkpoint differ from the sealed inputs")


def probe_variable(name):
    return name.startswith("DYNO_LEAN_") and any(marker in name for marker in ("PROBE", "READINESS", "KV_READY"))


env = {name: value for name, value in os.environ.items() if not probe_variable(name)}
vllm = "/usr/local/lib/python3.12/dist-packages/vllm"
probe_dir = inputs / "probe"
on_mounts = [f"{probe_dir}:/probe:ro",
             f"{probe_dir}/async_llm.py:{vllm}/v1/engine/async_llm.py:ro",
             f"{probe_dir}/scheduler.py:{vllm}/v1/core/sched/scheduler.py:ro"]
step = r'''set -euo pipefail
phase=$1
mode=$2
shift 2
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
python3 -m zipfile -e /package.whl "$overlay"
python3 -m zipfile -e /runtime.whl "$overlay"
if [[ $mode == on ]]; then
    export DYNO_LEAN_GB300_PROBE_RECEIPT=/probe/probe-receipt.json
fi
block=/output/$phase/$mode
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$block/gpus.csv"

PYTHONPATH="$overlay:/runner" python3 -B - "$mode" "$block" <<'IMPORTS'
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import socket
import sys

mode, block = sys.argv[1:]
paths = {filename: str(Path(importlib.import_module(module).__file__).resolve()) for filename, module in (
    ("async_llm.py", "vllm.v1.engine.async_llm"), ("scheduler.py", "vllm.v1.core.sched.scheduler"),
)}
module_digests = {name: sha256(Path(path).read_bytes()).hexdigest() for name, path in paths.items()}
receipt = json.loads(Path("/output/probe-receipt.json").read_bytes())
expected = receipt["instrumentedSha256" if mode == "on" else "sourceSha256"]
loaded_probe = sys.modules.get("experiments.vllm_kv_ready_probe")
probe_digest = sha256(Path(loaded_probe.__file__).read_bytes()).hexdigest() if loaded_probe else None
probe_env = sorted(name for name in os.environ if name.startswith("DYNO_LEAN_")
                   and any(marker in name for marker in ("PROBE", "READINESS", "KV_READY")))
if (module_digests != expected or (mode == "off" and (loaded_probe is not None or probe_env))
        or (mode == "on" and (probe_digest != receipt["probeSha256"]
                              or probe_env != ["DYNO_LEAN_GB300_PROBE_RECEIPT"]))):
    raise SystemExit(f"{mode} block imported unexpected vLLM code or probe settings")
offsets = Path("/proc/self/timens_offsets").read_text().splitlines()
record = {
    "schemaVersion": 1, "mode": mode, "modulePaths": paths, "moduleSha256": module_digests,
    "probeImported": loaded_probe is not None, "probeModuleSha256": probe_digest, "probeEnvironment": probe_env,
    "slurmJobId": os.environ["SLURM_JOB_ID"],
    "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname().split(".")[0],
    "clockDomain": {"clock": "CLOCK_MONOTONIC", "bootId": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    "timeNamespace": os.readlink("/proc/self/ns/time"),
                    "monotonicOffset": next(" ".join(line.split()[1:]) for line in offsets if line.startswith("monotonic"))},
}
(Path(block) / "engine-imports.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
IMPORTS

python3 -B - "$overlay" "$block" "$@" <<'BLOCK'
import json
from pathlib import Path
import subprocess
import sys
import time

overlay, block, *subset = sys.argv[1:]
order = json.loads(Path("/plan.json").read_bytes())["armOrder"]
start = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
subprocess.run([
    sys.executable, "-B", "-m", "experiments.gb300_engine_codesign", "--plan", "/plan.json",
    "--output", str(Path(block) / "arms"), "--model-dir", "/model", "--overlay", overlay,
    "--base-budget", "512", "--engine-budget", "1024", "--gpu-devices", "0,1", "--split-role-budgets",
    "--prefill-readiness-crossover", "--order", *order, "--arm-subset", *subset,
], check=True)
end = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
path = Path(block) / "engine-imports.json"
record = json.loads(path.read_bytes())
record.update(startMonotonicNs=start, endMonotonicNs=end)
path.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
BLOCK
'''

blocks = {}
identity = None
last_end = 0
for block, subset in zip(sequence, arms):
    phase, mode = block.split("/")
    folder = output / phase / mode
    folder.mkdir(parents=True)
    plan_path = inputs / f"{phase}.json"
    shutil.copyfile(plan_path, folder / "plan.json")
    mounts = [f"{inputs}/runner:/runner:ro", f"{plan_path}:/plan.json:ro", f"{model}:/model:ro",
              f"{package}:/package.whl:ro", f"{runtime}:/runtime.whl:ro", f"{output}:/output:rw"]
    if mode == "on":
        mounts.extend(on_mounts)
    print(f"launching {block}: {' '.join(subset)}", flush=True)
    subprocess.run([
        "srun", "--nodes=1", "--ntasks=1", "--mpi=none", "--export=ALL", f"--container-image={image}",
        "--no-container-mount-home", "--container-workdir=/runner", f"--container-mounts={','.join(mounts)}",
        "bash", "-se", "--", phase, mode, *subset,
    ], input=step, text=True, env=env, check=True)
    with (folder / "gpus.csv").open() as gpu_file:
        gpus = list(csv.DictReader(gpu_file, skipinitialspace=True))
    uuids = [row["uuid"] for row in gpus]
    if len(gpus) != 4 or len(set(uuids)) != 4 or any("GB300" not in row["name"] for row in gpus):
        raise SystemExit(f"{block} did not expose one four-GPU GB300 node")
    imports_bytes = (folder / "engine-imports.json").read_bytes()
    imports = json.loads(imports_bytes)
    launch_bytes = (folder / "arms" / "launch-receipt.json").read_bytes()
    launch = json.loads(launch_bytes)
    allocation_bytes = (folder / "arms" / "allocation.json").read_bytes()
    allocation = json.loads(allocation_bytes)
    allocation_digest = sha256(allocation_bytes).hexdigest()
    plan_digest = sha256((folder / "plan.json").read_bytes()).hexdigest()
    start, end = imports["startMonotonicNs"], imports["endMonotonicNs"]
    gpu_digest = sha256((folder / "gpus.csv").read_bytes()).hexdigest()
    current = (imports["node"], imports["clockDomain"], uuids, gpu_digest)
    if identity is None:
        identity = current
        shutil.copyfile(folder / "gpus.csv", output / "gpus.csv")
    if (identity != current or imports["slurmJobId"] != job_id or imports["mode"] != mode or not last_end < start < end
            or imports["moduleSha256"] != probe["instrumentedSha256" if mode == "on" else "sourceSha256"]
            or str(allocation["slurmJobId"]) != job_id or allocation["cudaVisibleDevices"] != devices
            or allocation["order"] != subset or allocation["coreSha256"] != plans[phase]["nativeCoreSha256"]
            or allocation["modelConfigSha256"] != model_digest or allocation["planSha256"] != plan_digest
            or launch["planSha256"] != plan_digest or launch["allocationSha256"] != allocation_digest
            or set(launch["arms"]) != set(subset)):
        raise SystemExit(f"{block} did not use the sealed plan, execution order, runtime and common physical node")
    last_end = end
    blocks[block] = {
        "armOrder": subset, "planSha256": plan_digest, "launchSha256": sha256(launch_bytes).hexdigest(),
        "allocationSha256": allocation_digest, "engineImportsSha256": sha256(imports_bytes).hexdigest(),
        "startMonotonicNs": start, "endMonotonicNs": end,
    }

node, clock, uuids, gpu_digest = identity
record = {
    "schemaVersion": 1, "kind": "gb300-prefill-probe-crossover", "slurmJobId": job_id, "node": node,
    "sequence": sequence, "blocks": blocks, "gpuDevices": devices, "gpuUuids": uuids, "clockDomain": clock,
    "gpuInventorySha256": gpu_digest, "modelConfigSha256": model_digest,
    "inputsManifestSha256": sha256((output / "inputs.sha256").read_bytes()).hexdigest(),
    "inputSha256": sha256(input_file.read_bytes()).hexdigest(), "probeReceiptSha256": sha256(probe_bytes).hexdigest(),
}
(output / "crossover-receipt.json").write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
HOST
