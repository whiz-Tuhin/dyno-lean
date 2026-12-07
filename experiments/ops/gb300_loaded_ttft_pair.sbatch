#!/usr/bin/env bash
set -euo pipefail
umask 077

root=${1:?Lyris campaign runtime root}
inputs=${2:?sealed runner and plan directory}
model=${3:?model directory}
build=${4:?Slurm candidate build ID}
[[ $build =~ ^[0-9]+$ ]]
baseline="$root/work/build-4079104/artifacts"
candidate="$root/work/build-$build/artifacts"
image="$root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"
output="$root/ttft-loaded-${SLURM_JOB_ID:?expected a Slurm allocation}"
mkdir "$output"
(cd "$inputs" && sha256sum --strict -c inputs.sha256)
sha256sum "$image" "$baseline"/*.whl "$baseline"/baseline/*.whl "$candidate"/*.whl \
    "$candidate/native-core-sha256.json" > "$output/input-sha256.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$output/gpus.csv"

srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$inputs/runner:/runner:ro,$inputs/plan.json:/plan.json:ro,$model:/model:ro,$baseline:/baseline:ro,$candidate:/candidate:ro,$output:/output:rw" \
    bash -se <<'RUN'
set -euo pipefail
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
cp /candidate/native-core-sha256.json /output/native-core-sha256.json
for arm in candidate baseline; do
    path="$overlay/$arm"
    mkdir "$path"
    python3 -m zipfile -e /baseline/ai_dynamo-1.8.0-py3-none-any.whl "$path"
    if [[ $arm == baseline ]]; then
        wheel=/baseline/baseline/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl
    else
        wheels=(/candidate/*.whl)
        test "${#wheels[@]}" -eq 1
        wheel=${wheels[0]}
    fi
    python3 -m zipfile -e "$wheel" "$path"
    printf '%s\n' "$arm" >> /output/build-order.txt
    python3 -B -m experiments.gb300_engine_codesign --plan /plan.json --output "/output/$arm" \
        --model-dir /model --overlay "$path" --disaggregation --gpu-devices 0,1 \
        --base-budget 512 --engine-budget 1024 --order baseline routerOnly joint engineOnly
    python3 - "$arm" <<'PY'
import json
from pathlib import Path
import sys

arm = sys.argv[1]
expected = json.loads(Path('/output/native-core-sha256.json').read_bytes())
actual = json.loads(Path(f'/output/{arm}/allocation.json').read_bytes())
if expected['baseline'] == expected['candidate'] or actual['coreSha256'] != expected[arm]:
    raise SystemExit(f'{arm} did not load the sealed, distinct native runtime')
PY
done
RUN
