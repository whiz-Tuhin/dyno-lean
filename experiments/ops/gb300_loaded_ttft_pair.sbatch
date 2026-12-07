#!/usr/bin/env bash
set -euo pipefail
umask 077

root=${1:?Lyris campaign runtime root}
inputs=${2:?sealed runner and plan directory}
model=${3:?model directory}
build=${4:?Slurm candidate build ID}
incumbent=${5:-4079104}
[[ $build =~ ^[0-9]+$ && $incumbent =~ ^[0-9]+$ && $build != "$incumbent" ]]
python_package="$root/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
baseline="$root/work/build-$incumbent/artifacts"
candidate="$root/work/build-$build/artifacts"
image="$root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"
label=itl-loaded
if [[ $incumbent == 4079104 ]]; then
    baseline="$baseline/baseline"
    label=ttft-loaded
fi
runtime_wheel=ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl
output="$root/$label-${SLURM_JOB_ID:?expected a Slurm allocation}"
mkdir "$output"
(cd "$inputs" && sha256sum --strict -c inputs.sha256)
sha256sum "$image" "$python_package" "$baseline/$runtime_wheel" "$candidate/$runtime_wheel" \
    "$candidate/native-core-sha256.json" > "$output/input-sha256.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$output/gpus.csv"

srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$inputs/runner:/runner:ro,$inputs/plan.json:/plan.json:ro,$model:/model:ro,$baseline:/baseline:ro,$candidate:/candidate:ro,$python_package:/package.whl:ro,$output:/output:rw" \
    bash -se -- "$runtime_wheel" <<'RUN'
set -euo pipefail
wheel=$1
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
cp /candidate/native-core-sha256.json /output/native-core-sha256.json
mapfile -t order < <(python3 -c 'import json; print(*json.load(open("/plan.json"))["buildOrder"], sep="\n")')
[[ ${order[*]} == 'candidate baseline' || ${order[*]} == 'baseline candidate' ]]
for arm in "${order[@]}"; do
    path="$overlay/$arm"
    mkdir "$path"
    python3 -m zipfile -e /package.whl "$path"
    python3 -m zipfile -e "/$arm/$wheel" "$path"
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
