#!/usr/bin/env bash
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime work directory}
source_root=${2:?shared path to the experiment source}
plan_path=${3:?shared path to the sealed plan}
model_path=${4:?shared path to the local model directory}
shift 4

image=${DYNO_LEAN_GB300_IMAGE:-"$runtime_root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"}
python_dir=${DYNO_LEAN_GB300_PYTHON_DIR:-}
wheels="$runtime_root/work/build-4079104/artifacts"
output="$runtime_root/codesign-${SLURM_JOB_ID:?expected a Slurm allocation}"
mkdir "$output"
sha256sum "$image" "$wheels/ai_dynamo-1.8.0-py3-none-any.whl" \
    "$wheels/baseline/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl" > "$output/input-sha256.txt"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$output/gpus.csv"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$source_root:/runner:ro,$plan_path:/plan.json:ro,$model_path:/model:ro,$wheels:/native:ro,$output:/output:rw" \
    bash -ec '
        if [[ -n $1 ]]; then export PATH="$1:$PATH"; fi
        shift
        overlay=$(mktemp -d)
        trap '\''rm -rf -- "$overlay"'\'' EXIT
        python3 -m zipfile -e /native/ai_dynamo-1.8.0-py3-none-any.whl "$overlay"
        python3 -m zipfile -e /native/baseline/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl "$overlay"
        python3 -B -m experiments.gb300_engine_codesign --plan /plan.json --output /output/arms \
            --model-dir /model --overlay "$overlay" "$@"
    ' bash "$python_dir" "$@"
