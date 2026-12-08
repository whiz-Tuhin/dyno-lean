#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed input directory}
image=${2:?ARM64 vLLM squashfs}
model=${3:?local DeepSeek checkpoint}
run="$stage/job-${SLURM_JOB_ID:?expected Slurm job}"
mkdir "$run"
(cd "$stage" && sha256sum --strict -c inputs.sha256) > "$run/input-check.log"
(cd "$model" && sha256sum --strict -c "$stage/checkpoint.sha256") > "$run/checkpoint-check.log"
printf '%s  %s\n' 24778905db058b63958711d4ebb4263ef8f413e7f2f93d56a8da6e1fca26134a "$image" \
    | sha256sum --strict -c - > "$run/image-check.log"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$run/gpus.csv"
runner=/bench/serve.sh
if [[ -f "$stage/dspark-crossover.enabled" ]]; then runner=/bench/dspark_crossover.sh; fi
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-mounts="$stage:/bench:ro,$model:/model:ro,$run:/output:rw" \
    --container-workdir=/output bash "$runner"
