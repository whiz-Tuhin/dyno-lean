#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime root}
stage=${2:?sealed stock reference stability bundle}
model=${3:?qualified shared Qwen3-0.6B checkpoint}
image='nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime@sha256:46e8aff664e29cb42d302f557188cba25c2adf69db46671c605424c65bcbeb30'
output="$runtime_root/trtllm-stock-reference-${SLURM_JOB_ID:?expected one Slurm allocation}"

[[ $# -eq 3 ]]
(cd "$stage" && sha256sum --strict -c inputs.sha256)
printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c -
mkdir "$output"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$stage/runner:/runner:ro,$stage:/stage:ro,$model:/model:ro,$output:/output:rw" \
    env PYTHONPATH=/runner python3 -B /stage/stock_replay.py
