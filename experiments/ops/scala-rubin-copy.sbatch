#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed stage directory}
manifest_digest=${2:?input manifest SHA-256}
image=${3:?pinned ARM64 SquashFS image}
image_digest=${4:?image SHA-256}

[[ $stage == /* && $image == /*.sqsh && $manifest_digest =~ ^[a-f0-9]{64}$ && $image_digest =~ ^[a-f0-9]{64}$ ]]
[[ ${SLURM_JOB_NUM_NODES:?} == 1 && $(uname -m) == aarch64 ]]
dir="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$dir"
(
    cd "$stage"
    printf '%s  inputs.sha256\n' "$manifest_digest" | sha256sum --strict --check -
    sha256sum --strict --check inputs.sha256
    printf '%s  %s\n' "$image_digest" "$image" | sha256sum --strict --check -
) > "$dir/input-check.txt"
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,clocks.mem --format=csv,noheader > "$dir/gpus.csv"
awk '/Rubin|VR200/ {rubin++} END {exit !(NR == 4 && rubin == 4)}' "$dir/gpus.csv"
srun --ntasks=1 --container-image="$image" --container-mounts="$stage:$stage" --no-container-mount-home \
    env HOSTMEM=thp SIZE_GIB=4 REPEATS=3 python3 -B "$stage/scala_rubin_copy.py" \
    > "$dir/copy.jsonl" 2> "$dir/copy.log"
(cd "$dir" && sha256sum copy.jsonl gpus.csv > results.sha256)
