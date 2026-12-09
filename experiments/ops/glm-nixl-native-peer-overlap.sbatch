#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed private stage}
image=${2:?pinned TensorRT-LLM OCI image}
manifest=${3:?input manifest SHA-256}
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$out/input-check.txt"
cp "$stage/inputs.sha256" "$out/"
nvidia-smi --query-gpu=index,name,uuid,compute_cap,driver_version --format=csv > "$out/gpus.csv"
extra=()
result=native-peer-overlap
if test -d "$stage/overlay"; then
  extra=(--pool-overlay /input/overlay)
  result=native-pool-overlap
fi
srun --mpi=none --nodes=1 --ntasks=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$out:/output:rw" --container-workdir=/input \
  python3 -B -m experiments.glm_nixl_native_peer_overlap --mover /input/nixl.py \
    "${extra[@]}" --output "/output/$result.json" > "$out/$result.log" 2>&1
