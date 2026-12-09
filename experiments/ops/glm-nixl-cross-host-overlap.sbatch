#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed private stage}
image=${2:?pinned TensorRT-LLM OCI image}
manifest=${3:?input manifest SHA-256}
transport=${4:-rdma}
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 3
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
cleanup() {
  rm -f -- "$out"/rank-{0,1,2}.{json,part}
}
trap cleanup EXIT
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$out/input-check.txt"
cp "$stage/inputs.sha256" "$out/"
nvidia-smi --query-gpu=index,name,uuid,compute_cap,driver_version --format=csv > "$out/gpus.csv"
case "$transport" in
  rdma) export UCX_TLS=rc,cuda_copy,cuda_ipc,self,sm ;;
  tcp) export UCX_TLS=tcp,cuda_copy,cuda_ipc,self,sm ;;
  *) exit 2 ;;
esac
export UCX_NET_DEVICES=all
srun --mpi=none --nodes=3 --ntasks=3 --ntasks-per-node=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$out:/output:rw" --container-workdir=/input \
  python3 -B -m experiments.glm_nixl_cross_host_overlap --mover /input/nixl.py \
    --directory /output --transport "$transport" > "$out/native-cross-host-overlap.log" 2>&1
