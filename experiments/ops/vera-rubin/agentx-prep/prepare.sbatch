#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?content-addressed private Lustre packet}
manifest=${2:?SHA-256 of inputs.sha256}
hf=/lustre/fsw/coreai_comparch_aarwlt/itabrizian/hf_cache
model=/lustre/share/coreai_dlalgo_ci/artifacts/model/deepseek-ai_deepseek-v4.1-flash/hf/hf-dba1be0_orig
image=/lustre/share/coreai_mlperf_inference/bofengl_agentperf_kit_20261016/containers/centml-vllm-dsv41line-v3283272b5-d06ac0f988.sqsh
image_sha=129e810e29106f3466ccbaab3f5820f7f43d1e36303ed56a5813a0cfa5042caf
out="$stage/job-${SLURM_JOB_ID:?}"
test "$(uname -m)" = aarch64
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum -c && sha256sum -c inputs.sha256) > "$out/input-check.txt"
printf '%s  %s\n' "$image_sha" "$image" | sha256sum -c > "$out/image-check.txt"
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
  --container-workdir=/output --container-env=CUDA_VISIBLE_DEVICES,NVIDIA_VISIBLE_DEVICES \
  --container-mounts="$stage:/packet:ro,$hf:/hf:ro,$model:/model:ro,$out:/output:rw" \
  bash /packet/prepare-arm.sh > "$out/prepare.log" 2>&1
