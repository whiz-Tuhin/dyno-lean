#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?sealed private stage}
manifest=${2:?stage manifest digest}
image=/lustre/share/coreai_mlperf_inference/bofengl_agentperf_kit_20261016/containers/centml-vllm-dsv41line-v3283272b5-d06ac0f988.sqsh
model=/lustre/share/coreai_dlalgo_ci/artifacts/model/deepseek-ai_deepseek-v4.1-flash/hf/hf-dba1be0_orig
hf=/lustre/fsw/coreai_comparch_aarwlt/itabrizian/hf_cache
prep=/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-rubin-agentx-v1-e47bd9ab5d162e99
prep_job="$prep/job-1502699"
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
printf 'input-verification\n' > "$out/phase.txt"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum -c && sha256sum -c inputs.sha256) > "$out/input-check.txt"
(cd "$prep" && printf '%s  inputs.sha256\n' e47bd9ab5d162e994d4fb5df94725de04149be6bb61ea3bb5045284c8a32000f | sha256sum -c && sha256sum -c --quiet inputs.sha256) > "$out/prep-check.txt"
(cd "$prep_job" && printf '%s  %s\n' \
  f872323f25ff4e3cbdbf7709e20a3441efcc6136e8822628cf81729c43f4d5c9 requirements-runtime.txt \
  0835c0db88bffc678d0e80d2dfe18b7b85643b1f38632b596ca4aa4173b2c4ee preflight.json \
  eebfd3949ca311724cc2d85057866d99f64b327fb0bb70fc7698bb680e60daa4 wheels/crick-0.0.8-cp312-cp312-linux_aarch64.whl | sha256sum -c) >> "$out/prep-check.txt"
printf '%s  %s\n' "$(cat "$stage/image.sha256")" "$image" | sha256sum --strict -c > "$out/image-check.txt"
nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version,memory.total --format=csv > "$out/gpus.csv"
test "$(wc -l < "$out/gpus.csv")" = 5
export STARTUP_TIMEOUT_SECS=1320 REQUEST_TIMEOUT_SECS=45
printf 'engine-start\n' > "$out/phase.txt"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
  --container-workdir=/runner --container-env=STARTUP_TIMEOUT_SECS,REQUEST_TIMEOUT_SECS \
  --container-mounts="$stage/runner:/runner:ro,$stage:/qualify:ro,$model:/model:ro,$hf:/hf:ro,$prep:/prep:ro,$prep_job:/prep-job:ro,$out:/output:rw" \
  bash /runner/serve.sh agentx-qualification
printf 'qualification-verification\n' > "$out/phase.txt"
/usr/bin/python3 "$stage/verify.py" "$stage" "$out" "$SLURM_JOB_ID"
printf 'checked\n' > "$out/phase.txt"
