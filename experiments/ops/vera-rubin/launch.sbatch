#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?private Lustre staging directory}
image=${2:?Vera Rubin image path}
model=${3:?DeepSeek V4.1 Flash checkpoint}
profile=${4:-smoke}
case "$profile" in smoke|long-context) ;; *) echo "unknown serving profile: $profile" >&2; exit 2 ;; esac
test "$(uname -m)" = aarch64
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && sha256sum -c inputs.sha256)
(cd "$model" && printf '%s  %s\n' \
  8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879 config.json \
  74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8 model.safetensors.index.json | sha256sum -c | tee "$out/model-check.txt")
test "$(stat -c %s "$image")" = 14643625984
if [[ "$profile" == long-context ]]; then
  read -r image_sha < "$stage/image.sha256"
  [[ "$image_sha" =~ ^[a-f0-9]{64}$ ]]
  printf '%s  %s\n' "$image_sha" "$image" | sha256sum --strict -c - | tee "$out/image-check.txt"
fi
nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version,memory.total --format=csv > "$out/gpus.csv"
printf '%s\n' "$profile" > "$out/profile.txt"
printf '%s\n' "$image" > "$out/image.txt"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
  --container-workdir=/runner \
  --container-mounts="$stage/runner:/runner:ro,$model:/model:ro,$out:/output:rw" \
  bash /runner/serve.sh "$profile"
