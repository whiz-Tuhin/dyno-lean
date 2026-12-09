#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?sealed private stage}
image=${2:?pinned Rubin image}
model=${3:?pinned DeepSeek V4.1 Flash checkpoint}
manifest=${4:?sealed input manifest SHA-256}
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - && sha256sum --strict -c inputs.sha256) > "$out/input-check.txt"
read -r image_sha < "$stage/image.sha256"
test "$(stat -c %s "$image")" = 14643625984
printf '%s  %s\n' "$image_sha" "$image" | sha256sum --strict -c - > "$out/image-check.txt"
(cd "$model" && printf '%s  %s\n' \
  8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879 config.json \
  74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8 model.safetensors.index.json | sha256sum --strict -c -) > "$out/model-check.txt"
cp "$stage/inputs.sha256" "$stage/runner/diagnostic.json" "$out/"
nvidia-smi --query-gpu=name,uuid,compute_cap,driver_version,memory.total --format=csv > "$out/gpus.csv"
arm_rows=$(python3 -B -c '
import json, sys
with open(sys.argv[1]) as stream:
    plan = json.load(stream)
for arm in plan["order"]:
    print(arm, plan.get("armBudgets", {}).get(arm, plan["budget"]))
' "$stage/runner/diagnostic.json")
while read -r mode budget; do
  arm="$out/$mode"
  mkdir "$arm"
  mounts="$stage/runner:/runner:ro,$model:/model:ro,$arm:/output:rw"
  mounts="$mounts,$stage/runner/scheduler-$mode.py:/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py:ro"
  srun --nodes=1 --ntasks=1 --mpi=none --input=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner --container-mounts="$mounts" bash -c '
      export RUBIN_DIAG_MODE="$1" OUTPUT_DIR=/output PYTHONPATH="/runner${PYTHONPATH:+:$PYTHONPATH}"
      tmp=$(mktemp -d /dev/shm/rubin-fixed-seed.XXXXXXXX)
      export RUBIN_SCHEDULE_SOCKET="$tmp/sock"
      trap '\''rm -f -- "$tmp/sock"; rmdir -- "$tmp"'\'' EXIT
      bash /runner/serve.sh "$2"
    ' bash "$mode" "$budget"
  python3 -B "$stage/check.py" "$stage" "$out" "$mode"
done <<< "$arm_rows"
