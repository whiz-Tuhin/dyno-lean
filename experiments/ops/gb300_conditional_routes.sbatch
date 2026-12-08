#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:12:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
runtime_root=${1:?Lyris runtime directory}
stage=${2:?sealed conditional trial stage}
sequence=${3:?abba or baab}
model=${4:-/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig}
case "$sequence" in
  abba) order=(baseline routerOnly joint engineOnly);;
  baab) order=(routerOnly baseline engineOnly joint);;
  *) exit 2;;
esac
(cd "$stage" && sha256sum --strict -c inputs.sha256)
sha256sum --strict -c "$stage/runtime-inputs.sha256"
model_sha=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["modelConfigSha256"])' "$stage/$sequence.json")
printf '%s  %s\n' "$model_sha" "$model/config.json" | sha256sum --strict -c -
unset DYNO_LEAN_GB300_PROBE_DIR DYNO_LEAN_GB300_PROBE_RECEIPT DYNO_LEAN_GB300_IMAGE DYNO_LEAN_GB300_PYTHON_DIR
unset DYNO_LEAN_KV_READY_FILE DYNO_LEAN_KV_READY_FLUSH_FIFO DYNO_LEAN_KV_READY_HANDOFF
export DYNO_LEAN_GB300_RUNTIME_BUILD=4082306
export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
bash "$stage/engine.sbatch" "$runtime_root" "$stage/runner" "$stage/$sequence.json" "$model" \
  --base-budget 512 --engine-budget 512 --split-role-budgets --gpu-devices 0,1 --order "${order[@]}"
output="$runtime_root/codesign-${SLURM_JOB_ID:?}"
cmp "$stage/runtime-inputs.sha256" "$output/input-sha256.txt"
cp "$stage/$sequence.json" "$output/plan.json"
cp "$stage/inputs.sha256" "$output/inputs.sha256"
(cd "$output" && sha256sum plan.json input-sha256.txt inputs.sha256 gpus.csv arms/allocation.json arms/launch-receipt.json > trial.sha256)
