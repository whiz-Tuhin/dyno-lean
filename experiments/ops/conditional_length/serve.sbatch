#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
r=${1:?Lyris runtime root}
stage=${2:?new sealed matched-wheel serving stage}
model=${3:-/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig}
(cd "$stage" && sha256sum --strict -c inputs.sha256)
read -r build < "$stage/build-id"
[[ $build =~ ^[0-9]+$ ]]
art="$r/work/build-$build/artifacts"
cmp "$art/same-wheel-recipe.json" "$stage/same-wheel-recipe.json"
export DYNO_LEAN_GB300_PYTHON_WHEEL="$art/ai_dynamo-1.8.0-py3-none-any.whl"
export DYNO_LEAN_GB300_RUNTIME_BUILD="$build"
export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
unset DYNO_LEAN_GB300_PROBE_DIR DYNO_LEAN_GB300_PROBE_RECEIPT DYNO_LEAN_GB300_IMAGE DYNO_LEAN_GB300_PYTHON_DIR
unset DYNO_LEAN_KV_READY_FILE DYNO_LEAN_KV_READY_FLUSH_FIFO DYNO_LEAN_KV_READY_HANDOFF
(cd "$r" && sha256sum --strict -c "$stage/runtime-inputs.sha256")
printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c -
read -r sequence < "$stage/sequence"
case "$sequence" in
  abba) order=(baseline routerOnly joint engineOnly);;
  baab) order=(routerOnly baseline engineOnly joint);;
  *) exit 2;;
esac
bash "$stage/engine.sbatch" "$r" "$stage/runner" "$stage/plan.json" "$model" \
  --base-budget 512 --engine-budget 512 --split-role-budgets --gpu-devices 0,1 --order "${order[@]}"
out="$r/codesign-${SLURM_JOB_ID:?}"
cp "$stage/plan.json" "$stage/same-wheel-recipe.json" "$stage/inputs.sha256" "$out/"
(cd "$out" && sha256sum plan.json same-wheel-recipe.json input-sha256.txt inputs.sha256 gpus.csv arms/allocation.json arms/launch-receipt.json arms/calibration/allocation.json arms/calibration/launch-receipt.json > trial.sha256)
