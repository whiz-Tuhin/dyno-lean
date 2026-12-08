#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:12:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime=${1:?Lyris runtime root}
stage=${2:?sealed receive diagnostic stage}
model=${3:-/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig}
(cd "$stage" && sha256sum --strict -c inputs.sha256)
(cd "$runtime" && sha256sum --strict -c "$stage/runtime-inputs.sha256")
printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c
unset DYNO_LEAN_GB300_IMAGE DYNO_LEAN_GB300_PYTHON_DIR
export DYNO_LEAN_GB300_PYTHON_WHEEL="$runtime/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
export DYNO_LEAN_GB300_RUNTIME_BUILD=4082306
export DYNO_LEAN_GB300_PROBE_DIR="$stage/probe"
export DYNO_LEAN_GB300_PROBE_RECEIPT=/probe/probe-receipt.json
export DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT=/probe/nixl-probe-receipt.json
export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
bash "$stage/engine.sbatch" "$runtime" "$stage/runner" "$stage/plan.json" "$model" \
  --base-budget 512 --engine-budget 1024 --gpu-devices 0,1 --split-role-budgets --order joint engineOnly routerOnly baseline
output="$runtime/codesign-${SLURM_JOB_ID:?}"
cp "$stage/plan.json" "$stage/inputs.sha256" "$stage/probe/"*receipt.json "$output/"
(cd "$output" && sha256sum plan.json inputs.sha256 input-sha256.txt gpus.csv *probe-receipt.json arms/allocation.json arms/launch-receipt.json > trial.sha256)
