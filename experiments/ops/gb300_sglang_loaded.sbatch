#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --exclusive
#SBATCH --time=00:08:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime work directory}
stage=${2:?sealed staged source directory}
model=${3:-/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig}
unset DYNO_LEAN_GB300_PROBE_DIR DYNO_LEAN_GB300_PROBE_RECEIPT DYNO_LEAN_GB300_RUNTIME_BUILD
(cd "$stage" && sha256sum --strict -c inputs.sha256)
sha256sum --strict -c "$stage/runtime-inputs.sha256"
printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c -
export DYNO_LEAN_GB300_IMAGE=/lustre/fsw/coreai_comparch_aarwlt/tkhare/mlperf/images/dynamo-sglang-20260918-dyn20261009-pr15722-ft033.sqsh
export DYNO_LEAN_GB300_PYTHON_DIR=/opt/sglang/bin
exec bash "$stage/engine.sbatch" "$runtime_root" "$stage/runner" "$stage/plan.json" "$model" \
  --base-budget 128 --engine-budget 512 --sglang-prefill-tokens 512 --queue-threshold-tokens 768 \
  --gpu-devices 0,1 --order baseline engineOnly joint routerOnly
