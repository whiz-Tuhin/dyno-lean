#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:16:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime=${1:?Lyris runtime root}
stage=${2:?sealed early-receive stage}
model=${3:-/lustre/share/coreai_dlalgo_ci/artifacts/model/qwen_qwen3-0.6b/hf/hf-c1899de_orig}
(cd "$stage" && sha256sum --strict -c inputs.sha256)
(cd "$runtime" && sha256sum --strict -c "$stage/runtime-inputs.sha256")
model_receipt=
if [[ -f "$stage/model-metadata.sha256" ]]; then
    (cd "$model" && sha256sum --strict -c "$stage/model-metadata.sha256")
    if [[ -f "$stage/model-inputs-expected.sha256" ]]; then
        model_receipt="$stage/model-inputs-expected.sha256"
        (cd "$model" && sha256sum --strict -c "$model_receipt")
    else
        model_receipt=$(mktemp)
        trap 'rm -f -- "$model_receipt"' EXIT
        (cd "$model" && sha256sum config.json tokenizer.json model.safetensors.index.json model-*.safetensors) > "$model_receipt"
    fi
else
    printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c
fi
unset DYNO_LEAN_GB300_IMAGE DYNO_LEAN_GB300_PYTHON_DIR DYNO_LEAN_GB300_PROBE_DIR
unset DYNO_LEAN_GB300_PROBE_RECEIPT DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT
export DYNO_LEAN_GB300_PYTHON_WHEEL="$runtime/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
export DYNO_LEAN_GB300_RUNTIME_BUILD=4082306
export DYNO_LEAN_GB300_EARLY_RECEIVE_CORE="$stage/core.py"
unset DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER DYNO_LEAN_GB300_FORWARD_RUNNER DYNO_LEAN_GB300_FIRST_OUTPUT DYNO_LEAN_GB300_GRAPH_RUNNER
unset DYNO_LEAN_GB300_GRAPH_MODEL_STATE
unset DYNO_LEAN_GB300_GRAPH_SCHEDULER
unset DYNO_LEAN_GB300_GRAPH_TOKEN_OUTPUT
if [[ -f "$stage/base_worker.py" ]]; then
    export DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER="$stage/base_worker.py"
fi
if [[ -f "$stage/model_runner.py" ]]; then
    export DYNO_LEAN_GB300_FORWARD_RUNNER="$stage/model_runner.py"
fi
if [[ -f "$stage/graph_model_runner.py" ]]; then
    export DYNO_LEAN_GB300_GRAPH_RUNNER="$stage/graph_model_runner.py"
fi
if [[ -f "$stage/graph_model_state.py" ]]; then
    export DYNO_LEAN_GB300_GRAPH_MODEL_STATE="$stage/graph_model_state.py"
fi
if [[ -f "$stage/graph_scheduler.py" ]]; then
    export DYNO_LEAN_GB300_GRAPH_SCHEDULER="$stage/graph_scheduler.py"
fi
if [[ -f "$stage/async_utils.py" ]]; then
    export DYNO_LEAN_GB300_FIRST_OUTPUT="$stage/async_utils.py"
fi
if [[ -f "$stage/token_async_utils.py" ]]; then
    export DYNO_LEAN_GB300_GRAPH_TOKEN_OUTPUT="$stage/token_async_utils.py"
fi
export DYNO_LEAN_GB300_INPUT_MANIFEST="$stage/inputs.sha256"
mapfile -t order < "$stage/order.txt"
bash "$stage/engine.sbatch" "$runtime" "$stage/runner" "$stage/plan.json" "$model" \
  --base-budget 512 --engine-budget 512 --gpu-devices 0,1 --split-role-budgets --order "${order[@]}"
output="$runtime/codesign-${SLURM_JOB_ID:?}"
cp "$stage/plan.json" "$stage/inputs.sha256" "$output/"
extra=()
if [[ -n "$model_receipt" ]]; then
    cp "$model_receipt" "$output/model-inputs.sha256"
    extra+=(model-inputs.sha256)
fi
(cd "$output" && sha256sum plan.json inputs.sha256 input-sha256.txt gpus.csv arms/allocation.json arms/launch-receipt.json "${extra[@]}" > trial.sha256)
