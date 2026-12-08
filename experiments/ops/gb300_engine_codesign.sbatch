#!/usr/bin/env bash
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime work directory}
source_root=${2:?shared path to the experiment source}
plan_path=${3:?shared path to the sealed plan}
model_path=${4:?shared path to the local model directory}
shift 4

image=${DYNO_LEAN_GB300_IMAGE:-"$runtime_root/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"}
python_dir=${DYNO_LEAN_GB300_PYTHON_DIR:-}
wheels="$runtime_root/work/build-4079104/artifacts"
python_wheel=${DYNO_LEAN_GB300_PYTHON_WHEEL:-"$wheels/ai_dynamo-1.8.0-py3-none-any.whl"}
runtime_name=ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl
runtime_wheel="$wheels/baseline/$runtime_name"
if [[ -n ${DYNO_LEAN_GB300_RUNTIME_BUILD:-} ]]; then
    [[ $DYNO_LEAN_GB300_RUNTIME_BUILD =~ ^[0-9]+$ ]]
    runtime_wheel="$runtime_root/work/build-$DYNO_LEAN_GB300_RUNTIME_BUILD/artifacts/$runtime_name"
fi
if [[ -n ${DYNO_LEAN_GB300_INPUT_MANIFEST:-} ]]; then
    (cd "$(dirname "$DYNO_LEAN_GB300_INPUT_MANIFEST")" && sha256sum --strict -c "$(basename "$DYNO_LEAN_GB300_INPUT_MANIFEST")")
fi
output="$runtime_root/codesign-${SLURM_JOB_ID:?expected a Slurm allocation}"
mkdir "$output"
sha256sum "$image" "$python_wheel" "$runtime_wheel" > "$output/input-sha256.txt"
mounts="$source_root:/runner:ro,$plan_path:/plan.json:ro,$model_path:/model:ro,$python_wheel:/package.whl:ro,$runtime_wheel:/runtime.whl:ro,$output:/output:rw"
if [[ -n ${DYNO_LEAN_GB300_PROBE_DIR:-} ]]; then
    probe=$DYNO_LEAN_GB300_PROBE_DIR
    vllm=/usr/local/lib/python3.12/dist-packages/vllm
    sha256sum "$probe/async_llm.py" "$probe/scheduler.py" >> "$output/input-sha256.txt"
    mounts+=",$probe/async_llm.py:$vllm/v1/engine/async_llm.py:ro,$probe/scheduler.py:$vllm/v1/core/sched/scheduler.py:ro"
    if [[ -n ${DYNO_LEAN_GB300_NIXL_PROBE_RECEIPT:-} ]]; then
        sha256sum "$probe/base_worker.py" >> "$output/input-sha256.txt"
        mounts+=",$probe:/probe:ro,$probe/base_worker.py:$vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:ro"
        if [[ -f $probe/core.py ]]; then
            sha256sum "$probe/core.py" >> "$output/input-sha256.txt"
            mounts+=",$probe/core.py:$vllm/v1/engine/core.py:ro"
        fi
    fi
fi
if [[ -n ${DYNO_LEAN_GB300_EARLY_RECEIVE_CORE:-} ]]; then
    test -z "${DYNO_LEAN_GB300_PROBE_DIR:-}"
    sha256sum "$DYNO_LEAN_GB300_EARLY_RECEIVE_CORE" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_EARLY_RECEIVE_CORE:/usr/local/lib/python3.12/dist-packages/vllm/v1/engine/core.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER:-} ]]; then
    test -n "${DYNO_LEAN_GB300_EARLY_RECEIVE_CORE:-}"
    sha256sum "$DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER:/usr/local/lib/python3.12/dist-packages/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_FORWARD_RUNNER:-} ]]; then
    test -n "${DYNO_LEAN_GB300_PASSIVE_HANDOFF_WORKER:-}"
    sha256sum "$DYNO_LEAN_GB300_FORWARD_RUNNER" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_FORWARD_RUNNER:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_GRAPH_RUNNER:-} ]]; then
    test -n "${DYNO_LEAN_GB300_EARLY_RECEIVE_CORE:-}"
    test -z "${DYNO_LEAN_GB300_FORWARD_RUNNER:-}"
    sha256sum "$DYNO_LEAN_GB300_GRAPH_RUNNER" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_GRAPH_RUNNER:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_runner.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_GRAPH_MODEL_STATE:-} ]]; then
    test -n "${DYNO_LEAN_GB300_GRAPH_RUNNER:-}"
    sha256sum "$DYNO_LEAN_GB300_GRAPH_MODEL_STATE" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_GRAPH_MODEL_STATE:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/model_states/default.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_GRAPH_SCHEDULER:-} ]]; then
    test -n "${DYNO_LEAN_GB300_GRAPH_MODEL_STATE:-}"
    test -z "${DYNO_LEAN_GB300_PROBE_DIR:-}"
    sha256sum "$DYNO_LEAN_GB300_GRAPH_SCHEDULER" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_GRAPH_SCHEDULER:/usr/local/lib/python3.12/dist-packages/vllm/v1/core/sched/scheduler.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_FIRST_OUTPUT:-} ]]; then
    test -n "${DYNO_LEAN_GB300_FORWARD_RUNNER:-}"
    sha256sum "$DYNO_LEAN_GB300_FIRST_OUTPUT" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_FIRST_OUTPUT:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/async_utils.py:ro"
fi
if [[ -n ${DYNO_LEAN_GB300_GRAPH_TOKEN_OUTPUT:-} ]]; then
    test -n "${DYNO_LEAN_GB300_GRAPH_RUNNER:-}"
    test -z "${DYNO_LEAN_GB300_FIRST_OUTPUT:-}"
    sha256sum "$DYNO_LEAN_GB300_GRAPH_TOKEN_OUTPUT" >> "$output/input-sha256.txt"
    mounts+=",$DYNO_LEAN_GB300_GRAPH_TOKEN_OUTPUT:/usr/local/lib/python3.12/dist-packages/vllm/v1/worker/gpu/async_utils.py:ro"
fi
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$output/gpus.csv"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$mounts" \
    bash -ec '
        if [[ -n $1 ]]; then export PATH="$1:$PATH"; fi
        shift
        overlay=$(mktemp -d)
        trap '\''rm -rf -- "$overlay"'\'' EXIT
        python3 -m zipfile -e /package.whl "$overlay"
        python3 -m zipfile -e /runtime.whl "$overlay"
        python3 -B -m experiments.gb300_engine_codesign --plan /plan.json --output /output/arms \
            --model-dir /model --overlay "$overlay" "$@"
    ' bash "$python_dir" "$@"
