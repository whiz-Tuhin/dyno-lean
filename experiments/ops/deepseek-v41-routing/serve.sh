#!/usr/bin/env bash
set -euo pipefail
umask 077

output=${DYN_LEAN_OUTPUT_DIR:-/output}
overlay=$(mktemp -d)
processes=()
cleanup() {
    local status=$?
    trap - EXIT
    for pid in "${processes[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    for pid in "${processes[@]}"; do wait "$pid" 2>/dev/null || true; done
    rm -rf -- "$overlay"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for wheel in /bench/wheels/*.whl; do python3 -m zipfile -e "$wheel" "$overlay"; done
export PYTHONPATH="$overlay" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DYN_DISCOVERY_BACKEND=file DYN_FILE_KV="$output/dyn-file-kv" DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_TOKENIZER=fastokens DYN_TOKENIZER_CACHE=1 DYN_TOKENIZER_CACHE_BYTES=8000000000
export VLLM_ENGINE_READY_TIMEOUT_S=2100 VLLM_HTTP_TIMEOUT_KEEP_ALIVE=3600
export DYN_ROUTER_TEMPERATURE=0 DYN_LOG=info
unset DYN_ROUTER_QUEUE_THRESHOLD
unset DYN_LEAN_AFFINITY_PROFILE DYN_LEAN_AFFINITY_STACK_ID

export DYN_LEAN_EXPECTED_DYNAMO=1.7.0.dev20261112
if [[ -f /bench/affinity-calibration-plan.json || -f /bench/affinity-profile.json ]]; then
    if [[ -v DYN_LEAN_DSPARK_OFF_INDEX ]]; then [[ -z "$DYN_LEAN_DSPARK_OFF_INDEX" ]]; fi
    DYN_LEAN_EXPECTED_DYNAMO=$(< /bench/dynamo-version.txt)
    DYN_LEAN_AFFINITY_STACK_ID=$(
        (
            cd /bench
            printf '%s\n' '24778905db058b63958711d4ebb4263ef8f413e7f2f93d56a8da6e1fca26134a'
            sha256sum checkpoint.sha256 worker-args.json dynamo-version.txt wheels/*.whl
        ) | sha256sum | cut -d ' ' -f 1
    )
    export DYN_LEAN_AFFINITY_STACK_ID
fi

python3 - <<'PY' > "$output/versions.txt"
from importlib.metadata import version
from importlib.util import find_spec
from os import environ
from pathlib import Path
from runpy import run_path

for package in ('ai-dynamo', 'ai-dynamo-runtime', 'vllm'):
    print(package, version(package), flush=True)
assert version('ai-dynamo') == environ['DYN_LEAN_EXPECTED_DYNAMO']
assert version('ai-dynamo-runtime') == environ['DYN_LEAN_EXPECTED_DYNAMO']
engine_version = run_path(str(Path(find_spec('vllm').origin).with_name('_version.py')))['__version__']
print('vllm source', engine_version, flush=True)
assert engine_version == '0.34.0rc1.dev206+gf5d93296c.d20261111'
PY

visible=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
IFS=, read -r -a gpu_ids <<< "$visible"
[[ ${#gpu_ids[@]} == 4 ]]

frontend_kv=(--no-router-kv-events)
worker_kv=()
driver=/bench/probe.py
if [[ -f /bench/residency.enabled || -f /bench/affinity-calibration-plan.json || -f /bench/affinity-profile.json ]]; then
    # The pinned vLLM PUB binds IPC but connects to a literal TCP loopback address.
    # All workers, the Dynamo relay and the tap share this private container directory.
    export DYN_LEAN_KV_SOCKET_DIR="$overlay/kv-events"
    mkdir "$DYN_LEAN_KV_SOCKET_DIR"
    frontend_kv=(--router-kv-events --kv-cache-block-size 128)
    worker_kv=(--kv-events)
    driver=/bench/residency.py
    if [[ -f /bench/affinity-calibration-plan.json ]]; then
        [[ ! -f /bench/affinity-profile.json ]]
        unset DYN_LEAN_AFFINITY_PROFILE
        driver=/bench/affinity_calibration.py
    elif [[ -f /bench/affinity-profile.json ]]; then
        export DYN_LEAN_AFFINITY_PROFILE=/bench/affinity-profile.json
        driver=/bench/probe.py
    fi
elif [[ -f /bench/pressure.enabled ]]; then
    driver=/bench/calibrate_pressure.py
elif [[ -f /bench/quality.enabled ]]; then
    driver=/bench/quality_controls.py
fi
python3 -m dynamo.frontend --http-host 127.0.0.1 --http-port 8000 --router-mode kv \
    "${frontend_kv[@]}" --router-session-affinity-ttl-secs 14400 \
    > "$output/frontend.log" 2>&1 &
processes+=("$!")
for worker in 0 1; do
    mkdir "$output/metrics-$worker"
    worker_args=("${worker_kv[@]}")
    visible_worker="${gpu_ids[2 * worker]},${gpu_ids[2 * worker + 1]}"
    if [[ -n ${DYN_LEAN_DSPARK_OFF_INDEX:-} ]]; then
        nvidia-smi --id="$visible_worker" --query-gpu=uuid --format=csv,noheader > "$output/worker-$worker-gpus.txt"
        if [[ $DYN_LEAN_DSPARK_OFF_INDEX == "$worker" ]]; then worker_args+=(--no-dspark); fi
    fi
    CUDA_VISIBLE_DEVICES="$visible_worker" \
        DYN_SYSTEM_PORT="$((8081 + worker))" PROMETHEUS_MULTIPROC_DIR="$output/metrics-$worker" \
        python3 /bench/probe.py --worker "$worker" "${worker_args[@]}" > "$output/worker-$worker.log" 2>&1 &
    processes+=("$!")
done
python3 "$driver" "${processes[@]}"
if [[ -f /bench/affinity-profile.json ]]; then
    grep -Fq -- 'Dyno-Lean affinity profile loaded' "$output/frontend.log"
fi
