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

python3 - <<'PY' > "$output/versions.txt"
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path

for package in ('ai-dynamo', 'ai-dynamo-runtime', 'vllm'):
    print(package, version(package), flush=True)
assert version('ai-dynamo') == '1.7.0.dev20261112'
assert version('ai-dynamo-runtime') == '1.7.0.dev20261112'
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
if [[ -f /bench/residency.enabled ]]; then
    # The pinned vLLM PUB binds IPC but connects to a literal TCP loopback address.
    # All workers, the Dynamo relay and the tap share this private container directory.
    export DYN_LEAN_KV_SOCKET_DIR="$overlay/kv-events"
    mkdir "$DYN_LEAN_KV_SOCKET_DIR"
    frontend_kv=(--router-kv-events --kv-cache-block-size 128)
    worker_kv=(--kv-events)
    driver=/bench/residency.py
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
