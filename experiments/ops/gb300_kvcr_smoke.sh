#!/usr/bin/env bash
set -euo pipefail
umask 077

export DYN_DISCOVERY_BACKEND=file DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_HOST_IP=127.0.0.1 DYN_EVENT_PLANE_HOST=127.0.0.1 DYN_SYSTEM_HOST=127.0.0.1
export CUDA_VISIBLE_DEVICES=0,1 VLLM_LOGGING_LEVEL=DEBUG
export DYN_LOG="info,dynamo_backend_common::kv_publisher=debug,dynamo_scheduler=debug,dynamo_state_sync::indexer=debug"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
unset NATS_SERVER UCX_REG_NONBLOCK_MEM_TYPES UCX_IB_ODP_PREFETCH

# Reserve G2 space for the complete seed. The offloading connector owns the event format setting.
kv_transfer='{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"TieringOffloadingSpec","cpu_bytes_to_use":2000000000,"self_describing_kv_events":true,"secondary_tiers":[{"type":"kvcr","secondary_g2_slots":128,"router_capabilities":["router_hint"],"control_host":"127.0.0.1","control_ports":[17771,17772],"control_advertise_host":"127.0.0.1","operation_timeout_ms":5000,"abandon_timeout_ms":10000,"enable_telemetry":true}]}}'
# vLLM binds the wildcard endpoint. Dynamo subscribes at that port on loopback.
kv_events='{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20081","enable_kv_cache_events":true}'

cat > /output/router-policy.yaml <<'EOF'
worker_selection:
  aggregated:
    type: kvcr
    parameters:
      shared_cache_multiplier: 0.5
EOF

for arm in "$@"; do
    [[ $arm == baseline || $arm == candidate ]]
    directory="/output/$arm"
    mkdir -p "$directory/overlay" "$directory/discovery"
    python3 -m zipfile -e /native/ai_dynamo-1.8.0-py3-none-any.whl "$directory/overlay"
    python3 -m zipfile -e "/native/$arm/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl" "$directory/overlay"
    export PYTHONPATH="$directory/overlay:/inputs/kvcr-0.2.0-py3-none-any.whl"
    export DYN_FILE_KV="$directory/discovery"
    python3 - "$directory/overlay" > "$directory/import.txt" <<'PY'
import hashlib
from pathlib import Path
import sys
import dynamo._core
import vllm
core = Path(dynamo._core.__file__).resolve()
assert core.is_relative_to(Path(sys.argv[1]).resolve())
print(core)
print(hashlib.sha256(core.read_bytes()).hexdigest())
print(vllm.__version__)
PY
    (
        frontend=
        worker=
        stop() {
            for pid in "$worker" "$frontend"; do
                if [[ -n $pid ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
            done
            wait 2>/dev/null || true
        }
        trap stop EXIT
        setsid env DYN_SYSTEM_PORT=8091 python3 -m dynamo.frontend --router-mode kv \
            --http-host 127.0.0.1 --http-port 18769 --kv-cache-block-size 64 \
            --router-policy-config /output/router-policy.yaml > "$directory/frontend.log" 2>&1 &
        frontend=$!
        setsid env DYN_SYSTEM_PORT=8092 python3 -m dynamo.vllm --model /model --tensor-parallel-size 1 \
            --data-parallel-size 2 --block-size 64 --max-model-len 4096 --enable-prefix-caching \
            --disable-hybrid-kv-cache-manager --enforce-eager --gpu-memory-utilization 0.35 \
            --kv-transfer-config "$kv_transfer" --kv-events-config "$kv_events" > "$directory/worker.log" 2>&1 &
        worker=$!
        python3 -B /probe/kvcr_smoke.py --base-url http://127.0.0.1:18769 \
            --metrics-url http://127.0.0.1:8092/metrics --output "$directory" \
            --serving-pid "$frontend" --serving-pid "$worker" --source-event-port 20081
        grep -E 'kvcr_(transfer_blocks|transfer_bytes|duration_seconds)|kv_offload_tiering_read_bytes' \
            "$directory/worker.log" > "$directory/transfer-metrics.txt" || true
    )
done
