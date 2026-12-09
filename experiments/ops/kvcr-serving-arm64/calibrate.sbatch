#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed calibration packet}
expected=${2:?packet manifest SHA256}
runtime=${3:?checked Rhea preflight output directory}
image_digest=${4:?checked squashfs SHA256}
model=${5:?pinned calibration checkpoint}
image="$runtime/vllm-v035-arm64.sqsh"
test "$(uname -m)" = aarch64
test "$(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1)" = "$expected"
(cd "$stage" && sha256sum --strict -c inputs.sha256)
(cd "$model" && sha256sum --strict -c weights.sha256)
cmp "$stage/weights.sha256" "$model/weights.sha256"
test "$(sha256sum "$image" | cut -d' ' -f1)" = "$image_digest"
out="$stage/calibration-${SLURM_JOB_ID:?requires Slurm allocation}"
mkdir "$out"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader > "$out/gpus.csv"
cp "$stage/inputs.sha256" "$out/inputs.sha256"
printf '%s\n' "$image_digest" > "$out/image-sha256.txt"

blackwell=/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home --container-workdir=/runner \
    --container-mounts="$stage/runner:/runner:ro,$stage/runner/toolchain/ptxas:/usr/local/cuda/bin/ptxas:ro,$stage/runner/toolchain/ptxas:$blackwell:ro,$runtime:/runtime:ro,$model:/model:ro,$out:/output:rw" bash -se <<'RUN'
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0 DYN_DISCOVERY_BACKEND=file DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_HOST_IP=127.0.0.1 DYN_EVENT_PLANE_HOST=127.0.0.1 DYN_SYSTEM_HOST=127.0.0.1
export PYTHONPATH=/runner:/runtime/overlay/stock:/runtime/overlay/common
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
export TRITON_CACHE_DIR=/output/triton-cache
unset NATS_SERVER

# The worker selects this absolute path even when given a different environment override.
cmp "$TRITON_PTXAS_PATH" /runner/toolchain/ptxas
sha256sum "$TRITON_PTXAS_PATH" > /output/ptxas.sha256
"$TRITON_PTXAS_PATH" --version > /output/ptxas-version.txt
cat > /output/ptxas-probe.ptx <<'EOF'
.version 9.4
.target sm_107a
.address_size 64
.visible .entry probe() { ret; }
EOF
"$TRITON_PTXAS_PATH" --gpu-name=sm_107a /output/ptxas-probe.ptx -o /output/ptxas-probe.cubin
test -s /output/ptxas-probe.cubin

# Verify that the compute job sees the same imported packages as the preflight.
python3 -B /runner/probe.py /runtime/packet.json stock /runtime/overlay > /output/probe.json
python3 -B /runner/triton_probe.py "$TRITON_PTXAS_PATH" > /output/triton-probe.json
cat > /output/router.yaml <<'EOF'
worker_selection:
  aggregated:
    type: kvcr
EOF

for profile in headroom steadyEviction; do
    directory="/output/$profile"
    mkdir -p "$directory/discovery" "$directory/prometheus"
    export DYN_FILE_KV="$directory/discovery" PROMETHEUS_MULTIPROC_DIR="$directory/prometheus"
    config=$(python3 - "$profile" <<'PY'
import json
import sys
from experiments.kvcr_engine_calibration import SLOTS
print(json.dumps({"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": 134217728, "self_describing_kv_events": True,
    "secondary_tiers": [{"type": "kvcr", "secondary_g2_slots": SLOTS[sys.argv[1]], "router_capabilities": ["router_hint"],
                         "control_host": "127.0.0.1", "control_ports": [17771], "control_advertise_host": "127.0.0.1",
                         "operation_timeout_ms": 5000, "abandon_timeout_ms": 10000, "enable_telemetry": True}]
}}))
PY
    )
    printf '%s\n' "$config" > "$directory/connector.json"
    (
        frontend= worker=
        stop() {
            for pid in "$worker" "$frontend"; do
                if [[ -n $pid ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
            done
            wait 2>/dev/null || true
        }
        trap stop EXIT
        setsid env DYN_SYSTEM_PORT=19021 python3 -m dynamo.frontend --router-mode kv --kv-cache-block-size 64 \
            --http-host 127.0.0.1 --http-port 19022 --router-policy-config /output/router.yaml \
            > "$directory/frontend.log" 2>&1 &
        frontend=$!
        setsid env DYN_SYSTEM_PORT=19023 KVCR_KEY_HISTORY=1 DYNO_LEAN_KVCR_HISTORY="$directory/history.log" \
            PYTHONPATH="/runner/observer:$PYTHONPATH" python3 -m dynamo.vllm --model /model \
            --tensor-parallel-size 1 --data-parallel-size 1 --block-size 64 --max-model-len 2048 \
            --enable-prefix-caching --disable-hybrid-kv-cache-manager --enforce-eager \
            --attention-backend TRITON_ATTN \
            --num-gpu-blocks-override 128 --max-num-seqs 8 --gpu-memory-utilization 0.25 \
            --kv-transfer-config "$config" --kv-events-config \
            '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20081","enable_kv_cache_events":true}' \
            > "$directory/worker.log" 2>&1 &
        worker=$!
        python3 -B -m experiments.kvcr_engine_calibration "$profile" http://127.0.0.1:19022 \
            http://127.0.0.1:19023/metrics "$directory/history.log" "$directory" "$frontend" "$worker"
        grep -E 'Using.*TRITON_ATTN.*backend|attention[[:space:]]*\|.*\|[[:space:]]*TRITON_ATTN[[:space:]]*\|' \
            "$directory/worker.log" > "$directory/backend.txt" || true
    )
done
RUN
