#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed calibration packet}
expected=${2:?packet manifest SHA256}
runtime=${3:?checked Rhea preflight output directory}
image_digest=${4:?checked squashfs SHA256}
model=${5:?pinned calibration checkpoint}
mode=${6:-calibration}
case "$mode" in calibration|abba|baab|returning|selective|g3-returning|g3-loaded|g3-loaded-batch-invariant|g3-loaded-batch-invariant-32|g3-loaded-batch-invariant-192|g3-loaded-native-policy|loaded-32|loaded-96|capacity-96|capacity-trace-96|retry-32|retry-96|output-isolation) ;; *) exit 2 ;; esac
image="$runtime/vllm-v035-arm64.sqsh"
test "$(uname -m)" = aarch64
test "$(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1)" = "$expected"
(cd "$stage" && sha256sum --strict -c inputs.sha256)
(cd "$model" && sha256sum --strict -c weights.sha256)
cmp "$stage/weights.sha256" "$model/weights.sha256"
test "$(sha256sum "$image" | cut -d' ' -f1)" = "$image_digest"
out="$stage/$mode-${SLURM_JOB_ID:?requires Slurm allocation}"
mkdir "$out"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader > "$out/gpus.csv"
cp "$stage/inputs.sha256" "$out/inputs.sha256"
printf '%s\n' "$image_digest" > "$out/image-sha256.txt"

blackwell=/usr/local/lib/python3.14/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home --container-workdir=/runner \
    --container-mounts="$stage:/stage:ro,$stage/runner:/runner:ro,$stage/runner/toolchain/ptxas:/usr/local/cuda/bin/ptxas:ro,$stage/runner/toolchain/ptxas:$blackwell:ro,$runtime:/runtime:ro,$model:/model:ro,$out:/output:rw" bash -se -- "$mode" <<'RUN'
set -euo pipefail
mode=$1
batch_invariant=0
g3_offer_rate=96
native_read_policy=0
case "$mode" in
    g3-loaded-native-policy)
        g3_offer_rate=192
        batch_invariant=1
        native_read_policy=1
        mode=g3-loaded
        ;;
    g3-loaded-batch-invariant-32|g3-loaded-batch-invariant-192)
        g3_offer_rate=${mode##*-}
        batch_invariant=1
        mode=g3-loaded
        ;;
    g3-loaded-batch-invariant)
        batch_invariant=1
        mode=g3-loaded
        ;;
esac
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0 DYN_DISCOVERY_BACKEND=file DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_HOST_IP=127.0.0.1 DYN_EVENT_PLANE_HOST=127.0.0.1 DYN_SYSTEM_HOST=127.0.0.1
export PYTHONPATH=/runner:/runtime/overlay/stock:/runtime/overlay/common
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export TRITON_PTXAS_BLACKWELL_PATH="$TRITON_PTXAS_PATH"
export TRITON_CACHE_DIR=/output/triton-cache
unset NATS_SERVER
if [[ $mode == g3-loaded ]]; then
    export VLLM_BATCH_INVARIANT=$batch_invariant
fi
if [[ $mode == g3-* ]]; then
    export UCX_TLS=self,tcp,cuda_copy UCX_NET_DEVICES=lo
    findmnt -J -T /output -o SOURCE,TARGET,FSTYPE > /output/storage.json
    python3 -B - "$mode" "$g3_offer_rate" <<'PY'
from inspect import signature
import sys
from experiments.kvcr_g3_returning_turn import snapshot
from experiments.live_http_ab import offered_load

if "slots" not in signature(snapshot).parameters:
    raise RuntimeError("The packet contains the old returning-turn snapshot helper")
if sys.argv[1] == "g3-loaded":
    from experiments.kvcr_g3_loaded import RATES

    rate = int(sys.argv[2])
    if rate not in RATES:
        raise RuntimeError("The packet does not support the assigned offer rate")
    signature(offered_load).bind(0, [], 1, rate, token_digests=True, capture_token_ids=True)
PY
fi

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
if [[ $batch_invariant == 1 ]]; then
    python3 -B - <<'PY' > /output/batch-invariant.json
import json
from vllm import envs
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

enabled = envs.VLLM_BATCH_INVARIANT is True
supported = TritonAttentionBackend.supports_batch_invariance()
if not (enabled and supported):
    raise RuntimeError("Pinned vLLM did not enable batch invariance with Triton attention")
print(json.dumps({"enabled": enabled, "attentionBackend": TritonAttentionBackend.get_name(),
                  "backendSupportsBatchInvariance": supported}))
PY
fi
cat > /output/router.yaml <<'EOF'
worker_selection:
  aggregated:
    type: kvcr
EOF

if [[ $mode != calibration ]]; then
    python3 - "$mode" <<'PY'
import json
import sys
from pathlib import Path
receipt = json.loads(Path('/stage/qualified-calibration.json').read_bytes())
assert receipt['kind'] == 'kvcr-engine-calibration' and receipt['qualified'] is True
assert receipt['attentionBackend'] == 'TRITON_ATTN'
assert receipt['imageSha256'] == Path('/output/image-sha256.txt').read_text().strip()
if sys.argv[1] == 'selective' or sys.argv[1].startswith(('loaded-', 'capacity-', 'retry-')):
    returning = json.loads(Path('/stage/qualified-returning.json').read_bytes())
    assert returning['kind'] == 'kvcr-returning-turn' and returning['leanVerdict']['status'] == 'accepted'
    assert returning['runtimeJobId'] == receipt['runtimeJobId']
if sys.argv[1].startswith(('loaded-', 'capacity-', 'retry-')):
    selective = json.loads(Path('/stage/qualified-selective.json').read_bytes())
    assert selective['kind'] == 'kvcr-selective-restore' and selective['leanVerdict']['status'] == 'accepted'
    assert selective['runtimeJobId'] == receipt['runtimeJobId']
if sys.argv[1] == 'output-isolation':
    trace = json.loads(Path('/stage/qualified-promotion-trace.json').read_bytes())
    assert trace['kind'] == 'kvcr-loaded-promotion-trace' and trace['slurmJobId'] == '270223'
    assert len(trace['rounds']) == 6 and all(arm['leanVerdict']['status'] == 'accepted' for arm in trace['rounds'])
if sys.argv[1] == 'g3-loaded':
    disk = json.loads(Path('/stage/qualified-g3-returning.json').read_bytes())
    assert disk['kind'] == 'kvcr-g3-returning-turn' and disk['leanVerdict']['status'] == 'accepted'
    assert disk['runtimeJobId'] == receipt['runtimeJobId']
PY
fi

if [[ $mode == calibration ]]; then
    rounds=(headroom:stock steadyEviction:stock)
elif [[ $mode == returning ]]; then
    rounds=(cold-1:stock restore-2:stock restore-3:stock cold-4:stock)
elif [[ $mode == selective ]]; then
    rounds=(control-1:stock selective-2:stock selective-3:stock control-4:stock)
elif [[ $mode == g3-returning ]]; then
    mapfile -t rounds < <(python3 - <<'PY'
from experiments.kvcr_g3_returning_turn import ARMS
for index, arm in enumerate(ARMS, 1):
    print(f'{arm}-{index}:stock')
PY
    )
    [[ ${#rounds[@]} == 4 ]]
elif [[ $mode == g3-loaded ]]; then
    mapfile -t rounds < <(python3 - <<'PY'
from experiments.kvcr_g3_loaded import ARMS
for index, arm in enumerate(ARMS, 1):
    print(f'{arm}-{index}:stock')
PY
    )
    [[ ${#rounds[@]} == 6 ]]
elif [[ $mode == output-isolation ]]; then
    mapfile -t rounds < <(python3 - <<'PY'
from experiments.kvcr_output_isolation import ROUNDS
for name in ROUNDS:
    print(f'{name}:stock')
PY
    )
    [[ ${#rounds[@]} == 8 ]]
elif [[ $mode == loaded-* || $mode == capacity-* || $mode == retry-* ]]; then
    mapfile -t rounds < <(python3 - "$mode" <<'PY'
import sys
from experiments.kvcr_loaded_restore import ARM_ORDER, BUDGET_ARM_ORDER, CAPACITY_ARM_ORDER
arms = {"capacity": CAPACITY_ARM_ORDER, "retry": BUDGET_ARM_ORDER}.get(sys.argv[1].split("-")[0], ARM_ORDER)
for index, arm in enumerate(arms, 1):
    print(f'{arm}-{index}:stock')
PY
    )
    [[ ${#rounds[@]} == 6 ]]
else
    mapfile -t rounds < <(python3 - "$mode" <<'PY'
import sys
from experiments.kvcr_engine_timed import TIMED_ARMS
for index, arm in enumerate(TIMED_ARMS[sys.argv[1]]):
    print(f'round-{index+1}:{arm}')
PY
    )
    case "$mode" in abba) [[ ${#rounds[@]} == 6 ]] ;; baab) [[ ${#rounds[@]} == 4 ]] ;; esac
fi

for round in "${rounds[@]}"; do
    name=${round%%:*}
    arm=${round##*:}
    test_arm=${name%-*}
    profile=$name
    observer=(KVCR_KEY_HISTORY=1 "DYNO_LEAN_KVCR_HISTORY=/output/$name/history.log")
    if [[ $mode != calibration ]]; then
        profile=steadyEviction
        observer=(KVCR_KEY_HISTORY=0)
    fi
    if [[ $mode == returning || $mode == selective ]]; then
        profile=returning
    fi
    if [[ $mode == g3-* ]]; then
        profile=$mode
        observer=(KVCR_KEY_HISTORY=1 "DYNO_LEAN_KVCR_HISTORY=/output/$name/history.log" "DYNO_LEAN_KVCR_G3_ADMISSION=$test_arm")
        if [[ $mode == g3-loaded ]]; then
            observer+=("DYNO_LEAN_KVCR_G3_AUDIT_GATE=/output/$name/end-history.request")
        fi
    fi
    if [[ $mode == loaded-* || $mode == capacity-* || $mode == retry-* ]]; then
        profile=loaded
    fi
    if [[ $mode == selective || $mode == loaded-* ]]; then
        observer+=("DYNO_LEAN_KVCR_FILTER=${name%-*}")
    elif [[ $mode == capacity-* || $mode == retry-* ]]; then
        observer+=("DYNO_LEAN_KVCR_FILTER=control")
    fi
    if [[ $mode == retry-* ]]; then
        observer+=("DYNO_LEAN_KVCR_BUDGET=${name%-*}")
    fi
    capacity_arm=$test_arm
    if [[ $mode == output-isolation ]]; then
        profile=loaded
        capacity_arm=large
        filter=control
        if [[ $test_arm == cold-* ]]; then filter=bypass; fi
        observer+=("DYNO_LEAN_KVCR_FILTER=$filter")
        if [[ $test_arm == *-pair ]]; then observer+=(DYNO_LEAN_KVCR_GROUP_ADMISSION=1); fi
    fi
    directory="/output/$name"
    mkdir -p "$directory/discovery" "$directory/prometheus"
    export PYTHONPATH="/runner:/runtime/overlay/$arm:/runtime/overlay/common"
    export DYN_FILE_KV="$directory/discovery" PROMETHEUS_MULTIPROC_DIR="$directory/prometheus"
    printf '%s\n' "$round" >> /output/order.txt
    if [[ $mode != calibration ]]; then
        python3 -B /runner/probe.py /runtime/packet.json "$arm" /runtime/overlay > "$directory/probe.json"
    fi
    config=$(python3 - "$profile" "$capacity_arm" "$directory" "$native_read_policy" <<'PY'
import json
import sys
from experiments.kvcr_engine_calibration import SLOTS
profile = sys.argv[1]
primary_bytes = 134217728
disk = {}
if profile == "returning":
    from experiments.kvcr_returning_turn import G2_SLOTS
    slots = G2_SLOTS
elif profile == "loaded":
    from experiments.kvcr_loaded_restore import G2_SLOTS, LARGE_PRIMARY_BYTES, PRIMARY_BYTES
    slots = G2_SLOTS
    primary_bytes = LARGE_PRIMARY_BYTES if sys.argv[2] == "large" else PRIMARY_BYTES
elif profile in ("g3-returning", "g3-loaded"):
    from experiments.kvcr_g3_returning_turn import BLOCK_BYTES, G2_SLOTS, G3_SLOTS
    slots = G2_SLOTS
    if profile == "g3-loaded":
        from experiments.kvcr_g3_loaded import G3_SLOTS, LARGE_PRIMARY_BYTES
        primary_bytes = LARGE_PRIMARY_BYTES
    disk = {"policy": "g3_fifo", "g3": {"backend": "POSIX", "paths": [f"{sys.argv[3]}/g3.data"],
                                          "capacity_bytes_per_file": G3_SLOTS * BLOCK_BYTES}}
    if sys.argv[4] == "1":
        disk["allow_g3_reads"] = sys.argv[2] != "skip"
else:
    slots = SLOTS[profile]
print(json.dumps({"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {
    "spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": primary_bytes, "self_describing_kv_events": True,
    "secondary_tiers": [{"type": "kvcr", "secondary_g2_slots": slots, "router_capabilities": ["router_hint"],
                         "control_host": "127.0.0.1", "control_ports": [17771], "control_advertise_host": "127.0.0.1",
                         "operation_timeout_ms": 5000, "abandon_timeout_ms": 10000, "enable_telemetry": True, **disk}]
}}))
PY
    )
    printf '%s\n' "$config" > "$directory/connector.json"
    (
        frontend= worker= trace_dir=
        trace_options=()
        stop() {
            for pid in "$worker" "$frontend"; do
                if [[ -n $pid ]]; then kill -TERM -- "-$pid" 2>/dev/null || true; fi
            done
            wait 2>/dev/null || true
            if [[ $mode == g3-* ]]; then
                rm -f "$directory/g3.data"
            fi
            if [[ -n $trace_dir ]]; then
                shopt -s nullglob
                local captures=("$trace_dir"/trace-*.jsonl)
                if ((${#captures[@]})); then
                    mv -- "${captures[@]}" "$directory/"
                fi
                rmdir "$trace_dir"
            fi
        }
        trap stop EXIT
        if [[ $mode == capacity-trace-96 || $mode == output-isolation ]]; then
            trace_dir=$(mktemp -d /dev/shm/dyno-lean-kvcr-trace.XXXXXXXX)
            observer+=("DYNO_LEAN_KVCR_TRACE=$trace_dir")
            trace_options+=(--capture-token-ids)
        elif [[ $mode == retry-* ]]; then
            trace_options+=(--capture-token-ids)
        fi
        setsid env DYN_SYSTEM_PORT=19021 python3 -m dynamo.frontend --router-mode kv --kv-cache-block-size 64 \
            --http-host 127.0.0.1 --http-port 19022 --router-policy-config /output/router.yaml \
            > "$directory/frontend.log" 2>&1 &
        frontend=$!
        worker_path="/runner/observer:$PYTHONPATH"
        if [[ $native_read_policy == 1 ]]; then
            observer+=(DYNO_LEAN_KVCR_NATIVE_ADAPTER=/runner/native-vllm/manager.py)
            worker_path="/runner/native-kvcr:$worker_path"
        fi
        setsid env "${observer[@]}" DYN_SYSTEM_PORT=19023 \
            PYTHONPATH="$worker_path" python3 -m dynamo.vllm --model /model \
            --tensor-parallel-size 1 --data-parallel-size 1 --block-size 64 --max-model-len 2048 \
            --enable-prefix-caching --disable-hybrid-kv-cache-manager --enforce-eager \
            --attention-backend TRITON_ATTN \
            --num-gpu-blocks-override 128 --max-num-seqs 8 --gpu-memory-utilization 0.25 \
            --kv-transfer-config "$config" --kv-events-config \
            '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:20081","enable_kv_cache_events":true}' \
            > "$directory/worker.log" 2>&1 &
        worker=$!
        if [[ $mode == calibration ]]; then
            python3 -B -m experiments.kvcr_engine_calibration "$profile" http://127.0.0.1:19022 \
                "$directory/prometheus" "$directory/history.log" "$directory" "$frontend" "$worker"
        elif [[ $mode == returning || $mode == selective ]]; then
            python3 -B -m experiments.kvcr_returning_turn "${name%-*}" http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
        elif [[ $mode == g3-returning ]]; then
            python3 -B -m experiments.kvcr_g3_returning_turn "$test_arm" http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
            grep '^DYNO_LEAN_KVCR_G3_ADMISSION ' "$directory/worker.log" > "$directory/g3-admission.txt"
        elif [[ $mode == g3-loaded ]]; then
            python3 -B -m experiments.kvcr_g3_loaded --rate "$g3_offer_rate" "$test_arm" http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
            grep '^DYNO_LEAN_KVCR_G3_ADMISSION ' "$directory/worker.log" > "$directory/g3-admission.txt"
        elif [[ $mode == output-isolation ]]; then
            python3 -B -m experiments.kvcr_output_isolation "$test_arm" http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
        elif [[ $mode == loaded-* || $mode == capacity-* || $mode == retry-* ]]; then
            python3 -B -m experiments.kvcr_loaded_restore "${trace_options[@]}" "${mode##*-}" http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
        else
            python3 -B -m experiments.kvcr_engine_timed http://127.0.0.1:19022 19022 \
                "$directory/prometheus" "$directory" "$frontend" "$worker"
        fi
        grep -E 'Using.*TRITON_ATTN.*backend|attention[[:space:]]*\|.*\|[[:space:]]*TRITON_ATTN[[:space:]]*\|' \
            "$directory/worker.log" > "$directory/backend.txt" || true
        if [[ $mode == selective || $mode == loaded-* || $mode == capacity-* || $mode == retry-* || $mode == output-isolation ]]; then
            grep '^DYNO_LEAN_KVCR_POLICY ' "$directory/worker.log" > "$directory/policy.txt"
        fi
        if [[ $mode == retry-* ]]; then
            grep '^DYNO_LEAN_KVCR_BUDGET ' "$directory/worker.log" > "$directory/budget.txt"
        fi
    )
done
RUN
