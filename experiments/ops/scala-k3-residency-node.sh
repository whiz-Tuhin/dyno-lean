#!/usr/bin/env bash
# One task per Rubin node. Both variants leave NUMA placement on the engine's local path.
set -euo pipefail

stage=$1
job_dir=$2
arm=$3
head=$4
model=$5
node=${SLURM_NODEID:?missing Slurm node index}
arm_dir="$job_dir/$arm"
export PYTHONPATH="$job_dir/source/python"
export PATH="/opt/sglang/bin:/usr/local/cuda/bin:$PATH" CUDA_HOME=/usr/local/cuda
export SGLANG_CACHE_DIR="$job_dir/cache/sglang" TRITON_CACHE_DIR="$job_dir/cache/triton"
export XDG_CACHE_HOME="$job_dir/cache" HF_HUB_OFFLINE=1
unset SCALA_NUMA_FLIP

python3 -B - "$arm" > "$arm_dir/topology-$node.json" <<'PY'
import json,sys
from sglang.srt.scala.numa import gpu_numa_node
nodes=[gpu_numa_node(index) for index in range(4)]
assert all(type(node) is int for node in nodes) and sorted(nodes)==[0,0,1,1], nodes
print(json.dumps({"arm":sys.argv[1],"gpuLocalNuma":nodes}))
PY
nvidia-smi --query-gpu=index,name,pci.bus_id,uuid,clocks.mem --format=csv,noheader > "$arm_dir/gpus-$node.csv"

resident_layers=$(python3 -B - "$arm" <<'PY'
import sys
from sglang.srt.scala.kimi_k3 import KIMI_K3_KDA_LAYER_IDS, KIMI_K3_MLA_LAYER_IDS

assert len(KIMI_K3_KDA_LAYER_IDS) == 69 and len(KIMI_K3_MLA_LAYER_IDS) == 24
assert KIMI_K3_MLA_LAYER_IDS[:4] == (3, 7, 11, 15)
additional = KIMI_K3_MLA_LAYER_IDS[:4] if sys.argv[1] == "resident4" else ()
print(*sorted(KIMI_K3_KDA_LAYER_IDS + additional), sep="\n")
PY
)
mapfile -t residents <<< "$resident_layers"
case "$arm" in
  stock) [[ ${#residents[@]} == 69 ]] ;;
  resident4) [[ ${#residents[@]} == 73 ]] ;;
  *) exit 2 ;;
esac

python3 -B -m sglang.launch_server --model-path "$model" --host 0.0.0.0 --port 30000 \
    --dist-init-addr "$head:5000" --nnodes 2 --node-rank "$node" --tp-size 8 --dcp-size 8 \
    --trust-remote-code --language-only --weight-loader-prefetch-checkpoints --weight-loader-prefetch-num-threads 2 \
    --dtype bfloat16 --kv-cache-dtype fp8_e4m3 --page-size 64 \
    --context-length 66816 --max-running-requests 49 --chunked-prefill-size 4096 \
    --cuda-graph-backend-decode full --cuda-graph-max-bs-decode 49 --disable-radix-cache \
    --enable-scala --scala-resident-layers "${residents[@]}" --max-total-tokens 405504 --disable-cuda-graph-padding \
    --random-seed 1234 --skip-server-warmup --log-level info --log-level-http warning > "$arm_dir/server-$node.log" 2>&1 &
server=$!
cleanup() {
    kill -TERM "$server" 2>/dev/null || true
    for ((attempt=0; attempt<12; attempt++)); do
        kill -0 "$server" 2>/dev/null || break
        sleep 1
    done
    kill -KILL "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap cleanup EXIT

if [[ $node == 0 ]]; then
    deadline=$((SECONDS + 1650))
    until curl -fsS --max-time 2 http://127.0.0.1:30000/health >/dev/null 2>&1; do
        if ! kill -0 "$server" 2>/dev/null || ((SECONDS >= deadline)); then
            tail -60 "$arm_dir/server-$node.log" >&2
            exit 1
        fi
        sleep 3
    done
    printf '%s server is ready on %s\n' "$arm" "$(hostname)"
    timeout 1200 python3 -B "$stage/scala_k3_residency_client.py" --output "$arm_dir"
    touch "$arm_dir/client-completed"
else
    while [[ ! -f $arm_dir/client-completed ]]; do
        if ! kill -0 "$server" 2>/dev/null; then
            [[ -f $arm_dir/client-completed ]] && break
            tail -60 "$arm_dir/server-$node.log" >&2
            exit 1
        fi
        sleep 2
    done
fi
