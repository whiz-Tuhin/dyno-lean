#!/usr/bin/env bash
set -euo pipefail

# Fixed-workload one-node TP4 proxy for DeepSeek-V4.1-Flash on Vera Rubin.
# Expected bind mounts: /model (read-only checkpoint), /runner (read-only code),
# /output (unique writable job directory). This is a qualification smoke, not a
# scored AgentX or AgentPerf run.

MODEL_PATH=${MODEL_PATH:-/model}
RUNNER_DIR=${RUNNER_DIR:-/runner}
OUTPUT_DIR=${OUTPUT_DIR:-/output}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
MODEL_ID=${MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash}
STARTUP_TIMEOUT_SECS=${STARTUP_TIMEOUT_SECS:-1800}
REQUEST_TIMEOUT_SECS=${REQUEST_TIMEOUT_SECS:-180}
budget=${1:?8192 or 16384}
case "$budget" in 8192|16384) ;; *) exit 2 ;; esac
context_limit=1048576
max_sequences=16

mkdir -p "$OUTPUT_DIR"
exec > >(tee -a "$OUTPUT_DIR/serve.log") 2>&1

frontend_pid=
worker_pid=
metrics_path=
cleanup() {
  status=$?
  trap - EXIT INT TERM
  for pid in "$worker_pid" "$frontend_pid"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$worker_pid" "$frontend_pid"; do
    if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
  done
  if [[ -n "$metrics_path" ]]; then rm -rf -- "$metrics_path"; fi
  exit "$status"
}
trap cleanup EXIT INT TERM

[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: checkpoint config not found: $MODEL_PATH/config.json" >&2; exit 2; }
[[ -w "$OUTPUT_DIR" ]] || { echo "ERROR: output mount is not writable: $OUTPUT_DIR" >&2; exit 2; }
[[ -r "$RUNNER_DIR/probe.py" ]] || { echo "ERROR: probe source not found: $RUNNER_DIR/probe.py" >&2; exit 2; }
command -v python3 >/dev/null || { echo "ERROR: python3 is missing" >&2; exit 2; }
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi is missing" >&2; exit 2; }

gpu_count=$(nvidia-smi --list-gpus | wc -l | tr -d '[:space:]')
[[ "$gpu_count" == 4 ]] || { echo "ERROR: expected four visible GPUs for TP4, found $gpu_count" >&2; exit 2; }
python3 -c 'import dynamo.vllm' || { echo "ERROR: dynamo.vllm is unavailable in this image" >&2; exit 2; }
nvidia-smi --query-gpu=uuid --format=csv,noheader >"$OUTPUT_DIR/gpu-uuids.txt"

export DYN_DISCOVERY_BACKEND=file
export DYN_FILE_KV="$OUTPUT_DIR/dyn_file_kv"
export DYN_REQUEST_PLANE=tcp
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_BOFENGL_ENGINECORE_NUMA=0
export VLLM_BOFENGL_FI_MXFP8_UNTUNED=1
export VLLM_BOFENGL_SWAPAB_ATTN=1
export VLLM_DSV41_FAST_CANDIDATE_TOPK=1
export VLLM_DSV41_GRAPH_BOUNDED_REPLAY=1
export VLLM_ENGINE_DEFER_FULL_GC=1
export VLLM_MXFP8_TRITON_QUANT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export DYN_TOKENIZER=${DYN_TOKENIZER:-fastokens}
export DYN_TOKENIZER_CACHE=${DYN_TOKENIZER_CACHE:-1}
export DYN_TOKENIZER_CACHE_BYTES=${DYN_TOKENIZER_CACHE_BYTES:-8000000000}
export VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}

echo "profile=vera-rubin-fixed-workload-proxy"
echo "model=$MODEL_ID"
echo "model_path=$MODEL_PATH"
echo "base_url=$BASE_URL"
echo "visible_gpus=$gpu_count"
echo "context_limit=$context_limit"
echo "max_sequences=$max_sequences"
echo "max_num_batched_tokens=$budget"
echo "output_dir=$OUTPUT_DIR"
echo "engine_image=${ENGINE_IMAGE_ID:-unspecified-by-runner}"
echo "note=qualification-only; no benchmark score or official quality result"

python3 -m dynamo.frontend --http-host 127.0.0.1 --http-port 8000 >"$OUTPUT_DIR/frontend.log" 2>&1 &
frontend_pid=$!
sleep 2
kill -0 "$frontend_pid" || { echo "ERROR: Dynamo frontend exited during startup" >&2; exit 1; }

metrics_path=$(mktemp -d /dev/shm/dyno-lean-prom.XXXXXXXX)
PROMETHEUS_MULTIPROC_DIR="$metrics_path" python3 -m dynamo.vllm \
  --model "$MODEL_PATH" \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false,"use_thp":false}' \
  --gpu-memory-utilization 0.92 \
  --language-model-only \
  --max-cudagraph-capture-size 32 \
  --max-model-len "$context_limit" \
  --max-num-seqs "$max_sequences" \
  --max-num-batched-tokens "$budget" \
  --served-model-name "$MODEL_ID" \
  --speculative-config '{"draft_sample_method":"probabilistic","enable_adaptive_verification":false,"method":"dspark","num_speculative_tokens":6,"rejection_sample_method":"block"}' \
  --tensor-parallel-size 4 \
  --tokenizer-mode deepseek_v41 \
  --trust-remote-code \
  --numa-bind --numa-bind-nodes 0 0 1 1 \
  --dyn-tool-call-parser deepseek_v41 \
  --dyn-reasoning-parser deepseek_v41 \
  --reasoning-parser deepseek_v41 \
  >"$OUTPUT_DIR/worker.log" 2>&1 &
worker_pid=$!
export FRONTEND_PID="$frontend_pid" WORKER_PID="$worker_pid"

python3 "$RUNNER_DIR/probe.py" \
  --base-url "$BASE_URL" \
  --model "$MODEL_ID" \
  --wait-model \
  --startup-timeout "$STARTUP_TIMEOUT_SECS" \
  --request-timeout "$REQUEST_TIMEOUT_SECS" \
  --output "$OUTPUT_DIR/probe_results.json"

python3 "$RUNNER_DIR/long_context.py" --base-url "$BASE_URL" --model "$MODEL_ID" \
  --model-path "$MODEL_PATH" --batch-tokens "$budget" --metrics-dir "$metrics_path" \
  --output "$OUTPUT_DIR/long-context.json"

echo "proxy_arm_status=PASS"
