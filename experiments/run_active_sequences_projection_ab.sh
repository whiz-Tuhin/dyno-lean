#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
baseline_root="$repo_root/vendor/dynamo"
candidate_input="${1:?usage: $0 CANDIDATE_ROOT [OUTPUT_BASE]}"
output_input="${2:-$repo_root/.lake/projection-campaign/upstream-active-sequences}"
case "$candidate_input" in
  /*) candidate_root="$candidate_input" ;;
  *) candidate_root="$PWD/$candidate_input" ;;
esac
candidate_root="$(cd "$candidate_root" && pwd)"
case "$output_input" in
  /*) output_base="$output_input" ;;
  *) output_base="$PWD/$output_input" ;;
esac
mkdir -p "$output_base"
output_base="$(cd "$output_base" && pwd)"
patch_file="$repo_root/experiments/patches/skip-terminal-projection-active-set.patch"
trace_rel="lib/bench/testdata/mooncake_trace_1000.jsonl"
expected_head="e78fed08a42ecde86725f316bb15991086b98f75"
expected_patch_sha="ecdfa6b4602a1f4a6c8ca4c04b7a1e5659afeb1eb68e698c47d851d241a6debf"
expected_trace_sha="e2bec9bccd21978f69a2ace7886ee2e5192a64839f7aa2c4dd5d8766fd392510"
expected_candidate_blob="8da2014c2ebb6c338df58e5590cd2efedadf484c"

backend_cpus="${BACKEND_CPUS:-2-5}"
issuer_cpu="${ISSUER_CPU:-6}"
launch_cpus="${LAUNCH_CPUS:-2-6}"
duration_ms="${BENCHMARK_DURATION_MS:-4000}"
workers="${NUM_UNIQUE_INFERENCE_WORKERS:-128}"
lanes="${OPERATION_LANES:-128}"
pairs="${PAIRS:-5}"
spin_us="${ISSUER_SPIN_US:-75}"
issue_lag_threshold_us="${ISSUE_LAG_DIAGNOSTIC_THRESHOLD_US:-250}"
seed="${SEED:-42}"
if [[ ! "$pairs" =~ ^[1-9][0-9]*$ ]]; then
  echo "PAIRS must be a positive integer" >&2
  exit 2
fi
pair_order=""
for ((pair = 1; pair <= pairs; pair++)); do
  if (( pair % 2 == 1 )); then
    pair_order+="baseline,candidate"
  else
    pair_order+="candidate,baseline"
  fi
  if (( pair < pairs )); then
    pair_order+=";"
  fi
done

if [[ "$(git -C "$baseline_root" rev-parse HEAD)" != "$expected_head" ]]; then
  echo "baseline checkout is not pinned to $expected_head" >&2
  exit 2
fi
if [[ -n "$(git -C "$baseline_root" status --porcelain)" ]]; then
  echo "baseline checkout is dirty" >&2
  exit 2
fi
if [[ "$(git -C "$candidate_root" rev-parse HEAD)" != "$expected_head" ]]; then
  echo "candidate base is not pinned to $expected_head" >&2
  exit 2
fi
if [[ "$(git -C "$candidate_root" status --short)" != " M lib/router/slot-tracker/src/prompt_membership_trie.rs" ]]; then
  echo "candidate checkout has unexpected changes" >&2
  git -C "$candidate_root" status --short >&2
  exit 2
fi
if [[ "$(git -C "$candidate_root" hash-object lib/router/slot-tracker/src/prompt_membership_trie.rs)" != "$expected_candidate_blob" ]]; then
  echo "candidate source blob does not match the recorded terminal-first-edge candidate" >&2
  exit 2
fi
if [[ "$(sha256sum "$patch_file" | awk '{print $1}')" != "$expected_patch_sha" ]]; then
  echo "candidate patch hash does not match the recorded patch" >&2
  exit 2
fi
git -C "$candidate_root" apply --reverse --check --whitespace=nowarn "$patch_file"
baseline_trace="$baseline_root/$trace_rel"
candidate_trace="$candidate_root/$trace_rel"
for trace in "$baseline_trace" "$candidate_trace"; do
  if [[ "$(sha256sum "$trace" | awk '{print $1}')" != "$expected_trace_sha" ]]; then
    echo "trace fixture hash mismatch: $trace" >&2
    exit 2
  fi
done

run_id="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
run_dir="$output_base/timed-$run_id"
if [[ -e "$run_dir" ]]; then
  echo "output directory already exists: $run_dir" >&2
  exit 2
fi
mkdir -p "$run_dir"

latest_bench_binary() {
  find "$1/target/release/deps" -maxdepth 1 -type f -executable -name 'active_sequences_bench-*' -printf '%T@ %p\n' \
    | sort -nr \
    | sed -n '1s/^[^ ]* //p'
}

baseline_bin="$(latest_bench_binary "$baseline_root")"
candidate_bin="$(latest_bench_binary "$candidate_root")"
if [[ -z "$baseline_bin" || -z "$candidate_bin" ]]; then
  echo "build both benchmark arms with cargo bench --no-run before timing" >&2
  exit 2
fi
baseline_bin_sha="$(sha256sum "$baseline_bin" | awk '{print $1}')"
candidate_bin_sha="$(sha256sum "$candidate_bin" | awk '{print $1}')"
if [[ "$baseline_bin" == "$candidate_bin" || "$baseline_bin_sha" == "$candidate_bin_sha" ]]; then
  echo "baseline and candidate must have distinct independently built binaries" >&2
  exit 2
fi
baseline_bench_src_sha="$(sha256sum "$baseline_root/lib/bench/kv_router/active_sequences_bench.rs" | awk '{print $1}')"
candidate_bench_src_sha="$(sha256sum "$candidate_root/lib/bench/kv_router/active_sequences_bench.rs" | awk '{print $1}')"
if [[ "$baseline_bench_src_sha" != "$candidate_bench_src_sha" ]]; then
  echo "benchmark source differs between arms" >&2
  exit 2
fi

{
  printf 'created_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'baseline_root=%s\n' "$baseline_root"
  printf 'baseline_head=%s\n' "$(git -C "$baseline_root" rev-parse HEAD)"
  printf 'baseline_binary=%s\n' "$baseline_bin"
  printf 'baseline_binary_sha256=%s\n' "$baseline_bin_sha"
  printf 'baseline_benchmark_source_sha256=%s\n' "$baseline_bench_src_sha"
  printf 'candidate_root=%s\n' "$candidate_root"
  printf 'candidate_head=%s\n' "$(git -C "$candidate_root" rev-parse HEAD)"
  printf 'candidate_source_blob=%s\n' "$(git -C "$candidate_root" hash-object lib/router/slot-tracker/src/prompt_membership_trie.rs)"
  printf 'candidate_patch=%s\n' "$patch_file"
  printf 'candidate_patch_sha256=%s\n' "$(sha256sum "$patch_file" | awk '{print $1}')"
  printf 'candidate_binary=%s\n' "$candidate_bin"
  printf 'candidate_binary_sha256=%s\n' "$candidate_bin_sha"
  printf 'candidate_benchmark_source_sha256=%s\n' "$candidate_bench_src_sha"
  printf 'fixture=%s\n' "$trace_rel"
  printf 'fixture_sha256=%s\n' "$expected_trace_sha"
  printf 'fixture_rows=1000\ntrace_block_size=512\nblock_size=128\n'
  printf 'trace_length_factor=1\ntrace_duplication_factor=1\ninference_worker_duplication_factor=1\n'
  printf 'seed=%s\nunique_workers=%s\noperation_lanes=%s\n' "$seed" "$workers" "$lanes"
  printf 'benchmark_duration_ms=%s\nissuer_spin_us=%s\nissue_lag_diagnostic_threshold_us=%s\n' "$duration_ms" "$spin_us" "$issue_lag_threshold_us"
  printf 'backend_cpus=%s\nissuer_cpu=%s\nlauncher_cpus=%s\n' "$backend_cpus" "$issuer_cpu" "$launch_cpus"
  printf 'modeled_prefill_tokens_per_sec=omitted\ntrace_simulation_duration_ms=omitted\n'
  printf 'pairs=%s\npair_order=%s\n' "$pairs" "$pair_order"
  printf 'cargo_version=%s\n' "$(cargo --version)"
  printf 'rustc_version=%s\n' "$(rustc --version)"
  printf 'kernel=%s\n' "$(uname -srmo)"
  printf 'cpu_model=%s\n' "$(LC_ALL=C lscpu | awk -F: '/Model name/ {sub(/^[ \t]+/, "", $2); print $2; exit}')"
  printf 'patch_sha256_expected=%s\n' "$expected_patch_sha"
} > "$run_dir/manifest.txt"

printf 'pair\tarm\tstart_utc\tend_utc\texit_code\tlog\tresult\n' > "$run_dir/run-plan.tsv"
printf 'run_dir=%s\n' "$run_dir"
printf 'timing_started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

run_one() {
  local pair="$1"
  local arm="$2"
  local arm_root trace binary result log started ended status
  if [[ "$arm" == baseline ]]; then
    arm_root="$baseline_root"
    trace="$baseline_trace"
    binary="$baseline_bin"
  else
    arm_root="$candidate_root"
    trace="$candidate_trace"
    binary="$candidate_bin"
  fi
  result="$run_dir/pair-${pair}-${arm}.json"
  log="$run_dir/pair-${pair}-${arm}.log"
  started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if (
    cd "$arm_root"
    taskset -c "$launch_cpus" "$binary" \
      "$trace" \
      --operation-lanes "$lanes" \
      --issuer-spin-us "$spin_us" \
      --issue-lag-diagnostic-threshold-us "$issue_lag_threshold_us" \
      --num-unique-inference-workers "$workers" \
      --num-gpu-blocks 16384 \
      --block-size 128 \
      --trace-block-size 512 \
      --trace-length-factor 1 \
      --trace-duplication-factor 1 \
      --inference-worker-duplication-factor 1 \
      --seed "$seed" \
      --benchmark-duration-ms "$duration_ms" \
      --backend-cpus "$backend_cpus" \
      --issuer-cpu "$issuer_cpu" \
      --trials 1 \
      --result-json-output "$result"
  ) > "$log" 2>&1; then
    status=0
  else
    status=$?
  fi
  ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$pair" "$arm" "$started" "$ended" "$status" "$log" "$result" >> "$run_dir/run-plan.tsv"
  return "$status"
}

run_failure=0
for ((pair = 1; pair <= pairs; pair++)); do
  if (( pair % 2 == 1 )); then
    run_one "$pair" baseline || run_failure=1
    run_one "$pair" candidate || run_failure=1
  else
    run_one "$pair" candidate || run_failure=1
    run_one "$pair" baseline || run_failure=1
  fi
done

python3 - "$run_dir" "$pairs" <<'PY'
import csv
import json
import pathlib
import sys

run_dir = pathlib.Path(sys.argv[1])
pairs = int(sys.argv[2])
plan_rows = list(csv.DictReader((run_dir / "run-plan.tsv").open(), delimiter="\t"))
summary_path = run_dir / "summary.tsv"
fields = [
    "pair", "arm", "process_exit_code", "result_present", "result_parse_error",
    "project_samples", "project_p99_ns", "project_p999_ns",
    "add_p99_ns", "add_p999_ns", "free_p99_ns", "free_p999_ns",
    "generator_valid", "kept_up", "claim_valid", "failure_reasons",
    "adds", "prefill_completes", "frees", "total_logical_operations",
    "issued_operations", "completed_operations", "successful_operations",
    "issue_lag_p99_ns", "queue_wait_p99_ns", "scheduled_to_completed_p99_ns", "drain_ns",
]
valid_count = 0
valid_json_count = 0
arm_counts = {"baseline": 0, "candidate": 0}
with summary_path.open("w", newline="") as output:
    writer = csv.DictWriter(output, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    for planned in plan_rows:
        path = pathlib.Path(planned["result"])
        arm = planned["arm"]
        if arm in arm_counts:
            arm_counts[arm] += 1
        data = None
        parse_error = ""
        if path.exists():
            try:
                data = json.loads(path.read_text())
                valid_json_count += 1
            except Exception as error:  # retain a row for a truncated or malformed raw result
                parse_error = str(error)
        total = data.get("total_logical_operations") if data else None
        claim_valid = bool(
            int(planned["exit_code"]) == 0
            and data is not None
            and data.get("generator_valid") is True
            and data.get("kept_up") is True
            and data.get("exact_ids") is True
            and data.get("per_worker_fifo") is True
            and data.get("zero_fixed_buffer_overflow") is True
            and data.get("issue_span_valid") is True
            and data.get("final_state_empty") is True
            and data.get("issued_operations") == total
            and data.get("completed_operations") == total
            and data.get("successful_operations") == total
            and data.get("total_adds") == data.get("total_prefill_completes")
            and data.get("total_adds") == data.get("total_frees")
        )
        valid_count += int(claim_valid)
        row = {
            "pair": planned["pair"],
            "arm": arm,
            "process_exit_code": planned["exit_code"],
            "result_present": path.exists(),
            "result_parse_error": parse_error,
            "project_samples": data.get("total_adds") if data else None,
            "project_p99_ns": data.get("project_service", {}).get("p99_ns") if data else None,
            "project_p999_ns": data.get("project_service", {}).get("p999_ns") if data else None,
            "add_p99_ns": data.get("add_service", {}).get("p99_ns") if data else None,
            "add_p999_ns": data.get("add_service", {}).get("p999_ns") if data else None,
            "free_p99_ns": data.get("free_service", {}).get("p99_ns") if data else None,
            "free_p999_ns": data.get("free_service", {}).get("p999_ns") if data else None,
            "generator_valid": data.get("generator_valid") if data else None,
            "kept_up": data.get("kept_up") if data else None,
            "claim_valid": claim_valid,
            "failure_reasons": json.dumps(data.get("failure_reasons", [])) if data else "",
            "adds": data.get("total_adds") if data else None,
            "prefill_completes": data.get("total_prefill_completes") if data else None,
            "frees": data.get("total_frees") if data else None,
            "total_logical_operations": total,
            "issued_operations": data.get("issued_operations") if data else None,
            "completed_operations": data.get("completed_operations") if data else None,
            "successful_operations": data.get("successful_operations") if data else None,
            "issue_lag_p99_ns": data.get("issue_lag", {}).get("p99_ns") if data else None,
            "queue_wait_p99_ns": data.get("queue_wait", {}).get("p99_ns") if data else None,
            "scheduled_to_completed_p99_ns": data.get("scheduled_to_completed", {}).get("p99_ns") if data else None,
            "drain_ns": data.get("drain_ns") if data else None,
        }
        writer.writerow(row)
expected_trials = pairs * 2
campaign_valid = (
    len(plan_rows) == expected_trials
    and valid_json_count == expected_trials
    and valid_count == expected_trials
    and arm_counts == {"baseline": pairs, "candidate": pairs}
)
with (run_dir / "summary-status.txt").open("w") as output:
    output.write(f"expected_trials={expected_trials}\n")
    output.write(f"planned_trials={len(plan_rows)}\n")
    output.write(f"successful_process_trials={sum(int(row['exit_code']) == 0 for row in plan_rows)}\n")
    output.write(f"valid_json_trials={valid_json_count}\n")
    output.write(f"claim_valid_trials={valid_count}\n")
    output.write(f"baseline_trials={arm_counts['baseline']}\n")
    output.write(f"candidate_trials={arm_counts['candidate']}\n")
    output.write(f"campaign_valid_for_claim={str(campaign_valid).lower()}\n")
print(f"summary={summary_path}")
print(f"campaign_valid_for_claim={str(campaign_valid).lower()}")
PY
campaign_valid="$(sed -n 's/^campaign_valid_for_claim=//p' "$run_dir/summary-status.txt")"
if [[ "$run_failure" -ne 0 || "$campaign_valid" != true ]]; then
  exit 1
fi
