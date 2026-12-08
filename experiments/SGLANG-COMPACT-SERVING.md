# Qualify compact SGLang decode graphs under the original serving load

The controlled GB300 padding experiment showed a repeatable change in output. All 64 matched target requests emitted the known alternate in 12-slot replays and the frozen output in 9-slot replays, with the same nine logical requests and preceding token prefixes. This serving experiment tests whether the compact graph policy preserves every output and delivers a performance benefit during continuous traffic. [Controlled padding result](results/gb300-sglang-graph-padding-pair-4094734-4094736.json)

Both reciprocal orders retain the original 720 arrivals at 72 requests per second, 10.5-second measurement window, two single-GPU SGLang workers and Dynamo queue policy. The model, ARM64 wheels, image, concurrency, 512-token prefill setting, KV capacity and timeout and latency budgets come from the original packet. Outputs still use the isolated eager reference from job 4081486. The builder rechecks both archived eager captures and all 48 distinct prompt references before staging the new packets. [Original serving pair](results/gb300-sglang-decode-graph-pair-4093902-4093905.json) · [Reference result](results/gb300-engine-codesign-4081486.json)

| Cell | Decode policy |
| --- | --- |
| Eager calibration, two fresh starts | Prefill and decode both eager |
| Eager comparison | Prefill and decode both eager |
| Compact graph comparison | Prefill eager, full decode graph with sizes 1, 2, 4, 8, 9, 12 and 16 |

Each allocation starts the two identical eager calibration cells, followed by four fresh ABBA or BAAB comparison cells. The eager A/A pair measures ordinary drift so the crossover can distinguish a policy effect from run-to-run variation. The standard padded graph stays in the preceding diagnostic. The only serving policy factor here is enabling full decode graph replay with the compact capture list. [Packet builder](prepare_sglang_compact_serving.py)

The ModelRunner observer records bounded counts by logical batch size and actual graph bucket. It verifies the native capture list and the replay key, subtracts each worker’s warmup snapshot, and records eager steps without a graph bucket. The timed path collects aggregate counters. The run avoids the per-request and scheduler instrumentation used for the controlled diagnostic. [Shape attestation and serving check](sglang_compact_serving.py)

## How to read the outcome

The unchanged Lean comparison gate requires every scheduled offer to complete and match its frozen output in both calibration and all comparison arms. It also checks the original p95 TTFT, mean inter-token latency, response time and dispatch-delay guards, along with the original goodput and ITL calibration bounds. Each graph arm must additionally observe a real full-graph forward with nine logical requests in a native nine-slot bucket. A run without that shape still reports the observed shape distribution, exactness, latency and goodput. Its compact-policy qualification stays inconclusive. [Original guard](sglang_graph_smoke.py) · [Compact guard](sglang_compact_serving.py)

The original token-five divergence remains part of the historical quality record. The new result applies to this candidate, pinned stack, model and workload. The prior controlled experiment supplies the bucket comparison.

## Checked full-load GB300 gain

Jobs `4095287` and `4095289` matched all **8,640** outputs across the eager calibrations and the four matched comparisons. All four graph starts replayed a native nine-request, nine-slot graph. Lean accepted the exact-output goodput and p95 inter-token latency gains. Counts below use the original latency limits and 720 offers per arm. [ABBA](results/gb300-sglang-compact-serving-abba-4095287.json) · [BAAB](results/gb300-sglang-compact-serving-baab-4095289.json) · [Checked pair](results/gb300-sglang-compact-serving-pair-4095287-4095289.json)

| Matched comparison | Exact outputs within SLO, eager → compact | P95 mean inter-token latency, eager → compact | Native nine-slot graph forwards |
| --- | ---: | ---: | ---: |
| ABBA, first pair | 109 → 652 | 58.80 → 31.88 ms | 90 |
| ABBA, second pair | 107 → 654 | 55.05 → 31.97 ms | 81 |
| BAAB, first pair | 109 → 689 | 55.70 → 24.78 ms | 16 |
| BAAB, second pair | 139 → 673 | 56.34 → 28.15 ms | 17 |

Compact graphs delivered **534–580** additional qualifying completions per window, or **4.8–6.3×** the eager goodput on this workload. The largest eager A/A goodput change was **46** offers. P95 mean inter-token latency fell **23.09–30.92 ms**, exceeding the **1.04 ms** eager A/A movement. P95 first-token latency decreased **122–150 ms** in the comparisons, while eager A/A moved **221–287 ms**. We report the first-token values as descriptive. The result covers the frozen Qwen3-0.6B workload with two workers at 72 requests/s.

## Build and read the paired experiment

Run one reciprocal order per exclusive four-GPU GB300 node, with two active workers per cell. Historical runs spent about five minutes from the first to the last frontend activity. Allow roughly five to six minutes per allocated job plus queue time. The packet retains the original 16-minute time limit.

The first qualification ran on Lyris as `4095072` (ABBA) and `4095090` (BAAB). Both eager calibrations completed. The observer then stopped the first compact-graph worker in each order because it checked the capture sizes during model construction, before SGLang initialized the graphs. The revised observer checks the native list immediately after graph capture. A lifecycle regression test covers eager startup, compact startup, and shape recording in both modes. [Startup test](../tests/test_sglang_compact_startup.py)

The repaired pair was submitted as `4095287` (ABBA) and `4095289` (BAAB). The packets normalize back to the original matched-plan SHA-256 `6695bbe6…` after restoring the graph candidate declaration and observer. The image and wheel digests match the original runtime inputs.

```bash
for sequence in abba baab; do
  python3 -m experiments.prepare_sglang_compact_serving \
    --base ".lake/gb300-sglang-decode-graph-v2/$sequence" \
    --source "$pinned_model_runner_py" \
    --output ".lake/sglang-compact-serving-rebuild/$sequence" \
    --sequence "$sequence"
done
```

After each allocated job completes, read its sealed captures with the corresponding stage and manifest.

```bash
python3 -m experiments.sglang_compact_serving order \
  --captures "$capture_directory" \
  --stage "$private_stage_directory" \
  --manifest-sha256 "$stage_manifest_sha256" \
  --job-id "$slurm_job_id" --sequence "$sequence" \
  --output "$new_checked_directory"

python3 -m experiments.sglang_compact_serving pair \
  --abba "$abba_checked_directory/results.json" \
  --baab "$baab_checked_directory/results.json"
```
