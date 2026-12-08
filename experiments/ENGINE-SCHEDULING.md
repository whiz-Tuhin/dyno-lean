# Dynamo admission and engine scheduling

## Source review

The Hub's release calendar and Quick Updates are community views. The stable artifact inventory is Dynamo `v1.7.1` at `c3420db`. Its backend pins are vLLM 0.33.0, SGLang 0.5.23, and TensorRT-LLM 1.4.0rc2. Public `main` was `2ca07f6` at the time of this review, with default CUDA engine pins vLLM 0.34.0, SGLang 0.5.23, and TensorRT-LLM 1.4.0rc5. The replay below uses the existing pinned simulator fixture at `e78fed0` with Dynamo development wheels and AISim 0.15 development binaries. [Hub updates](https://ai-dynamo.org/#updates) · [Stable release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1) · [Main engine image configuration](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/container/context.yaml)

The Hub has separate dashboards for published deployment performance and AISim fidelity against GPU measurements. Use the former for comparable deployment recipes and the latter to choose a hardware-calibrated simulation model for ranking candidates. [Deployment performance](https://ai-dynamo.org/hub/dashboard/model-perf.html) · [AISim accuracy](https://ai-dynamo.org/aisim/)

The existing framework checks sequential lifecycle traces, projection depth, hashing observations, KV transfer choice and order, and sampler output. Its scheduling bounds and fixed rewards apply to explicit discrete service models. Native component timing and the live CPU Mocker comparisons provide performance evidence for the workloads they ran. [Experiment index](README.md) · [Serving comparisons](LIVE-SERVING.md)

| Scheduler | Decisions to capture | First experiment to try |
| --- | --- | --- |
| [vLLM V1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L716-L742) | Effective step token budget, scheduled work per request, KV allocation and preemption | Pair Dynamo queue admission with engine token budget under mixed long prefill and short decode load. Join scheduler iterations and observed completions by request attempt. |
| [SGLang](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/managers/schedule_policy.py#L607) | Prefill chunk size, page reservations, cache hit length, and retraction | Vary chunk size and cache-aware queue order on repeated-prefix workloads. Track recompute after retraction and inter-token latency of concurrent decodes. |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/d4314fac700084dddd87118c0570dc5732df2e1e/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L612) | Capacity admission, context/decode microbatches, pause and recompute | Select the exact scheduler backend and policy before comparing GPU packing, paused requests, and tail latency. |

Stable Dynamo includes deadline-ordered router queues, KV fetch hints, cross-pool routing, live Planner retuning, and multinode Sidecar recovery. A TTFT target used to order an EDF queue does not by itself imply expiration. Tests should record explicit deadlines, queue policy and expiration mode. [Dynamo v1.7.0 features](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.0) · [Current admission profile](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/admission/src/profile.rs#L24-L89)

## CPU replay

Use the pinned simulation environment from the repository [build instructions](../README.md). The runner attaches Dynamo's native KV router to two modeled aggregated workers and replays a fixed stream. It varies the router queue threshold and the simulator's engine-specific token knob. The SGLang model uses `sglang.chunked_prefill_size`. The vLLM and TensorRT-LLM models use `max_num_batched_tokens` and share an AISim scheduler core with backend-specific policies. Fixed forward-pass times and cache-disabled synthetic requests define this experiment. [AISim scheduler dispatch](https://github.com/ai-dynamo/aisim/blob/93105851352b5801bc9b542b7c0592fd977fa62d/crates/core/src/engine/scheduler/rank.rs#L180-L193) · [AISim SGLang prefill model](https://github.com/ai-dynamo/aisim/blob/93105851352b5801bc9b542b7c0592fd977fa62d/crates/core/src/engine/scheduler/sglang/prefill.rs#L34-L64)

```bash
lake build
PYTHONPATH="$PWD/vendor/dynamo/components/src" DYN_LOG=error .venv/bin/python \
  -B -m experiments.engine_queue_budget \
  --output .lake/engine-budget-standard
PYTHONPATH="$PWD/vendor/dynamo/components/src" DYN_LOG=error .venv/bin/python \
  -B -m experiments.engine_queue_budget \
  --output .lake/engine-budget-double-rate --arrival-interval-ms 0.5
```

The [Lean checker](../DynamoVerification/EngineReplay.lean) takes a separate offered workload and a completion ledger. It checks the exact request IDs and requested token counts, chronological timestamps, and the number of requests reaching both TTFT ≤30 ms and mean inter-token latency ≤3 ms. Mean inter-token latency uses first and last token timestamps with the number of output intervals. The runner requires the Lean count to match the native replay's summary and saves raw per-request rows and their digests. Queue outcomes come from native routing records. The checker sees completed request records, so engine token-budget enforcement, preemption, and queue behavior remain separate evidence.

Each cell repeats the same 48 offered requests five times. Values below are SLO-qualified completions per run, including the range where a count varied. All 120 replays completed all offers, and Lean matched the native score for all 5,760 completions. All misses came from TTFT, with every completion meeting the mean inter-token latency target. [Paired settings and per-run results](results/engine-queue-budget.json)

| Engine model | Arrival interval | 32, queue disabled | 32, threshold 0.35 | 96, queue disabled | 96, threshold 0.35 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 1 ms | 22 | 10 | 48 | 30 |
| vLLM | 0.5 ms | 16–17 | 10 | 46 | 20 |
| SGLang | 1 ms | 48 | 48 | 48 | 48 |
| SGLang | 0.5 ms | 30 | 30 | 48 | 48 |
| TensorRT-LLM | 1 ms | 24 | 16 | 48 | 48 |
| TensorRT-LLM | 0.5 ms | 18 | 12 | 48 | 48 |

With a 96-token budget at the higher offered rate, the vLLM settings with threshold 0.35 queued 44 requests and qualified 20. The corresponding TensorRT-LLM setting also queued 44 requests and qualified 48. None of the SGLang settings entered the router queue, even when the smaller prefill chunk reduced qualification. Equal-cost worker choices can vary with the same arrival seed, so compare the distribution across repeats and record the selected workers. The replay ranks configurations under fixed modeled service times. Identical work submitted at a larger batch size can take more time per step on hardware. [Replay reproducibility](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/mocker/src/replay/offline/README.md)

## Parallel SGLang and TensorRT-LLM replays at 192 tokens

Both scheduler models replayed the same 48 offers per window, with 192 input tokens, eight output tokens, and 0.5 ms between offers. Each engine had ten settings with five repetitions. Lean checked all 4,800 request records and confirmed the native SLO counts.

| Model and change | Within-SLO offers out of 48 |
| --- | ---: |
| SGLang, chunk size 32 to 96 with router queue off | 0 to 32 in every repeat |
| TensorRT-LLM, batch token budget 32 to 96 with router queue off | 5–6 to 18 |
| TensorRT-LLM, budget 96 with fractional cutoff 0.35 | 12 in every repeat |
| TensorRT-LLM, budget 96 with nominal absolute cutoff 192 | 18 in every repeat |

The 192-token SGLang cutoff queued 46 offers at either budget while leaving the SLO counts unchanged. The corresponding TensorRT-LLM cutoff queued 42 offers with the 96-token budget, compared with 46 under the fractional cutoff. These are modeled engine timings. The SGLang GPU follow-up uses the hardware trace's mixed prompt lengths and its own same-engine outputs. [SGLang replay](results/engine-replay-sglang-192.json) · [TensorRT-LLM replay](results/engine-replay-trtllm-192.json)

On GB300, SGLang 0.5.19 job 4082976 replayed 720 offers at 72 requests/s on two aggregate workers. Raising the prefill chunk from 128 to 512 tokens increased exact-output SLO completions from 0 to 99 with the Dynamo queue disabled. The 768-token queue cutoff alone scored 2. With both changes, 108 requests met the SLO. Baseline and queue-only completed 465 and 467 requests, while both larger-chunk arms completed all 720. Every completed output matched the SGLang reference. These measurements come from one allocation and one order. [GB300 receipt](results/gb300-sglang-loaded-4082976.json)

### TensorRT-LLM output reference on GB300

Job `4083071` returned eight Qwen3-0.6B tokens through distinct prefill and decode workers on the digest-pinned ARM64 Dynamo image with TensorRT-LLM `1.4.0rc2`. The opt-in `--reference` launch repeats that route check, then sends the 48 distinct raw prompt and output-cap pairs from the 720-offer replay twice at concurrency one. The second pass reverses case order. Each streamed completion must return the requested number of native token IDs, and both token sequences must match exactly. The resulting digests supply the TensorRT-LLM quality reference for a later load test. [Launcher](ops/gb300_trtllm_smoke.sbatch) · [Token capture and check](ops/trtllm_smoke/reference.py)

Job `4083234` completed all 96 streamed requests on that split stack. Both passes returned identical native token sequences for all 48 cases, and the checker recorded a reference digest for every case. [Checked TensorRT-LLM reference](results/gb300-trtllm-reference-4083234.json)

`collect_loaded_decode_readiness --trtllm-reference` checks the staged inputs, checkpoint and worker identities, raw completion IDs, and reference receipt. It records `native_ids_absent` only when every observed stream reaches its terminal markers and reports the full server count without an ID chunk. Other malformed or contradictory terminal artifacts are retained with a `check_failed` disposition. [Reference checker](check_trtllm_reference.py) · [Background collector](collect_loaded_decode_readiness.py)

## Match the queue threshold across engine budgets

Dynamo considers a worker rank full when its active prefill tokens strictly exceed the configured fraction times its advertised batch budget. At fraction 0.35, budgets of 32 and 96 tokens imply thresholds of 11.2 and 33.6 tokens. The follow-up set both engine budgets to each of those effective thresholds. In both workload profiles, the qualified counts remained the same as with fraction 0.35. Under both thresholds, a single 64-token prompt can put a worker over the limit. [Pinned fullness rule](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/lib/router/slot-tracker/src/busy.rs) · [Exact-rational Lean argument](../DynamoVerification/EngineReplay.lean)

Wider thresholds showed the transition. With 64-token prompts arriving every 0.5 ms and the vLLM budget set to 96, the numbers below are medians across five replays of the same trace. Lean checked all 800 replays across the two backends and four workload profiles for complete ledgers and correct latency qualification. All 38,400 offers completed. [Sweep results and raw trace digests](results/queue-threshold-sweep.json)

| Effective queue threshold | Qualified out of 48 | Requests queued | p95 queue wait among queued requests |
| --- | ---: | ---: | ---: |
| Queue off | 46 | 0 | — |
| 33.6 tokens | 20 | 44 | 63 ms |
| 63 tokens | 20 | 44 | 63 ms |
| 64 tokens | 38 | 42 | 30 ms |
| 128 tokens | 44 | 40 | 23 ms |
| 192 tokens | 46 | 36 | 21 ms |

The first jump moved from 63→64 to 47→48 and 79→80 on the two prompt-length holdouts. A threshold of three prompt lengths matched queue-off qualification for all three fixed prompt lengths at the higher load while queueing 36 requests in each profile. At the lower load it also matched queue-off qualification and queued seven or eight. This is a candidate for the mixed-prompt GB300 experiment. TensorRT-LLM with the 96-token budget already qualified all 48 at every tested threshold. SGLang's chunk-size knob leaves the advertised router capacity unchanged in this replay, so matching its queue threshold needs a separate advertised-capacity control.

For the 64-token high-rate sweep, run `python -B -m experiments.engine_queue_budget --backends vllm trtllm --output .lake/queue-threshold-double --arrival-interval-ms 0.5 --absolute-queue-threshold-tokens 11.2 33.6 48 63 64 96 128 192` in the pinned simulation environment above. Each run records its source revision, implementation hashes, workload digest and per-arm Lean verdict.

## SGLang queue engagement

The pinned replay worker uses the configured top-level batch limit when it exists. SGLang's nested chunk setting leaves that limit unset in these runs, so the router uses a fallback capacity of 10,000,000 tokens. The configured fraction of 0.35 places the threshold at 3,500,000 prefill tokens. The complete 48-request, 64-token input offers only 3,072 prefill tokens. Scale the fraction to the fallback to test a 64-token cutoff while keeping the SGLang engine inputs identical. [Replay worker registration](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/lib/mocker/src/replay/router_shared.rs#L177) · [Fallback capacity](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/lib/router/protocol/src/worker.rs#L38)

At 0.5 ms between arrivals and 64 prompt tokens, the effective 64-token cutoff moved 46 requests through the router queue at chunk size 32 and 32 requests at chunk size 96. The qualified counts stayed at 30 and 48 respectively. At chunk size 96, median p95 TTFT rose from 18 to 22 ms across the five replays. In the 48-prompt-token holdout, the same cutoff at chunk size 32 reduced qualification from 48 of 48 to 32 of 48 and raised median p95 TTFT from 28 to 38 ms. Queue cost depends on the prompt and engine chunk sizes. [SGLang results](results/sglang-queue-engagement.json)

The extended `check-engine-replay` checker accepts an `engine-replay-queue-completions` ledger. It checks each initial router queue interval against the offered arrival and observed first token, and verifies that the wait equals release minus entry. Lean proves that a valid queue wait fits within TTFT. The replay adapter uses the initial aggregate router decision. Later engine readmissions appear separately in the native admission history. All 1,220 replay ledgers, covering 58,560 requests across vLLM, SGLang, and TensorRT-LLM, passed the stricter check.

To reproduce the high-rate SGLang control, use the same pinned environment and run `python -B -m experiments.engine_queue_budget --backends sglang --output .lake/sglang-queue-threshold-double --arrival-interval-ms 0.5 --absolute-queue-threshold-tokens 64`.

### SGLang hardware qualification

GB300 job `4081356` served an eight-token Qwen3-0.6B response through the pinned Dynamo native build using SGLang 0.5.19. The scheduler reported a 128-token chunk and a 512-token maximum prefill budget. Dynamo's model card advertised the same 512-token budget. This verifies the loaded runtime and serving path for the archived container. [Qualification receipt](results/gb300-sglang-smoke-4081356.json)

Job `4081435` uses the sealed 96 requests/s prompt mix and the 150 ms TTFT, 30 ms mean ITL and 400 ms response limits from the vLLM fixture. It changes only SGLang's chunk size from 128 to 512 on the engine axis while keeping its advertised prefill capacity at 512 in both conditions. The router axis compares queue-off with a 768-token cutoff. The launcher checks scheduler startup logs and the model card for each of two GPU workers. The comparison is within SGLang under one CPU and GPU allocation. Output digests are the same vLLM baseline reference used in the original workload. A reference mismatch leaves the latency ledger valid and the reference-validated count unavailable. The plan seal is `36b0157b7f12b1bd88ea8d2cf6ce35c9fc773f1f9a8e6ccb61b669946f32a127`.

All four settings served on two GB300s. The 128-token chunk with the router queue off completed 454 of 960 requests. The 512-token chunk completed 877. The queue-only and joint settings completed 451 and 855, with peak sampled queues of 493 and 114. All four arms had zero SLO-qualified requests. Neither queue-off arm met the 400 ms full-response limit on any request. Client dispatch p99 stayed below 0.53 ms. Completed outputs agreed across all SGLang arms on all 48 distinct prompts. Three prompts consistently differed from the sealed vLLM output digests, so cross-engine reference-validated goodput is unavailable. [96 requests/s receipts](results/gb300-engine-codesign-4081435.json)

Job `4081486` retains the same latency limits and factors at 48 requests/s. It seals the matching digests from the two 128-token SGLang arms before launch and checks the candidate against that SGLang baseline reference. This tests whether the chunk change raises SLO qualification at a lower offered load with stable within-engine outputs. The plan seal is `beda8e870d76cf76f87f4816b82afa0a5b85a18f918f200290424779ebf7eec3`.

The 512-token chunk completed all 480 requests with the router queue off, compared with 436 for the 128-token baseline. P95 time to first token among completed requests fell from 1,034 ms to 80 ms. In the larger-chunk arm, 471 requests met the first-token target and only eight met the 30 ms mean inter-token target. Eight met all three latency targets, compared with two at baseline. The router-only and joint arms qualified two and five requests respectively. Each 512-token arm had one completion that differed from the sealed SGLang reference, involving the same prompt. The two 128-token arms matched the reference on every completed response. Reference-validated goodput is unavailable for the larger chunk. [48 requests/s receipts](results/gb300-engine-codesign-4081486.json)

At 72 requests/s, separate GB300 jobs used the same 720-offer workload and the same four settings in opposite orders. Lean checked the matching SGLang reference for all completed responses. With the Dynamo queue off, moving from 128 to 512 tokens raised the count of exact-output requests meeting all three latency targets in both allocations. The joint configuration beat the chunk alone by nine in the first allocation and trailed it by 15 in the reverse allocation. This measures an engine chunk-size improvement at this workload and gives mixed evidence about the additional Dynamo queue.

| Slurm job | Baseline | Dynamo queue only | SGLang chunk only | Both changes |
| --- | ---: | ---: | ---: | ---: |
| [4082976 · original order](results/gb300-sglang-loaded-4082976.json) | 0 | 2 | 99 | 108 |
| [4083177 · reverse order](results/gb300-sglang-loaded-reverse-4083177.json) | 2 | 0 | 110 | 95 |

### SGLang decode-only CUDA graph follow-up

The best repeated queue-off setting used 512-token chunks and completed all 720 offers in both starts. P95 mean inter-token latency was **55.75–59.59 ms** against a 30 ms target, and p95 first-token latency was **216–270 ms** against a 150 ms target. The launcher disabled CUDA graphs. This leaves an engine-side question that the chunk and queue tests did not measure. [Original order](results/gb300-sglang-loaded-4082976.json) · [Reverse order](results/gb300-sglang-loaded-reverse-4083177.json)

The follow-up keeps Dynamo queueing off, the chunk and maximum prefill budgets at 512 tokens, and the SGLang output reference fixed. It compares eager decode with full decode CUDA graphs while holding prefill graphs disabled and verifying matched KV capacity. Fresh eager A/A starts measure drift before opposite-order runs on independent GB300 nodes. The graph arm must show actual replay. The primary endpoint is p95 mean inter-token latency, with the original first-token, full-response, goodput, and exact-token checks. The first comparison retains the two aggregate workers so it can reuse the qualified baseline.

The observer is pinned to the GB300 image source. It counts successful model forwards after replay or eager execution returns and records a snapshot on each side of the scored window. The hardware packet mounts the observer and seals both snapshots from both workers. [SGLang observer](sglang_decode_graph.py) · [Sealed packet builder](prepare_sglang_graph_smoke.py)

#### Checked SGLang decode graph result

Jobs `4093902` and `4093905` completed all **8,640 offers**, including the eager A/A calibrations. Both candidate workers replayed full graphs on every measured decode forward. At 72 requests/s on Qwen3-0.6B, p95 of per-request mean inter-token latency fell from **55.55–56.38 ms to 23.81–40.04 ms**, an improvement of **16.10–32.57 ms** across the four comparisons. P95 first-token latency fell by **126–147 ms**. [ABBA 4093902](results/gb300-sglang-decode-graph-abba-4093902.json) · [BAAB 4093905](results/gb300-sglang-decode-graph-baab-4093905.json)

All eager arms preserved the SGLang reference. The four graph arms changed **1, 3, 1, and 0** outputs out of 720 each. Comparing matched offer IDs in the captures placed all five changes at the fifth generated token of the same 64-token prompt. The exact arm qualified **559 versus 116** offers within the latency targets. Lean returned **inconclusive** for the pair because the other graph arms failed the output check. The repeated prompt supplies a small reproduction for a targeted test under controlled decode batch shapes. [Checked pair verdict](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)

## vLLM engine readmission and KV capacity

The 80-token-prompt replay contains engine readmissions after Dynamo has already routed the request. The new `engine-replay-admission-completions` ledger checks that the initial engine admission follows any router queue release and precedes the first token. It then checks event order, ordinals, readmission flags, counters, and that all admissions occur by the recorded terminal time. This distinguishes an engine readmission from a second visit to the Dynamo router queue.

With 48 requests arriving every 0.5 ms, a 96-token engine budget, an effective queue cutoff of 240 tokens, and cache blocks of four tokens, the vLLM model produced the following medians over five replays per configuration. Changing KV-cache capacity keeps the number of modeled workers and token budget fixed. [Checked KV capacity and admission screens](results/vllm-kv-readmissions.json)

| KV-cache blocks per rank | Qualified out of 48 | Requests queued | Requests readmitted by the engine |
| --- | ---: | ---: | ---: |
| 128 | 36 | 36 | 10 |
| 136 | 38 | 36 | 0 |
| 152 | 44 | 36 | 0 |
| 176 | 48 | 36 | 0 |
| 192 | 48 | 36 | 2 |

At the original 128-block capacity, a router gate at 75% booked decode blocks removed readmissions and qualified 30 requests. A four-sequence engine limit removed readmissions and qualified 32. The original setting qualified 36. The extra capacity at 176 blocks matched the 192-block qualification count while recording fewer readmissions. Both observations matter when ranking experiments by qualified goodput and cache cost.

On the 96-token prompt holdout with queueing still enabled, 176 blocks improved the result from 22 to 28 qualified requests. Neither setting readmitted a request. At a slower 0.75 ms offered interval with 80-token prompts, the same capacity change moved qualification from 47 to 48 and readmissions from 10 to zero. These are modeled cache allocations. The hardware comparison needs the actual bytes per KV block, occupied memory, preemption counters, and goodput at fixed GPU count. The replay uses synthetic requests and fixed forward-pass times.

Reproduce a capacity cell with `python -B -m experiments.engine_queue_budget --backends vllm --output .lake/readmission-kv-176 --prompt-tokens 80 --arrival-interval-ms 0.5 --absolute-queue-threshold-tokens 240 --kv-blocks 176` in the pinned simulation environment. The additional admission checks accepted all 390 capacity replays and 64 gate-screen replays.

## Where to extend Dyno-Lean

### First GB300 scheduling qualification

Slurm job `4080761` completed all four conditions on one GB300 node with vLLM 0.34.0. It used two GPUs and reserved all four. Each condition received the same sealed burst of 48 requests. Lean accepted the four offer and outcome ledgers and matched the capture, runtime, and allocation receipts. [Hardware result and digests](results/gb300-engine-codesign-4080761.json)

| Condition | Completed requests | Timeouts | TTFT p95 among completed requests | Peak sampled queue |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 48 | 0 | 610.0 ms | 0 |
| Dynamo queue only | 23 | 25 | 791.7 ms | 43 |
| vLLM token budget only | 48 | 0 | 278.9 ms | 0 |
| Both | 48 | 0 | 667.1 ms | 42 |

Increasing the vLLM budget from 128 to 512 was associated with a 54.3% lower p95 TTFT in this pair. Mean ITL p95 went from 20.1 to 21.3 ms. The enabled queue was sampled in both arms. Every completed candidate response matched the baseline token digest for that request. The queue-only tail covers its 23 completions. The timeouts remain in the offered-request ledger.

All four conditions qualified zero requests against the sealed 30 ms TTFT, 3 ms mean ITL, and 100 ms response limits. Client dispatch p99 stayed below 0.34 ms in all four conditions. This was one eager vLLM qualification with a fixed burst and no independent quality reference. Repeated hardware runs at a calibrated offered load and a predeclared SLO will establish whether the same direction holds in sustained serving.

Slurm job `4080917` repeated the same offers, warmup, factors and latency targets in reverse order on a second GB300 node. The launcher and comparator checked the sealed `armOrder` against the allocation receipt. Raising the vLLM budget alone again improved p95 TTFT, from 638.2 ms to 280.7 ms (56.0% lower), with 48 completions in each arm. The queue-only arm timed out 26 requests and the joint arm completed all 48 at 677.7 ms p95 TTFT. The two runs agree on the direction of the latency and completion effects under this burst. Every completed response in the repeat matched its token digest in the first job's baseline. All four repeat arms again had zero SLO-qualified requests. A separate fixed-rate experiment is needed to measure sustained goodput. [Repeat results and digests](results/gb300-engine-codesign-4080917.json)

### Sustained-load calibration on GB300

Job `4081058` offers 72 requests per second for 10 seconds, with another 500 ms to drain. It cycles the 48 original prompts, with prefix caching disabled, and uses their matching output token digests from both earlier baselines as a regression reference. The sealed latency budgets for this synthetic calibration are 150 ms to the first token, 30 ms mean inter-token latency, and 400 ms for the full response. The cutoff is fixed at 768 active prefill tokens in both queue-enabled conditions, so the vLLM budget cannot move the trigger. The seal is `84f9633afff2e9ca943d12739cfcdd8625dff206170d4dfa3aa887df52fb81d1`.

The engine budget is expected to reduce first-token latency under saturation. For a goodput gain, more requests must meet all three limits with exact reference-token agreement in the same allocated window. With four GPUs reserved and a 10.5 s window, the workload allows at most 17.14 qualified requests per allocated GPU-second. This upper bound comes from the fixed number of offers. A sweep across arrival rates is needed to measure sustainable capacity.

All arms completed and qualified 720 offers with zero reference mismatches. The vLLM budget alone moved p95 TTFT from 101.8 to 59.2 ms (41.9% lower) and p95 mean ITL from 20.36 to 19.78 ms. SLO goodput was 17.14 requests per allocated GPU-second in every arm, reaching the offered-load ceiling. No pending requests were sampled at the 768-token cutoff. The maximum client dispatch p99 was 0.28 ms. [Sustained-load receipts](results/gb300-engine-codesign-4081058.json)

Job `4081117` raises the offered rate to 120 requests/s for 1,200 total offers and reverses the arm order. It reuses the prompt mix, reference tokens, latency limits, router cutoff and observation window. The higher-rate plan seal is `b7cc3e96df48da380e9272f002930d6825eb74cd34b9a39dfa359494bbc74fe3`.

At 120 requests/s, the 128-token baseline completed 788 offers and qualified 17. The 512-token arm completed and qualified all 1,200. Lean matched every completed token digest to the reference. The qualified rates were 0.40 and 28.57 requests per allocated GPU-second. Baseline p99 client dispatch delay reached 3.51 s, versus 0.35 ms with the larger budget. Among completed streams, p95 from client dispatch to first token was 521 ms versus 65 ms. The client limited when some requests reached the baseline, so the tail and goodput ratio depend on that client. Repeat job `4081183` uses 768 client lanes versus 48 and preserves the sealed latency targets, output reference and factor settings. [Higher-load evidence](results/gb300-engine-codesign-4081117.json)

Job `4081183` completed the repeat on a second GB300 node. Client dispatch p99 was below 0.47 ms in all arms and 0.373 ms in each queue-off arm. With the queue off, the baseline completed 781 offers and qualified 18. The 512-token budget qualified all 1,200 and lowered p95 time to first token among completed requests from 3,681 ms to 62.5 ms. Reference-validated goodput rose from 0.43 to 28.57 requests per allocated GPU-second at this offered load. Lean matched every completed token digest to the sealed reference. Queue-only reached 457 pending requests and qualified 18. The joint arm qualified all 1,200 with a peak sampled queue of zero. [Client concurrency repeat evidence](results/gb300-engine-codesign-4081183.json)

Job `4081319` used the same event window, SLO, reference, 768 client lanes, and router and engine settings at 96 requests/s. The 128-token baseline completed 778 and qualified 29 of 960 offers. The 512-token budget qualified all 960 and reduced p95 first-token latency from 2,165 ms to 62.5 ms. Client dispatch p99 stayed below 0.37 ms in every arm. Lean matched every completed token digest. Queue-only qualified 29 and reached 210 pending requests. [96 requests/s evidence](results/gb300-engine-codesign-4081319.json)

| Offered requests/s | Qualified with 128 tokens | Qualified with 512 tokens | Baseline goodput per allocated GPU-second | 512-token goodput per allocated GPU-second |
| ---: | ---: | ---: | ---: | ---: |
| 72 | 720/720 | 720/720 | 17.14 | 17.14 |
| 96 | 29/960 | 960/960 | 0.69 | 22.86 |
| 120 | 18/1,200 | 1,200/1,200 | 0.43 | 28.57 |

These three queue-off observations place the 128-token budget's transition away from full qualification between 72 and 96 requests/s for this 10-second fixture. The 512-token budget still qualified the full workload at the highest tested rate of 120 requests/s. The 72 requests/s job used 48 client lanes and reported p99 dispatch below 0.28 ms in all arms. The higher-rate checks used 768 lanes.

### Further checks

1. **Join Dynamo admission and engine iterations.** Start with a timed-event differential test of the actual [`PolicyQueue`](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/admission/src/queue.rs) against a Lean model, using controlled clock offsets, explicit deadlines, cancellation and capacity transitions. Then record stable request and attempt IDs, worker generation, effective per-step capacity, and issued versus committed work at the real engine. Check budgets and reservation cleanup across cancel, preempt, and retry. Under a calibrated service model, a feasible schedule and a separately proved resource bound can establish how far a candidate is from the model's optimum. A matched real-engine run should measure goodput, p99 TTFT and inter-token latency, and recompute under fixed offered load.
2. **Add a verifier alongside Planner live retuning.** Score complete offered-request ledgers on a held-out window and account for GPU-seconds and startup delay. Retuning already searches router and Planner knobs. Dyno-Lean can provide a reproducible decision record and a check on the declared budget before testing new settings. [Planner configuration and retuning](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/planner/planner-guide)
3. **Exercise KV fetch hints and recovery.** Join router hints with engine transfer completion, local prefix availability and worker generation. Check fallback on eviction or stale source state. For a GPU A/B, measure useful bytes, recompute avoided, and tail latency under identical topology and cache warmth. [Router configuration](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/configuration-and-tuning)
4. **Model Global Router and Sidecar failover.** Check routing after a pool retires and request-attempt cleanup across a worker restart. Record output continuity and recovery goodput for each injected outage. Use the supported retry contract for the tested path. [Global Router design slides](https://ai-dynamo.org/slides/global-router.html) · [Released Sidecar features](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.0)
