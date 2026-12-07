# Dynamo whole-system performance campaign

The [system portfolio](CAMPAIGN-PORTFOLIO.md) covers KVCR, Atrium, SCALA, Dynamo Sandbox, and ARX.

Maximize valid, SLO-qualified work per accelerator-second at a fixed offered workload and quality target. Measure the best sustainable goodput on the same hardware and report the distance to the applicable resource bound. Evaluate whether the agents help by running a conventional search with the same time and GPU budget.

The router campaign is one part of this effort. Roadmap items guide integration and identify work already underway. A measured bottleneck can justify changing an existing component, splitting a responsibility across components, introducing a new path, or testing a change in an engine fork. Keep the incumbent configuration and implementation as controls. Start a new component only when the current interface prevents a measured opportunity or the existing design cannot satisfy the correctness constraint at the target cost. [Router campaign and first experiments](ROUTER-CAMPAIGN.md)

## Measure distance to a serving limit

For each workload and hardware envelope, report the strongest serving run, the best feasible configuration found by the search, and the relevant resource bounds. Use measured stage capacity under the same precision, context and hardware when estimating useful GPU work, HBM traffic, and KV transfer. Use the joined request events to see which stages can overlap. Use sustained goodput under rising offered load to find the knee where client-visible latency or quality begins to fail. Serving every request in one load cell establishes a feasible point. The highest offered rate in the sweep establishes the measurement range.

| Area | Measure before changing code | Candidate when evidence supports it |
| --- | --- | --- |
| Router and frontend | CPU cycles per admitted request, allocation and queue contention, queue residence by class, routing accuracy given measured KV state | Redesign admission and dispatch ownership, replace a costly selection hot path, or move independent work off the critical path |
| Prefill/decode and distributed runtime | Prefill completion, decode KV-ready and first useful decode, transfer bytes, routed versus recomputed work, GPU idle time with eligible work | Change overlap, remote-versus-local choice, transport stages, or how engine capacity is reserved |
| Engine and GPU | Useful and wasted token work, per-stage service capacity, memory traffic and usable batch sizes at matched quality | Change vLLM, SGLang or TensorRT-LLM scheduling, KV reservation, kernel dispatch, or compute/communication overlap |
| Distributed placement | Transfer and queue penalties across hardware and links, cache locality, per-pool load and fault recovery | Introduce placement or replication policies when existing controls leave a qualifying system-level gain |

Compare with the strongest stock configuration and use a separate held-out workload before promoting a candidate. Cover single-node and multi-node runs, more than one engine where the mechanism is shared, and both synthetic and representative agent workloads. Keep these as independent measurements. Attribute each gain to the workload, hardware and revision that produced it. Lean checks the selected bounds, invariants and benchmark accounting. Measured service rates and actual hardware telemetry determine the size of the gap.

```mermaid
flowchart LR
    A[Fixed arrivals and latency budgets] --> B[Lean checks workload and outcomes]
    A --> C[Resource envelope and feasible witness]
    B --> D[CPU component tests and simulation]
    C --> D
    D --> E[Actual Dynamo HTTP with CPU Mocker]
    E --> F[Paired real-engine AgentX or AgentPerf]
    F --> G[Held-out confirmation and evidence ledger]
    G --> A
```

## Methods

| Project | Practice to reuse |
| --- | --- |
| [Dynamis](https://gitlab-master.nvidia.com/peili/dynamis) | Match trace, runtime, and hardware. Verify policy engagement and keep the run receipts. Its existing same-server experiment drivers cover narrower changes than whole-engine replacements. |
| [SOLIS-Auto](https://gitlab-master.nvidia.com/compute/solis/solis-auto-core/-/blob/056347cb3f542370b8bcd24a182e2e9d160993f9/prompts/claude_overview.md) | Model costs first. Spend GPU time on falsifiable gaps. Measure variation with identical builds before claiming a win. |
| [ARIA-OP](https://gitlab-master.nvidia.com/nbommi/aria-op) | Test below saturation, near the knee, and in overload. Keep quality, SLO, and cost trade-offs visible. |
| [Energeia](https://gitlab-master.nvidia.com/peili/energeia) | Retain failed predictions, flat results, and improvements. Attach checked evidence to the existing ledger. |

[A2Optimizer](https://arxiv.org/abs/2611.36831) evaluated a simulation-to-hardware agent loop. [InferenceBench](https://arxiv.org/abs/2607.20468) found a strong equal-budget conventional search baseline. [BLIS](https://arxiv.org/abs/2610.14255) validated two simulation-discovered policies on hardware. Track elapsed time and GPU-hours to the first confirmed goodput gain. Use [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) for the SLO goodput framing.

## Ranked experiments

The December 5 audit covered current public changes and internal campaigns. These are lower-overlap evaluation gaps. Individual ownership still needs confirmation. The latest stable release is [Dynamo v1.7.1](https://docs.nvidia.com/dynamo/latest/reference/releases). Keep each experiment's revision explicit.

| Priority | Experiment | Existing work to reuse |
| --- | --- | --- |
| Admission × engine scheduling | Join admission, issued/committed engine work, expiry, and cancellation by request and attempt. Check exactly-once capacity release and prefill starvation. | [Queue semantics](https://github.com/ai-dynamo/dynamo/pull/20124), [queue telemetry](https://github.com/ai-dynamo/dynamo/pull/20143), [selection replay](https://github.com/ai-dynamo/dynamo/pull/20087) |
| Mocker-to-GPU calibration | Score sign and rank agreement on held-out policies. Identify whether errors come from queue residence, transport, or engine timing. | [Three-engine parity harness](https://github.com/ai-dynamo/dynamo/pull/19099), [Autoscaling Gym](https://github.com/ai-dynamo/dynamo/pull/19951) |
| Prefill-to-decode handoff | Check the feasible overlap between prefill, KV transfer, and first decode. Compare warm-cache local work with remote transfer or recompute. | [SGLang stage spans](https://github.com/ai-dynamo/dynamo/pull/19834), [Evolving Infra](https://arxiv.org/abs/2611.12304) |
| Engine scheduling | In vLLM, SGLang, and TensorRT-LLM, account for useful, issued, and discarded tokens for a fixed mixed workload. Compare one batch-cap or graph coverage change where profiling shows a bottleneck. | [vLLM spans](https://github.com/ai-dynamo/dynamo/pull/19833), [TensorRT-LLM spans](https://github.com/ai-dynamo/dynamo/pull/19835), [VelServe](https://arxiv.org/abs/2611.18392) |
| Frontend and sidecar saturation | Compare real tool-call text with exactly equivalent token IDs. Vary CPU placement and cache warmth, then measure the load at which goodput stops increasing. | [Tokenizer cache](https://github.com/ai-dynamo/dynamo/pull/19140), [GraphTok](https://arxiv.org/abs/2610.13325) |

Follow with independent workload families for Global Router, Planner, Operator, restart/recovery, and multimodal serving. For recovery, measure time to restore qualified capacity and charge standby and warmup GPU-seconds.

## Dynamo × engine experiment

Start at the boundary between Dynamo admission and the engine scheduler. Admission determines which requests get a worker, while the engine decides which requests actually get token and KV capacity in each iteration. Capture what the router expected, what the engine scheduled, and when the reservation was released. Compare native token budgets in vLLM, chunked prefill and KV reservation in SGLang, and iteration scheduling in TensorRT-LLM on a workload served through Dynamo. A candidate rewrite can target the queue-to-scheduler contract if the trace shows avoidable GPU idle time, starvation, or wasted reservations at that boundary. The next alternatives are the KV delivery work that blocks decode and frontend CPU work on the critical path. Keep the changes on experiment branches or private forks and qualify each with matched runs before proposing upstream changes.

The December 7 public roadmap review found adjacent work on [queue policy](https://github.com/ai-dynamo/dynamo/pull/19526), [KV hint inventory](https://github.com/ai-dynamo/dynamo/pull/20220), [planner decode budgets](https://github.com/ai-dynamo/dynamo/pull/19356), and [three-engine Mocker parity](https://github.com/ai-dynamo/dynamo/pull/19099). Use these efforts as starting points for a cross-layer comparison.

Run the same workload in four conditions. With a fixed GPU and time budget, count successful requests that meet TTFT, mean ITL, and full-response budgets. The interaction is `joint − Dynamo-only − engine-only + baseline`. When the engine-only condition scores 46, the Dynamo-only condition scores 10, and the baseline scores 16, their separate changes sum to 24 additional requests. The observed joint score of 20 amounts to four additional requests, leaving an interaction of −20. Dyno-Lean checks the underlying offer ledger and proves that the interaction plus the two individual effects equals the joint effect.

The first application checked 120 archived Dynamo Mocker arms, with 48 offers per arm. At the high offered rate the vLLM model met SLOs on 46 engine-only requests and 20 joint requests in every repeat. The TensorRT-LLM model hit 48 for both. The SGLang model also hit 48 for both, and the queue never engaged. These modeled timings nominate the vLLM queue and budget interaction for hardware measurement. The recorded replays share deterministic workload shapes and use calibrated model times. [Lean-checked replay results](results/engine-codesign-replay.json)

The queue threshold in the tested Dynamo revision is a fraction of the worker's advertised prefill token capacity. Changing the engine budget can therefore change both scheduling and the absolute threshold. Record the advertised capacity and the number of requests that actually queue in each arm. On SGLang, set `--max-prefill-tokens` explicitly so discovery advertises a per-step prefill limit. Add a second four-way comparison with an equivalent absolute queue threshold if the first GPU run shows an interaction.

Reproduce with `python3 -B -m experiments.check_engine_codesign --source <native-replay-directory> --output <new-directory>`. The adapter verifies the saved workload and JSONL digests, invokes Lean once per repeat and engine, and compares the counts to the original native replay. For GPU runs, capture backend-confirmed reservation and dispatch events, record quality and exact artifact hashes, and keep p95 and p99 tails alongside SLO-qualified requests per GPU-second. Use same-build controls and repeat on a held-out load point before declaring a gain.

### Collect four live HTTP runs

Generate a version 1 `codesign-http-plan` JSON file before starting any arm. Include `schemaVersion`, `kind`, `model`, `gpuCount`, `concurrency`, `windowUs`, `ttftUs`, `meanItlUs`, and `responseUs`. Pin `routerBaseline`, `routerCandidate`, `engineBaseline`, and `engineCandidate` to independently recorded configuration fingerprints. In `requests`, list `id`, `arrivalUs`, `prompt` as an array of token IDs, and `outputTokens` for each offer. For a deterministic quality check, include `expectedTokenSha256` for each offer from a qualified reference run. Compute it as `sha256(json_bytes(token_ids))` using [the repository's canonical encoding](../dynosim/capture.py). The last offer needs room for its full response budget within the fixed window.

Start each arm with its pinned runtime and the same warmup. Keep the allocated GPUs reserved throughout the measurement window. With Dynamo listening locally, run the capture command once per arm with the fingerprints recorded from the running frontend and engine. Change only Dynamo admission in `routerOnly` and only the engine token budget in `engineOnly`. Apply both in `joint`. Keep Slurm placement, loaded library and config digests, and warmup receipts alongside the captures. Rotate the arm order across repeated allocations. On a whole-node partition, `gpuCount` records the devices used and `allocatedGpuCount` records the devices reserved. Lean charges all allocated GPU-seconds.

```bash
python3 -B -m experiments.live_engine_codesign capture --plan plan.json \
  --arm baseline --port 18769 --router "$ROUTER_FINGERPRINT" \
  --engine "$ENGINE_FINGERPRINT" --output baseline.json
python3 -B -m experiments.live_engine_codesign compare --plan plan.json \
  --output checked baseline.json routerOnly.json engineOnly.json joint.json
```

The runner schedules the same offers regardless of how many earlier requests are in flight. Actual dispatch can lag when all client lanes are busy. The runner records that lag, retains partial streams, and counts unfinished requests as timeouts at the window boundary. TTFT starts at scheduled arrival and includes opening a local HTTP connection. Mean ITL uses client-observed first and last token events, with grouped SSE tokens sharing an arrival timestamp. The capture runner hashes each emitted token stream. Lean checks the request ledgers, factor assignments and exact agreement with the sealed reference digests. It returns a reference-validated count only when the reference covers every offer and every completed output matches it. Divide the checked counts by the same allocated GPU-seconds. The launcher supplies GPU count and runtime fingerprints. Verify those against the allocation and process receipts before attributing a change to either factor.

### GB300 queue and budget qualification

The [Slurm recipe](ops/gb300_engine_codesign.sbatch) launches Dynamo and vLLM with fresh processes and isolated discovery for each condition. It uses the ARM64 baseline Dynamo wheels and digest-recorded vLLM container from the KV-transfer qualification. The live experiment changes settings within that build. Eager execution and disabled prefix caching keep the initial run focused on queue and batch-budget behavior. The launcher checks the current queue threshold from the frontend's config dump and the advertised vLLM budget and DP size from the live model deployment card. It samples pending requests every 50 ms plus scrape time. Positive samples establish queue activity. Zero samples leave brief queue events unresolved.

The first profile schedules 48 tokenized offers on two GB300s, staggered by 500 µs. It alternates 64-token and 256-token prompts, requests eight output tokens, and compares 128 versus 512 batched tokens with queueing off or set to 0.35. The respective nominal queue thresholds are 44.8 and 179.2 active prefill tokens. Use this profile to qualify setup and queue engagement. A quality reference and repeated measurements of sustained load are required for a production performance claim.

The [CPU threshold sweep](ENGINE-SCHEDULING.md#match-the-queue-threshold-across-engine-budgets) nominates a second profile with an absolute cutoff. For a first mixed-prompt trial, use 768 tokens, three times the longest test prompt, and declare `prefill-queue-tokens:768` as the plan's `routerCandidate`. Replace the recipe's `--queue-threshold 0.35` with `--queue-threshold-tokens 768`. Both engine budgets then get the same queue trigger. The launcher computes the fraction for each budget, verifies it through the live config, and requires that its product with the advertised budget realizes the declared cutoff exactly.

Stage the source, sealed plan, and model in shared storage. The Lyris `gb300` partition allocates the whole four-GPU node, so seal `gpuCount: 2` and `allocatedGpuCount: 4` for the two-engine-GPU profile. Pass the runtime root used for job `4079204` as the first argument.

```bash
sbatch --nodes=1 --ntasks=1 --exclusive --time=00:25:00 \
  --account="$ACCOUNT" --partition="$PARTITION" gb300_engine_codesign.sbatch \
  "$RUNTIME_ROOT" "$SOURCE_ROOT" "$PLAN" "$MODEL_DIR" \
  --base-budget 128 --engine-budget 512 --queue-threshold 0.35 --gpu-devices=0,1
```

After collecting the run, link the launcher receipt to Lean's comparison. This checks the plan and allocation digests along with each arm's capture, runtime readback, and queue samples.

```bash
python3 -B -m experiments.live_engine_codesign compare --plan "$PLAN" \
  --gb300-receipt "$RUN/arms/launch-receipt.json" --output checked \
  "$RUN"/arms/{baseline,routerOnly,engineOnly,joint}/capture.json
```

### GB300 KV-capacity qualification

The [vLLM capacity replay](ENGINE-SCHEDULING.md#vllm-engine-readmission-and-kv-capacity) motivates a second use of the same recipe. Hold the advertised engine budget at 384 tokens in each condition and change vLLM's block override from 128 to 176 on the engine axis. On the router axis compare queue-off with an effective 960-token prefill cutoff. The staged workload has 48 offers on two GPUs with a 320-token prompt and 32 output tokens per offer. With 16-token cache blocks, this preserves the 20 prompt blocks per request used in the 80-token replay. The GPU forward times and hardware queue behavior still need measurement.

Pair the sealed factors `vllm-token-budget:384/kv-blocks-per-rank:128` and `vllm-token-budget:384/kv-blocks-per-rank:176` with the recipe's arguments below. The launcher uses one independent vLLM worker per GPU in capacity mode. Each must advertise the exact configured block count in its own model card before requests are measured. This avoids treating a data-parallel average as a per-GPU measurement.

```bash
sbatch --nodes=1 --ntasks=1 --exclusive --time=00:25:00 \
  --account="$ACCOUNT" --partition="$PARTITION" gb300_engine_codesign.sbatch \
  "$RUNTIME_ROOT" "$SOURCE_ROOT" "$KV_PLAN" "$MODEL_DIR" \
  --base-budget 384 --engine-budget 384 --base-kv-blocks 128 --engine-kv-blocks 176 \
  --block-size 16 --max-model-len 1024 --queue-threshold-tokens 960 --gpu-devices=0,1
```

The receipt includes the worker capacity readbacks and vLLM's preemption counters before and after the fixed window. A missing series, a reset, or a label change yields an unavailable result. The counter is a worker aggregate. It cannot attribute preemption to an individual request. Use the same receipt join as above to report measured goodput, tail latency, block count, and preemptions. A matched capacity run also needs actual KV bytes and a complete quality reference before promoting the result.

## From a model to a real run

If a workload requires at least 80 GB of reads from a resource that can deliver at most 8 GB/s, it needs at least ten seconds on that resource. Compute, memory, network, CPU, and mandatory stage ordering each give a floor. Take the maximum when resources can overlap. Add runtimes along a path where stages must run in order. A valid floor uses required work and upper bounds on service rates. Observed trace times explain where a particular run spent time.

[Envelope.lean](../DynamoVerification/Envelope.lean) proves a completion limit for a declared finite resource model. A feasible witness that reaches the limit certifies that model's optimum. Report the hardware measurements, assumptions, bound, and uncertainty together. When the bound is loose, profile or improve the model before changing policy.

The first experiment calibrates actual Dynamo HTTP with CPU Mocker. Both arms use the same native library. An open-loop client sends the same 64-token prompts at fixed rates and counts dispatch delay in the 50 ms first-token and 65 ms full-response budgets. The `check-live-serving` command verifies that each ordinal appears once in order, the stream produced the expected output length, and the measured latencies yield the reported SLO count.

At 600 requests/s, all 14,400 streams completed and 14,394 met both latency limits. Lean accepted all eight ledgers after the run. The median paired qualification-rate difference was zero. The median paired p95 first-token latency ratio was 0.903 with the same binary in both arms. A tail-latency change of that size alone is weak evidence of a code benefit at this test size. [Paired results](results/fixed-offer-mocker-aa-600.json)

At 900 requests/s with 64 client lanes, all 14,400 streams completed and Lean accepted every ledger. Only 2,685 met both measured budgets. Client dispatch delay reached 77.4 ms at p99 in the slowest arm, enough to consume the 50 ms TTFT budget before the HTTP request left the client. At 128 lanes, 1,933 of 14,400 met both budgets, and the worst arm's p99 dispatch delay reached 109.9 ms. The controller held the picker comparison and moved the next calibration to 750 requests/s. [64-lane results](results/fixed-offer-mocker-aa-900.json) · [128-lane results](results/fixed-offer-mocker-aa-900-128-lanes.json)

At 750 requests/s, the control and picker comparison each completed 14,400 requests within both budgets. Lean accepted every ledger. The median paired p95 TTFT ratio fell 5.81% in the picker comparison, within the range observed with identical builds. SLO-qualified goodput was unchanged. The next calibration probes 825 requests/s. [750 A/A](results/fixed-offer-mocker-aa-750.json) · [750 picker A/B](results/fixed-offer-mocker-picker-ab-750.json)

The desk controller starts one ready serving job per timer tick under the existing campaign lock. The cached `5539b33` build is the instrument baseline. A picker comparison requires a matching control result, Dynamo revision, digest, and profile. It also requires each control arm's p99 dispatch delay to stay within 10% of its TTFT budget. Setup failures retain their logs. Once no serving job is ready, the timer runs its existing agent-led component loop.

The next research comparison targets [Dynamis issue 045](https://gitlab-master.nvidia.com/peili/dynamis/-/blob/41d8716c4c70b3ed0b9e43c26d472fd5c09d584c/issues/045-replay-misses-router-queue-harm.md), where a prefill queue looked faster in replay and slower in two hardware trials. Join queue wait, engaged scheduler policy, prefill occupancy, and KV transfer progress. Predict the sign of a held-out load point before reading the hardware result. On GB300, match model, engine runtime, placement, arrivals, quality and warmup, then reverse arm order and repeat before reporting a gain.

The baseline-first DeepSeek V4.1 Flash AgentX pair measured +0.61% total tokens/s/GPU, +0.55% output tokens/s/GPU, +2.59% p90 TTFT, and −2.38% p90 ITL. The candidate-first pair reused the original input seal and measured +1.64%, +0.95%, +8.19%, and +3.71%, respectively. These were tests of the earlier text hashing patch. The paired profiles served different request counts and the reverse-order baseline recorded one empty response. Higher SLO-qualified goodput remains unestablished.

## ARIA experiment for the prefill-to-decode handoff

An ARIA channel report started from an already tuned Qwen3.8 Pareto point, profiled short DRAM and matrix-engine utilization gaps, and reported 7.2% higher throughput per GPU and 11.3% lower decode ITL with bit-exact changes. Reuse the same method at Dynamo's system boundary. Align router, engine, transfer, and GPU timelines and determine why a ready-to-run decode batch has no GPU work. Use a fine-grained GPU profile when the regular stage spans place the gap inside the GPU execution interval. [ARIA profiling report](https://nvidia.enterprise.slack.com/archives/C0AUHBD76QH/p1795799460186759)

1. Start with Dynamo and vLLM on the same GB300 allocation. Reuse one workload and tag every event with request, attempt, and reservation IDs. Join prefill ready, destination reservation, DMA issue and completion, first decode launch, cancellation, and release. Charge network bytes, recomputed tokens, GPU idle intervals, and GPU-seconds to the same trace. Check the baseline below saturation, near its goodput knee, and under overload.
2. Give Lean a small protocol for one request attempt and its KV blocks. A decode launch requires a verified contiguous prefix in buffers still held by that attempt. A cancelled or superseded transfer may complete, but its completion cannot make data available to a new attempt. Every acquired reservation releases exactly once, after the last relevant GPU or DMA operation. Replay duplicate and reordered completions before using the checker on matched engine traces.
3. If profiling finds link work queued while the GPU has useful work available, compare the current scheduler with a bounded earlier receive window. Verify whether the existing vLLM async remote-prefill path already overlaps those loads. If the connector is already issuing them early, use the trace to find whether decode admission, transport contention, or HBM pressure is limiting overlap. [vLLM scheduler configuration](https://docs.vllm.ai/en/stable/api/vllm/config/scheduler/)
4. Pass the campaign a runnable workload and a result record carrying both native digests, the Lean verdict and checker digest, output quality, and the paired goodput and tail-latency metrics. Promote after the gain repeats at a held-out arrival rate and passes the real engine's acceptance checks. ARIA's speculative decoding discussion shows why acceptance length belongs in the record for speculative workloads. [ARIA quality gate discussion](https://nvidia.enterprise.slack.com/archives/C0AUHBD76QH/p1793051101655779)

The first Astra review recommends a baseline-only trace before changing scheduling. Check the active NIXL connector and Dynamo's precomputed bootstrap branch. The NIXL push scheduler can already register destination blocks at allocation. A request wait exposes an optimization only when it lies on the critical path and the GPU has no feasible alternative decode work. Record reserved HBM block-seconds and preemptions so any earlier reservation is charged to the result.

[HandoffReplay.lean](../DynamoVerification/HandoffReplay.lean) starts with one request, two attempts, and separate KV reservations. It accepts a reordered copy with a duplicate completion and a late completion from a cancelled attempt. It rejects stale or incomplete decode, duplicate release, release during DMA or decode, and reservation beyond capacity. The model still needs an adapter that derives attempt identity, block validity, and event ordering from real engine telemetry.

Run `python3 -B -m experiments.vllm_handoff_probe` in the selected vLLM image to compare the model's cancellation rule with the installed scheduler and allocator. The probe injects an old completion while the retry is waiting, checks that only the old allocation drains, and then delivers the retry's completion. It records source digests and selected token and block counts. This tests the real scheduler with simulated transport and model output. It uses whole-request NIXL callbacks, so it cannot establish per-block transfer integrity or a GPU speedup.

GB300 job `4081466` used the pinned Dynamo build and vLLM 0.34.0 with one prefill GPU and one decode GPU on the same node. Two real responses named distinct workers for the two roles. The decode worker recorded two NIXL transfers totaling 88,080,384 bytes, 768 external prompt tokens and zero locally computed prompt tokens. The prefill worker counted 768 computed prompt tokens. Validation joined the model cards, HTTP roles and worker-labeled counters, counting repeated identical metric series once. This qualifies the handoff path for the fixture. A performance comparison still needs a fixed offered load, matched SLOs, and timing on both sides of the transfer. [NIXL smoke evidence](results/gb300-nixl-smoke-4081466.json)

### Match aggregate and disaggregate serving on GB300

Job `4081679` uses the previous 72 requests/s vLLM offers and sealed token digests. Each arm serves the same 720 requests on two active GB300s, with four reserved for each arm under the exclusive-node allocation. The two layouts are two aggregate workers and one prefill plus one decode worker with NIXL. Both layouts run with the same 512- and 1,024-token vLLM budgets, prefix caching disabled, and the Dynamo prefill queue off. Compare layouts at each fixed budget. The four-arm ledger checks that every scheduled offer is accounted for and applies the same 150 ms first-token, 30 ms mean inter-token, and 400 ms response targets. The plan seal is `30d6a83efd8d104abedc01e11fa617676d9880cf84168490327a6293113347f3`.

Use `--disaggregation --base-budget 512 --engine-budget 1024` with the GB300 launcher and the plan order `baseline routerOnly joint engineOnly`. The launcher checks the role and batch budget on both model cards. A disaggregated sentinel establishes that the frontend reached the registered prefill and decode workers. Worker-labeled counter deltas record local compute, externally supplied prompt tokens, NIXL transfer activity, and vLLM queue and stage times. Engine counters use before/after scrapes with a short post-window export delay. HTTP goodput comes from the fixed observation window. These counters describe activity across the arm and cannot establish the critical path of an individual request.

All four arms completed all 720 requests. At 512 tokens, aggregate and disaggregate qualified 720 and 129 respectively. At 1,024 tokens the counts were 720 and 225. Every disaggregated SLO miss exceeded the first-token budget. Its p95 was 213.3 ms at 512 and 177.0 ms at 1,024, versus 60.2 ms in both aggregate arms. In each disaggregated arm the same two 256-token prompts differed from the sealed reference on all 15 repeats, for 30 mismatches per arm. Their output digests agreed across the two disaggregated arms. Both aggregate arms matched all 720 references. Reference-validated goodput is unavailable for the disaggregated arms.

Each disaggregated decode worker received all 115,200 prompt tokens through 720 NIXL transfers totaling 13,212,057,600 bytes. The reported transfer time averaged 1.14 ms per transfer at either budget. On the same decode workers, vLLM's reported request queue time averaged 56.5 ms at 512 and 47.3 ms at 1,024. These arm-level observations motivate a request-correlated trace of decode admission and ready KV. The latency and repeatable output differences need separate follow-up checks before modifying the handoff. [Checked four-arm benchmark](results/gb300-engine-codesign-4081679.json)

### Isolate the handoff output divergence

Job `4081743` retains the two divergent 256-token prompts and two matching prompts of the same length from the sealed `4081679` workload. It serves each prompt four times per layout and token budget, with one client lane and 750 ms between scheduled offers. Every request generates eight tokens with greedy sampling. The plan seal is `1e96616172099a86d538927a881db9cb6056d09c5638b436115dc660f06d9330`.

With `captureTokenIds` enabled in the plan, the HTTP capture keeps the raw completion IDs and sends the offer ID as `X-Request-Id`. Its frontend writes only request-end records. Run the same `live_engine_codesign compare` command for Lean verification, then run `python3 -B -m experiments.check_handoff_isolation --plan PLAN --directory ARMS --comparison RESULTS --output RECEIPT`. The diagnostic checks that each response finished before the next scheduled offer, verifies token hashes, joins request-end records by the external ID, and locates the first token that differs from the aggregate arm at the same budget.

Lean accepted all four ledgers and the diagnostic joined all 64 frontend traces. Both disaggregated arms reproduced eight mismatches out of 16 offers, with the same token digests as the 72 requests/s run. One prompt first diverged at position 2 (`198` to `220`) and the other at position 1 (`198` to `271`). The controls and both aggregate arms matched every reference. Queue load and simultaneous requests are unnecessary to reproduce these particular output differences. Their numerical or KV-path cause remains open.

At the 512-token budget, disaggregated median client TTFT was 65.30 ms while the frontend trace reported 21.18 ms. At 1,024 tokens the corresponding values were 64.20 ms and 21.17 ms. By comparison, the paired client-minus-trace gap for aggregate serving was about 0.33 ms. In the pinned code the same first-token latch is used in prefill and decode, so the recorded prefill event can win the latch before the first token reaches the client. The separately recorded prefill-complete to decode-first-token span was 43.91 and 42.60 ms at the two budgets. Adding that span per request left a median gap under 0.4 ms. The span includes routing, transport, and the initial decode step. The decode-side NIXL counters reported about 1.0–1.2 ms per transfer. [Checked output and frontend traces](results/gb300-handoff-isolation-4081743.json) · [First-token tracking in the pinned code](../vendor/dynamo/lib/frontend/protocols/src/request_state/tracker.rs)

Job `4081927` verified the candidate native timing correction. On identical isolated offers, the disaggregated median gap between client and trace was 41.96 ms at 512 tokens and 42.02 ms at 1,024. The candidate reduced those gaps to 0.39 ms and 0.30 ms. Its p95 absolute error stayed below 0.59 ms in all four configurations. Both aggregate configurations still agreed with the client clock. Lean accepted both offer ledgers, and all 64 matched requests produced identical token IDs across native builds within their respective layouts. This qualifies the trace correction on the isolated HTTP path. The pre-existing output divergence between aggregate and disaggregate and the causes of handoff delay remain open. [Matched build evidence](results/gb300-ttft-pair-4081927.json) · [Candidate branch](https://github.com/whiz-Tuhin/dyno-lean/tree/campaign/dynamo-ttft-reporting)

Astra's source review found that the candidate still starts mean inter-token latency at the first internal token, which can come from prefill. Replaying all 128 observations in `4081927` found that the candidate trace reported mean inter-token latency 5.89 ms and 6.00 ms above the client measurement in the two split configurations. The corresponding aggregate differences were within 0.03 ms. The same discrepancy was present in the incumbent build. The client-observed inter-token interval and the Lean SLO calculation use emitted token timestamps. [Checked timing data](results/gb300-ttft-pair-4081927.json)

### Repeat the timing check under load

Job `4082183` replays the 720 offers at 72 requests/s from `4081679` on the same Qwen3-0.6B serving configuration. Both native runtimes use the same two GB300 GPUs and the same engine image within one four-GPU allocation. The candidate runs first, reversing the build order in `4081927`. The primary comparison holds the prefill budget at 512 tokens and uses aggregate serving as a control. The same comparison at 1,024 tokens is secondary. The sealed plan digest is `fcad5f8fcbc561b79b1b38dbf8853e13c276af3dcf1d6dfd16ff97ef80630b45`.

Lean checks all offered request IDs and terminal records against the sealed workload. The timing join compares dispatch-to-first-token time with the frontend trace for completed requests and groups matches by the worker roles Dynamo reported. Offers that never emitted a first token remain in the ledger. Each timing gate requires a join to the expected route on at least 99% of offers in both builds, equal completion sets, and unchanged token IDs for matched outputs. The incumbent remote-prefill median gap must exceed 10 ms. The candidate p95 absolute gap and the incumbent aggregate p95 absolute gap must stay within 3 ms. The receipt reports client latency and SLO goodput separately. [Launcher](ops/gb300_loaded_ttft_pair.sbatch) · [Checker](check_loaded_ttft_pair.py)

Both timing gates passed. The median split-serving TTFT reporting gap fell from 132.55 to 0.39 ms at 512 tokens and from 102.83 to 0.38 ms at 1,024. Candidate p95 absolute error stayed below 0.60 ms in every arm. Lean accepted both ledgers and all 2,880 matched outputs retained identical token IDs across builds. The remaining split-serving trace excess for mean inter-token latency was 30.43 ms at 512 and 15.25 ms at 1,024 in the candidate, with aggregate controls below 0.05 ms.

In the 512-token split pair, client median dispatch-to-first-token time was 183.18 ms on the baseline and 264.91 ms on the candidate. Latency-qualified completions were 54 and 28 of 720. The 1,024-token split totals were 226 and 191. Each split arm still had 30 output differences against the aggregate reference. The aggregate arms qualified all 720 in both builds. A single order on one allocation establishes first-token trace agreement. Estimating a serving performance effect requires order-balanced repetitions, and resolving the ITL trace error requires a separate correction. [Loaded result receipt](results/gb300-loaded-ttft-pair-4082183.json)

The checked traces localize the 512-token difference to the interval from router receipt of the prefill result to its first decode token. The same-offer candidate-minus-baseline median increased 71.11 ms in that interval and 71.73 ms on the client. The decode worker's exporter mean from request enqueue to first scheduling increased from 76.73 to 147.94 ms. The aggregate mean across completed NIXL handles changed from 1.073 to 1.133 ms. These histograms describe different intervals. A request-ID join at the decode scheduler's all-rank KV-ready event would separate delay before KV is usable from the wait to schedule decode. The budget affected both workers in this capture. Hold prefill at 512 tokens and test decode at 512 and 1,024 in both orders before attributing the effect to decode capacity.

### Validate the response ITL correction

The [candidate patch](patches/report-response-token-timing.patch) uses the same response first-token boundary for TTFT and the mean ITL recorded in request traces. The router's stage metrics still use the original span. ARM64 build `4082306` supplies the candidate. Pair `4082335` uses the same 720 offers at 72 requests/s and runs the TTFT-only wheel from `4081903` first. The comparison uses the same model, engine and allocation. Its plan digest is `c781907e0bbf7d78178216375ef1a60fdbc5a31639d49391e1774a14bcd9181a`.

At each tested budget, require the incumbent split median trace ITL excess to reach 3 ms, the candidate p95 absolute ITL error to stay within 1 ms, and both builds' TTFT p95 absolute errors to stay within 3 ms. Also require the expected route and both timing samples on at least 99% of offers per build. Lean checks the complete offer ledgers, including failed requests. The output check requires the same completed request IDs and token sequences across builds. [ARM64 build](ops/gb300_build_response_timing.sbatch) · [Pair checker](check_loaded_ttft_pair.py)

On December 7, Slurm job `4079156` passed against the installed ARM64 vLLM prerelease and its `NixlPullConnector`. The old attempt held blocks 1–3 and the retry held 4–6. The late callback released the old blocks and scheduled zero retry tokens. The retry's own callback enabled one scheduled token. Cleanup restored all 15 free blocks. The image lacked KVCR, so use a separate compatible engine for the peer-transfer A/B. [Probe receipt](results/vllm-handoff-scheduler-probe.json)

The [two-rank KVCR smoke runner](ops/gb300_kvcr_smoke.sh) uses two separate observation windows. It forces the cold seed onto rank 0 and waits for KVCR fill and tier-write counters to confirm persistence. It then forces a shared-prefix request onto rank 1 and checks its response plus new remote delivery, tier-read bytes, and externally supplied prompt tokens. The runner saves all three raw Prometheus snapshots and rejects counter resets or disappeared series. This establishes peer reuse under that test's routing and topology. A timed comparison still needs to engage the production patch's continuation pruning and use paired workloads. [Dynamo's live KVCR guard test](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/tests/deploy/test_kvcr_guard.py)

Job `4079326` observed GPU-to-CPU offloading with no KVCR G2 storage configured. Job `4080853` requested G2 slots and failed at argument parsing because the pinned vLLM global `KVEventsConfig` does not accept `self_describing_kv_events`. In that image, `OffloadingSpec` reads the option from `kv_connector_extra_config`. The global config enables KV event publishing. Job `4080921` kept 128 G2 slots and passed the option through the connector. Its baseline recorded local KVCR fill and tier writes, then completed the pinned target request with zero cached tokens. The candidate arm did not run. The smoke checks both process IDs during startup so a rejected argument surfaces promptly.

Job `4081079` again persisted the seed. Its diagnostic subscriber saw zero source batches in the seed window, and the target again returned zero cached tokens. The pinned vLLM publisher connects to an explicit IPv4 endpoint and binds wildcard TCP endpoints. Both the smoke's publisher and Dynamo's subscriber had been configured to connect. Job `4081120` uses vLLM's `tcp://*:20081` bind form. Dynamo's worker code resolves the wildcard to loopback for its subscription, and the diagnostic subscriber connects on loopback. Rank 1 uses the next port. The retained event summaries record event kind and tier.

Job `4081120` completed both smoke arms. In each arm, rank 0 announced 28 persisted KVCR blocks and rank 1 retrieved 28 blocks, read 205,520,896 bytes and reused 1,792 prompt tokens. The raw rank-labeled counters match the HTTP receipts. Both arms loaded the same `_core.abi3.so` digest even though their wheel archive hashes differ. This is a peer reuse qualification on the same native code. The patch timing comparison still needs distinct libraries and evidence that the continuation guard engaged. [Peer reuse receipts](results/gb300-kvcr-smoke-4081120.json)

The candidate build log shows Cargo finished in 2.57 s without recompiling. The candidate overlay retained a timestamp older than the baseline build. Job `4081199` reapplies the verified overlay with a fresh timestamp, clears the `dynamo-kv-hints` package's cached release artifacts and checks the digests of the native libraries extracted from the wheels. [Candidate rebuild script](ops/gb300_rebuild_kvcr_candidate.sh)

Job `4081199` completed and verified distinct native digests. The baseline starts with `9835dac2` and the rebuilt candidate with `75e74c13`. Job `4081304` uses those two libraries in the same two-rank peer reuse smoke. A later performance test needs verified continuation pruning under a matched load.

Job `4081304` passed with both distinct libraries. Each arm delivered 28 blocks to rank 1, read 205,520,896 bytes and reused 1,792 prompt tokens. The visible completions matched. Run `python3 -B -m experiments.check_kvcr_pair --directory <captures> --job-id 4081304 --native-receipt <native-core-sha256.json> --output <result.json>` to verify the raw HTTP responses, source event counts, per-rank counter changes and loaded library digests. [Distinct-build smoke receipts](results/gb300-kvcr-smoke-4081304.json)

On the pinned Rust code, a test-only diagnostic observed one actual prune when a later depth-4 continuation ended below the two retained choices. A later equal-length offer with a lower source ID still won the expected tie. Lean proves that a strictly shorter source leaves both retained choices unchanged under the existing ordering invariant, regardless of attachment. Apply the [test-only diagnostic](patches/diagnose-continuation-guard.patch) after the [candidate patch](patches/skip-dominated-continuation-offers.patch) to an isolated Dynamo checkout and run `cargo test -p dynamo-kv-hints --lib -- --nocapture`. The counters exist only in the unit-test build. The GPU timed workload still needs a destination with local prefix coverage through the later continuation and competing eligible sources that establish the top two. [Native diagnostic receipt](results/kv-continuation-guard.json) · [Lean guard proof](../DynamoVerification/TransferChoice.lean)

The six-worker HTTP fixture provides a shape for the hardware qualification. Use device prefixes of length 2 and 4 on two destinations, two rooted KVCR sources reaching depths 13 and 8, and detached source intervals `[2,12)` and `[4,9)`. The depth-2 interval must reach the bucket first and extend its runner-up to 12. The depth-4 interval can then be pruned because it ends at 9. A peer read alone only shows that some eligible source was chosen. Record the actual intervals offered by the router, since evicting a G2 prefix can leave a source eligible through another cache tier. Keep the placement and requested chunks identical across arms before comparing timed runs. [Fixture source](live_transfer_worker.py) · [Source collection](../vendor/dynamo/lib/router/kv-indexer/src/lower_tier.rs)

## Desk and website

The controller reads its private `serving.json` profile from the campaign state directory. It records jobs by ID and rate, with a candidate build path and control ID for comparisons. Run `lake build` for the verifier and provision the matching Dynamo native libraries before enabling the queue. Archive interrupted or failed directories before retrying so the next attempt has clean output. The [owner-private website](https://dyno-lean-performance-campaign.nvidia.chatgpt.site) receives numeric evidence and run status. The workstation dashboard retains raw results.

When enabled, the desk reviewer checks new evidence at :00 and :30 Pacific. It uses GPT-6.2 Astra at high effort and keeps its input digests and verdict in the campaign's `reviews` directory. The experiment round starts at :10 and :40, with Sol designing the local experiment and Luna executing it. The designer receives Astra's latest recommendation and uses the existing experiment and evidence checks. The reviewer reads saved scouting notes. Slack research uses the live connector, and the desk reviewer requires no Slack credentials.

## Energeia contribution

Propose an optional record tied to a Dynamis result pair. Include the metric name, unit, direction, sample size, uncertainty, workload and build digests, measurement tier, and Lean verdict/checker digest. Keep TTFT p90 explicit because the legacy pair parser assumes TTFT mean. Retain failed and flat comparisons with the same fields. This is an integration proposal for Pei.
