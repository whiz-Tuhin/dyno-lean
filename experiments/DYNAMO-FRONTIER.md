# Dynamo whole-system performance campaign

The [system portfolio](CAMPAIGN-PORTFOLIO.md) covers KVCR, Atrium, SCALA, Dynamo Sandbox, and ARX.

Maximize valid, SLO-qualified work per accelerator-second at a fixed offered workload and quality target. Measure the best sustainable goodput on the same hardware and report the distance to the applicable resource bound. Evaluate whether the agents help by running a conventional search with the same time and GPU budget.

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

## From a model to a real run

If a workload requires at least 80 GB of reads from a resource that can deliver at most 8 GB/s, it needs at least ten seconds on that resource. Compute, memory, network, CPU, and mandatory stage ordering each give a floor. Take the maximum when resources can overlap. Add runtimes along a path where stages must run in order. A valid floor uses required work and upper bounds on service rates. Observed trace times explain where a particular run spent time.

[Envelope.lean](../DynamoVerification/Envelope.lean) proves a completion limit for a declared finite resource model. A feasible witness that reaches the limit certifies that model's optimum. Report the hardware measurements, assumptions, bound, and uncertainty together. When the bound is loose, profile or improve the model before changing policy.

The first experiment calibrates actual Dynamo HTTP with CPU Mocker. Both arms use the same native library. An open-loop client sends the same 64-token prompts at fixed rates and counts dispatch delay in the 50 ms first-token and 65 ms full-response budgets. The `check-live-serving` command verifies that each ordinal appears once in order, the stream produced the expected output length, and the measured latencies yield the reported SLO count.

At 600 requests/s, all 14,400 streams completed and 14,394 met both latency limits. Lean accepted all eight ledgers after the run. The median paired qualification-rate difference was zero. The median paired p95 first-token latency ratio was 0.903 with the same binary in both arms. A tail-latency change of that size alone is weak evidence of a code benefit at this test size. [Paired results](results/fixed-offer-mocker-aa-600.json)

At 900 requests/s with 64 client lanes, all 14,400 streams completed and Lean accepted every ledger. Only 2,685 met both measured budgets. Client dispatch delay reached 77.4 ms at p99 in the slowest arm, enough to consume the 50 ms TTFT budget before the HTTP request left the client. At 128 lanes, 1,933 of 14,400 met both budgets, and the worst arm's p99 dispatch delay reached 109.9 ms. The controller held the picker comparison and moved the next calibration to 750 requests/s. [64-lane results](results/fixed-offer-mocker-aa-900.json) · [128-lane results](results/fixed-offer-mocker-aa-900-128-lanes.json)

At 750 requests/s, the control and picker comparison each completed 14,400 requests within both budgets. Lean accepted every ledger. The median paired p95 TTFT ratio fell 5.81% in the picker comparison, within the range observed with identical builds. SLO-qualified goodput was unchanged. The next calibration probes 825 requests/s. [750 A/A](results/fixed-offer-mocker-aa-750.json) · [750 picker A/B](results/fixed-offer-mocker-picker-ab-750.json)

The desk controller starts one ready serving job per timer tick under the existing campaign lock. The cached `5539b33` build is the instrument baseline. A picker comparison requires a matching control result, Dynamo revision, digest, and profile. It also requires each control arm's p99 dispatch delay to stay within 10% of its TTFT budget. Setup failures retain their logs. Once no serving job is ready, the timer runs its existing agent-led component loop.

The next research comparison targets [Dynamis issue 045](https://gitlab-master.nvidia.com/peili/dynamis/-/blob/41d8716c4c70b3ed0b9e43c26d472fd5c09d584c/issues/045-replay-misses-router-queue-harm.md), where a prefill queue looked faster in replay and slower in two hardware trials. Join queue wait, engaged scheduler policy, prefill occupancy, and KV transfer progress. Predict the sign of a held-out load point before reading the hardware result. On GB300, match model, engine runtime, placement, arrivals, quality and warmup, then reverse arm order and repeat before reporting a gain.

The initial DeepSeek V4.1 Flash AgentX pair measured +0.61% total tokens/s/GPU, +0.55% output tokens/s/GPU, +2.59% p90 TTFT, and −2.38% p90 ITL. The candidate-first job reuses the original input seal and native builds. Keep the two pair results visible independently so any run-order effect can be inspected.

## Desk and website

The controller reads its private `serving.json` profile from the campaign state directory. It records jobs by ID and rate, with a candidate build path and control ID for comparisons. Run `lake build` for the verifier and provision the matching Dynamo native libraries before enabling the queue. Archive interrupted or failed directories before retrying so the next attempt has clean output. The [owner-private website](https://dyno-lean-performance-campaign.nvidia.chatgpt.site) receives numeric evidence and run status. The workstation dashboard retains raw results.

## Energeia contribution

Propose an optional record tied to a Dynamis result pair. Include the metric name, unit, direction, sample size, uncertainty, workload and build digests, measurement tier, and Lean verdict/checker digest. Keep TTFT p90 explicit because the legacy pair parser assumes TTFT mean. Retain failed and flat comparisons with the same fields. This is an integration proposal for Pei.
