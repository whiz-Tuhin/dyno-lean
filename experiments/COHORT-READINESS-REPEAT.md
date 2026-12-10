# Lower-overhead GB300 readiness repeat

Jobs `4095206` and `4095210` completed all 2,880 exact-output offers and joined all 928 selected attempts. The observer moved metrics beyond the two probe-off control comparisons. The largest absolute movements were seven versus four goodput offers, 6.637 versus 4.782 ms p95 first-token latency, and 0.647 versus 0.426 ms p95 mean inter-token latency. The contrasts moved in both directions. This makes the captured timing descriptive of the observed runs. The pair cannot distinguish recorder overhead from serving variation. [Checked pair](results/gb300-cohort-readiness-observe-pair-4095206-4095210.json)

Every selected offer issued either on its first eligible scheduler step or on the next step. Every delayed offer saw a nonempty opposite-cohort forward on the eligibility step. The table joins that step to the recorded graph mode. The interval measures host eligibility to finalized issue, which includes time between scheduler passes.

| Delayed cohort | Opposite forward mode | Offers | Median | P95 |
| --- | --- | ---: | ---: | ---: |
| Short | Long full graph | 40 | 3.604 ms | 3.966 ms |
| Short | Long eager | 262 | 23.943 ms | 25.233 ms |
| Long | Short full graph | 58 | 3.589 ms | 4.173 ms |

There were 302 delayed short offers and 58 delayed long offers out of 464 per cohort. Same-step p95 was at most 0.109 ms. All 960 measured native attempts across the probe-on arms first reached the waiting gate. The graph/eager association is compatible with different forward cadences. The trace does not partition the wait into GPU execution, result handling and host scheduling.

## How much would changing the next cohort recover?

Lean re-scored the 240 exact outputs in each of the four instrumented starts after crediting the entire observed wait before first issue whenever a request sat behind an opposite-cohort forward. The replay advanced the first token and response by that amount and held inter-token gaps and all other work fixed. It recovered **2, 7, 4, and 3** latency-qualified offers. The largest stock-repeat movement was **4**. Removing only the waits of short requests behind longer eager steps recovered the same counts and improved short-request p95 first-token latency by **14–23 ms**. The improvement applied to the short cohort. Whole-workload p95 improved by **0–7 ms** across the four starts. These bounds use the instrumented profiles, which moved beyond stock-repeat variation. [Lean and Python re-score](results/gb300-cohort-wait-headroom-4095206-4095210.json)

Of the **89** remaining misses across the four starts, **64** were 1,024-token prompts. Compare those prompts to the **56** of the same length within the first-token target after the replay. Median frontend prefill time was **73.9 vs 72.3 ms**. The frontend interval from completed prefill to the first decode token was **92.1 vs 69.1 ms**, and the decoder's recorded receipt-to-first-issue time was **0.19 vs 0.17 ms**. The frontend interval includes router dispatch, transport, KV receive, decode work and delivery to the frontend. Keep the scheduler fixed for the next diagnostic and join the same 1,024-token attempt to the native KV completion and the first decode output. That will test which part of the longer interval is exposed on the critical path. [Joined timing receipt](results/gb300-cohort-wait-headroom-4095206-4095210.json) · [Frontend timing definition](../vendor/dynamo/lib/frontend/protocols/src/request_state/tracker.rs)

The prepared first-token variant keeps the shuffled 240-offer workload and records extra events only for the 30 1,024-token prompts in each instrumented arm. It follows the native attempt from the NIXL worker publishing KV readiness to the scheduler seeing it, first issue, model result, EngineCore output queue, socket send, and the matching first client token. It uses the same monotonic clock domain and Lean checks event order, attempt uniqueness, and token identity. The issue-to-result interval includes model execution and host waiting. Isolating a device kernel requires a separate device measurement. Both run orders retain probe-off controls and check the 1,024-token latency and goodput against their own stock variation. [Prepared packet qualification](results/gb300-cohort-first-token-path-qualification.json) · [Native observer](vllm_cohort_readiness_lite.py)

## Two host timestamps and an offline join

1. Keep the existing native attempt ID and `EngineCoreRequest.external_req_id` registration. The verified frontend trace already maps the external Dynamo request ID to the sealed HTTP offer ID. Select the fixed 232 offers offline after checking the full 240-offer identity and route bijection. Registration needs an attempt fence and capture-epoch membership. It needs no per-request clock or additional transported request fields.
2. Keep a successful async KV receipt marker and scheduler step for each fenced attempt. A failed or repeated receipt invalidates that attempt. At the native waiting gate, immediately before the existing cohort veto, take the first monotonic timestamp and retain its step. All measured attempts used this path. Make a later first issue with no waiting observation fail coverage.
3. At finalized scheduler issue, walk the existing `scheduled_new_reqs` list and look up those requests in `num_scheduled_tokens`. Record the second timestamp only for the first positive issue. Require one positive token, matching attempt and object identity, and zero preemptions. A later resumed or retried attempt cannot replace the first record. The checked scheduler normally places the request in `scheduled_new_reqs` only after successful admission and uses this same scheduler output to issue work.

The timing endpoints answer whether an eligible first token waited behind another cohort. This design drops the receive and promotion **clocks**, so a separate study would be needed to time receipt-to-eligibility. Keep the existing graph-mode and step receipts for the offline join. Leave optional eligibility visit aggregates disabled in the primary repeat. Keep short, lock-protected updates for cross-thread registration, the first event transitions and the existing arm/seal barriers. Avoid locks and lookups on every running-token visit.

The original observer made at least 4,108 step-finalizer calls in the observed step spans and visited 7,680 issued token items. Every issued item also passed a native eligibility callback. These are lower bounds on recorder work, not CPU timings. The lighter recorder handles first issue for newly admitted requests rather than all scheduled items. A desk replay can compare CPU time for the two recorders on the same callback workload. If a GPU-side overhead sample is needed, collect paired thread-CPU readings around a bounded sample of scheduler calls in a separate diagnostic, with the same sampler in both conditions. Report sample coverage and CPU time separately from client latency.

## Matched repeat

Freeze the same 240 offers, output vectors, input manifests, graph guard, ready policy, P512/D512 settings, warmup order and exclusive placement. Run both opposite orders with the lighter observer and fresh probe-off same-setting repeats on each allocation. Include additional off/off block pairs if control variation is still comparable to the original probe contrasts. Report each signed probe contrast and the contemporaneous off/off spread at allocation level. Individual offers on one worker share a queue and cannot substitute for independent control runs.

The repeat can support an ordinary serving diagnosis only if both orders preserve all exact outputs and physical route identities, every selected attempt joins within its capture window, and probe effects stay within the predeclared limits on goodput, p95 first-token latency, p95 mean inter-token latency and p95 response latency. Report separate short and long tails. Reject missing or duplicate attempts, failed KV receipt, preemption, dropped records and reordered timestamps. Treat a first issue without its waiting-gate event as missing coverage. Report any new eligibility-to-issue gap pattern even if the overall latency gate passes.

If the observer passes those controls, check whether one-step delay counts and the full-graph/eager split persist in both orders. That would support a separate bounded first-token urgency experiment. An off/off-only replay can estimate whether the original contrast magnitudes are common at this allocation and load. It cannot establish what happened inside its uninstrumented scheduler.

## Reproduction

Stage the lite repeat from the sealed shuffled packet and the measured observation packet. The command writes a new directory and retains both sources. The output stages share the same probe-off calibration and opposite comparison orders. Their checker applies the perturbation gate to all offers together and separately to the short and long cohorts.

```bash
python3 -B -m experiments.prepare_cohort_readiness_lite \
  .lake/gb300-qwen8b-shuffled-length-batches-v1 \
  .lake/gb300-cohort-readiness-observe-v2 \
  .lake/gb300-cohort-readiness-lite-v1
```

For the 1,024-token first-token diagnostic, use a fresh output directory and add `--first-token-worker /path/to/pinned/base_worker.py`. The builder checks the original NIXL worker against the vLLM image's pinned source. Use `.lake/agent-campaign/gb300-cohort-first-token-path.json` as a separate tracker for that pair.

Use the [observation tracker format](COHORT-READINESS-OBSERVATION.md) with a separate tracker path and the lite stage directory. The watcher preserves the earlier experiment's tracker and receipts when invoked with the lite tracker.

```bash
python3 -B -m experiments.collect_cohort_readiness \
  --tracker .lake/agent-campaign/gb300-cohort-readiness-lite.json --watch
```

Reproduce the original step and graph audit locally.

```bash
python3 -B -m experiments.analyze_cohort_readiness_steps \
  .lake/gb300-cohort-readiness-observe-v2 \
  .lake/agent-campaign/gb300-cohort-readiness-observe/abba/4095206/captures \
  .lake/agent-campaign/gb300-cohort-readiness-observe/baab/4095210/captures
```
