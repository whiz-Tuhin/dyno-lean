# Dyno-Lean router performance campaign

The campaign improves the Dynamo router's decisions about where requests run, how long they wait and when transferring a KV cache is worth the cost. The primary metric is reference-validated, SLO-qualified requests per allocated GPU-second. We also track per-class tails and the fraction of offered work each class completes. A scheduling change that improves the aggregate by starving one class fails its acceptance check.

This track starts at the router and follows measured bottlenecks across the engine and distributed runtime. A roadmap item gives a potential integration point. Improvements must also survive independent workload and hardware comparisons. [Whole-system campaign and resource bounds](DYNAMO-FRONTIER.md#measure-distance-to-a-serving-limit)

## What Dyno-Lean has demonstrated

| Finding | Result on real GB300 serving |
| --- | --- |
| A vLLM budget can dominate the effect of a Dynamo queue setting | At 96 requests/s, changing the vLLM prefill budget from 128 to 512 took strict SLO attainment from 29 to 960 out of 960 offers, or 0.69 to 22.86 qualified requests per allocated GPU-second. Queueing alone still qualified 29. All completed outputs checked against the sealed reference matched. A separate 120 requests/s run reproduced the direction. [96 requests/s](results/gb300-engine-codesign-4081319.json) · [120 requests/s](results/gb300-engine-codesign-4081183.json) |
| Fixed disaggregation lost goodput on this workload | At 72 requests/s, two aggregate workers qualified 720 of 720 offers. One prefill and one decode worker qualified 129 at the 512-token budget and 225 at 1,024. Both layouts completed every request. The decode worker verified live KV reuse, and every SLO miss exceeded the first-token target. [Matched GB300 layouts](results/gb300-engine-codesign-4081679.json) |
| Output and telemetry checks change which candidates can be promoted | Two prompts changed output in both disaggregated arms. The differences reproduced with one request in flight. For those isolated disaggregated requests, the median client time to first token was 64–65 ms, while the frontend trace reported about 21 ms. All 64 request traces joined to their HTTP observations. [Isolated correctness and timing run](results/gb300-handoff-isolation-4081743.json) |

These are controlled Qwen3-0.6B workloads. The scheduling result establishes a configuration improvement in those loads. The layout and output results identify conditions for the next router experiment. The [private dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site) displays the runs and their receipts.

## Experiment order

| Priority | Question and first comparison | Decision |
| --- | --- | --- |
| Conditional prefill/decode | Compare the shipping unconditional and conditional policies with one prefill and one decode GPU. Start with the `prefill_load` trigger and a decode busy guard. Measure cache-based bypass once live engine KV events are qualified. Use fixed two-worker aggregate as a reference point on the same node. [Pinned conditional-disaggregation guide](../vendor/dynamo/docs/fern/pages/developer-guide/advanced-customizations/conditional-disaggregation.md) | Infer the region where bypass brings enough earlier first tokens to outweigh local prefill's effect on decode interactivity. Consider a cost-based policy only where the current triggers leave a repeatable gap. |
| Service-class admission | Replay identical mixed interactive and batch arrivals through the current policy-class scheduler. Compare the incumbent queue with one change to deadline handling or quantum. Run near the goodput knee with one idle-to-burst transition, then hold out a different turn-length mix. [Pinned policy configuration](../vendor/dynamo/docs/fern/pages/reference/components/frontend-configuration.mdx) | Increase qualified interactive work at fixed total GPU cost while retaining the predeclared batch service floor. Check expiry, cancellation, FIFO within the incumbent class where applicable, and exactly-once release. |
| KV-aware placement across turns | Compare the incumbent placement policy with one narrowly scoped change to the cost of remote fetch versus local recompute. First reproduce actual peer delivery and the targeted router condition. Replay varying cache pressure, reuse distance, and tool pauses. | Count remote bytes, recomputed tokens, and topology-constrained source choices per request. Promote only when verified goodput or GPU cost improves on held-out session sequences. |

The first conditional comparison uses the sealed short/long prompt mix from `4081679`, the same 150 ms first-token, 30 ms mean ITL, and 400 ms response targets, and a fixed 512-token engine budget. Use 48, 72 and 96 requests/s for the first load sweep. At 72 requests/s, repeat the unconditional setup on the same node as the conditional arm and reverse the order in a repeat. Start route-engagement qualification with `prefill_load`, a 0.05 prefill-busy threshold, and a 0.25 decode-busy guard. The prefill threshold previously exercised bypass in Mocker. The decode guard is an experiment setting whose effect needs hardware measurement. Keep the two isolated divergent prompts in the quality check. A deterministic digest difference remains visible even if the latency count improves. Retain all offers and actual route choices. Confirm that both bypass and remote prefill occurred before interpreting a conditional-policy result. The next workload is a held-out multi-turn agent trace with warm prefixes and tool waits, followed by an AgentPerf or AgentX candidate matching the intended serving setup.

## Run the campaign

1. Seal a workload and a falsifiable prediction. Record the current policy, candidate, expected effect, mechanism, and what would disprove it. Keep changes in private campaign branches.
2. Screen the candidate against native Dynamo Mocker and an equal-budget parameter sweep. Save A/A variation and failed predictions. Use the replay to rank candidates and select rates for hardware trials.
3. Measure on GB300 or Vera Rubin with the same workload, warmup, model, engine build and GPU count within a pair. Record the settings the running processes report. Use the client clock for SLOs, and join router choices and engine counters to the same requests where available. [Vera Rubin campaign](VERA-RUBIN.md)
4. Run `check-codesign` to verify scheduled offers, latency accounting and sealed output digests. Use `check-handoff` for captures with the required per-attempt block events. Missing route or reservation evidence limits what can be concluded about that mechanism. [Checker commands](../README.md#compare-changes-to-dynamo-and-an-engine-together)
5. Promote only a gain that exceeds A/A variation and repeats under a held-out load or workload. Record regressions and inconclusive runs alongside the wins. The campaign tracker holds the hypothesis, branch and revision, settings, job IDs, receipts, verdict, and next decision. [Experiment tracker](EXPERIMENT-TRACKER.md)

Native tests cover API and failure behavior. Lean checks the invariants and comparisons we can express from the traces. The first scenario additions should cover prefill-only cancellation, decode bypass, and stale handoff completion because those cases can misstate capacity or client latency. Keep those checks beside the experiment that needs them.

## Expire a single shared queue head

An explicit deadline can be stored anywhere in a class's heaps. The pinned queue normally scans its entries when deadlines expire. When the class has only a shared queue, exactly one deadline is due, and the due request is already the root, the candidate removes it directly and updates the deadline index and token counts. A buried deadline, a separate lane, or several simultaneous expirations still uses the ordinary removal path. The queue source at the campaign revision matched the file on public main when checked. [Current Dynamo queue source](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/admission/src/queue.rs) · [Private candidate patch](patches/pop-single-expired-shared-queue-root.patch)

| Other queued requests | Stock median time | Candidate median time |
| ---: | ---: | ---: |
| 128 | 0.509–0.521 µs | 0.074 µs |
| 2,048 | 7.33–7.46 µs | 0.114 µs |
| 8,192 | 29.75–30.12 µs | 0.132 µs |

Each row includes 16 alternating-order pairs on each of two logical CPUs, using separate locked Rust release builds. The timer covers the native expiry call. The buried and simultaneous-expiry controls had at most **1.3%** higher median paired CPU time. Both builds passed **23 upstream admission tests** and matched **36 Lean cases** for inclusive expiry, deadline indexing, queued token accounting, and subsequent dispatch order. The standalone measurements leave the frequency of the shortcut and its effect on router or serving latency open. A matched router test should count eligible expiry events and measure time from their due timestamp to the next dispatch under mixed deadline load. [Raw pairs and native outcomes](results/dynamo-admission-expiry-cpu.json)

```sh
python3 -B -m experiments.compare_admission_expiry --output .lake/admission-expiry-measurement --pairs 16 --sample-ms 20
```

The follow-up drives the native scheduler actor with one busy worker and a backlog of requests. It triggers either the expiry timer with the worker still busy or a capacity wake that lets the oldest valid request book the freed worker. The experiment uses the scheduler's existing test factory and a paused Tokio clock to control the deadline. The CPU timer runs from the ready actor turn to the observed reply or replies. Queue setup, advancing the clock, releasing the worker, and reading counters sit outside that interval. A pinned worker-lane request exercises the ordinary expiry path as a control.

| Actor path | Other queued requests | Stock median wall time | Candidate median wall time |
| --- | ---: | ---: | ---: |
| Timer, worker busy | 128 | 2.98 µs | 0.93 µs |
| Timer, worker busy | 8,192 | 231.35 µs | 1.07 µs |
| Worker capacity, then next booking | 128 | 3.67 µs | 1.56 µs |
| Worker capacity, then next booking | 8,192 | 233.33 µs | 2.09 µs |
| Worker capacity, pinned deadline control | 8,192 | 10.47 µs | 10.54 µs |

The comparison used 12 alternating-order process pairs on one logical CPU and 48 timed turns per process after warmup. Both builds matched all **24 Lean-checked actor cases** across the two wake paths, inclusive deadlines, and pinned and shared requests. Lean checked the deadline reply, which request booked the worker, pending requests and tokens, and the rejection count. The paired interval for the pinned control included parity. Serving impact still depends on how often real workloads reach the eligible shared queue case. [Actor raw timings and verdicts](results/dynamo-admission-expiry-actor-cpu.json)

```sh
python3 -B -m experiments.compare_admission_expiry_actor --output .lake/admission-expiry-actor --pairs 12 --turns 48
```

## Batch expiry for a configured EDF class

The earlier shared-head shortcut applies to explicit request deadlines. The pinned stock classifiers do not set those deadlines. A frontend can instead configure `controlled_delay` and a class TTFT budget on an EDF policy. When a burst of requests uses up that budget, stock removes each due head and publishes the index and queue counters after each removal. The candidate uses the heap's same expiry order and publishes the new shared root and queue totals once per due group. Classes with separate lanes retain the existing path. Lean proves that applying the debits as a batch preserves the final accounting. [Candidate patch](patches/batch-shared-class-budget-expiry.patch)

| Actor path | Due requests | Stock median wall time | Candidate median wall time |
| --- | ---: | ---: | ---: |
| Shared queue timer | 1 | 1.18 µs | 1.16 µs |
| Shared queue timer | 128 | 47.31 µs | 44.19 µs |
| Shared queue timer | 1,024 | 310.55 µs | 284.83 µs |
| Shared expiry and next booking | 1,024 | 322.25 µs | 289.98 µs |
| Separate-lane control | 1,024 | 320.08 µs | 319.52 µs |

The shared expiry and next booking case saved **9.3%** at the paired median across 12 alternating-order process pairs with 32 measured turns each. The separate-lane paired interval included parity. Both native actor builds agreed with Lean on all 12 cases. After the first sweep, a later deadline drained the retained requests, checking that the queue still had the correct next deadline and token counts. [Paired timings and both verdicts](results/dynamo-admission-budget-actor-cpu.json)

The same policy also engaged through stock Dynamo HTTP with a 150 ms class budget and one CPU Mocker worker. While an anchor held the worker busy, six queued requests returned deadline errors and the frontend recorded six expiry rejections. With controlled delay disabled, the six contenders completed and the expiry counter stayed at zero. The anchor completed in both arms. [HTTP checks and native build digest](results/dynamo-admission-budget-http.json)

```sh
python3 -B -m experiments.compare_admission_expiry_actor --class-budget \
  --output .lake/admission-budget-actor --pairs 12 --turns 32
"$DYNAMO_PYTHON" -B -m experiments.qualify_admission_budget_http --native "$BASELINE_ARM" \
  --pythonpath "$DYNAMO_PYTHONPATH" --output .lake/admission-budget-http
```

### Compare deadline delivery through HTTP

The matched comparison keeps the CPU Mocker worker at stock and swaps only the frontend's native binding. Each wave uses a 1,024-token prompt to hold the worker busy. Once the worker reports active prefill, the client releases 32 ready connections, each with a distinct 64-token prompt. The frontend must produce a deadline response for every contender. A recovery request follows the anchor and the entire expiry wave. Mocker uses fixed replay tokens for both the anchor and recovery.

Lean checks the same offered payloads, exact successful streams, per-wave expiry counters, request order, dispatch skew and arm order. Lean and Python calculate the p95 of deadline response elapsed time and of recovery time to first token independently. Faster deadline delivery requires every candidate pair to exceed the largest stock repeat change and to preserve the recovery tail within its stock variation. The client clock starts before submitting each HTTP request. It includes transport and frontend time and leaves actual scheduler expiry batch sizes unobserved.

Four fresh stock pairs and six alternating stock/candidate pairs accounted for **2,560 deadline responses and 160 exact-output streams**, with at most **5.90 ms** of client dispatch skew. Deadline response p95 was **0.38% higher** at the paired median, within the **0.54%** maximum stock repeat change. Individual pairs ranged from **0.45% faster to 2.08% slower**. Recovery first-token p95 changed by **+0.01%** at the paired median. The HTTP comparison did not establish a speedup. The paired actor saving with 1,024 already-due requests remains a component result. Before testing the patch further, measure how many expiry events the scheduler actually processes together under representative load. [Matched receipt](results/dynamo-admission-budget-http-ab.json) · [Raw Lean input](results/dynamo-admission-budget-http-ab-observations.json.gz)

```sh
"$DYNAMO_PYTHON" -B -m experiments.admission_budget_http_ab --baseline "$BASELINE_ARM" \
  --candidate "$CANDIDATE_ARM" --pythonpath "$DYNAMO_PYTHONPATH" --output .lake/admission-budget-http-ab
.lake/build/bin/dyno-lean check-admission-budget-http-ab .lake/admission-budget-http-ab/observations.json
```

## Branches

| Branch | Work |
| --- | --- |
| `campaign/dynamo-codesign` | Checked cross-system receipts and current campaign baseline |
| `campaign/dynamo-router-performance` | Router experiment design and implementation |
| `campaign/dynamo-ttft-reporting` | Candidate Dynamo timing correction and native build |
| `campaign/dynamo-handoff-output` | Isolated token-divergence investigation |
| `campaign/dynamo-vera-rubin` | Vera Rubin serving, AgentX, and AgentPerf v2 |
