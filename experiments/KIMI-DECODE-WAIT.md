# Where Kimi K3.1 Pro waited before its first token

These are archived Kimi K3.1 Pro vLLM traces from the GB300 SOLIS AgentX campaign. They cover a half rung at 512 concurrent sessions and a partial profile window including the start burst at 1,280. The original export matched client, prefill and decode records by prompt length and nearby wall timestamps. On decode it recorded scheduler-observed transfer states, the first scheduler admission and the first engine output. A full GPU attribution needs a follow-up capture with request IDs, physical completion and launch timestamps. [Source campaign and model](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/README.md>) · [Original timing export and method](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/campaign/sim/srv3/ttft_decomp.py>)

## What the exports measure

| AgentX concurrency | Decode rows with a witnessed fetch | Fetch report interval p90 | Reported ready to schedule p90 / p99 | Scheduled to engine first token p90 |
| --- | ---: | ---: | ---: | ---: |
| 512 | 1,098 | 114.0 ms | 0.10 / 33.80 ms | 74.2 ms |
| 1,280 | 1,685 | 204.3 ms | 0.10 / 5.20 ms | 83.9 ms |

The fetch interval runs from the scheduler's `in_progress` marker to `completed_waiting`, when the scheduler processes the connector's completion report. It can include reporting delay after the underlying transfer. The instrumentation rounds these timestamps to 0.1 ms, so the observed p90 after the report is approximately one recorded tick. [Scheduler trace hook](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/tools/bin/e2e/pyhook/k31p_srvtrace.py:180>)

The within-decode calculation requires both fetch markers, a positive duration between them and nonnegative decode intervals. It retains a decode-local row when a different stage crosses clocks or fails to match. In the 512-session export, every complete join had a negative interval outside the decode worker, so the end-to-end screen has zero usable rows. The partial 1,280-session export contains 6,511 rows, of which 1,685 include a complete join with a witnessed fetch. A further 155 had a negative interval outside decode. The other 1,530 add up to the client-measured time within one microsecond. The original request-ID join remains unverified. [Lean audit and cohort counts](results/kimi-k31-gb300-decode-wait-audit.json)

In those 1,530 screened rows, the observed p90 was **51.828 s**. Subtracting each request's entire observed ready-to-schedule wait and recomputing p90 left it **51.828 s**. When the calculation removes each request's prefill queue and additional prefill wait, p90 becomes **19.176 s**. Both calculations hold every other timing fixed. The prefill intervals combine several waits, including lookup and store-related waits, and supply a ceiling for that cohort with all those waits removed. The fetch-report interval and the archive's prefill backlog give concrete places to investigate on the current image. [Original 1,280-session burst analysis](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/notes/serving/engine_fixes_v3.md:121>) · [Checked per-request arithmetic](../DynamoVerification/DecodeWaitAudit.lean)

Lean also recomputed that cohort's p90 after removing narrower intervals. Erasing every reported prefill store load changes **51.828 s to 51.331 s**. Erasing the reported load and all additional prefill wait changes it to **50.331 s**. Erasing the combined **queue and lookup** interval changes it to **20.727 s**. These are per-request ceilings for removing the named intervals with other work held fixed. The join uses prompt length and nearby timestamps, and the export has no separate store-write timing. The numbers leave the effects of moving writes out of the critical path and relieving GPU admission pressure open. [Checked prefill components](results/kimi-k31-gb300-decode-wait-audit.json)

### Match the original HT1 run before testing a Dynamo candidate

The HT1 receipt identifies **64 GB300 GPUs**, with eight four-GPU nodes and 32 expert-parallel ranks in each prefill and decode pool. The recorded frontend was four SOLIS `pd_router` processes over the vLLM Rust frontend. The packaged router enables body capture on process zero and limits it to 12 sufficiently large requests. The partial CSV carries latency and stage durations. It lacks the exact offer IDs and send offsets. The full-run report records **14,174 warmup requests**, **86,941 profiled requests**, and **66.334 s p90 TTFT**. The screened cohort's **51.828 s** uses 1,530 of those 86,941 requests. Use a separately measured baseline for the C56 packet. [Pinned HT1 recipe and report](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/notes/serving/e2e_ht1.md:114>) · [Provenance receipt](results/kimi-k31-gb300-decode-wait-audit.json)

The SOLIS bundle contains the full int-5 commit `1bf96013d1142f6296784af854d810bd27d6972b`. The provenance receipt binds its Git tree and the documented registry digest for `vllm/vllm-openai:kimi-k31-mc-f4c9618`. The loaded-image receipt and full client ledger remain open. The original archive path is absent on Hecate. Recover the independent client journal together with the AIPerf profile. A nearby archived profile includes IDs and timing alongside token counts. Exact replay still needs the original request bytes or token IDs and ordered completion evidence. The packaged router forwards the client `X-Request-Id` to both engines only in shared-ID mode, which the packaged HT1 recipe leaves off. A new diagnostic should independently record the mapping from the original client offer to the native prefill and decode attempts while preserving the NIXL request IDs. [Build and router provenance](results/kimi-k31-gb300-decode-wait-audit.json)

Dyno-Lean can stage the lookup observer directly on that int-5 source. The original HT1 recipe enables asynchronous Mooncake lookup with **16 early prefetch slots** and at most **four new async loads per prefill step**. The seven CPU cases exercise the pinned lookup client, waiting branch and wire codec with scripted capacity and results. The stock and instrumented methods agree, and Lean checks the lookup headroom with full and incomplete poll records. The live SOLIS frontend-to-attempt join, per-rank batch capacity, and GPU issue still need a traced run. [HT1 qualification](results/kimi-ht1-lookup-service-qualification.json)

The HT1 observer also records whether the scheduler chose compute or an asynchronous KV load after successful block allocation in the same pass as lookup consumption. Lean still reports the upper bound that allows either mode. A separate bound holds each observed stock mode fixed and uses that mode's gate. In the scripted held-out window, allowing either mode lowered the optimistic p90 to **1,070 ns**. Holding the asynchronous load mode fixed put it at **1,500 ns**, above the **1,440 ns** target, because the earlier opening was for compute only. Missing mode evidence or incomplete polls get the more generous bound. This screen keeps the observed scheduler budgets fixed. A candidate that changes allocation or transfer policy needs its own measurement. [Stock-mode fixture and controls](results/kimi-ht1-lookup-service-qualification.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse "<int-5 source>" "<observer output>" --ht1-lookup
python3 -B -m experiments.qualify_kimi_agentx_lookup "<int-5 source>" "<observer output>" "<receipt.json>" --ht1-overlay
```

#### Join client offers to the original engine attempts

The original NIXL pull connector sends the prefill engine ID, attempt ID, and registration generation with the handoff. The observer records the same tuple at the prefill producer, at the router where it still has the client offer ID, and when decode registers the handoff. The logs carry hashes. The router keeps its stock headers, routing decisions, and transfer parameters. A full local prefix hit can still register a handoff. Use the separate transfer and GPU records to measure bytes and timing.

Set `DYNO_LEAN_HT1_HANDOFF_SCOPE` to the same fresh run ID in the observed router and both engine roles. Stage the router and engine files alongside the lookup observer, and retain the router and native standard-output logs. Pass an independent client census with `kind` set to `kimi-ht1-independent-offers`, the same `scope`, and an `offerIds` array covering every warmup and profiling offer. Lean rejects mixed runs, duplicate mappings and unexpected router offers. A missing native side or a different registration generation leaves coverage incomplete. Accepted output includes the hashed native prefill and decode attempt for each offered request. Join those attempts to the capacity, GPU and content-token records in the next diagnostic.

```sh
python3 -B -m experiments.stage_kimi_ht1_handoff stage "<SOLIS Git repo>" "<vLLM Git repo>" "<handoff output>"
python3 -B -m experiments.stage_kimi_ht1_handoff check offers.json joined-input.json router.log prefill.log decode.log
```

The CPU qualification runs the original SOLIS router over loopback and uses the exact NIXL producer and recipient methods with scripted blocks. Both offers joined, including a full local hit. Stock, observer-disabled and observer-enabled runs produced identical upstream HTTP requests and client replies. Lean accepted all **101,115** offers in a synthetic census at the original run's size. Removing one decode record kept all offers in the census and produced an inconclusive verdict. The hardware capture still needs the independent ledger, loaded image manifest, calibrated batch traces, and stock brackets. [Identity qualification](results/kimi-ht1-handoff-identity-qualification.json)

For a new Dynamo baseline, preserve the model, draft settings and trace corpus, seal the actual loaded runtime and GPU placement, and retain every warmup and profiling offer. Capture body and token digests, wire send offsets, both AgentX first-token metrics, ordered completion digests and finish reasons. Compare the traced start with fresh stock starts on either side. Join the same offer and winning attempt to **lookup completion, KV-load start and successful return, the queued store-write path, prefill eligibility and actual GPU issue**. Check for time in the foreground store submission, and check the separate allocation gate when saves hold blocks needed by waiting requests. Concurrent GPU work or a pending KV load can keep an offer waiting even after store work ends. [Existing attempt, rank and lease checks](KIMI-COLD-PREFILL.md#measure-before-first-scheduling) · [Observer controls](KIMI-COLD-PREFILL.md#check-the-traced-run-against-the-two-stock-repeats)

### A background save can still constrain prefill admission

In the pinned C56 vLLM source, `wait_for_save` records a CUDA fence and queues saves. A background worker waits for that fence and calls the store. The scheduler holds one reference per store job per physical GPU block until that job receives every rank's acknowledgement. A completed request can release its own reference while two pending saves keep the same block out of the free pool. The scheduler can then decline a different request at the block allocation gate. [Source-pinned runner](qualify_kimi_store_pressure.py) · [Lean checker](../DynamoVerification/KimiStorePressure.lean)

The CPU replay ran the pinned store ledger, worker enqueue path, acknowledgement aggregation, block-pool methods and allocation gate. It scripted two saves of one block with eight acknowledgements per save. The incoming request needed two blocks, a one-block watermark and one reserved block. The allocator returned no allocation with **three free blocks**. Finishing the first save and receiving seven of eight acknowledgements for the second changed nothing at the gate. The final acknowledgement freed the block, and the same allocator admitted the request with **four free blocks**. Holding a request reference prevented that release. Raising the total capacity requirement to five kept the request blocked after both saves finished. Lean accepted all **16** observations and rejected four corruptions. The fixture uses a simple CPU free queue and a fixed coordinator demand. It covers the per-step allocation gate and the acknowledgement ledger, with GPU work and store timing outside the fixture. [Checked receipt](results/kimi-mooncake-store-pressure.json)

For the stock serving capture, record the failed allocation branch, the requested blocks, watermark and reservations, the free count, and blocks held exclusively by pending saves at that decision. Join each relevant store's final acknowledgement to the same scheduler clock and identify the first batch admitting the waiting attempt. Count each physically held block once even when several saves reference it. If finishing every store could not cover the deficit, increasing store speed alone cannot make that allocation pass with the other inputs fixed. The next GPU capture can tell whether this gate explains any of the queue time in the current Dynamo recipe. [Pinned scheduler admission arithmetic](../DynamoVerification/KimiStorePressure.lean)

```sh
python3 -B -m experiments.qualify_kimi_store_pressure \
  --source <extracted-c56-vllm-root> --output .lake/kimi-store-pressure
```

#### Prepare the stock GPU observation

Add `--store-pressure` to the [C56 stock packet](KIMI-COLD-PREFILL.md#launch-packets-for-the-1p3d-and-1p5d-stock-brackets). This stages the observer only in the middle arm, preserves the native allocation policy and switches off the decode and prefix-forward probes for this bracket. It captures first denials at the full-request or per-step allocation gate. The latter includes reserved blocks, while the full-request gate uses free blocks and the watermark. At each sampled denial it records the actual free count, block demand, pending save references, and the native attempt. When those saves retire, it records which blocks actually became free. A subsequent prefill schedule must match the same attempt, registered Dynamo worker, pool, and clock. [Packet and CPU qualification](results/kimi-mooncake-pressure-observer-qualification.json)

The observer samples at most eight first denials per scheduler in each 15-second interval. It marks missing connector identity and snapshots above 8,192 pending references as incomplete. A sampled wait can span other work. The checker reports whether retiring the recorded saves could cover the original shortage and whether that many of the original store-only blocks became free before first schedule. These are properties of sampled allocation decisions. Measuring a serving gain still requires a policy change, matched runs, and the separate client goodput check.

Pass the prefill logs through the existing `check_kimi_agentx_stock_prefill` run. Its sealed plan enables the pressure check and restricts accepted evidence to independently joined profiling offers. For a scheduler-local replay of the same observations, run the standalone parser with the scope from the qualified launch.

```sh
python3 -B -m experiments.check_kimi_live_pressure \
  --prefill-log <observed-prefill.out> --scope <prefill-scope> --output <windows.json>
```

### Separate Mooncake lookup queueing from lookup service

The exact C56 prefill recipe enables asynchronous lookup and allows **16** early prefetches in flight. Admission submits a normal lookup if prefetch found no free slot. Both paths share one client executor and one REQ socket. A single rank-zero REP loop receives each lookup, runs it and sends its reply. Raising the prefetch limit allows more early submissions, while the native socket and server still process one lookup at a time. This is the C56 Dynamo recipe's behavior. The original HT1 capture uses a separate serving stack. [Pinned recipe and CPU qualification](results/kimi-agentx-lookup-service-qualification.json)

The C56 observer ties submit, start, return and consumption to the exact future that the winning native attempt used. It records when the scheduler first checked that future and found it pending. Lean splits the time from that observation to consumption into the remaining executor queue, remaining client operation, and scheduler pickup, using timestamps from one process. The client operation includes transport and the server call. An ahead-of-time prefetch that has already returned carries no pending interval. A reply from a previous prefix or request object cannot supply the new attempt's timing. Queue expiry and transport timeout can both produce zero reusable tokens, so the observer withholds successful-lookup timing for both.

At the native waiting branch, the observer samples the gate for compute and the independent gate for starting an asynchronous read. A full active-request limit or insufficient token or input budget blocks immediate compute. A full per-step or in-flight transfer limit blocks an asynchronous read. Lean checks that when both gates are closed, making the lookup ready cannot start either kind of work during that examined pass. When either gate is open, the request still has to pass KV-block, workspace and other admission checks. Keep up to eight samples per lookup. The checker withholds an all-polls verdict when there are gaps, including when there are more than eight polls. [Lean model](../DynamoVerification/PrefillReuseShadow.lean)

The scripted fixture ran the pinned lookup methods and scheduler's pending branch with the observer off and on. Lean checked **12 gate samples across 13 polls**. Both gates were closed at all polls for one lookup, an open gate was observed for another, and the capped sample left the third incomplete. The negative controls rejected invalid poll order, endpoints, and an incorrectly encoded step limit. The three 48-GPU C56 recipes passed local Slurm dry runs. The `--lookup-service` switch on the [stock bracket builder](KIMI-COLD-PREFILL.md#launch-packets-for-the-1p3d-and-1p5d-stock-brackets) enables this check. The stock verifier reports the intervals by cache outcome after joining exact offer IDs. [Qualification receipt](results/kimi-agentx-lookup-service-qualification.json)

The stock verifier also uses the sampled gates to bound how much earlier the same lookup could move first-token work under a fixed stock schedule. It grants each request an immediate first schedule at the earliest examined poll where either gate was open. When every pending poll was checked and both gates were closed, it grants an immediate schedule when stock consumed the lookup. A gap grants advancement back to the first pending poll. An unresolved lookup gets the full enqueue-to-schedule interval. The bound keeps every offer in the original population and re-sorts the times for the opening window, the held-out window, and the full run. A missing timing endpoint makes that window inconclusive. [Lean model and poll bound](../DynamoVerification/PrefillReuseShadow.lean)

In the CPU fixture, six of seven offers could cross the 10% target under these optimistic assumptions. The fully sampled blocked offer kept the full-run p90 above target. Dropping one of its poll samples restored possible headroom, and dropping its endpoint produced an inconclusive window with all seven offers retained in the census. These are scripted times. On hardware, a bound that falls short can rule out advancing the same lookup under the captured stock limits. A bound that clears the target calls for all-rank KV validity, batch capacity, GPU issue, and a matched serving comparison. [Checked window and negative controls](results/kimi-agentx-lookup-service-qualification.json)

## Capture the missing GPU boundary

For a current Kimi or GLM benchmark, join the HTTP offer and actual dispatched CUDA rank to the engine attempt by ID. Record the all-rank KV-ready notification, first scheduled batch containing the attempt, launch on its host and correlated first CUDA kernel. Export the request and batch IDs along with the GPU timestamp correlation used by the profiler. Each `clockDomain` identifies one scheduler and its calibrated device stream. It includes the allocation, worker instance, rank, process and clock calibration identity. Keep a capture without that calibration at decode-local scope. Use the unchanged serving configuration when comparing timeline captures.

Pass the expected offer-to-domain mapping from the dispatcher to `dyno-lean check-device-timeline`. The scoped schema uses `decode-device-scoped-workload` with `offers` containing `offerId` and `clockDomain`. Use `decode-device-scoped-observations` with `samples` containing those fields plus `attemptId`, `batchId`, `kvUsableNs`, `scheduledNs`, `launchNs`, `deviceStartNs` and `deviceEndNs`. Both artifacts use schema version 1. The checker independently validates event order and batch consistency inside each domain and reports the three component timings. For GPU goodput attribution, keep the native serving receipt, quality comparison and exact original offer ledger alongside the timeline check.

The checker accepted 192 archived Qwen diagnostic offers across two actual GB300 allocation captures. Their engines reused 28 numeric batch IDs across the two domains. The single-clock schema rejected the flattened ledger. The scoped version still rejected an event attributed to the wrong domain, a reused attempt within one domain, inconsistent timestamps within a batch and an inverted launch order. These captures validate how to handle worker clocks and batch IDs before applying the check to Kimi or GLM. [Validation receipt](results/gb300-scoped-device-timeline-validation.json) · [Scoped timeline checker](../DynamoVerification/DeviceTimeline.lean)

### Kimi vLLM rank-local capture

The int-96c vLLM scheduler object omits the external request ID even though the engine input carries it. The trace overlay preserves the ID as the request enters the scheduler. After a successful connector completion report, the scheduler packages the exact request and attempt IDs with its first dispatched batch. Each decode worker writes that identity into a profiler marker around its own model forward, after the connector's pre-forward work. It emits a marker only when the request appears in that rank's actual input batch. Failed or repeated completion reports, preempted attempts, and resumable input sessions are outside this capture. The report records the connector's expected completion count separately from the execution ranks required by the workload. [Pinned source overlay](stage_kimi_first_decode.py) · [Runtime markers](vllm_ranked_first_decode.py)

```text
Independent client/dispatch receipt: offer → frontend ID → expected decode ranks
                                           │
Scheduler: successful KV report → first prepared batch with the same frontend ID
                                           │   serialized SchedulerOutput
                                           ├─ Rank A: model forward → CUDA API → first correlated kernel
                                           └─ Rank B: model forward → CUDA API → first correlated kernel
```

Build the trace overlay from the exact int-96c Python source tree at `2b096412faa28485e8c1c2b9dac8e0ba803927c6`. The command refuses mismatched files and hashes the staged files. Apply them at the matching package paths on the decode workers in an isolated diagnostic allocation. Set `DYNO_LEAN_RANKED_FIRST_DECODE=1` and give each Dynamo decode worker group a unique `DYNO_LEAN_DECODE_SCOPE` inherited by its scheduler and all its engine ranks. Use the worker startup and registration records to create a `ranked-first-decode-topology` schema version 1 with `workers` containing `dynamoWorkerId`, `decodeScope` and `ranks` containing `dpRank` and `workerRank`. Keep that topology independent of profiler output. [Overlay builder](stage_kimi_first_decode.py)

Enable Dynamo’s `DYN_REQUEST_TRACE_FILE_PATH` on the frontend and send each sealed HTTP offer’s ID as `X-Request-ID`. Start the decode workers with the Torch profiler configured for a bounded capture using `max_iterations`. Warm up the workers, then bracket the diagnostic client with the profiler controller. Preserve one raw profiler trace per participating decode rank. The controller stops all attempted profilers even if somebody cancels the client or one worker fails to start profiling. [Capture controller](capture_ranked_first_decode.py)

The workload builder joins the fixed plan prefix to completed frontend requests and uses the recorded Dynamo decode worker and DP rank to select the independently registered rank list. Its receipt pins the plan, frontend trace and topology by hash. The profile reducer rejects selected requests appearing on any other worker or rank, including cross-worker attempts that reuse the same local numeric rank. Require exact coverage of the selected offers before using the resulting timing distributions. [Workload builder](prepare_ranked_first_decode.py) · [Profile reducer](check_ranked_first_decode.py)

```sh
python3 -B -m experiments.stage_kimi_first_decode /path/to/int96c /tmp/kimi-decode-overlay
python3 -B -m experiments.capture_ranked_first_decode --decoder decode-a:8081 --decoder decode-b:8081 \
  --prefix kimi-first-decode --timeout 90 -- /path/to/sealed-client
python3 -B -m experiments.prepare_ranked_first_decode --plan plan.json --count 96 \
  --frontend-trace frontend-request --topology topology.json --output workload.json
python3 -B -m experiments.check_ranked_first_decode workload.json rank-0.json.gz rank-1.json.gz \
  --output ranked-first-decode-result.json
```

Lean checks that the expected ranks all saw the same scheduler dispatch and that the CUDA launch and kernel occur in order inside each local timeline. It reports scheduler completion-report to prepared-batch time once per offer. It includes prepared-batch to model-forward time only where the scheduler and worker identify the same Linux monotonic clock. CUDA launch and kernel durations come from each worker's profiler clock. Use the timed window for attribution and run the serving A/B without the profiler.

The workload builder recovered 384 exact frontend-to-attempt matches across four archived GB300 Qwen arms, using the allocation’s original routing readback for the expected worker. Each arm rejected both a changed registered worker and a removed frontend row. The current int-96c overlay also staged and compiled against all four pinned Kimi engine files. Four CPU PyTorch profiler processes captured two independent workers with reused local rank IDs. With synthetic CUDA events added, Lean accepted both worker groups and rejected a missing rank or a CPU-only capture. Live CUDA correlation on GB300 remains the hardware qualification step. [Archived dispatch receipt](results/gb300-ranked-dispatch-validation.json) · [Kimi scope validation receipt](results/kimi-k31-ranked-worker-scope-validation.json)

### Tell connector wait apart from reporting delay

The pinned Kimi recipe runs NIXL Push alongside Mooncake. On a NIXL push, the decode worker first observes the expected prefill notifications. It then finishes any local KV processing before reporting that rank's completion. The scheduler waits for the completion report before it can schedule the request. The new trace puts a timestamp at both connector boundaries on each execution rank. The first timestamp records when the decode worker observes the notifications, which can already include polling delay after the writes finish.

```mermaid
flowchart LR
    N[Rank observes all expected push notifications] --> C[Rank finishes connector processing]
    C --> R[Scheduler sees completion]
    R --> S[Scheduler prepares the first batch]
    S --> G[Worker issues its first GPU kernel]
```

Use `--require-push-receive` for a bounded capture whose sealed offers all use NIXL Push. The reducer requires both markers from the same worker process and engine attempt as the first GPU issue. Lean checks order on each rank and uses the last expected rank for the report interval only when every rank and the scheduler share the same clock. Missing NIXL markers make a strict capture inconclusive. Keep any mixed-route observations scoped to the path they actually exercised.

The staged vLLM methods emitted both markers for a completed push in a CPU Torch profiler fixture. A partial push emitted neither. Failed and recovered receives emitted no connector-ready marker. Lean accepted the same-clock synthetic timeline and rejected reversed boundaries and a scheduler report before connector readiness. It withheld the cross-host interval when the clocks differed. These checks qualify the instrumentation. First collect a healthy, unchanged GB300 diagnostic at the existing AgentX rung. Test faster report delivery only if the wait after the last ready rank recurs above the repeated baseline variation and is exposed on the same first-token critical path. In the unprofiled comparison, hold load, model, drafter and decode limit fixed and check first-token latency, on-time exact outputs and cancellations. [CPU fixture and Lean controls](results/kimi-k31-ranked-nixl-push-qualification.json)

Reproduce the Kimi audit from the two CSV files in the SOLIS source checkout. The runner reads a snapshot of each export, records its digest and saves only the aggregate checked receipt.

```sh
python3 -B experiments/audit_kimi_decode_wait.py \
  /path/to/ttft_rows_half0722.csv /path/to/ttft_rows_official_partial.csv \
  --source-revision 5f368e82a9600bfa29a691a27179e85ac1896902 \
  --solis-checkout /path/to/solis-source \
  --engine-checkout /path/to/vllm-with-int-88-bundle \
  --output /tmp/kimi-decode-wait.json
```

### Measure kernel activity inside the device span

The time from the first to the last correlated CUDA kernel includes gaps between kernels. For example, a kernel from 1 to 3 ms and another from 9 to 10 ms produce a 9 ms span with 3 ms of kernel activity. A copy on another stream can occupy part of the gap. Lean merges overlapping intervals and accounts for correlated kernels, other observed device activity, and time with no captured kernel, copy or memory-set event.

```text
First correlated kernel                        Last correlated kernel
|==== kernel ====| ... gap ... |== copy ==| ... |==== kernel ====|
|<------------------------ elapsed span ----------------------->|
```

On four archived GB300 vLLM captures from jobs `4091387` and `4091388`, the checker covered **375 decode batches**. Across the four captures, median batch spans were **29.0–30.2 ms**, median correlated kernel coverage was **1.47–1.48 ms**, and median time with no captured device activity was **27.6–28.7 ms**. The raw traces are the same ones used in the earlier off/on timeline comparison. In that experiment the profiler substantially reduced completions even on the controls. These are time partitions of marked windows, which can overlap, and provide neither full-run GPU utilization nor a bound on production savings. [Archived device activity receipt](results/gb300-archived-decode-device-activity.json) · [Profile overhead and matched early-receive results](CONDITIONAL-LENGTH-HOLDOUT.md#decode-device-trace-at-24-active-requests)

The follow-up joins the device event ending each gap to a unique CUDA API call in the same worker process. This divides the gap into time before the CPU enters the call, time while the call is active, and time after it returns. Lean reconstructs the gaps from the union of observed activity and checks that every reported join corresponds to a distinct gap. The four captures joined **131,380 gaps**, covering at least **99.95%** of gap time in each capture. **82.6–82.9%** of all gap time preceded API entry, **14.0–14.3%** fell inside the API and **3.0–3.2%** followed API return. The median batch accumulated **22.8–23.8 ms** before the corresponding calls. This locates elapsed time in the instrumented runs. The trace alone cannot assign that time to Python, synchronization, earlier work, or profiling overhead. [Checked CUDA API split](results/gb300-archived-decode-submission-gaps.json)

Use the same reducer on each Kimi rank's bounded profile. With the ranked markers installed it limits the correlation to the model-forward annotation. Keep the original offer-to-rank check for coverage. Hold graph mode, decode capacity, and the drafter fixed. First compare profiler-off repeats to establish normal variation in exact-output goodput, TTFT and ITL. Require a lower-overhead capture to stay within that variation before using its gap timings for optimization. A recurring pre-API gap then motivates a scheduler or launch-grouping candidate. Use an unprofiled, matched serving A/B to measure the candidate.

```sh
python3 -B -m experiments.audit_decode_device_activity rank-0.pt.trace.json.gz --output /tmp/rank-0-device-activity.json
```

### Qualify a lower-overhead Kimi capture

The native event mode brackets successive model forwards on each decode rank's current CUDA stream. It allocates and initializes event handles before issuing offers and reads the device timestamps after the window drains. During serving it records two events and two host timestamps per forward. It retains the original engine attempt on the batch where the workload first appears. The host call time and CUDA stream span stay on their own clocks. In particular, a span can include waits or gaps inside a forward and gives no breakdown of individual kernels. [Pinned recorder](vllm_ranked_forward_events.py) · [PyTorch CUDA event semantics](https://docs.pytorch.org/docs/2.15/generated/torch.cuda.Event.html)

On the staged int-96c overlay, set `DYNO_LEAN_RANKED_EVENTS_DIR` to an allocation-local directory on decode workers, set their `DYNO_LEAN_DECODE_SCOPE`, and leave Torch profiling disabled. The default budget is 128 forward calls per rank. `DYNO_LEAN_RANKED_EVENTS_BUDGET` sets a bound from 1 to 512. Start the existing profile controller after warmup and run the sealed client to completion. EngineCore rejects an active start and discards an early stop before taking a device wait. A stream change or a microbatch forward invalidates the window. Use the existing frontend/worker mapping to build the independent expected rank ledger and pass one native receipt per required rank.

```sh
python3 -B -m experiments.check_ranked_first_decode workload.json receipts/*.json \
  --native-events --output native-forward-check.json
```

Before interpreting a live capture, compare the same staged binary with the recorder off, on, and off in fresh starts. Hold the model, draft, offered load, and decode limit fixed. Require exact outputs, joint rank coverage, and movement in p90 TTFT, p90 ITL and completions within the off/off variation. The CPU stand-in checked the pinned control paths and two rank receipts, including coverage, batch identity and event order. Real event overhead and Kimi serving measurements remain pending. [Checked qualification](results/kimi-k31-ranked-native-forward-qualification.json)
