# Does busy-prefill routing beat a short-prompt rule?

On GB300 job 4083256 every 64-token prompt bypassed the prefill worker, and every 256-token prompt used it. The input schedule alternated lengths throughout. The load policy improved exact-output SLO attainment in both orders, but its realized decisions were identical to a rule that placed short prompts on the decoder. All 2,880 completed request-end records reported zero cached tokens. [Measured ABBA receipt](results/gb300-conditional-routes-4083256.json)

## Two policies on the same build

A is an experimental rule that proposes local prefill when the raw prompt has fewer than 128 tokens. B is the measured stock `prefill_load` rule with a 0.05 prefill threshold. Both pass through the stock 0.25 projected decode-occupancy guard. Unknown or excessive decoder load denies a proposed bypass. Each arm uses the same patched frontend and native wheel, the same prefill and decode workers at 512 tokens, and the same stock vLLM image with prefix caching disabled. The patch adds one policy choice and leaves the existing policy implementations intact. [Experimental source patch](patches/conditional-static-short-holdout.patch)

The pinned frontend offers `isl_bounding`, which tests effective input length and a strict cache-relative ratio. Cold prompts have ratio 1.0, and 1.0 is the largest allowed frontend setting. An absolute threshold of 128 with that ratio would send both lengths remotely. The stock configuration therefore cannot realize this cold static control. [Pinned policy](../vendor/dynamo/lib/router/worker-selection/src/conditional_disagg.rs) · [Frontend validation](../vendor/dynamo/components/src/dynamo/frontend/frontend_args.py)

## Workload and score

For each consecutive group of eight original offers, the staged workload sorts offer identities by a seeded SHA-256 digest and reassigns them to the original arrival slots. Every group retains four short and four long prompts. Every original request ID carries its original prompt, generation limit, and reference token digest. Warm both policies with the same first eight shuffled requests. The schedule has 169 short→short, 190 short→long, 190 long→short, and 170 long→long transitions. Its 720 offers, 72 requests/s, 10.5-second observation window, and SLOs match the previous allocation. [Workload digests](results/conditional-length-holdout-design.json)

Start each exclusive-node allocation with two fresh static-policy starts using the same wheel and workload. Follow this A/A calibration with four fresh starts in static, load, load, static order. In a second independent allocation, repeat the A/A calibration and reverse the comparison order. Every arm uses two serving GPUs and 42 allocated GPU-seconds (four GPUs × 10.5 seconds). Compare candidate minus static on the same offers in each adjacent pair. A positive qualification requires all four contrasts to exceed the larger absolute measured A/A difference strictly, with complete common-reference quality and route divergence in every comparison. The observed A/A difference measures drift in two pairs and supplies no confidence interval. Freeze the Python package and native binary hash for **both** policies before hardware measurement. The pre-registered fixture leaves the patched ARM64 wheel digest open until both policy parsers and native constructors pass the same-wheel readback. The staged Lean workload uses the same engine identity for all four starts. Primary endpoint is the candidate-minus-static change in exact-output qualifying offers in each order. SLO budgets are 150 ms TTFT from scheduled arrival, 30 ms mean ITL, and 400 ms completion. Report p95 TTFT and mean ITL, dispatch delay, failures, and global reference mismatches for every offered arm.

## Separating the explanations

- Verify each offer's actual route using its native request ID, registered workers, and successful INFO dispatch spans. Reconcile NIXL transfers and local/external prompt token totals for each worker. The static arm must never send a long prompt locally. A short static prompt sent remotely needs a separately attributed guard denial before interpreting it as a departure from the length rule. Default INFO records do not distinguish guard veto from other declines. Keep any additional decision-level diagnostic in an untimed calibration.
- Tabulate short and long offers by previous length and by both policies' routes for the same ID, separately for each comparison. If the routes diverge within a length and the load policy improves exact qualification in both orders with intact quality, the length-only explanation loses support on this trace. Agreement across policies leaves routing attribution unresolved, even if the two runs have different timings.
- If routes diverge and the static rule scores at least as well in both orders, the experiment supplies no evidence that adapting to prefill load improves this workload. Reversed effects across orders are inconclusive. Treat matched-dispatch subsets as descriptive because other requests affect each request's latency. An independent allocation and seed are needed before generalizing a positive result.

## Guarded short-load follow-up

The short-load follow-up keeps the experimental 128-token cutoff and the same decode-load veto. It allows the same short-prompt bypass only when the chosen prefill worker is above its load threshold. The aim is to preserve long-prompt routing while testing whether using idle prefill frees enough decode time to improve goodput. The first comparison uses the same binaries on both arms and keeps the frozen output reference.

The Lean model proves that every bypass under the new rule is also allowed by the static short-prompt rule. It also proves that long prompts and a closed decode guard prevent bypass. In the pinned Rust loopback test, the model agreed with 64 actual dispatches across both policy orders. The fixture covers 64, 127, 128 and 256 tokens, idle and busy prefill, and both decode-guard states. It checks recorded worker identities and handoffs. [Checked replay](results/conditional-short-load-replay.json)

On GB300 job 4085803, all six starts completed all 720 offers with exact reference tokens. Every long prompt used remote prefill. In the two comparisons, 95 and 96 matching short offers switched from local prefill under the static policy to remote prefill with an observed idle prefill worker. The comparison counts were **520 to 504** and **598 to 497**, while the same-policy calibration moved from 510 to 634. The guarded candidate cleared the route and output checks and failed the performance screen. The guarded packet enabled targeted frontend decision logging in all six starts. These timings describe this allocation and logging configuration. [Checked GB300 result](results/gb300-conditional-short-load-abba-4085803.json)

The matched offers that switched from local to idle remote prefill had median paired client TTFT changes of **+74.3 ms** and **+76.0 ms**. The matched offers that stayed short and local changed by **−1.4 ms** and **+0.4 ms**. Median client dispatch differences for these groups were within 2 µs. These groups come from the routes observed after the policy change, so they point to a part of the system to instrument. The current traces cannot divide the extra time among transfer, decode readiness, and scheduler wait. [Sealed cohort analysis](results/gb300-conditional-short-load-cohorts-4085803.json)

The next handoff comparison should assign the same short offers to local and remote paths before the run and keep the other offers fixed. Capture remote prefill completion, transport completion, the decode-ready transition, and first decode scheduling with the same request and attempt identity. Use identical-policy starts to measure drift. This tests whether most of the extra first-token delay lies in remote handoff or waiting for an engine step. [Existing handoff contract](../DynamoVerification/HandoffReplay.lean) · [Readiness probe](check_loaded_decode_readiness.py)

The completion-triggered wake model replays a cancelled attempt, the retry’s first block, a duplicate, the old attempt’s late receive, and the retry’s final block. Only the final verified receive for the current attempt produces a wake. The model also checks that launch still waits for capacity and that a drained reservation cannot be released twice. With fixed prefix readiness at time 10, capacity at 12, and four units of decode work, the example finishes at 24 with a notification at 20 and 16 with a notification at 10. If capacity arrives at 20, both launches occur at 20. These are synthetic times used to check the decision rule. [Lean wake model](../DynamoVerification/HandoffWake.lean)

In the GB300 vLLM 0.34.0 image used for job 4085803 (`95fbd8d2…`), the NIXL worker checks every outstanding handle in `base_worker.py::_pop_done_transfers` (`2a7cfaae…`). It observes `DONE` by polling. `get_transfer_results` then processes the receive and synchronizes device visibility where needed before returning `finished_recving`. The scheduler accepts `finished_recving` for a waiting request and moves it forward in `_update_waiting_for_remote_kv` (`8f5bd5d0…`). First observed `DONE`, verified usable prefix, scheduler readiness, and first GPU launch are distinct events. A probe at the `DONE` poll can bound the delay after observation. Finding time lost before the poll requires an independently timestamped transport completion. Any wake must remain after receive post-processing and the current-attempt check.

The passive diagnostic keeps the stock P512/D512 runtime and all 720 frozen offers from job 4082922. It brackets the NIXL completion-status transition between the start of the last poll that saw work pending and the return of the last outstanding handle’s first completed poll. If every handle was complete on its first poll, the interval has an open end. Device-side DMA can finish before the connector reports completion. The sidecar also records when the worker publishes the receive and joins it to the scheduler’s readiness and first scheduling events on the same monotonic clock. The recorder flushes after measurement. A GPU launch timestamp and a probe-off performance comparison are separate steps. [Packet builder](prepare_nixl_receive_diagnostic.py) · [Lean timing bound](../DynamoVerification/HandoffWake.lean) · [Collector](collect_gb300_nixl_receive.py)

GB300 job `4086166` preserved all 720 reference outputs and joined every offer to its worker and scheduler timing. Median intervals were **0.035 ms** from the completed poll to worker publication, **22.65 ms** from worker publication to scheduler readiness, and **0.10 ms** from readiness to first scheduling. The last interval reached **40.57 ms at p95**. For 617 of 651 first-token misses, the deadline overrun exceeded that request’s entire readiness-to-scheduling wait. Only one request had an earlier pending poll, so most estimates from transport completion to first scheduling are lower bounds. These are timings from one probe-on allocation. [Checked GB300 receipt](results/gb300-nixl-receive-diagnostic-4086166.json)

Both probes reported the same EngineCore PID. In the pinned `vllm/v1/engine/core.py` (`246bfaa9…`), both `step` and `step_with_batch_queue` retrieve a model output and process aborts before calling `scheduler.update_from_output`. The queued path can hold a future across steps. Stamp the path taken, model output retrieval and entry to `update_from_output` for each finished receive. Early retrieval with late scheduler entry points to work between those calls. Late retrieval points to the in-process executor or engine-step loop. Match the request and attempt at all three boundaries and quantify any gain on a separate probe-off run.

The EngineCore diagnostic uses the same 720 offers, exact output references, stock wheels, and P512/D512 settings. Passing `--core-source` to the packet builder mounts the sealed EngineCore and scheduler instrumentation. It records the direct or queued path, queue depth, the start of the output wait, model output retrieval, scheduler-update entry, and connector consumption. Lean checks a distinct attempt for each offer and verifies that the four consecutive intervals account for the full publication-to-readiness duration. The packet leaves the serving policy intact. [Packet builder](prepare_nixl_receive_diagnostic.py) · [Lean boundary check](../DynamoVerification/HandoffWake.lean)

GB300 job `4086291` matched all 720 reference outputs, and Lean accepted the boundary ledger for every attempt. All 720 receives took the EngineCore batch-queue path at depth one. From worker publication to the start of result retrieval took **21.95 ms at the median** and **24.22 ms at p95**. Result retrieval itself took **0.020 ms at the median** and **0.022 ms at p95** after publication. From publication to scheduler readiness took **22.10 ms at the median**, and from readiness to first scheduling took **0.091 ms at the median** and **39.88 ms at p95**. The worker and scheduler reported the same EngineCore PID. [Checked GB300 receipt](results/gb300-nixl-core-receive-diagnostic-4086291.json)

The next diagnostic can timestamp future enqueue, the next EngineCore step, and branch decisions before calling `result()` to explain why the completed receive stays queued. The observed delay comes from this instrumented stock run. Any proposal to consume completions earlier still needs an exact-output, probe-off comparison with the same offered workload and client latency limits.

Pass `--queue-phases` with `--core-source` for that follow-up. The stock batch-queue step can schedule and execute a new batch before retrieving the previous result. The probe carries the producing step's execute return and enqueue times with its scheduler output. It records the consuming step's entry, schedule return, execute return, dequeue, and wait start. Lean and the collector independently partition each receive's publication-to-wait interval. In a same-step retrieval, the partition assigns no second charge to work that happened before enqueue. The same sealed stock configuration, reference outputs, and 720 offers apply. [Pinned source instrumentation](vllm_nixl_receive_probe.py) · [Lean queue boundaries](../DynamoVerification/HandoffWake.lean)

On GB300 job `4086377`, all 720 exact-output receives were retrieved in a later EngineCore step with queue depth one after dequeue. Lean and Python agreed on all 720 phase partitions. Publication to wait start took **21.74 ms at the median** and **22.74 ms at p95**. The consuming step spent **18.55 ms at the median** in the interval from schedule return to `execute_model` return, and another **2.57 ms** from execute return to dequeue. Enqueue to the consuming step's entry took **0.25 ms**. Ready-to-first-scheduled time took **0.09 ms**. The execute interval measures host elapsed time for that call and may include time spent waiting for GPU work. [Checked GB300 receipt](results/gb300-nixl-queue-receive-diagnostic-4086377.json)

This points to a candidate that retrieves an already-ready receive-bearing result before scheduling another batch. Qualify engagement without blocking on a pending result. Preserve the full scheduler output and abort ordering, then test in both run orders against the same stock workload with exact output checks and the full client latency limits. One instrumented stock allocation supports the timing diagnosis. The performance effect depends on how early retrieval changes batch composition, GPU overlap, and the tail latency of other requests.

The early-receive comparison uses the pinned EngineCore overlay in both modes. The candidate inspects only a lone, receive-bearing async batch whose output copy event has already completed. Every included receive must still belong to a request waiting for remote KV. Failed receives, invalid blocks, send completions, auxiliary output, and speculative decoding use the regular path. The candidate calls the stock retrieval, abort, and `update_from_output` path before scheduling the next batch. Its counters distinguish early retrieval from dispatching the same request in that next batch. [Overlay and counter contract](vllm_early_receive.py)

The sealed workload runs fresh A/A starts followed by ABBA on one allocation and BAAB on another, always at P512/D512 with the original 720 offers. Lean independently scores all six ledgers per allocation from the exact reference and client limits. The pair qualifies when all four signed goodput differences exceed the larger absolute A/A difference, both candidates in each allocation dispatch receives early, and client p95 regressions stay within the corresponding observed A/A ranges. The counters establish model submission and do not timestamp the first device instruction. [Packet builder](prepare_early_receive.py) · [Collector and verdict](collect_early_receive.py)

### Matched early-receive result on GB300

The candidate qualified in all four comparisons on Qwen3-0.6B with vLLM 0.34.0, one prefill GPU and one decode GPU, and 72 offered requests/s. Each candidate start recorded **719 early dispatches** across 720 offered requests. Each 10.5-second arm accounted for 42 allocated GPU-seconds. All 8,640 offered requests across both allocations, including the A/A arms, completed with the exact reference output. [ABBA job 4086498](results/gb300-early-receive-abba-4086498.json) · [BAAB job 4086497](results/gb300-early-receive-baab-4086497.json) · [Pair verdict](results/gb300-early-receive-pair-4086498-4086497.json)

| Run order | Baseline → candidate within SLO | p95 first-token latency |
| --- | ---: | ---: |
| ABBA, first pair | 250 → 719 | 170.76 → 123.73 ms |
| ABBA, second pair | 261 → 720 | 172.51 → 123.94 ms |
| BAAB, first pair | 424 → 720 | 162.64 → 121.46 ms |
| BAAB, second pair | 489 → 720 | 160.08 → 123.09 ms |

The four gains were **47% to 188%** in exact-output SLO goodput. The smallest change was **+231** requests per window. The largest stock A/A change was **164**. Client p95 response latency improved **35.25 to 46.29 ms**, and the largest p95 inter-token regression was **0.65 ms**, within the **0.98 ms** stock A/A range. The paired result supports the one-prefill, one-decode recipe at this load. The next test should keep the gate and score fixed while varying the workload and checking GPU utilization and overlap.

The held-out `--holdout-load` packet raises the offered rate from 72 to **96 requests/s**. It uses 20 repeats of the original 48 tokenized prompt and exact-output pairs for 960 offers across ten seconds. The 10.5-second scoring window, latency limits, model, split budgets, hardware exposure, overlay, fresh A/A starts, and two comparison orders stay fixed. This tests the established gain under more contention. [Held-out packet builder](prepare_early_receive.py)

At 96 requests/s, jobs `4086679` and `4086677` measured exact-output SLO counts of **8 → 27**, **3 → 25**, **6 → 22**, and **6 → 20** per 960 offers. All four differences exceeded the largest stock A/A difference of seven. All completed responses matched the reference. Candidate p95 time to first token was **1.13–1.60 s**, and one of the four pairs rose by **79 ms**, within the stock A/A variation. By this load, each candidate early-consumed **884–959** receives and dispatched **127–182** of them in the immediately following batch. At 72 requests/s, 719 early-consumed receives reached that batch in each start. The smaller effect at 96 requests/s identifies a follow-up question about what limits dispatch capacity under load. [ABBA 4086679](results/gb300-early-receive-load96-abba-4086679.json) · [BAAB 4086677](results/gb300-early-receive-load96-baab-4086677.json) · [Pair verdict](results/gb300-early-receive-load96-pair-4086679-4086677.json)

Across the eight measured comparison arms at 96 requests/s, the decode worker reported **544–868 ms mean queue time**, **1.05–1.44 ms mean NIXL transfer time**, and **13.75–14.01 tokens per engine iteration**. Every decode iteration recorded at most 16 scheduled tokens. The worker's `--max-num-seqs 16` also supplied its default active-admission limit. The pinned scheduler switches to load-only processing after reaching the active limit, which allows pending transfers to progress while the current batch retains its slots. These counters support testing the admission constraint and do not assign a specific wait reason to each request.

The `--decode-capacity` packet keeps the original 96 requests/s workload, both token budgets at 512, the prefill worker's 16 slots, and early receive enabled in every arm. It holds the decode runner at 32 physical slots and changes only the active limit from 16 to 24 within each comparison. Both orders include fresh A/A starts at 16. EngineCore records the effective scheduler capacity before and after the timed window. The collector checks realized capacity, equal KV block counts, exact output, and that each candidate produces some decode iterations above 16 tokens. In the Lean model, a full step can admit zero requests, even if their cache has arrived. If the existing 16 requests are still running, an active limit of 24 permits up to eight more admissions subject to the remaining constraints. [Matched packet builder](prepare_early_receive.py) · [Lean admission bound](../DynamoVerification/HandoffWake.lean)

### Matched decode admission result on GB300

Jobs `4086807` and `4086806` qualified the 24-active setting on Qwen3-0.6B at **96 requests/s**, with early receive and 32 physical decode slots in both arms. Exact-output latency-qualified counts moved **21 → 959**, **22 → 958**, **18 → 960**, and **20 → 960** per 960 offers. The largest 16/16 A/A control difference was **3**. All **10,631** completed outputs matched the reference across 11,520 total offers, including calibrations. Every candidate start completed all 960 requests. [ABBA job 4086807](results/gb300-early-receive-capacity96-abba-4086807.json) · [BAAB job 4086806](results/gb300-early-receive-capacity96-baab-4086806.json) · [Pair verdict](results/gb300-early-receive-capacity96-pair-4086807-4086806.json)

Client p95 first-token latency fell from **1.43–1.68 s to 123–132 ms**, and p95 mean inter-token latency fell **7.01–12.20 ms** in all four comparisons. Decode iterations above 16 tokens went from zero to **190–417** per candidate start. The runtime reported identical KV block counts across all arms, and early dispatch rose from **104–152 to 959** requests in each candidate start. This establishes the effect of changing the active limit with early receive already enabled. A crossover with the limit fixed at 24 and early receive toggled can measure the patch's remaining contribution at that setting.

The `--fixed-decode-crossover` packet compares early receive off and on at **24 active decode requests and 32 physical decode slots** in every start. It uses the same 960 offers at 96 requests/s, P512/D512, exact reference outputs, and opposite run orders. Each allocation includes two fresh early-receive-off controls. The collector verifies the effective capacity before and after each window, identical reported KV block counts, and actual decode iterations above 16 scheduled tokens in every start. It also checks early dispatch in the candidate starts. The prior 24-active runs qualified 958–960 offers, leaving little room to improve the count at this load. Client latency remains a separately reported measurement. [Packet builder](prepare_early_receive.py) · [Collector](collect_early_receive.py)

### Fixed-capacity early-receive crossover on GB300

Jobs `4086996` and `4086995` completed all **11,520 offers** across both allocations, including controls. All outputs matched the exact reference. Every start reported 24 active and 32 physical decode slots and ran iterations above 16 tokens. Every early-receive start dispatched **959** ready requests in the immediately following batch. [ABBA receipt](results/gb300-early-receive-fixed24-abba-4086996.json) · [BAAB receipt](results/gb300-early-receive-fixed24-baab-4086995.json)

| Run order | Early receive off → on within SLO | Client p95 first-token latency |
| --- | ---: | ---: |
| ABBA, first pair | 223 → 960 | 171.80 → 125.31 ms |
| ABBA, second pair | 226 → 960 | 173.05 → 131.26 ms |
| BAAB, first pair | 186 → 959 | 172.12 → 130.32 ms |
| BAAB, second pair | 159 → 958 | 174.98 → 130.09 ms |

All four exact-output goodput changes, **+734 to +799** per window, exceeded the largest off/off change of **64**. The predeclared verdict is **inconclusive**. One comparison raised p95 of per-request mean inter-token latency from **23.534 to 24.133 ms**, an increase of **0.599 ms**. The largest same-setting change was **0.376 ms**. Next, resolve the inter-token tail with per-token timing and join the first scheduled decode batch to its device launch in a separate diagnostic. [Checked pair verdict](results/gb300-early-receive-fixed24-pair-4086996-4086995.json)

An exploratory join on offer ID found that the slower ABBA candidate increased per-request mean inter-token latency on **895 of 960** offers. The other three candidates increased it on 218, 566, and 396 offers. Among the 768 offers scheduled at or after **1 s** and before **9 s**, the slower pair still moved p95 from **23.508 to 24.094 ms**. The capture records the first and last token arrivals. A diagnostic with every token-bearing chunk timestamp and its token count can locate which part of each stream slowed. Use the same observer in every start, score the full offer window, and compare the middle of that window separately.

The `--stream-timing` packet adds the same client observation to all six starts per allocation. It records the timestamp and token count of every token-bearing response chunk. Lean checks that the counts sum to emitted tokens, that timestamps are ordered, and that the first and last chunks match the scored endpoints. The analysis reports p50 and p95 gaps by the first token position of the following chunk, for both the full capture and the fixed `[1 s, 9 s)` offer slice. A chunk can carry multiple tokens. The summary shows how often that happens and leaves the gaps within one chunk unobserved. These are client arrivals. The GPU launch diagnostic uses a separate clock and trace. The whole-window goodput and A/A gates are the same as in the fixed-capacity crossover. [Packet builder](prepare_early_receive.py) · [Lean chunk check](../DynamoVerification/EngineReplay.lean) · [Collector](collect_early_receive.py)

The worker's counters give a second clue for the tail regression. In that ABBA pair both arms scheduled 7,680 decode tokens. Early receive moved the average batch from **17.30 to 17.82 tokens** and the worker-reported decode time from **161.08 to 165.39 ms per request**. Other comparisons did not show the same combination. A device diagnostic can test whether batch shape or the selected CUDA graph accounts for the slower iterations. Use the decode worker's profiling route after warmup and correlate a marked, nonempty scheduler batch with CUDA runtime and device events. Require the graph or kernel event on the same decode worker and retain unmapped batches as missing evidence. Report the profiled timings separately from the probe-off goodput comparison. [ABBA counters](results/gb300-early-receive-fixed24-abba-4086996.json) · [Dynamo profiling guide](../vendor/dynamo/docs/fern/pages/developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md#runtime-profiling) · [Nsight analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)

### Fixed-capacity chunk-timing result on GB300

Jobs `4087216` and `4087217` completed all **11,520** offers across both allocations, including controls. Every output matched the reference and every token-bearing chunk carried one token. Lean checked all 92,160 chunk observations through the offer ledgers. [ABBA receipt](results/gb300-early-receive-fixed24-stream-abba-4087216.json) · [BAAB receipt](results/gb300-early-receive-fixed24-stream-baab-4087217.json)

| Run order | Early receive off → on within SLO | Client p95 first-token latency |
| --- | ---: | ---: |
| ABBA, first pair | 184 → 959 | 173.42 → 127.88 ms |
| ABBA, second pair | 217 → 960 | 170.83 → 127.97 ms |
| BAAB, first pair | 185 → 960 | 174.07 → 123.52 ms |
| BAAB, second pair | 326 → 959 | 167.89 → 123.81 ms |

The instrumented pair passed its declared gate. Every goodput difference (**+633 to +775**) exceeded the largest off/off change of **117**. The largest positive p95 mean inter-token change was **0.244 ms**, within the instrumented off/off variation of **0.988 ms**. The probe-off pair retains its inconclusive verdict. [Checked instrumented pair](results/gb300-early-receive-fixed24-stream-pair-4087216-4087217.json)

The position-by-position view found no isolated slow token. In the second ABBA pair, p95 client gaps rose at all seven positions (**0.35–0.60 ms** across the full window and **0.39–0.63 ms** in the steady offer slice). The other three comparisons fell at every position, and the increases at each position stayed within the corresponding instrumented off/off differences. Profiling each decode batch is the next way to test whether GPU execution explains the shift.

### Decode device trace at 24 active requests

The `--device-trace` packet holds the same 960 offers, GPU roles, 24 active and 32 physical decode slots, and P512/D512 budgets. It profiles one off/on comparison in each order. The remaining starts use the regular observer. Both profiled starts use the decode worker's CUDA profiler after warmup. Each batch marker carries the current engine attempt and scheduled token count. The parser joins that marker to a CUDA launch on the same CPU thread and then to a correlated device kernel. The three intervals run from scheduler-visible KV completion to batch submission, submission to the CUDA API, and the CUDA API to the first correlated device kernel. Lean checks their order and that timestamps for a shared batch agree across requests. The trace measures when the scheduler sees the receive result. The earlier NIXL transfer has its own diagnostic.

In the initial profile jobs, `4091169` and `4091168`, the profiler retained CPU launch calls and GPU kernels. It replaced the quote characters in marker names, causing both reductions to fail. Each first profiled start completed 729 of 960 offers inside the window. The revised packet uses quote-free markers, caps the profiler at 96 iterations, and uses the first 96 planned offers for trace coverage while keeping the full 960-offer load. It requires at least 90% shared coverage of those 96 IDs in both run orders. Profiled timing is reserved for attribution. [Trace adapter](vllm_decode_gpu_trace.py) · [Lean timeline](../DynamoVerification/DeviceTimeline.lean)

Jobs `4091387` and `4091388` each joined all **96** prospectively chosen offers in both starts. All joined outputs matched the reference. The raw profiles independently reproduced the launch correlations, and their clocks joined to the same-node frontend receive timestamp. CUDA launch-to-kernel time was about **16 µs** in every start. The table reports the mean of on-minus-off for each matched offer. Its first four rows add to the last row within rounding. [Timeline pair](results/gb300-early-receive-fixed24-device-pair-4091387-4091388.json) · [ABBA ingress join](results/gb300-early-receive-fixed24-device-ingress-abba-4091387.json) · [BAAB ingress join](results/gb300-early-receive-fixed24-device-ingress-baab-4091388.json)

| Interval | ABBA mean change | BAAB mean change |
| --- | ---: | ---: |
| Frontend receive to scheduler-visible KV | −37.87 ms | −51.86 ms |
| Scheduler-visible KV to batch submission | −10.77 ms | −13.37 ms |
| Batch submission to CUDA call | +0.030 ms | −0.019 ms |
| CUDA call to first device kernel | +0.0001 ms | −0.0001 ms |
| Frontend receive to first device kernel | **−48.61 ms** | **−65.25 ms** |

The first device kernel occurred earlier on **85/96** and **93/96** offers. Most of the paired change appeared before KV became visible to the scheduler. That interval includes frontend, prefill, transfer and processing the completion notification. The trace stops short of assigning that interval to a specific one of those pieces. The four profiled starts completed **266–303 of 960** requests inside the window, compared with **960/960** in the unprofiled controls. These results identify where time moved under the profiler. A lower-overhead trace of the worker's completion notification can test whether the same decomposition holds under the unprofiled workload.

### Passive handoff timestamps

The `--passive-handoff PINNED_BASE_WORKER` packet uses the fixed-24 release and the original 96 requests/s workload. The NIXL worker marks publication of a successful receive. EngineCore marks consumption for the current live attempt and its first submission with scheduled tokens. The recorder counts every EngineCore pass, including passes with no submission. It buffers rows in memory and flushes after the capture. Client and worker clocks must share the namespace and boot ID. The formal check orders timestamps and passes for distinct current attempts and accounts for the whole first-token interval. It tests host scheduling directly. The CUDA diagnostic remains the device-event measurement. [Recorder](vllm_passive_handoff.py) · [Timeline checker](check_passive_handoff.py)

Every start, including the fresh off/off controls, uses the passive recorder. The pair keeps the original 960-offer scorer and p95 gate. Each interval compares the same completed, exact-output offer ID, and each contrast needs at least 90% joined coverage. A lower publication-to-consumption interval and fewer decision passes would support the receive handling hypothesis. Gains preceding publication would point toward prefill or transport, while a shift after submission would need device or output-path evidence.

#### Matched passive result on GB300

Both allocations completed all **11,520** offers across comparisons and controls. Every output matched, and Lean accepted all client and handoff ledgers. In each of the four comparisons, **959/960** offers needed fewer EngineCore passes from publication to submission. The off/off controls had no offers with a different pass count. [ABBA 4092313](results/gb300-early-receive-fixed24-passive-abba-4092313.json) · [BAAB 4092314](results/gb300-early-receive-fixed24-passive-baab-4092314.json)

| Run order | Exact outputs within SLO, early receive off → on | First-token p95 change | Publication to consumption, mean paired change | Submission to first token, mean paired change |
| --- | ---: | ---: | ---: | ---: |
| ABBA, pair 1 | 36 → 960 | −53.89 ms | −24.05 ms | −25.67 ms |
| ABBA, pair 2 | 289 → 958 | −38.18 ms | −22.08 ms | −21.01 ms |
| BAAB, pair 1 | 55 → 960 | −53.19 ms | −24.08 ms | −25.25 ms |
| BAAB, pair 2 | 45 → 960 | −55.36 ms | −24.22 ms | −25.94 ms |

The stock control changed publication-to-consumption time by at most **0.81 ms**. Arrival-to-publication changes ranged from **−4.87 to +2.64 ms** in the comparisons. The repeat locates a **22–24 ms** software wait after the NIXL worker publishes readiness. Time from submission to the first client token also fell, and this recorder does not split that interval into device work and output delivery.

The performance verdict is **inconclusive** under the original gate. Each gain of **669–924** qualifying offers exceeded the largest off/off change of **75**. One comparison increased p95 of per-request mean inter-token latency by **1.083 ms**, exceeding the **0.853 ms** control range. [Checked pair](results/gb300-early-receive-fixed24-passive-pair-4092313-4092314.json)

### Separating the first GPU forward from the remaining token path

The matched forward experiment keeps the same decode cap, model, workload, and off/off controls. The GPU runner records two CUDA events around the first forward shared by each new decode batch. The events bracket model execution or graph replay on the decode compute stream. They are read after the measurement window, so the runner does not wait for the events while serving requests.

```text
EngineCore submits    GPU stream starts       GPU stream ends       Client sees
the decode batch      the first forward       the first forward     the first token
        |---------------------|----------------------|---------------------|
           submit to forward       GPU forward           end to token
```

Two idle-stream clock samples align CUDA event offsets with the host timeline under a constant clock-rate model. The reported intervals include the host clock brackets and an event timing margin. These intervals describe stream boundaries. The exact timestamp of the first model kernel requires an activity trace.

The checker joins the batch to the exact live attempt and submit pass, requires matching output tokens, and checks the timestamp order and partition in Lean. Each off/on comparison and off/off control needs at least 90% paired coverage. The original first-token and inter-token latency gates still determine whether the experiment qualifies as a serving gain.

#### Matched GPU forward result on GB300

Jobs `4092473` and `4092472` joined all **960 exact-output offers per arm** across both off/off controls and all four off/on comparisons. The early-receive arm qualified **960/960** offers in every comparison, up from **73, 125, 258, and 255** in the paired baselines. P95 time to first token fell **42.97–48.67 ms**. The candidate moved scheduler consumption **22.50–24.03 ms** closer to NIXL publication, accounting for about half the first-token gain.

| Mean candidate minus baseline | ABBA pair 1 | ABBA pair 2 | BAAB pair 1 | BAAB pair 2 |
| --- | ---: | ---: | ---: | ---: |
| Submission to first GPU forward, ms | −0.042 to +0.017 | +0.008 to +0.068 | −0.030 to +0.030 | −0.030 to +0.029 |
| First GPU forward, ms | −0.128 to −0.009 | +0.423 to +0.544 | −0.183 to −0.064 | +0.015 to +0.134 |
| Forward end to first client token, ms | −23.990 to −23.931 | −23.051 to −22.991 | −22.490 to −22.430 | −22.443 to −22.384 |

The forward-end to first-token interval accounted for nearly all of the improvement after submission. It shortened **22.38–23.99 ms**, compared with at most **1.24 ms** of off/off movement. The recorded batches used eager execution. The interval can contain subsequent forwards, sampling, EngineCore output processing, or delivery to the client. The next trace should join the exact pass that produced the first token to the sampler result, EngineCore output queue, and client receipt.

The pair is **inconclusive** under the original gate. P95 of per-request mean inter-token latency stayed within same-setting variation in this pair. P95 client dispatch delay in one comparison rose **0.029 ms**, above the **0.021 ms** off/off range. Every goodput gain of **702–887** offers cleared the off/off variation of **123** offers. [ABBA 4092473](results/gb300-early-receive-fixed24-forward-abba-4092473.json) · [BAAB 4092472](results/gb300-early-receive-fixed24-forward-baab-4092472.json) · [Checked pair](results/gb300-early-receive-fixed24-forward-pair-4092473-4092472.json)

### Following the first emitted token

EngineCore can submit another batch before retrieving the preceding result. The single-process executor's future only resolves when EngineCore asks for the result, so the future's `done()` flag cannot establish that the GPU output copy has finished. The new trace uses the output copy's existing CUDA event, with timing enabled for batches carrying a tracked first token. It records the copy's completion estimate and the time EngineCore retrieves the result, queues it, and hands it to its output socket. It keeps the original asynchronous wait and adds no new timed-window synchronization.

```text
First forward → first-token producer pass → copy ready → result retrieved → output queued → socket send → client
```

The worker sample, emitted EngineCore result and first client token must carry the same token for the same live attempt. Lean checks both pass IDs, the timestamp order and the partition of the total interval. The controls and comparison reuse the pinned workload and decode limit. Reporting skips intervals with less than 90% paired coverage.

#### Matched first-token output result on GB300

Jobs `4092609` and `4092608` joined all **960 offers per arm** across both off/off controls and all four off/on comparisons. Every first token came from its initial forward and its device-to-host copy was ready before EngineCore began its existing wait. The estimated mean time from copy-ready to entering that wait was **25.7–27.4 ms** with early receive off and **3.0–3.1 ms** with it on. The wait call itself took **5–8 μs** on average. This locates the loss before EngineCore asks for the available result.

| Mean candidate minus baseline | ABBA pair 1 | ABBA pair 2 | BAAB pair 1 | BAAB pair 2 |
| --- | ---: | ---: | ---: | ---: |
| First forward end to copy ready, ms | −0.038 to +0.081 | −0.049 to +0.070 | −0.054 to +0.067 | −0.077 to +0.043 |
| Copy ready to result retrieval, ms | −22.630 to −22.570 | −23.357 to −23.298 | −22.719 to −22.659 | −24.404 to −24.344 |
| Retrieval to EngineCore queue, ms | +0.007 | −0.007 | −0.005 | −0.015 |
| EngineCore queue to socket, ms | −0.001 | −0.027 | −0.032 | −0.058 |
| EngineCore socket to first client token, ms | +0.039 | −0.074 | −0.039 | −0.048 |

P95 first-token latency fell **45.13–55.98 ms**. **959–960 of 960** exact-output offers met all latency targets with early receive, up from **21–163** in the paired baselines. Those goodput increases of **797–939 offers** all cleared the off/off difference of **32**. The preregistered verdict is **inconclusive** because the largest P95 increase in per-request mean inter-token latency was **1.164 ms**, above the **0.158 ms** same-setting range. [ABBA 4092609](results/gb300-early-receive-fixed24-output-abba-4092609.json) · [BAAB 4092608](results/gb300-early-receive-fixed24-output-baab-4092608.json) · [Checked pair](results/gb300-early-receive-fixed24-output-pair-4092609-4092608.json)

The next candidate is to retrieve and publish a first token whose output copy has already completed before submitting another batch. Keep early receive and the decode limit fixed in both arms. Bound retrieval to one already-ready batch per pass and test whether earlier delivery preserves the inter-token tail with the probe removed. The pinned scheduler's waiting-queue branch counts running requests plus paused streaming requests toward the active cap. Replaying that branch selected KV loads only at 24 counted requests with 32 physical slots and selected the ready-decode queue at 23 counted requests with token budget left. That replay covered the queue-selection branch with fixture queues.

### Ready first-token priority experiment

The control and candidate both use early receive and the same 24-active, 32-physical split-serving layout. The candidate checks the sole queued result when the existing receive path does not drain it. It uses a non-blocking event query before reading the sampled-token counts. It requires a live running request whose first token appears in that result. The normal scheduler processes the result and EngineCore queues the output before submitting more work. A pending copy, abort, transfer error, or speculative result uses the existing path.

The 96 requests/s workload was close to its goodput ceiling with early receive enabled, so the primary metric is p95 first-token latency. Each of the four comparisons must improve by more than the largest absolute off/off p95 first-token difference. Exact-token goodput cannot fall by more than the largest off/off difference. Both orders must use distinct GPU allocations, complete all offers with exact output, and show actual first-token priority emissions in each candidate arm. The existing p95 guards still apply. The GPU events and per-request trace are disabled in every arm.

#### Matched priority result on GB300

Jobs `4092758` and `4092757` completed all **11,520 offers** with exact token output. The candidate delivered **36 first tokens early across 3,840 candidate offers**. No control priority counters moved. Each candidate arm qualified **960/960** offers under the latency targets. Control arms qualified **958–960** and the maximum off/off goodput shift was one offer.

| Comparison | P95 first token, off → on | Change | Priority emissions |
| --- | ---: | ---: | ---: |
| ABBA pair 1 | 131.177 → 132.660 ms | +1.483 ms | 17 |
| ABBA pair 2 | 130.692 → 128.567 ms | −2.125 ms | 4 |
| BAAB pair 1 | 129.266 → 126.026 ms | −3.240 ms | 5 |
| BAAB pair 2 | 127.141 → 125.821 ms | −1.320 ms | 10 |

The largest control first-token change was **2.080 ms**. Two of the four comparisons improved beyond it. P95 of per-request mean inter-token latency fell in all four comparisons and the remaining latency guards stayed within their control ranges. Lean returned **inconclusive** because the primary p95 improvement did not replicate across all four comparisons. The small number of priority emissions also shows how little of this workload the extra branch reached once early receive was already enabled. The counters record successful priority actions and leave the frequency of each skipped condition unresolved. [ABBA 4092758](results/gb300-early-receive-fixed24-priority-abba-4092758.json) · [BAAB 4092757](results/gb300-early-receive-fixed24-priority-baab-4092757.json) · [Checked pair and Lean verdict](results/gb300-early-receive-fixed24-priority-pair-4092758-4092757.json)

The `--qwen8b-reference` packet qualifies a separate exact-output reference for Qwen3-8B. Its tokenizer has the same digest as the smaller model. Two fresh stock P512/D512 starts replay the 48 distinct tokenized prompts at one offer every 500 ms. The collector checks that each request finishes before the next offer and that the full returned token sequence is identical across starts. The compute node records the hashes of all weight shards, configuration, and tokenizer. This calibration provides reference tokens for a later loaded comparison. [Larger-model reference checker](collect_qwen8b_reference.py)

Stock reference job `4086713` completed all 48 isolated requests in each of its two starts with identical token sequences. The sealed receipt records the five loaded shards and exact reference tokens for all 48 prompt IDs. [Qualified Qwen3-8B reference](results/gb300-qwen8b-early-receive-reference-4086713.json)

Passing the qualified receipt via `--qwen8b-inputs` stages the larger-model crossover at **24 requests/s**. The packet takes five repeats of its 48 prompt and reference pairs over the same ten-second offer period. The latency limits, split budgets, two orders and A/A comparison remain fixed. Before launch, the compute node verifies every model file against the reference capture. [Matched packet builder](prepare_early_receive.py)

### Matched Qwen3-8B result on GB300

The two loaded allocations completed all **2,880** scored requests, including the stock A/A starts, with exact reference tokens. Each candidate recorded 239 early dispatches on 240 offers. The four adjacent comparisons had **194 → 239**, **209 → 239**, **172 → 237**, and **173 → 238** exact-output completions within all latency targets. The smallest change, +30, exceeded the maximum stock A/A difference of 26. Candidate p95 first-token latency fell **35–39 ms**, and p95 full-response latency fell **34–45 ms**. [ABBA job 4086769](results/gb300-early-receive-qwen8b-abba-4086769.json) · [BAAB job 4086770](results/gb300-early-receive-qwen8b-baab-4086770.json)

The pair verdict is **inconclusive** under the predeclared tail gate. In one reverse-order comparison, p95 of per-request mean inter-token latency rose **0.342 ms**, above the largest measured stock A/A change of **0.236 ms**. Across the four comparisons, the mean per-offer inter-token latency decreased **0.66–1.32 ms**. A per-token trace on fresh stock and early-receive runs could show whether a specific decode step explains the tail movement. [Checked pair verdict](results/gb300-early-receive-qwen8b-pair-4086769-4086770.json)

### Decode-only CUDA graph experiment on Qwen3-8B

The earlier Qwen3-8B runs forced eager execution. This comparison enables early receive in every arm and holds prefill eager. Both decode arms explicitly disable model compilation and JIT kernel warmup, retain the same 36,608 KV blocks per worker, and use the same 240 offers and the qualified exact-output reference. The candidate uses `FULL_DECODE_ONLY` with capture sizes 1, 2, 4, 8, 12 and 16. The control uses `NONE`. A counter in the pinned model runner records whether real decode forwards replayed a graph after startup. [vLLM compilation settings](https://docs.vllm.ai/en/stable/api/vllm/config/compilation/)

The primary endpoint is p95 of per-request mean inter-token latency. All four candidate comparisons must improve beyond the largest off/off change. Each candidate must replay a full graph in at least half of measured model forwards. The comparison also requires distinct allocations, exact output for every offer, goodput within the off/off range, and the original p95 guards for first-token, total response, and dispatch latency.

#### Matched decode graph result on GB300

Jobs `4092983` and `4092984` completed all **2,880 offers**, including the controls. Each candidate arm recorded **1,920 of 1,920 forwards** as full CUDA graph replays. P95 of per-request mean inter-token latency went from **27.75–29.84 ms to 3.82–3.85 ms**, a reduction of **23.90–26.02 ms** per comparison. The largest off/off movement was **0.255 ms**. P95 first-token latency fell **91.94–115.71 ms**. These are serving latency measurements at 24 requests/s, including requests that changed output.

The exact-output gate failed. Each graph arm changed **30 of 240 outputs**, and every eager output matched the frozen reference. The same six of 48 prompts changed on all five repeats in all four graph arms. Their first differing token was at positions **2–6**. For each prompt, the graph-generated sequence was identical across repeats and both orders. Both modes selected FlashInfer with the `trtllm-gen` decode backend. The experiment isolates the graph policy at the serving boundary and leaves the kernel-level source of those token differences open. Lean returned **inconclusive** and issued no reward. [ABBA 4092983](results/gb300-early-receive-qwen8b-graph-abba-4092983.json) · [BAAB 4092984](results/gb300-early-receive-qwen8b-graph-baab-4092984.json) · [Checked pair and prompt-level diagnosis](results/gb300-early-receive-qwen8b-graph-pair-4092983-4092984.json)

### Native FlashInfer decode graph experiment

This follow-up keeps the Qwen3-8B prompts, 24 requests/s arrival schedule, reference tokens, prefill worker, and graph capture sizes fixed. Both decode arms set `use_trtllm_attention=false` and must report `flashinfer-native` in the pinned worker log. Only `NONE` versus `FULL_DECODE_ONLY` changes within this pair. [vLLM attention backend settings](https://docs.vllm.ai/en/latest/design/attention_backends/)

The collector checks every arm against the original eager reference and also compares native eager and native graph token-for-token for the same offer. If both native arms change the same outputs, the backend switch accounts for those differences within this matrix. If the native graph arm changes further outputs, the graph-dependent difference persists with that backend. A serving gain still requires the original exact outputs and the predeclared graph replay, latency, and goodput gates.

#### Matched native FlashInfer result on GB300

Jobs `4093221` and `4093220` found **zero token differences across 960 paired native eager and native graph offers**. All native arms also changed the same **60 of 240 outputs** against the frozen TRTLLM-backed reference. The changes covered 12 of the 48 prompts and repeated across both orders. Graph replay kept the native backend's own token sequences on this workload. Raw p95 mean inter-token latency fell **24.56–25.72 ms** across the four comparisons. The original quality reference remained fixed, so Lean withheld a reward.

The runner omitted the decode-log hash from its launch receipts. The token and timing captures passed their original seals, and a separate readback from the completed Slurm directories verified the decoder logs against the retained copies. The archived receipts identify this evidence as a readback and keep it outside the performance qualification gate. The runner now seals the decode log in the launch receipt. [ABBA 4093221](results/gb300-early-receive-qwen8b-native-graph-abba-4093221.json) · [BAAB 4093220](results/gb300-early-receive-qwen8b-native-graph-baab-4093220.json) · [Checked pair and readback status](results/gb300-early-receive-qwen8b-native-graph-pair-4093221-4093220.json)

### Decode graph context-bound experiment

The pinned vLLM model state supplies the configured maximum context length to attention metadata at graph capture. Eager decode supplies the live batch maximum. The original runs therefore captured with a 4,096-token bound on a workload whose longest prompt and output together use 264 tokens. Both arms of this test set the decode limit to **272 tokens**, the next 16-token KV block boundary. The prefill worker keeps its original configuration. The plan covers every offer, and the verified decode log must report both the 272-token limit and the original `trtllm-gen` backend.

The experiment tests whether a smaller capture bound preserves the original eager tokens while retaining graph replay. Both arms carry the smaller limit so that graph mode is the sole changing setting within each comparison. The result applies to this fixed short-context workload. The exact-output reference and the latency and goodput gates stay fixed.

#### Matched 272-token decode graph result on GB300

Jobs `4093405` and `4093404` completed **2,880 of 2,880 offers** with the frozen reference tokens. Across the four adjacent eager and graph comparisons, **zero of 960** paired offers changed tokens. The previous run at a 4,096-token limit had changed 30 of 240 outputs in each graph arm. The new launch receipts sealed the worker logs and verified the 272-token limit with `trtllm-gen` in every arm. [ABBA 4093405](results/gb300-early-receive-qwen8b-context-graph-abba-4093405.json) · [BAAB 4093404](results/gb300-early-receive-qwen8b-context-graph-baab-4093404.json)

P95 of per-request mean inter-token latency fell from **27.59–29.05 ms to 3.83–3.85 ms**, an **86–87%** reduction. P95 first-token latency fell by **108.85–115.36 ms**. The four adjacent comparisons recorded **224 → 240**, **221 → 240**, **229 → 240**, and **240 → 240** exact-output requests within all latency targets per 240 offers. Each candidate replayed a full CUDA graph in all 1,920 decode forwards.

Lean returned **inconclusive** under the original protocol. It required at least one observed early dispatch in every candidate arm. Early receive was enabled throughout, and the counter recorded **239 of 240 offers per eager arm** and **zero per graph arm**. The counters establish the change in observed dispatch behavior. A request-level handoff trace would be needed to explain it. [Checked pair and Lean inputs](results/gb300-early-receive-qwen8b-context-graph-pair-4093405-4093404.json)

The native decoder counters show that every measured arm still completed **240 KV transfers** and imported **38,400 prompt tokens**. Eager averaged **4.57–4.75 tokens per model forward**, and each graph arm ran **1,920 single-token forwards**. The counters record faster graph decode at a different observed batch size, so a single kernel measurement cannot explain the entire serving gain. [ABBA worker counters](results/gb300-early-receive-qwen8b-context-graph-abba-4093405.json) · [BAAB worker counters](results/gb300-early-receive-qwen8b-context-graph-baab-4093404.json)

### Decode graphs with early receive disabled

This follow-up holds the decode limit at 272 tokens with `trtllm-gen` and keeps early receive disabled for both eager and graph decode. It reuses the same Qwen3-8B reference, arrivals, prefill configuration, and KV capacity. It runs four adjacent eager-versus-graph comparisons on two independently allocated GB300 nodes, plus eager A/A controls. [Sealed plan builder](prepare_early_receive.py)

The checker verifies the runtime setting and both counter snapshots in every arm. For a result to qualify, all arms must match the frozen outputs, the graph arms must replay full graphs in at least half their measured forwards, and the four p95 improvements must exceed eager A/A variation. Goodput and the other latency tails must also stay within the original control bounds. A passing result would establish that graphs can improve this workload with early receive disabled. The earlier experiment keeps its original verdict. [Python evidence checker](collect_early_receive.py) · [Lean paired-latency gate](../DynamoVerification/HandoffWake.lean)

#### Matched graph-only result on GB300

Jobs `4093529` and `4093531` passed on separate GB300 nodes. With early receive disabled throughout, the number of exact-output requests within all latency targets rose from **183 → 240**, **118 → 240**, **125 → 240**, and **120 → 240** out of 240 offers per comparison. The smallest increase was 57, above the 37-request same-setting movement. All **2,880 offers** across the comparisons and calibration completed with the frozen reference tokens. Each graph arm replayed all 1,920 decode forwards. [ABBA 4093529](results/gb300-early-receive-qwen8b-isolated-graph-abba-4093529.json) · [BAAB 4093531](results/gb300-early-receive-qwen8b-isolated-graph-baab-4093531.json)

P95 of per-request mean inter-token latency fell from **24.63–25.86 ms to 3.80–3.82 ms**, with a reduction of **20.82–22.04 ms** in every comparison. P95 first-token latency fell **131.89–141.75 ms**. Lean accepted the predeclared gate. The qualified result applies to this Qwen3-8B workload at 24 requests/s with a 272-token limit on the decode worker. [Checked pair verdict](results/gb300-early-receive-qwen8b-isolated-graph-pair-4093529-4093531.json)

#### Locate the shorter token gaps

The follow-up tests whether earlier CUDA submissions account for at least half of the smaller mean token gaps in the slow tail. The cohort is the **12 slowest of the original 240 offers**, ranked by mean ITL across the four archived eager controls from jobs 4093529 and 4093531. The new launch plans hash those control captures and fix the same 12 IDs for both orders. CUDA graph and eager decode use the same arrivals, context limit, token reference, placement and prefill/decode settings. One eager and one graph arm per allocation use the profiler. The other starts retain the matched settings and verify the ordinary comparison.

The checker joins every client token to the native scheduler emission, the materialized output, and the CUDA launch of its actual producing forward. It brackets the first model submission between entry into and return from the CUDA API with confirmed device activity. Sampled host-clock anchors must bracket the launches and stay within a 250 µs offset envelope. The estimate allows for that measured variation and is descriptive for the fixed tail cohort in these profiled runs. Both independent directions must agree for a directional attribution statement. If any required token, batch, clock, or exact output is missing, the attribution stays inconclusive. Compare each profiled start against its same-mode unprofiled start using the fresh eager/eager variation in goodput and the four p95 tails. The original unprofiled jobs remain the performance result. [Reducer and tail freeze](graph_attribution.py) · [Native receipt](vllm_token_production.py)

#### Torch profiling changes the workload under measurement

Jobs `4094218` and `4094220` completed all **2,880 offers**. Every unprofiled eager start and all graph starts matched the frozen output tokens. Torch-profiled eager changed **22 of 240** and **4 of 240** outputs. Compared with unprofiled eager, the same profiled starts increased p95 inter-token latency by **19.62 ms** and **17.74 ms**, and p95 first-token latency by **114.37 ms** and **85.31 ms**. Unprofiled eager met the latency targets on **137** and **134** offers. Profiled eager had **zero** offers within those targets before applying the quality check. [ABBA](results/gb300-early-receive-qwen8b-graph-attribution-abba-4094218.json) · [BAAB](results/gb300-early-receive-qwen8b-graph-attribution-baab-4094220.json)

The checker withheld attribution. The experiment establishes that this observation method changes eager serving under load. A lighter test can record CUDA events around the model call and reuse the existing output-copy wait to read the completed events. It should compare instrumented and original modes before interpreting any timing breakdown. [Checked profiler comparison](results/gb300-early-receive-qwen8b-graph-attribution-pair-4094218-4094220.json)

The native-checkpoint follow-up keeps the sealed offers and the same 12-request tail. It records checkpoints during the model call, GPU forward, output copy, and EngineCore retrieval. The original output wait establishes CUDA event completion. The collector checks the native token ledger for all 240 offers. Each instrumented start has a same-mode uninstrumented comparison. Require exact outputs, a replicated uninstrumented inter-token gain, and instrumentation changes within the fresh eager control ranges before interpreting the timing differences as representative of uninstrumented serving. Host call timestamps and GPU checkpoints use separate clocks. They describe different intervals and do not by themselves locate the first CUDA API launch. [Native timing overlay](vllm_native_token_timeline.py)

Jobs `4094515` and `4094519` matched all **2,880 outputs**. On the fixed tail, the mean client token gap fell **21.52 ms** and **22.45 ms**. The mean gap between the starts of the producing GPU forwards fell **21.53 ms** and **22.49 ms**. The similar changes after the GPU forward are consistent with the gap reduction already being present at that boundary in the measured sample. The instrumentation comparison failed its gate. One instrumented eager start qualified **93 fewer requests** than the same-mode uninstrumented start, beyond the fresh eager/eager movement of **31**. Treat the completed join as diagnostic. It leaves the share of the clean gain attributable to CUDA submission unresolved. [ABBA](results/gb300-early-receive-qwen8b-native-checkpoints-abba-4094515.json) · [BAAB](results/gb300-early-receive-qwen8b-native-checkpoints-baab-4094519.json) · [Checked pair](results/gb300-early-receive-qwen8b-native-checkpoints-pair-4094515-4094519.json)

#### Where the native forward interval shrank

Start the clock at the forward that produced a token and stop it at the forward that produced the next token for the same request. Lean checks the token identities, forward order, and arithmetic. It divides that gap into the previous forward's recorded span, any complete intervening forward spans, and the remaining time. Both run orders use the same 12 tail requests and each arm contributes 84 token gaps. [Checked native cadence](results/gb300-qwen8b-native-forward-cadence.json)

| GB300 run | Mean total reduction | Inside the producing forward | Inside intervening forwards | Outside recorded forwards |
| --- | ---: | ---: | ---: | ---: |
| 4094515, ABBA | 21.53 ms | 18.98 ms | 0 ms | 2.55 ms |
| 4094519, BAAB | 22.49 ms | 19.78 ms | 0 ms | 2.71 ms |

About 88% of the measured reduction fell within the producing forward's recorded span in each order. That span can contain launch gaps, dependency waits, and active GPU work. The observer exceeded the same-mode A/A control, so this diagnostic cannot attribute the independently measured serving gain to any one mechanism. The next capture needs both a cheaper observer and separate coverage of the forward's internal activity. [Collector](audit_native_forward_cadence.py) · [Kimi capture qualification](KIMI-DECODE-WAIT.md#qualify-a-lower-overhead-kimi-capture)

#### Extend the tested fast path to mixed contexts

The next design to test keeps the service's context limit at 4,096 and captures the fast graph with a 272-token attention bound. Before dispatch, the runner would compute the same CPU upper bound used by eager attention, `computed tokens + scheduled tokens`, for each live request. It would replay the graph only if every request fits. A mixed batch containing one longer request would run eagerly without truncating its context. The first experiment would exercise single-rank decoding at the boundary, then mix requests just below and above it under load.

The `dyno-lean check-decode-graph-bound` command checks batch records against that rule. Lean proves that every request in a permitted batch fits whenever the reported computed-token bound is sound. The GPU follow-up still needs to join those records to the realized forwards and check exact tokens, graph engagement, and the latency cost of switching to eager execution. [Lean bound check and theorem](../DynamoVerification/HandoffWake.lean)

The mixed-context crossover uses 48 prompts, six each at **64, 256, 263, 264, 265, 266, 512, and 1,024 tokens**, and requests eight generated tokens. It first collects a fresh 4,096-token eager reference from two independent worker starts. Both loaded arms retain that service context limit, the original attention backend and fixed KV capacity, and keep early receive disabled. The candidate captures the 272-token graph and uses eager execution for oversized batches. Both arms run at 24 requests/s on the same sealed arrival slots. [Mixed prompt construction](guarded_graph_workload.py) · [Experiment staging](prepare_early_receive.py)

The original all-offer gate still governs a gain, including at least half of forwards replaying a full graph in every candidate arm. This experiment additionally checks that the trace accounts for every measured forward, confirms that candidate capture used the bound, and requires an observed eager fallback in each candidate arm. The receipt reports p95 latency separately for requests that fit their entire prompt and requested output within 272 and for larger requests. These cohort measurements diagnose the result. A claim about mixed-length co-batching requires actual batches that contain both kinds of request. [Trace and pair checks](collect_early_receive.py)

#### Matched mixed-context result on GB300

Two isolated eager starts agreed on all 48 prompts at a 4,096-token service limit. The loaded jobs `4093764` and `4093765` then completed all **2,880 offers**. Lean accepted the recorded context guard in every arm. Every graph replay fit the 272-token capture bound, and each oversized batch ran eagerly. The candidate replayed graphs on **320 of 1,825 forwards (17.5%)**. **1,452 of 1,505 eager fallbacks** contained requests on both sides of the bound. [Isolated eager reference](results/gb300-qwen8b-mixed-output-reference-4093646.json) · [Loaded ABBA](results/gb300-early-receive-qwen8b-guarded-graph-abba-4093764.json) · [Loaded BAAB](results/gb300-early-receive-qwen8b-guarded-graph-baab-4093765.json)

The four matched eager-versus-graph comparisons had **zero token differences across 960 paired offers**. All twelve arms, including the fresh eager A/A controls, changed **10 of 240 outputs** against the isolated reference. The same 256-token and 64-token prompts changed at output positions two and four in all five repeats. The inter-token p95 change stayed between **0.33 ms faster and 0.16 ms slower**, inside the **0.40 ms** eager variation. One comparison also exceeded the first-token guard. The performance verdict is **inconclusive**. [Checked mixed-context pair](results/gb300-early-receive-qwen8b-guarded-graph-pair-4093764-4093765.json)

Rerunning the two sensitive prompts with controlled co-batch lengths can test whether their token differences track the attention shape or another part of loaded serving. The isolated reference stays fixed for performance qualification.

### Decode batches grouped by context length

The matched scheduler experiment keeps guarded CUDA graphs enabled in both arms, with the same 48 prompts, 240 offers, 4,096-token service limit, 272-token capture bound, and isolated eager reference. The candidate alternates length groups on scheduler attempts. A request belongs to the short group if its prompt plus maximum output fits the capture bound. The scheduler lets async KV transfers proceed on every attempt and limits each group to 15 of the existing 16 active slots. Alternation gives each group an opportunity every other attempt. Individual wall-clock wait still depends on KV readiness and available capacity. [Pinned scheduler overlay](vllm_length_batch.py)

The checker joins every nonempty scheduler step to a worker forward and uses Lean to verify the cohort and active-slot rules. To qualify, the candidate must raise the share of scheduled tokens that replay a graph by at least 15 percentage points in each matched comparison and meet the prior graph replay, exact-output and overall latency gates. P95 tails for longer requests must stay within the same-setting variation measured by the A/A controls. The all-offer and longer-request measurements use the same sealed workload in both arms. [Batching theorem and checker](../DynamoVerification/HandoffWake.lean) · [Matched comparison checks](collect_early_receive.py)

#### Matched vLLM length-batching result on GB300

Jobs `4093954` and `4093955` completed all **2,880 offers**. Both length groups ran. Lean verified that the candidate scheduled them separately and kept each below 16 active slots. The stock scheduler mixed lengths in **348–381 measured forwards** per arm. The candidate mixed them in **zero**. Its graph replay share rose from **10.1–17.7% to 52.8–57.6% of scheduled tokens**, while both variants retained the live context guard. [ABBA 4093954](results/gb300-early-receive-qwen8b-length-batches-abba-4093954.json) · [BAAB 4093955](results/gb300-early-receive-qwen8b-length-batches-baab-4093955.json)

Every candidate output matched the isolated eager reference. Each stock arm changed ten outputs. The candidate produced **218–238 exact outputs within all latency targets** per 240 offers. Stock produced **106–127 responses within the latency targets** before checking output parity. P95 first-token latency fell **52–70 ms**. P95 inter-token latency rose **1.50–3.12 ms**, beyond the **1.46 ms** same-setting movement in every comparison, and the larger-offer tail guard also failed. The paired verdict is **inconclusive**. [Checked length-batching pair](results/gb300-early-receive-qwen8b-length-batches-pair-4093954-4093955.json)

This gives us two questions for the next scheduler change. Can we preserve the length separation that restored the two sensitive outputs? Can the scheduler choose which group to serve based on readiness and waiting time so it avoids the inter-token cost of strict alternation? The device trace can test which part of the longer token gap moves.

### Let a ready decode group borrow an empty turn

The previous trace scheduled the same **1,920 tokens** in each start. Strict alternation used **778–851** nonempty GPU forwards versus **466–514** for the stock scheduler. It also recorded **66–89** missing scheduler attempt numbers between its first and last nonempty forwards, versus **27–30** for stock. Those numbers count attempts. They do not measure GPU idle time or establish that useful work was available on those attempts.

This test compares strict alternation with a candidate that uses the same short and long groups and reserved slot. Both arms observe readiness on every attempt. If the preferred group has no observed work and the other has a running request with tokens to schedule or a KV-holding request that can enter, the candidate picks the other group. The old alternating order still applies when both groups or neither group is observed ready. The observation comes before scheduling and cannot account for every later allocator decision. The Lean proof checks that every accepted nonempty step schedules one group and respects both the selection rule and the active-slot limit. [Runtime overlay](vllm_length_batch.py) · [Lean policy and theorem](../DynamoVerification/HandoffWake.lean)

Use fresh strict/strict controls in both run orders. Each comparison must preserve exact tokens, exceed the controls on p95 mean inter-token latency, meet the other overall and longer-request tail guards, and replay full graphs on at least half of the candidate forwards. The candidate must also use the fallback, preserve the replayed-token share within the strict/strict range, and reduce the number of empty attempts with observed ready work beyond that range. This tests whether avoiding those turns improves latency while preserving the outputs. The larger number of nonempty forwards may still limit the gain. [Matched comparison checks](collect_early_receive.py)

#### Matched ready-group crossover on GB300

Jobs `4094081` and `4094082` completed **2,880 offers**, all with the frozen output tokens. Lean accepted the recorded batching and active-slot rules in every start. Strict alternation made **63–84 empty attempts with observed ready work** per comparison arm. The candidate made **zero**, above the same-setting movement of 20 attempts. Each candidate used the fallback **35–54** times. The number of nonempty forwards moved from **756–845 to 758–804** per arm. The scheduler still ran many small forwards, even after it stopped making empty attempts with observed ready work. [ABBA](results/gb300-early-receive-qwen8b-ready-length-batches-abba-4094081.json) · [BAAB](results/gb300-early-receive-qwen8b-ready-length-batches-baab-4094082.json)

P95 time to first token rose **3.19–32.64 ms**. P95 inter-token latency fell **0.49–1.98 ms** in three comparisons and rose **0.11 ms** in the fourth. One decrease exceeded the **0.74 ms** strict/strict movement. Exact-output offers meeting all latency targets fell in every comparison, from **220 to 205**, **215 to 209**, **231 to 211**, and **235 to 212** per 240 offers. The pair is **inconclusive** under the predeclared performance gate. The replayed-token share also fell beyond the strict/strict range in one comparison. The result establishes that this fallback removes the observed empty turns and is insufficient to recover goodput under mixed lengths. [Checked pair](results/gb300-early-receive-qwen8b-ready-length-batches-pair-4094081-4094082.json)

Of **78** offers that newly crossed the 150 ms first-token limit, **46** were the recurring 1,024-token prompt and **31** were the immediately following 256-token prompt. The remaining miss was the next 64-token prompt. These counts join the same offer ID in each pair and compare `firstTokenUs - arrivalUs` against the sealed limit. The fixed eight-length arrival cycle makes prompt length and predecessor inseparable on this workload. Before changing selection again, permute the same requests at the same arrival rate and join observed KV-ready, first scheduling, and submission for each offer. The holdout can establish whether misses move with the predecessor or stay with the same length. The sampled frontend queue was empty and neither scheduler approached its 16-slot cap. Mean queue time recorded by the decode worker rose **1.66–5.91 ms** across the four comparisons, combining all time from queued to first scheduled. That counter alone cannot resolve when the waiting request became runnable.

The shuffled holdout keeps the first eight requests for identical warmup and assigns the other 232 frozen offers to the same arrival slots in a different order. Every prompt length follows every predecessor length. The verifier inverts the permutation to check the original workload digest, including every expected token vector. Compare the original strict and ready policies and show first-token threshold misses by current length and by predecessor. This comparison tests sensitivity to arrival order. Request-level engine timing is a subsequent diagnostic of the specific delay. [Shuffled workload and verifier](guarded_graph_workload.py)

#### Matched shuffled-arrival holdout on GB300

Jobs `4094342` and `4094362` matched the frozen tokens on all **2,880 offers**. Ready fallback reduced **200–221 empty attempts with observed ready work to zero** in every comparison. It also ran **12–90 more nonempty forwards** for the same 1,920 scheduled tokens, with the graph share preserved within the control range. Goodput fell from **229 to 216**, **233 to 215**, **227 to 209**, and **220 to 215** per 240 offers. The same-setting goodput movement was four. P95 first-token latency rose **6.35–19.52 ms**. The Lean performance verdict remains inconclusive. [ABBA](results/gb300-early-receive-qwen8b-shuffled-length-batches-abba-4094342.json) · [BAAB](results/gb300-early-receive-qwen8b-shuffled-length-batches-baab-4094362.json) · [Checked pair](results/gb300-early-receive-qwen8b-shuffled-length-batches-pair-4094342-4094362.json)

Across all four comparisons after excluding the first eight offers, the original two adjacency patterns accounted for **75 misses in 232 opportunities** in the periodic workload and **seven in 40** in the shuffled workload. Elsewhere the new misses went from **one in 696** to **54 in 888**. The 1,024-token class still accounted for **24 of 61** new misses in the shuffled workload. Reordering moved the misses across predecessor classes and left the first-token cost intact. A later scheduler candidate should measure whether packing more same-length requests per forward improves goodput while checking first-token waits for both length groups.

#### Larger-cohort packing screen

The two checked GB300 captures show 225–232 forwards per ready-policy start where both groups were observed ready and the opposing group's active count exceeded the batch issued. Active requests can be blocked or in flight, and the capture omits waiting requests the scheduler did not visit. Those counts identify places to look for more work per forward.

We replayed the 240 sealed arrivals with 14 combinations of modeled KV readiness and per-forward cost. Each policy prioritizes the cohort with the oldest executable first-token request within the same fairness rule. The packing variant additionally chooses the larger executable group when neither group has a first-token request or is due a turn. It changed total nonempty forwards by **−10 to +9**, or **−0.84% to +1.20%**, and worsened p95 inter-token latency in **13 of 14** scenarios. In the one scenario that reduced both forward count and p95 first-token latency, it saved **3 of 946** forwards and added **2.17 ms** to p95 inter-token latency. These are modeled effects. The rule stays off the hardware candidate list for now. Lean proves that the selector chooses executable work and honors an owed turn under the stated readiness assumptions. [Lean rules](../DynamoVerification/DecodeCohortPacking.lean) · [ABBA replay](results/vllm-decode-cohort-packing-4094342.json) · [BAAB replay](results/vllm-decode-cohort-packing-4094362.json)

The next hardware diagnostic follows the same request through successful KV receipt, first eligibility at the native pre-allocation gate, and first positive issue. Count visits to both groups before the existing parity choice and record budget cutoffs and allocation failures. A visited request can still fail to allocate, and the scheduler may never visit waiting entries. First run the unchanged policy with the recorder on and off, using exact outputs and matched goodput and latency controls to check whether the recorder perturbs serving.

Run the short-load replay with the pinned Lean and Cargo tools available on the path. The source argument must name a new directory.

```sh
bash experiments/ops/conditional_length_replay.sh scratch-source receipt.json short-load
```

## Reproduction

From the repository root, create a fresh local directory for each command.

```bash
python3 -m experiments.prepare_conditional_length_holdout \
  .lake/agent-campaign/gb300-conditional-routes/4083256/captures/plan.json \
  .lake/conditional-length-design-replay
bash experiments/ops/conditional_length_replay.sh \
  .lake/conditional-length-router-replay .lake/conditional-length-router-replay.json
```

The process-local Rust fixture passed all 24 cases. Below the decoder guard, the static and load policies disagreed on idle-prefill short prompts and busy-prefill long prompts. Above the guard, both routed remotely. The stock `isl_bounding` policy routed all eight of its cold cases remotely. Each case identified the destination workers, verified the handoff and rejected swapped worker IDs. The mock decoder returned one synthetic token. [Physical dispatch receipt](results/conditional-length-load-router-replay.json) · [Native fixture](conditional_length_replay.rs)

## Private ARM64 build

The compile-only packet reconstructs pinned commit `e78fed08`, applies the experimental policy patch and the three hash-checked source changes from measured build 4082306. The native crate has the same locked Cargo features as that build. Both serving arms must use the same new native wheel and the same Python wheel derived from the measured stock frontend. The Python repack changes only the policy-choice member and its wheel RECORD. The build runs both frontend argument paths through the ARM64 native constructor in the actual serving image and checks that default routing remains disabled with policy `isl_bounding`. It writes `same-wheel-recipe.json` with both wheel and native-library hashes only once all these checks pass. Shell syntax checks and CPU policy results alone cannot establish that readback.

```bash
bash experiments/ops/conditional_length/prepare.sh \
  .lake/gb300-conditional-length-build-new .lake/gb300-response-itl-build.VUB2MN/overlay.tar
```

After copying that directory to a dedicated private ARM64 runtime stage, `launch.sbatch` accepts the runtime root followed by the packet directory. It compiles and validates configuration without serving model requests. Qualifying the eventual four-arm run requires both actual worker registrations, a common read-back native digest, matching per-arm command lines except the policy, and the complete physical dispatch and output ledgers described above. [Compile-only job](ops/conditional_length/build.sbatch) · [Wheel and config verifier](ops/conditional_length/wheels.py)


After the ARM64 readback, bind the checked wheels to each serving stage with `python3 -m experiments.prepare_conditional_length_serving ORIGINAL_PLAN DESIGN_DIRECTORY BUILD_RECEIPT NEW_STAGE --sequence abba` and repeat with `--sequence baab`. The long untimed handoff canary is identical in all six starts in each allocation. After both allocations, `python3 -m experiments.check_conditional_length_holdout ABBA_CAPTURE ABBA_STAGE BAAB_CAPTURE BAAB_STAGE OUTPUT` checks the physical routes and six full Lean offer ledgers per allocation, computes signed control drift, and compares it with each signed effect.
