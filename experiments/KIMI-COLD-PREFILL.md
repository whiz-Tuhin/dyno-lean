# Kimi prefill placement during a burst

The archived Kimi K3.1 Pro AgentX run on GB300 recorded prefill arrival, first scheduling, completion, and reused tokens for 31,345 requests across 32 ranks. In the 20-second burst starting at 9:46:25 a.m. Pacific, **316 of 1,453 requests reused zero tokens**. They accounted for **22.67 million of 26.35 million uncached input tokens, or 86.0%**. One rank alone received 2.45 million uncached tokens, about three times the per-rank mean across the burst. The observed p90 from arrival at prefill to prefill completion was **71.63 s**. The archive contains completed request records from an older Kimi vLLM configuration. [SOLIS burst analysis](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/notes/serving/engine_fixes_v4.md:190>) · [Checked replay receipt](results/kimi-k31-gb300-cold-prefill-replay.json)

```text
Offer arrives
  ├─ Found a reusable prefix, or its cache state is unknown → keep existing placement
  └─ Confirmed no reusable prefix on the existing placement
       ├─ Pool is below the pressure threshold → keep existing placement
       └─ Pool is over the threshold → move only if a peer can start sooner by the margin
```

Prefill builds the KV cache from the input prompt. A warm request can reuse much of that work. A cold request has to compute the whole prompt, so moving one can relieve the busiest rank without paying to rebuild an already cached prefix. A move still consumes capacity on the destination. In the replay, moving cold requests before the burst made the cache-hit p90 **2–35% worse** across eight settings even though none of those warm requests moved. They were waiting behind different cold neighbors.

The pressure-gated candidate keeps the original placement until at least half of the ranks have more than twelve seconds of modeled work waiting. It also requires the alternate rank’s start to beat the existing rank by more than 50 ms under the replay rule. Over eight fixed-rate settings it made **zero moves before the burst** and reduced **modeled** burst p90 by **11.7–24.4%**. The recorded-placement model itself predicted **100.83–229.09 s**, above the observed 71.63 s in every setting. The model serializes token work within each rank and uses the archived reuse result as an oracle. It lacks the actual engine’s batch execution, shared collectives, asynchronous cache reads and live placement information. The 12-second threshold is a setting to test after calibration. [Replay inputs, variants and outputs](results/kimi-k31-gb300-cold-prefill-replay.json)

Looking at each modeled warm request separately changes the choice of policy. With just the pressure threshold, the worst warm request in each model cell took **99.8–237.2 s** longer than it did on recorded placement. The budgeted policy keeps a shadow queue for the recorded placement. It moves a cold request only if the destination can finish it within the destination’s shadow ready time plus the budget. Lean proves that the rule preserves the per-rank wait bound for one queue update. Lean and an independent Python replay agreed on the observed bound over **31,345 offers** in all eight model cells. [Checked warm-wait replay](results/kimi-k31-gb300-cold-prefill-replay.json) · [Queue update proof](../DynamoVerification/ColdPrefillReplay.lean#L78)

| Extra warm wait allowed in the model | Cold moves in the burst | Modeled burst p90 reduction |
| --- | ---: | ---: |
| 250 ms | 0–38 | 0–2.0% |
| 1 s | 61–94 | 1.5–6.7% |
| 3 s | 109–132 | 7.0–10.2% |

The 250 ms case gives a concrete screening result for the planned experiment. In this serial model, most of the original burst gain disappears when every warm request is protected. A live candidate needs measured queue and service-time estimates before the same rule can screen real moves. [Replay assumptions and cell results](results/kimi-k31-gb300-cold-prefill-replay.json)

The next replay reserves every recorded queue slot and lets a rerouted cold request pause and resume in idle gaps on one other rank. Lean checks that the proposed chunks contain the full service cost, finish earlier than the recorded-placement model, and overlap neither a stock slot nor another move. Under that policy, reaching the archived **71.63 s** p90 would take **147–493** additional requests below the cutoff across the eight model cells. Even when each eligible cold request gets first claim on every idle gap, only **0–10** can fit by the cutoff in any cell. Six constructive schedules leave burst p90 unchanged, and the other two improve it by about **0.1 s** and **0.2 s**. This screen keeps the source slots reserved, uses known future gaps, and gives pauses zero cost. The live experiment can measure whether actual scheduling creates more usable capacity or reduces the service time per prompt. [Idle-capacity replay and two-chunk controls](results/kimi-cold-prefill-idle-spill-replay.json)

The archive also lets us test where to look without using the serial service model. Among **1,453** burst requests, a **10%** reduction in observed p90 from **71.633 s** to **64.469 s** would require the following direct changes. Lean replays each affected request, and the independent calculation checks the threshold and the preceding basis point. [Observed stage budget](results/kimi-prefill-stage-budget-replay.json)

| Affected requests | Minimum reduction before first schedule | Minimum reduction after first schedule |
| --- | ---: | ---: |
| All requests | 11.61% | 28.53% |
| Zero-reuse requests | 24.88% | 32.24% |
| Requests with cache reuse | 12.41% | Full removal leaves 67.439 s p90 |

The replay holds arrivals and all other intervals fixed. The pre-schedule interval can include admission, queueing and cache work, and the post-schedule interval includes any later waits as well as model execution. The result narrows the next loaded capture to the time before first scheduling for both cache-hit and cold requests. [Per-request stage replay](audit_kimi_prefill_stage_budget.py)

Lean recomputes the two placements on the exact same arrivals and token counts. It proves that a move has zero cached tokens in the model and that the destination’s start beats the model’s margin. It also proves that every request with any cached prefix keeps its recorded rank. These checks preserve the policy’s intended behavior across the replay. Location and freshness of a live prefix still need evidence from the real serving stack. [Lean replay and proofs](../DynamoVerification/ColdPrefillReplay.lean)

## Hardware experiment

Start with a shadow run on a current, pinned Dynamo Kimi configuration. The router’s zero overlap is an estimate. The shared cache adapter can return an empty hit set when a lookup was skipped, such as for a namespace or configuration mismatch. The Kimi vLLM output path also starts its cached-token counter at zero before seeing prefill statistics. A meaningful cold trace needs the router estimate, the worker report, and a native scheduler record with explicit local and external token counts. [Shared cache lookup](../vendor/dynamo/lib/frontend/discovery/src/shared_cache.rs) · [Worker cache report](../vendor/dynamo/components/src/dynamo/vllm/handlers.py)

The shadow patch logs the raw estimate before dispatch and the worker’s reported reuse from the response. The Kimi overlay adds the first-schedule local and external counts under the exact request ID and native attempt ID. The collector joins both logs to the sealed frontend offers and the independently registered prefill worker and rank. A fixture using the native Dynamo router guard and Kimi’s pinned `PrefillStats` class checked three scripted outcomes. One request with router overlap zero had one externally reused token. A separate zero-overlap request lacked native statistics and stayed unconfirmed. The patch and overlay leave placement decisions intact. [Dynamo shadow patch](ops/kimi-prefill-reuse-shadow.patch) · [Shadow fixture](results/kimi-prefill-reuse-shadow-native-fixture.json)

For the live shadow, apply the Dynamo patch to the pinned router revision and enable the `dyno_lean::prefill_shadow=debug` logging target in the frontend. Stage the overlay from the pinned int-96c engine and apply it only to the isolated prefill deployment. Set `DYNO_LEAN_PREFILL_REUSE_SCOPE` to each prefill worker group’s launch identity and set `DYNO_LEAN_MOONCAKE_PROVENANCE=1` on that deployment to request the lookup outcome. Use `DYN_REQUEST_TRACE_FILE_PATH` and `X-Request-ID` for the fixed text diagnostic cohort. Create the `prefill-reuse-shadow-topology` version 1 registry independently of the logs. Its `ranks` entries contain `scope`, `engineDpRank`, `workerId` and `dpRank` from the startup layout and Dynamo registration.

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/prefill-reuse-overlay
python3 -B -m experiments.check_prefill_reuse_shadow --plan plan.json --count 96 \
  --frontend-trace frontend-request --router-log frontend.log --native-log prefill.log \
  --topology prefill-topology.json --output prefill-shadow.json
```

Report shadow coverage and contradictions before choosing a candidate. Read prefill backlog from the ranked scheduler load snapshots and calibrate it against measured queue time. Any future routing change requires fresh cache evidence for the relevant local and shared tiers. The shadow checker can count apparent misses with subsequent reuse and expose gaps in that evidence. [Dynamo scheduler load snapshots](../vendor/dynamo/lib/router/host/src/scheduler_load.rs) · [Ranked timing capture](KIMI-DECODE-WAIT.md#kimi-vllm-rank-local-capture) · [Lean shadow checker](../DynamoVerification/PrefillReuseShadow.lean)

Use one fixed AgentX rung and hold the image, topology, drafter, acceptance, prefix policy and offered requests constant. Compare the current placement against one pressure-gated cold placement change, with stock repeats to measure burst variability. Time prefill completion and client TTFT, and report prefix reuse, decode ITL, and SLO-qualified completions per allocated GPU-second. Require a burst benefit beyond stock repeat variation and preserve the warm cohort’s latency and completion rate. A current stack that spreads the burst evenly or lacks timely miss evidence gives a reason to park the routing change.

For a small exercise, put a cold request on a rank with 15 seconds of work waiting and give a peer five seconds. Now add a warm request arriving on the peer one second later. Compute its wait before and after moving the cold request if the cold prompt takes six seconds of service. The warm request’s placement can stay fixed and still get slower.

```sh
python3 -B -m experiments.audit_kimi_cold_prefill /path/to/ht1_burst_prefill.csv \
  --source-revision 5f368e82a9600bfa29a691a27179e85ac1896902 \
  --output /tmp/kimi-cold-prefill.json
```

## What a zero from Mooncake means

The pinned int-96c Mooncake response uses a four-byte token count when there are no tail boundaries. A fixture exercised the original worker, client, scheduler and codec code with a scripted backend. One completed miss, a store exception, a hierarchical probe exception, a transport timeout and an open circuit breaker all produced a result that encoded as `00000000`. The scheduler also returned zero new external tokens for a skipped lookup and for a positive external hit entirely covered by the local cache. Transport and breaker fallbacks produce their zero on the client after the RPC fails or is skipped. [Pinned source hashes and fixture receipt](results/kimi-k31-mooncake-lookup-audit.json)

The staged diagnostic adds an optional outcome to the existing lookup reply. A checked miss requires a zero reusable prefix before lease acquisition, enough hashes for the aligned lookup, and a complete binary response on every existence probe. The collector joins that outcome to the original offer, prefill rank and first native attempt. This is evidence about one connector after dispatch. A future placement policy also needs a fresh signal scoped to the selected rank and each relevant cache tier.

In **15 matched scripted cases** the patched code preserved the scheduler's token deltas and load boundaries. The observer separated **two checked misses from ten other native-zero cases**, including failure, skip, lost lease and a legacy server reply. It also captured a store hit already covered by the local prefix. Lean checked the joined counters and rejected a claimed miss with a nonzero store hit. With the extension disabled, the original client and patched server returned the same legacy response. A patched client also preserved the original token and load results when talking to a legacy server. The fixture uses the exact staged Python methods with scripted store, transport, and prefix matching. The GPU times and the live rate of checked misses remain to be measured. [Matched receipt](results/kimi-k31-mooncake-provenance-fixture.json) · [Lean proof and checker](../DynamoVerification/PrefillReuseShadow.lean)

```sh
python3 -B -m experiments.audit_kimi_mooncake_lookup /path/to/int96c /tmp/kimi-mooncake-audit.json
python3 -B -m experiments.qualify_kimi_mooncake_provenance /path/to/int96c /tmp/kimi-mooncake-provenance.json
```

## Measure before first scheduling

The opt-in prefill observer records four boundaries on one native scheduler clock. It starts after the native request object has been constructed and stops when the scheduler first adds it to the new work list.

```text
Request constructed → Enqueued → First queue inspection → First schedule
                                         ├─ local cache calls
                                         ├─ external cache calls, including retries
                                         └─ waiting for the scheduler to observe an async KV completion
```

The async interval starts when the request enters the native remote-KV wait state. It ends at the first completion notification the scheduler records. This measures scheduler-observed wait on that path. The lookup spans cover calls in the scheduler's main waiting loop. Background lookup between polls and early-issue work can fall into other intervals, as can capacity waits and scheduling other requests. Frontend transit and request construction are outside the clock window. Lean proves that the accepted spans fit within the observed interval after first inspection. Cohort p90s are computed on the individual request intervals and cannot be added together.

The qualification runs pinned enqueue and completion methods plus exact excerpts from the staged scheduling path. The observer-off and observer-on cases preserved cache and scheduling outcomes for a retried hit, a checked miss and an unconfirmed zero. In the scripted hit, Lean attributed 30 ns to the two local calls, 70 ns to the two external calls and 300 ns to the remote wait. It rejected overlapping spans and reversed boundaries and marked missing timing inconclusive under the strict gate. The clock and replies are scripted for this qualification. [Pinned source and checked fixture](results/kimi-prefill-stage-timing-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/prefill-timing-overlay --stage-timing
python3 -B -m experiments.qualify_kimi_prefill_stage_timing /path/to/int96c /tmp/kimi-prefill-timing.json
```

Enable `DYNO_LEAN_PREFILL_STAGE_TIMING=1` only on the instrumented prefill starts and keep the existing scope, provenance, and rank registry. Pass `--require-stage-timing` to the shadow checker to require a joined timing record for every selected offer. A request whose reported spans exceed the capture limit or whose remote wait has an unmatched boundary cannot supply complete timing. Preserve the occurrence and reason for each failed or missing offer with the raw captures. On the fixed loaded AgentX workload, compare the observer start with fresh stock repeats before using the intervals to choose a patch. The diagnostic needs comparable offered traffic, exact outputs, and TTFT and ITL within stock variation. Report queue, lookup, and remote wait for the cache-hit cohort separately from checked and unconfirmed zeroes.

### Distinguish lookup service from scheduler delay

The pinned Mooncake client uses one executor for its request socket. Prefetch can put a lookup on that executor at admission or during the early-issue scan. A request can then reach first inspection while its lookup is still queued or running. Even after the result arrives, the scheduler may first see it in an early peek and consume it on a later matching call. The timing hooks follow the particular future and result object the native request consumed. A timed-out queued lookup or a result borrowed from another native request object supplies no lookup-service timing.

```text
Submitted → Executor starts → Client operation returns → Scheduler first sees result → Lookup consumes result
```

The matched fixture exercised six paths through the pinned client with a scripted executor, clock, and transport. A prefetch completed before first inspection in one case. In the signature-replacement case, an early peek saw the older result, and the observer credited only the replacement that the scheduler consumed. Zero fallback and another request object's reply supplied no timing. Lean checked four consumed lookup timelines and rejected observation before the operation returned or consumption after the first schedule. [Matched native outcomes and controls](results/kimi-k31-mooncake-timing-fixture.json)

These timestamps can overlap the first-inspection queue interval and the scheduler's external-call spans. The checker reports them separately and counts lookups returned by first inspection. If long executor waits persist after inspection, test a bounded prefetch or lookup concurrency change on the matched load. If lookups usually return by inspection but consumption trails, measure admission and scheduler pickup under the same fixed load before changing the store. The fixture leaves the live distribution and timing overhead open.

```sh
python3 -B -m experiments.qualify_kimi_mooncake_timing /path/to/int96c /tmp/kimi-mooncake-timing.json
```

### How much can a faster store path move the tail?

The older GB300 run records local-cache and external-cache tokens separately. The first 20 seconds of the burst include **1,130 requests with external reuse, 7 with local-only reuse, and 316 with zero reuse**. The check pins the same archive and burst as the earlier prefill replay. It keeps all 1,453 requests in the percentile and offers a direct advance only to requests with external reuse, bounded by each one's observed time before first scheduling. All arrival times, placements, and other intervals stay fixed.

A related historical configuration measured roughly **2.7 s p90** from the asynchronous load's in-progress marker to the scheduler completion marker. Using **2.7 s as a uniform replay cap** on the older burst moves **4 of the 11 additional requests** needed below the 10% cutoff. Giving all external-cache hits up to **5 s** moves **5 of 11** and lowers p90 from **71.633 to 67.439 s**. That same 5 s screen misses the 10% target in all five later windows from the same run. The source wait was a percentile on a separate configuration. The fixed caps describe sensitivity scenarios and leave open larger direct savings and effects on other requests. [Historical load timing](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/notes/serving/loadwall.md:96>) · [Checked archive replay](results/kimi-mooncake-stage-ceiling.json)

| Seconds from burst start | Requests | Observed prefill p90 | Additional crossings at 5 s / needed | Minimum cap to reach 10% |
| --- | ---: | ---: | ---: | ---: |
| 0–20 | 1,453 | 71.633 s | 5 / 11 | 8.940 s |
| 20–120 | 2,323 | 75.976 s | 51 / 89 | 17.715 s |
| 120–240 | 3,023 | 57.616 s | 78 / 95 | 6.800 s |
| 240–360 | 3,359 | 62.554 s | 74 / 113 | 8.782 s |
| 360–480 | 2,715 | 78.277 s | 58 / 97 | 10.997 s |
| 480–600 | 2,530 | 88.604 s | 58 / 98 | 10.509 s |

Lean independently recomputes the percentile and crossing count at each cap and at the smallest successful cap and its preceding millisecond. A loaded capture can replace these uniform credits with each request's measured queue and lookup intervals. If the same request-level ceiling still misses, measure changes that alter batch admission or relieve rank pressure across multiple requests before spending a full serving pair on store transfer time alone.

#### Does a rank chosen in the burst help after it?

Freeze the smallest set of ranks that reaches the 10% target in **0–20 s**. Test those ranks on the **20–120 s** arrivals. With the discovery ceiling of **8.940 s** per store-reuse offer, ranks **8 and 24** account for all **11** required discovery crossings. The same ranks contribute **1 of 89** in the held-out window and leave p90 at **75.976 s**. At that cap even all 32 ranks achieve only **74 of 89**. This rules out reselecting a few ranks as a way to reach the held-out target under the same ceiling. [Lean-checked rank holdout](results/kimi-store-rank-holdout.json)

Giving every selected store hit its full pre-schedule wait, a still more generous ceiling, selects rank **2** for the burst. It yields **13 of 11** crossings there and **5 of 89** in the held-out window. The best single held-out rank with hindsight contributes **25**, and even with hindsight at least **four** ranks are needed under this ceiling. Lean recomputed the rank choices and the percentiles over all **1,453** discovery and **2,323** held-out offers. The export provides rank, arrival, first schedule, completion and token counts by cache tier. Exact per-attempt store completion and GPU eligibility still require the native logs. Use the first window to test the exposed-wait estimate and keep the second window for confirmation under the original placement. [Reproduction](audit_kimi_store_rank_holdout.py) · [Native capture contract](#measure-before-first-scheduling)

#### How much KV wait actually delays prefill?

If the store makes the last block ready at 30 ms but another forward keeps the worker busy until 35 ms, even instant loading leaves the same worker wait. If the worker and scheduler could have started at 10 ms, up to 20 ms of the observed interval is exposed. The checker subtracts the latest of enqueue, store submission, scheduler eligibility, and worker availability from KV-ready, floored at zero. It caps the result at the observed time before first scheduling. The direct replay preserves every offer, placement, and all other recorded durations.

Use the winning native attempt and its selected worker and rank. Record the store submission and the last required block becoming usable, including lookup ID, lease ID, and cache generation. Join the first GPU issue that actually depends on those blocks, and show the lease remains valid through that issue. Record when the request would be eligible with the KV gate masked and the other scheduling conditions and capacity held fixed. Derive worker availability independently of the store and retain the preceding work and reservations that justify it. The stock first schedule gives an ordering check. A stock eligibility marker emitted only after the KV gate opens cannot supply independent readiness.

Express timestamp bounds in one calibrated worker monotonic domain. Use one clock ID per host, boot and time namespace, after calibrating any device timestamps to that domain. The checker rejects mismatched attempts, ranks, clocks and leases. Its Lean proof checks that the outward bounds contain the modeled exposed interval. Missing evidence gives zero conservative credit and at most the full pre-schedule wait as an optimistic ceiling for store hits. The capture adapter must establish the underlying provenance. A passing time-order check establishes neither that provenance nor the effect of a candidate under load.

The original GB300 export has **3,776** offers across the two windows and zero complete native joins. Full optimistic credit crosses **68 of 11** needed in the burst and **228 of 89** held out. Conservative credit crosses zero in both. The measured p90s stay at **71.633 s** and **75.976 s** in the conservative replay. The archive alone leaves the opportunity unresolved. Separate scripted clocks check exposed, hidden, ambiguous, fractional-millisecond and missing observations. [Archive and clock-replay receipt](results/kimi-store-exposed-wait.json)

```sh
python3 -B -m experiments.audit_kimi_mooncake_stage_ceiling /path/to/ht1_burst_prefill.csv /tmp/kimi-mooncake-ceiling.json
python3 -B -m experiments.audit_kimi_store_exposed_wait /path/to/ht1_burst_prefill.csv /tmp/kimi-store-exposed-wait.json
jq '.scriptedClockFixtures.hidden_by_worker.input' /tmp/kimi-store-exposed-wait.json > /tmp/kimi-hidden-wait.json
.lake/build/bin/dyno-lean check-kimi-store-exposed-wait /tmp/kimi-hidden-wait.json
```

#### Read the scheduling gates before the store returns

The opt-in queue observer samples the native waiting queue on the pinned Kimi engine while an asynchronous load is pending. At normal queue inspection it records capacity, stale output, an earlier same-step load still outstanding, and the LoRA limit before the native KV check. When the loop cannot admit compute because it lacks an active slot, token budget, or input budget after draft slots, it also peeks at the head of the KV-holding queue. The pinned queue peek leaves the queue unchanged. Only the first observation of each reason per native attempt is retained.

Lean recomputes the reason from the captured counters and flags, and accepts a sample only inside that attempt's observed remote wait. One blocked poll shows that instant had another gate. An initial-clear poll leaves later chunk shaping, memory allocation, and GPU issue unresolved. The observer does not see every pending request, including those behind the head or those whose load returns without an intervening poll. Report the observed and sampled offer counts and keep missing evidence in the replay population.

The exact stock and instrumented queue excerpts made the same skip or proceed decisions in seven scripted cases. Three distinguish full active slots, zero token budget, and input slots reserved for drafts. The others cover stale output, a previous load report, LoRA, and the case where the initial checks pass after KV readiness. Lean rejected a relabelled reason and a timestamp after the receive. [Native-source fixture](results/kimi-prefill-queue-gates-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-queue-gates --queue-gates
python3 -B -m experiments.qualify_kimi_prefill_queue_gates /path/to/int96c /tmp/kimi-queue-gates-fixture.json
```

Enable `DYNO_LEAN_PREFILL_QUEUE_GATES=1` and `DYNO_LEAN_PREFILL_STAGE_TIMING=1` with the existing scoped shadow. Join the capture with the same native attempt and verify the observer against fresh stock repeats. The pinned engine's `VLLM_K31_LOAD_TRACE_DIR=step` trace publishes host-wall-clock load queue, completion and drain timestamps. These timestamps need clock alignment and per-worker success and coverage before supplying a store-ready bound. The lease used in the exposed-wait calculation is the destination KV allocation's validity through GPU issue. A source store lease that expires after a successful copy does not establish its lifetime.

#### Separate returned store reads from scheduler notification

In the pinned Mooncake worker, the existing load trace stamps completion after both a successful batch and a failed batch. A separate opt-in observer emits a return marker only when every GET in that worker's load returned successfully, or when no keys were required on that rank. It captures submission, receive-thread start after any GPU fence, and return on a monotonic clock. The scheduler shadow already records when it first received the aggregate notification. These observations time host boundaries. They leave destination lifetime and first dependent GPU issue to separate measurements.

Join by launch scope, native attempt and the independently registered DP, PP, PCP and TP ranks. A worker must have exactly one async submission and one returned record from the same process and clock. The collector leaves a missing contributor or ambiguous retry unresolved. Lean checks time ordering for each worker, and computes final-rank-return to scheduler delay only with complete coverage, one scheduler wait and the same monotonic clock on every contributor. Multi-node runs still provide durations within each worker. Joining across nodes requires an independently calibrated clock mapping.

The native-worker fixture ran the same pinned methods with telemetry off and on. Both builds completed the same GET calls and reported the same errors. Among six scripted offers, two had complete results, one also shared the scheduler's clock, and the failed, missing-rank and repeated-submission cases supplied no complete timing. Lean rejected a return timestamp after the scheduler's notification. [Matched trace fixture](results/kimi-prefill-store-load-timing-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-store-observer --queue-gates --store-load-timing
python3 -B -m experiments.qualify_kimi_store_load_timing /path/to/int96c /tmp/kimi-store-load-timing.json
```

Enable `DYNO_LEAN_PREFILL_STORE_LOAD_TIMING=1` with stage timing on the same isolated prefill workers. Give the engine scope a unique value per prefill deployment start. Pass the worker logs to the existing shadow checker with repeated `--store-worker-log` arguments. Pass `--store-worker-topology` with a `kimi-store-load-topology` version 1 registry whose `groups` carry `scope`, `engineDpRank` and the expected `workers` with `ppRank`, `pcpRank` and `tpRank`. Build that registry from the launch layout and check that every captured process belongs to the selected run. Keep the same complete arrival cohort when comparing the stock and observer starts.

#### Bound delivery across prefill hosts

For multi-node prefill, stage the same overlay with `--causal-store-clocks`. It logs each regular worker's receive report at the coordinator before aggregation. Run this diagnostic where Mooncake Store is the only receive connector on prefill. Add `receiveConnector: "MooncakeStoreConnector"` to each group in the worker registry and add the actual executor `outputIndex` for every registered PP, PCP and TP worker. Use the startup allocation and process layout to check the mapping. Include the coordinator report lines with the `--native-log` inputs. Salvaged reports carry uncertain rank provenance, so the observer leaves them out.

The scheduler enters the pending state before submitting the load to its workers. A worker's successful read return precedes that worker's report reaching the coordinator. If a different load on the same worker clock submitted before the target returned, its scheduler-side pending timestamp is also a lower bound on the target return. If another load on that clock returned later, its report at the coordinator gives an upper bound. Lean checks both references against the captured offer, worker and coordinator clocks and requires strict order between different attempts. It records the resulting interval per offer in `causalStoreDelivery.offerBounds`, in the scheduler's clock. Missing ranks and unjoined reports yield no cross-host timing.

The pinned aggregation fixture preserved the native decisions, kept a salvaged report out, and checked three complete scripted intervals. For one offer, other messages narrowed the last-rank return to **67–90 ns** in the scripted scheduler clock. Lean rejected a cross-clock reference, equal timestamps on different attempts, and a rank report after the scheduler notification. These are host-message bounds. Destination validity and the first dependent GPU issue still need separate observations. [Cross-host fixture](results/kimi-causal-store-clocks-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-prefill-observers --queue-gates --causal-store-clocks
python3 -B -m experiments.qualify_kimi_causal_store_clocks /path/to/int96c /tmp/kimi-causal-store-clocks.json
```

#### Follow the allocated blocks into the host forward

The engine may reuse a physical block ID after the last reference is dropped. The destination observer records an allocation generation at both async reservation and first schedule. The generation changes on a final free or unpin, including when the next allocation gets the same ID. It also fingerprints the ordered slots in Mooncake's prefix-cacheable groups. The worker records the projected slots it submitted to the actual block table after any runner remapping. A matching case requires the same prefix on the store load and in the table, a matching process and native attempt, and a real prefill row in the host forward on every registered rank. A longer suffix can coexist with a retained prefix.

The pinned allocator and model-runner excerpts agreed with stock in all **eight** scripted cases. Lean accepted two cases with retention through first schedule and matching blocks at the first host forward. The other cases covered recycled block IDs, a remapped table, a changed load destination, a missing forward and an unqualified context-parallel path. Lean rejected a forward timestamp earlier than its store return. The epoch records physical slot retention to first schedule. The runner marker records the host call before model dispatch. Checking the destination bytes and the first dependent device operation still requires GPU observations. [Destination and forward fixture](results/kimi-store-destination-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-prefill-observers --queue-gates --causal-store-clocks --destination
python3 -B -m experiments.qualify_kimi_store_destination /path/to/int96c /tmp/kimi-store-destination.json
```

Enable `DYNO_LEAN_PREFILL_DESTINATION=1` along with stage and store-load timing. Use the same prefill scope and worker registry. The bounded worker observer retains up to 4,096 unmatched destinations per process. The receipt leaves missing evidence unqualified.

#### Observe the matched forward's CUDA stream

The `--device-forward` overlay records CUDA events on the stream around the model call that contains the matched prefill row. A time sampled before recording the first event gives a lower bound. A later successful query of the final event gives an upper bound. The worker polls during normal execution and once after its existing device synchronization at shutdown. It does not synchronize the serving path. The pool accommodates 128 pending forward batches per worker. A foreign stream, microbatched forward or exhausted pool gives no device bracket.

The checker requires the same worker process, attempt, loaded prefix, installed table and first host forward before accepting the CUDA interval. The result is an interval on that worker's monotonic clock for operations on the observed stream. It leaves the exact kernel's identity and the bytes it read open. The scripted fixture accepted **two of nine** cases, withheld a host-forward-only case with a pending event, and rejected both a device bracket before its host enqueue and an end timestamp before the first event was seen. [Device stream fixture](results/kimi-device-forward-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-prefill-observers --queue-gates --causal-store-clocks --device-forward
python3 -B -m experiments.qualify_kimi_device_forward /path/to/int96c /tmp/kimi-device-forward.json
```

Enable `DYNO_LEAN_PREFILL_DEVICE_FORWARD=1` with the existing stage, store-load and destination flags. Retain coordinator and worker logs through clean shutdown. Treat the observer start as a diagnostic and compare its throughput, output parity and latency against both bracket stock repeats before using its timing. Keep unjoined or overly wide intervals in the comparison as unresolved observations.

#### Screen the fixed stock cohort before changing the read path

On the pinned frontend, `prefill_time_ms` ends at the first token and can include handoff and decode. This screen uses a worker-local endpoint. It measures from native enqueue until the scheduler publishes the first non-stale token with prefill statistics. It joins that result to the registered winning attempt and original clock. It measures a result on the prefill engine, before any client TTFT comparison.

The screen reports two optimistic ceilings. The **read service** case removes the longest parallel read interval for the same offer, keeping notification and other delays fixed. For a different worker clock, it uses the coordinator's upper bound on that rank's return and the scheduler's own earlier pending marker, without subtracting foreign clock timestamps. The **whole pending interval** case removes the scheduler's recorded remote-wait interval before first schedule. If read evidence is missing, the first case gets the full second ceiling. A missing native endpoint leaves its entire arrival window inconclusive. These estimates hold arrivals, placements, scheduler and poll behavior, and all other durations fixed. A ceiling that misses rules out that direct mechanism under those assumptions. A ceiling that reaches the target leaves the actually exposed wait unresolved. [Native endpoint and replay fixture](results/kimi-stock-prefill-screen-fixture.json)

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/int96c /tmp/kimi-prefill-observers --queue-gates --causal-store-clocks --device-forward --prefill-window
python3 -B -m experiments.qualify_kimi_stock_prefill_screen /path/to/int96c /tmp/kimi-stock-prefill-screen.json
```

Enable `DYNO_LEAN_PREFILL_WINDOW=1` on the scoped prefill engine. Set `prefillScreenBurstStartUs` in the sealed workload plan before the run. Run the shadow checker with `--screen-stock-prefill`, the full plan count, and the matched coordinator, worker, router and frontend logs. The two windows keep all offers arriving in 0–20 and 20–120 seconds relative to that anchor. The 10% target and crossing count come from that run's own native p90 in each window.

### Decision for a loaded residency test

The December 10 Astra review prioritized one stock dependency capture over a residency comparison. Bracket the observer start with fresh stock repeats and check output parity, tail latency and qualified goodput. The historical HT1 jobs served vLLM int-5. The observer is qualified on int-96c. The HT1 export has no native attempt ID, so attach each observed wait to the offer from the run that produced it. To investigate the historical configuration, port the observer to the exact int-5 source and first reproduce its operating point. To run the int-96c observer, seal a new stock baseline and derive the crossing counts from that run's fixed burst and held-out arrival cohorts.

For the historical replay the 10% p90 thresholds require **11** crossings in 0–20 s and **89** in 20–120 s. Rule out direct savings from faster reads if the optimistic bound misses in either window. Run a matched stock/resident serving pair in both orders only when the conservative exposure bound clears both windows on the chosen stock baseline. Confirm the resident variant actually suppresses the joined reads and preserves token output, finish reasons and latency-qualified work per GPU-second. The separate Rubin residency job can inform which path engages there once its receipt has a matched stock baseline.

### GB300 Dynamo AgentX stock configuration

The 1-prefill, 5-decode, 56-user AgentX reference from InferenceX uses Dynamo `229be5cff` with least-loaded routing and an ARM64 vLLM image built from `dbbc9e310`. The pinned image index is `sha256:0507dd0ba274bdb5bb8223f3248c0772db2a9517cfd1c06f132ec2989713635e` and its ARM64 manifest is `sha256:6f269182c121b81a785ed24fc3d5039b178a1fb4d62cd1e262b1306856c9a27e`. Its prefill role uses NIXL for handoff and Mooncake Store for prefix reuse. The Lyris reproduction sets synthetic acceptance length to 3.46, whereas the original published run used 3.19. Use 3.46 in all arms of the reproduction and retain the actual settings with each result. [Lyris recipe history](</home/tkhare/Inference/submissions-context/tasks/benchmarks/agentx/runs/ax-k31-tokfix/README.md>) · [vLLM source](https://github.com/vllm-project/vllm/commit/dbbc9e310d9b1bf6f9499bc27136686245acc7c7) · [ARM64 image manifest](https://hub.docker.com/layers/vllm/vllm-openai/kimi-k31-mc-dbbc9e3/images/sha256-6f269182c121b81a785ed24fc3d5039b178a1fb4d62cd1e262b1306856c9a27e)

The version-specific overlay edits only the request constructor and the scheduler. It checks both installed files against hashes from the public commit before creating any output. On the staged image use the directory containing the installed `vllm/` package as the source. Install the three overlay files at their relative paths in a disposable prefill copy of that package. Set `DYNO_LEAN_PREFILL_REUSE_SCOPE` to the prefill launch identity, `DYNO_LEAN_PREFILL_STAGE_TIMING=1`, and `DYNO_LEAN_PREFILL_WINDOW=1`. The observer requires no changes to the frontend, decode workers or the Mooncake protocol.

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/agentx/site-packages /tmp/kimi-agentx-prefill --agentx-stock
python3 -B -m experiments.qualify_kimi_agentx_stock /path/to/agentx/site-packages /tmp/kimi-agentx-stock-check.json
```

The stock Dynamo frontend can emit the request ID, client `X-Request-ID` and prefill worker and rank in its `request_end` trace. Set `DYN_REQUEST_TRACE_RECORDS=request_end`, `DYN_REQUEST_TRACE_SINKS=file`, `DYN_REQUEST_TRACE_FILE_FORMAT=jsonl` and a run-specific `DYN_REQUEST_TRACE_FILE_PATH`. Before the loaded diagnostic, send a counted text cohort and confirm these fields join unambiguously to vLLM's native attempt using an independently registered layout. Seal the offered load and burst anchor before the run. Pass the full sealed plan count to `check_prefill_reuse_shadow --screen-stock-prefill` with the frontend and native logs and the layout. The stock screen accepts matching router and engine identities in the plan and can use the frontend trace without router estimate logs. It treats missing native results as inconclusive. [Pinned Dynamo trace fields](https://github.com/ai-dynamo/dynamo/blob/229be5cff1156859b0e3e43b598ee800b2f81ccc/lib/llm/src/request_trace/types.rs)

Four scripted offers on the exact vLLM scheduler preserved the stock lookup results, receive transitions and prefill finalization. Lean reproduced both arrival-window calculations. A stale result left its window inconclusive, and a modified scheduler file failed the staging check. Interpret the stock screen as a bound on removing the **observed asynchronous prefill pending interval** with fixed stock placement. A ceiling that clears both windows calls for rank-level attribution before testing residency. One that misses rules out that direct interval removal as a route to the target under the fixed conditions. The fixture uses scripted arrivals and clocks. The live identity join, overhead, latency and goodput still need a loaded GB300 allocation. [AgentX scheduler fixture](results/kimi-agentx-stock-prefill-fixture.json)

#### What the archived GB300 runs tell us

The two InferenceX c56 stock runs have **19,393 measured requests** across Slurm jobs `45687` and `45722`. Every measured request and every warmup request matched an independent Dynamo frontend arrival by the AIPerf `X-Request-ID`. The checker requires one frontend context and process, successful prefill and decode routes to the workers in the request's final report, and agreement on prompt and completion token counts. It rejects archives with errors or incomplete request coverage. A fresh run should keep an independent client attempt journal so a connection failure before Dynamo can be counted too. [Checked archive receipt](results/kimi-agentx-archived-frontend-timing.json) · [Historical run identities](</home/tkhare/Inference/submissions-context/tasks/benchmarks/agentx/STATUS.md:209>) · [AIPerf request record fields](https://docs.nvidia.com/aiperf/v0.13.0/tutorials/metrics-analysis/working-with-profile-export-files)

```text
Dynamo request received → prefill worker selected → prefill route completes → frontend reports first token
      before dispatch          dispatch-to-result interval         after prefill result
```

The clocks only need to agree within the frontend process. AIPerf timestamps select the cohorts since the start of profiling. They also give an independent client TTFT, which stays separate from the frontend-only calculation.

| Layout | Requests in 0–20 s / 20–120 s | Whole-run client TTFT p90 | Uniform prefill interval reduction needed for 10% lower frontend TTFT p90 in 0–20 s / 20–120 s / whole run |
| --- | ---: | ---: | ---: |
| 1P3D | 32 / 225 | 1.708 s | 10.12% / 11.46% / 16.81% |
| 1P5D | 33 / 230 | 1.774 s | 10.17% / 11.63% / 16.04% |

Even removing the entire observed interval after the prefill result reduced opening p90 by only **0.76%** at 1P3D and **0.92%** at 1P5D in the fixed-offer replay. Whole-run ceilings for the same change were **13.60%** and **12.22%**.

In the opening window, only shortening prefill for requests that reported cache reuse yields **0 of 1** and **1 of 2** required crossings, even after granting those requests their entire prefill interval. Shortening prefill only for the 14 requests per layout that reported no reuse reaches the target at **10.12%** for 1P3D and **21.77%** for 1P5D. Over the full hour, the zero-reuse cohort alone falls short in both layouts. The client cache counter gives a way to stratify the archive. It does not identify the cache tier or guarantee a native miss.

For the opening tail, first validate those zero-reuse records on the native scheduler and measure whether they wait for admission, compete for batch capacity, or are slow during prefill. Then test the specific cause on matched load. For whole-run p90, measure the exposed Mooncake read interval and the post-prefill handoff separately. The dispatch-to-result interval includes worker queueing, GPU compute, and transport. Lean subtracts an assumed reduction from each original request and re-sorts the cohort. It checks that the reported percentage reaches the target and that the preceding basis point falls short. The replay holds observed arrivals, placements and other durations fixed. [Reproduction command and calculation](audit_kimi_agentx_frontend.py)

#### Dynamo worker admission explains little of the first-token tail

The archived OpenTelemetry trees cover the same 19,393 measured requests and 1,238 warmups. Each tree joins the client request to a successful prefill route and to ordered admission, dispatch, and response spans on one registered worker and process epoch. Lean checks the span order and reranks each arrival window after subtracting the recorded intervals from the original frontend first-token time. An independent Python calculation agrees for all three removal scenarios. Lean rejects the negative control with an out-of-order dispatch span. [Audit script](audit_kimi_agentx_worker_otel.py) · [Checked worker trace receipt](results/kimi-agentx-worker-prefill-otel.json)

| Layout | Opening worker admission p90 | Opening worker dispatch p90 | Opening prefill response span p90 | New requests under the 10%-lower frontend TTFT target after removing both worker admission and dispatch, opening / full run |
| --- | ---: | ---: | ---: | ---: |
| 1P3D | 1.71 ms | 0.26 ms | 4.88 s | 0 of 1 / 18 of 268 |
| 1P5D | 2.62 ms | 0.30 ms | 4.77 s | 0 of 2 / 9 of 239 |

Erasing both Dynamo worker spans improves opening first-token p90 by about 1 ms in each layout. The prefill response span covers the worker's wait for engine output and can include vLLM queueing, KV wait, GPU execution, and output handling. The archived spans cannot isolate those stages. For the opening slow requests with no reported reuse, measure vLLM enqueue-to-first-schedule time and the first prefill forward. For the full-run tail, measure whether native cache reads block dispatch or GPU work for the winning attempt. The replay keeps the recorded placements and other time fixed. A change that alters batching or queue order needs a new matched run.

#### Read timing in the AgentX image

The same AgentX pin supports an optional read observer for the Mooncake worker. It measures the host interval around exactly one native `batch_get_into_multi_buffers` call on each worker, sampling the end before status logging and emitting it only after the native code has validated every result. An empty load supplies a zero-length marker for ranks that did not need any keys. Failed, malformed or split-batch reads leave that rank without a qualified return. The observer records the worker coordinates and the native attempt ID.

```sh
python3 -B -m experiments.stage_kimi_prefill_reuse /path/to/agentx/site-packages /tmp/kimi-agentx-prefill-get --agentx-stock --store-load-timing
python3 -B -m experiments.qualify_kimi_store_load_timing /path/to/agentx/site-packages /tmp/kimi-agentx-store-get.json --agentx-stock
```

Set `DYNO_LEAN_PREFILL_STORE_LOAD_TIMING=1` with the scheduler observer's environment. Supply the worker startup layout using `--store-worker-topology` and preserve each worker log using `--store-worker-log`. In five scripted two-rank cases, Lean found all-rank returns only in the successful case. The malformed-response, failed-return, transport-exception and split-batch controls each left incomplete evidence. The checker still uses the whole scheduler pending interval as its savings ceiling for this image. Porting the allocation-to-forward and clock witnesses would let it narrow that ceiling using the per-worker reads when those reads supplied the KV that the winning prefill attempt consumed. [AgentX worker fixture](results/kimi-agentx-store-get-fixture.json)

#### Retain attempts in the full-run TTFT screen

The 02:00 Astra review selected the archived 1P3D job `45687` as the full-run comparison point. A 10% improvement on that point's frontend p90 requires **268** additional offers to finish first-token work by **1.534068 s**. Even removing each whole prefill interval on all reported-reuse offers gives only an optimistic ceiling. Use the live stock window to measure the much smaller part that faster asynchronous reads could advance. Anchor comparison runs to the same placement, model and draft revisions, request bodies, decoding settings, and load schedule. Use each new run's measured baseline for its own ceiling.

```sh
python3 -B -m experiments.stage_kimi_agentx_stock_capture /path/to/agentx/site-packages /tmp/kimi-agentx-stock-capture
```

The packet contains the prefill overlay, a client bootstrap, and a sealed window plan for an hour at concurrency 56. Record the printed plan digest at launch. For the benchmark process, set `TZ=UTC`, prepend `client-bootstrap` to `PYTHONPATH`, and set `DYNO_LEAN_AGENTX_HTTP_SENDS` to a fresh per-job directory. The bootstrap uses `SLURM_JOB_ID` and the pinned AgentX 1.0.14 HTTP client. The client records an attempt before connecting and keeps successful body digests separately. Preserve the native profile and summary, the journal, the Dynamo frontend trace, and the independently registered prefill layout.

```sh
python3 -B -m experiments.check_kimi_agentx_stock_prefill \
  --job "$SLURM_JOB_ID" --plan /path/to/packet/window-plan.json --plan-sha256 "$WINDOW_PLAN_SHA256" \
  --journals /path/to/http-journal --profile /path/to/profile_export.jsonl \
  --summary /path/to/profile_export_aiperf.json --frontend-trace /path/to/frontend.jsonl \
  --native-log /path/to/prefill.log --topology /path/to/prefill-layout.json --output /path/to/checked-prefill.json
```

The checker joins the native profile, independent attempt records and Dynamo placement before sending the timing evidence to Lean. It calculates the whole-run frontend TTFT ceiling and both predeclared arrival-window ceilings. The first token must come after the matched native prefill interval on that request. Missing attempts, reports or native endpoints cannot produce a passing percentile for an affected window. An actual refused connection over CPU loopback remained in both the opening and whole-run denominators, including when its client export row was removed. The unrelated later window still checked out. The prefill and frontend timings in this fixture are scripted. A loaded GB300 run is needed to validate the live join and observer overhead. [HTTP attempt fixture](results/kimi-agentx-stock-prefill-attempt-fixture.json)

When an arrival window has complete endpoints, the checker now reports enqueue-to-first-schedule and first-schedule-to-first-result times for requests whose native prefill stats show zero reused tokens. It removes each interval separately in the replay and keeps every offered request in the frontend p90. This uses the scheduler markers already present in the prepared run. Zero native reuse does not establish that a store lookup completed or that all of the post-schedule interval ran on GPU. A gain that requires removing that interval still needs a device trace to identify which work can move.

#### Launch packets for the 1P3D and 1P5D stock brackets

The recipe generator accepts the submitted job `45687` or `45722` config and the reviewed Lyris model and cache paths from the AX-K31-TOKFIX stock recipe. Both layouts retain 56 simultaneous users, synthetic acceptance length **3.19**, and the archived role and connector settings. Each 1P3D arm requests eight nodes and 32 GB300 GPUs. Each 1P5D arm requests 12 nodes and 48 GB300 GPUs. Both recipes use the Lyris platform template, with power collection disabled. The packet seals three recipes and runs the client journals in all three. Only the middle arm enables native prefill and frontend request tracing. Its bootstrap verifies the installed vLLM files against the pinned engine before loading the overlay in the prefill process. The fixture verified an unchanged read-only package and rejected an altered source file before starting the process.

```sh
python3 -B -m experiments.stage_kimi_agentx_stock_capture /path/to/dbbc9e310-sources /tmp/kimi-agentx-1p5d \
  --reference-config /path/to/job-45722/config.yaml --lyris-template /path/to/ax-k31-tokfix/recipes/armA.yaml \
  --mounted-packet /path/on/lyris/lustre/kimi-agentx-1p5d --account "$LYRIS_ACCOUNT"
```

The generated recipes are `stock-before.yaml`, `observed.yaml` and `stock-after.yaml`. Use the same qualified node pool in all three arms. Verify actual GPU identities, workload bodies, warmup, output parity and run order before interpreting observer overhead. Job `45722`'s exported profile contains trace selectors and request timestamps for 619 warmup and 9,882 timed requests. It does not carry the HTTP bodies or input and output token sequences. Treat the closed-loop bracket as a new stock operating point and use its own crossing target. A fixed-offer comparison requires a separately captured request sequence with verified body digests and arrival times.

Lean and an independent replay agreed on both stock archives, with 9,511 timed offers in `45687` and 9,882 in `45722`. Keeping recorded client dispatch time, a modeled 25 ms increase per response pushed 55 timed offers in each archive and 448 and 447 warmup offers beyond the 10 ms send tolerance. Each archive contains 70 same-execution links across the warmup boundary. Preserve that boundary in the next stock comparison. The replay uses same-execution continuations and does not model fork and join dependencies. [Checked arrival receipt](results/kimi-agentx-archive-arrival-replay.json)

For the observed run, `--prefill-registration-log` can replace `--topology` when the leader log proves one TP8/DCP8 prefill engine with data parallel size 1 and one Dynamo endpoint. The collector only supplies a missing rank from that proof when the frontend recorded the same worker ID. The archive check joined all **10,130** 1P3D and **10,501** 1P5D frontend completions, including warmup, to the worker registered for that run. It rejected a multi-DP control and a 1P3D log paired with the 1P5D recipe. Offline `srtctl dry-run` with the archive's SRT revision rendered the intended node counts and mounts. Lyris model, container, benchmark script and live allocation still need verification. [1P3D receipt](results/kimi-agentx-lyris-stock-launch-fixture.json) · [1P5D receipt](results/kimi-agentx-lyris-1p5d-stock-launch-fixture.json)

The 02:30 Astra review selected 1P5D to check whether prefill spends time recomputing an already-usable prefix. The launch packet records the scheduler boundaries and native GETs. To distinguish a ready prefix from a pending read or an uncached suffix, the trace must tie prefix identity, lease generation, scheduled token positions and GPU batch membership to the winning attempt. Grant hypothetical savings only for work that could advance that attempt. In the archive, a 10% improvement requires 239 more requests to finish first-token work by 1.593180 seconds. A live test must recalculate that target from its measured stock run.

The 1P5D observer now records the scheduler's prefix decision for the first admitted batch. Stock vLLM can rewind a cache hit to rebuild its sliding-window tail. It skips that rewind if the restore carries the window. On the asynchronous path, a fully restored hit can still schedule the final token to sample the next one. Lean checks the scheduler position and counts only the overlap between the first scheduled chunk and the acknowledged prefix. It reports failed remote loads separately. The six-case qualification executed the pinned methods with scripted cache state. Observing the methods preserved their outputs and state changes, and Lean rejected a false scheduled position and false replay count. [Pinned scheduler qualification](results/kimi-agentx-prefix-replay-fixture.json)

A positive overlap means the scheduler placed cached-prefix positions in this batch. The new runner observer matches the first prefill row to that decision by native attempt and batch digest. It records the CPU input projection and nonblocking CUDA checkpoints around the actual eager, piecewise graph, or full graph call. The collector joins the events to the independently registered TP8/DCP8 prefill engine. Lean checks the row, mode, and one ordered stream bracket for each of eight unique rank coordinates. Missing ranks stay incomplete. The observer skips dummy, draft, and multi-stream microbatch work. It uses each worker's local clock. [Model-runner qualification](results/kimi-agentx-prefix-forward-fixture.json)

The launch packet enables this observer only in the middle arm. Give the collector the leader's `--prefill-registration-log` and one `--prefix-forward-log` per file containing the prefill workers' forward and Mooncake events.

For an asynchronous read, Lean now requires matching slot and allocation-generation fingerprints at reservation, first scheduling, and first result. Every runner must have installed the matching remote-load destinations, issued the same batch, and reported a completed stream bracket. The collector matches the read and runner in the same worker process. A split read qualifies only after all of its native sub-batches return successfully. The six scripted cases qualified the retained allocation and withheld qualification on a recycled block ID, release after scheduling, a remapped slot, a missing rank, and a failed second GET. [Allocation and runner qualification](results/kimi-agentx-prefix-destination-fixture.json)

The fixture used the pinned native call sites and scripted store state and CUDA events. The split-read timing covers the first native GET through the last return, including time between sub-batches. The device brackets cover whole forward calls, including batch neighbors. A matched allocation and table identify the path of the remote read. Separating removable work from the sliding-window rebuild and final-token sampling still needs a live, matched trace.

The prefill runtime combines NIXL and Mooncake completion reports. The observer carries a fingerprint of each completed Mooncake load in that connector's worker metadata after all GET sub-batches succeed. The coordinator matches the fingerprint to the raw worker output and strips it before the normal aggregation. The collector uses the report on the coordinator clock and the corresponding native return on the worker clock to bound the last Mooncake return. This distinguishes what might be spent waiting for the transfer from the delay in acting on its completion without subtracting clocks across hosts. Unrelated NIXL completions, failed reads, and mismatched fingerprints leave the bound unresolved. The fixture checked the pinned metadata sender and aggregator with scripted workers. Preserve the coordinator output with the native scheduler log so the collector can join these reports. [Connector-specific clock fixture](results/kimi-agentx-causal-reports-fixture.json)

The observed arm also records the forward that reaches the last prompt position. For example, a 64-token prompt might have a first scheduled chunk covering positions 40–45 and end with a chunk covering positions 56–63. The first completion only tells us about the first six positions. The runner reports the last chunk after its CUDA checkpoint completes. A fully restored prompt can still run one token for sampling. When the first chunk also reaches the prompt end, both records share one pair of CUDA events.

Lean requires the terminal span to end at the matched prompt length and all eight TP/DCP ranks to agree on that native batch. It also requires the first scheduler result for the same attempt. When the first forward is available, Lean checks the worker identity and local ordering on each rank. A missing result, a missing rank, or a first chunk that leaves suffix work behind receives no prompt-end credit. The checker compares timestamps only within one clock domain. The stream checkpoint bounds the end of model forward. Measuring an exposed handoff wait still requires KV readiness, decode admission, and the frontend's first token in a loaded trace. [Cold, partial, and full-hit qualification](results/kimi-agentx-prefix-forward-fixture.json)

The pinned runner passes a CUDA tensor as its padding mask. The observer uses the dummy-run flag and real CPU rows to select work without treating the tensor as a Boolean. The fixture uses a mask that raises on truth-testing, which catches the original observer's failure before a GPU run.

For a full cache hit, the Kimi recipe can schedule one final prompt token and four speculative placeholders in the same CUDA graph row. The fixture runs the pinned scheduler branch that creates those four `-1` slots. The worker independently checks the placeholders and the actual packed row width before recording its stream checkpoint. Lean checks that the eight ranks and scheduler agree, then counts only the one real prompt token. A different request may be drafting in the same fixed-width batch. The observer withholds evidence when drafts belong to the target request, except for the scheduler's placeholders, or when adaptive verification can change the packed widths on the GPU. The fixture uses scripted CUDA completion. The live bracket must measure coverage and observer cost on the full DSpark recipe.

#### Decode-side KV handoff

The same observed arm now captures the decode scheduler's transition into async KV wait, its receipt of the completed report, its first admission, and its first result. The capture follows the exact prefill attempt named in the NIXL parameters. It checks that the MultiConnector actually selected NIXL pull. The NIXL worker reports only after its successful receive and stock visibility and postprocessing calls. The collector matches the scheduler, worker, and prefill records to one decode placement. Lean requires all eight distinct TP/DCP returns before reporting a duration, and checks ordering within each clock domain. [Decode handoff qualification](results/kimi-agentx-decode-handoff-fixture.json)

Pass each decode scheduler and worker log with `--decode-handoff-log` to `experiments.check_kimi_agentx_stock_prefill`. `pendingToReadyP90Ns` includes time until the scheduler receives the report, including queueing and polling. `readyToAdmissionP90Ns` measures the subsequent scheduler wait. `admissionToFirstResultP90Ns` ends at the native decode result. These are request-level intervals on the decode scheduler's clock. The current check grants no end-to-end savings and makes no subtraction between decode and prefill clocks. The loaded bracket still needs complete coverage, a measured observer cost, and a matched baseline to decide whether the handoff limits useful goodput.

Add `--decode-device` when staging the 48-GPU bracket to collect CUDA stream checkpoints in the observed decode arm. For a new native admission, each rank checks that its actual input batch contains the attempt whose NIXL read it reported. The observer records events around the stock eager, piecewise graph, or full graph forward without waiting on the stream. Pass these worker logs to the same collector. Lean ties the eight records to the same attempts, batch, worker processes, and rank clocks. If a rank is missing, the request contributes no complete device timing. The reported p90 uses the longest rank-local interval from NIXL return to enqueueing the pre-forward checkpoint. The checkpoint brackets the model call on its observed stream. Exact kernel start and observer overhead require live measurement. [Pinned CPU replay and launch qualification](results/kimi-agentx-decode-device-fixture.json)

#### How much room is left after decode dispatch?

The two archived runs contain the decode route and its worker's admission and dispatch spans for all **19,393 measured offers**, plus warmups. Each offer's replay keeps the interval from frontend receipt to the decode route start and the worker's interval from handler entry through engine dispatch. The handler descends from the matched route, so those two intervals are sequential. Each duration is measured on its own host. Lean recomputes frontend p90 after an optimistic cut to the remaining time, preserving placement, earlier work, and unaffected offers. [Archive replay and source digests](results/kimi-agentx-archived-decode-ceiling.json)

| Archived stock layout | Crossings needed for 10% lower p90 | Maximum additional crossings from offers reporting reuse | Maximum on one fewer decode worker | Retained time after dispatch that makes the scenario miss |
| --- | ---: | ---: | ---: | ---: |
| 1P3D | 268 | 297 | 205 on two | 43.541 ms on every eligible offer |
| 1P5D | 239 | 254 | 207 on four | 28.132 ms on every eligible offer |

At 1P5D, a change confined to the decode scheduler and to requests reporting reuse has room to lose only **15** of the **254** possible crossings. A cap below **300.640 ms** of savings per eligible offer also misses, even when each offer can take every available millisecond up to that cap. The loaded trace can stop pursuing this change as a standalone 10% fix if it establishes that at least **16** of those potential crossings cannot happen under the same stock operating point. The replay has deliberately removed decode execution, transfer, and response work after dispatch to give the optimization the widest possible latitude. The 28.132 ms value is a sensitivity threshold. The stock archive cannot establish how much work must remain. Recompute all of these numbers for a fresh stock operating point before applying them to a new run.

#### Reserving capacity for an earlier admission

When a traced NIXL pull goes pending, the observed arm starts recording complete stock turns and keeps recording until admission. Each record carries spare active-request slots, token and input budgets, and the context-page limit where configured. The attempt record identifies the first full turn after the pull started, the first turn after the scheduler received its report, and the stock admission and its resource use. The collector proposes an earlier stock turn only for an attempt with eight matched NIXL returns and complete frontend timing. Lean checks that the chosen turn opened after the relevant readiness boundary, already had a stock forward, and had room for the additional work. It reserves the extra active slot on every recorded turn until stock admission. A missing turn or a pause or preemption in that interval invalidates the proposal.

Two attempts can each fit when evaluated alone and still conflict when moved together. In the fixture, putting them in different earlier batches still needed the same active slot on an intervening turn. Lean accepted one moved attempt with that budget and rejected the pair. With two slots, both could move into separate batches. It also rejected double claims on the same token, input, and context-page budgets. The greedy replay checks one placement under the recorded scheduler limits. The exact maximum with all resource constraints, new KV allocations, CUDA graph execution, and GPU start time remain open. [Scheduler capacity fixture](results/kimi-agentx-decode-capacity-fixture.json)

For a separate upper bound, the observer anchors each ready attempt to the first stock turn after its NIXL report. Lean reconstructs the earlier turns that could save enough time to cross the 10% p90 target. It verifies an assignment of requests to turns and a matching cut in the capacity graph. The cut gives an upper bound because it allows different requests' active-slot reservations to overlap after their first earlier turn. It also gives each move the cheapest token and input cost, so a change in speculative padding cannot rule out a crossing. Every late offer with missing readiness, rank evidence, or a gap in the turn sequence is granted one possible crossing. If even that upper bound misses, earlier admission into existing stock batches with the recorded KV readiness falls short in the replay. A passing bound leaves actual GPU start and output parity to the matched serving run. [Upper bound, greedy miss, and missing-evidence controls](results/kimi-agentx-decode-capacity-fixture.json)

Lean also checks a tighter bound when proposed moves start in different batches and still need the same slot later. If the latest eligible start is turn 2 and stock admits the request at turn 4, every eligible move needs a slot on turns 2 and 3 under the replay's hold-until-stock-admission rule. The checker can count several requests against the same bottleneck turn. It checks the worker and scheduler process, recomputes the latest eligible start, and still grants an optimistic crossing to every late offer with incomplete evidence. In a 20-offer fixture, a 10% p90 improvement needs two crossings. The first-batch bound permits two, and the intervening one-slot bottleneck permits only one. The two-slot control permits two. The bound applies to moves that preserve the stock batch sequence and hold the extra slot until stock admission. [Shared-slot witness and controls](results/kimi-agentx-decode-capacity-fixture.json)

#### Match the winning attempt to the first token

The old decode join could take a losing attempt when it was the only scheduler row on that worker. In a ten-offer CPU fixture, the pinned Python worker handler carried a scripted batch and attempt identity on the first token without changing the client token sequence or finish reason. Lean credited one crossing only when the winning attempt supplied a matching scheduler row and its GPU issue and frontend first token both advanced enough. Losing-only, duplicate, wrong-batch, and tied-timestamp controls earned zero crossings. All 26 checks, including reversed row order, reproduced on the original pins. The matched live test still needs the instrumented worker and frontend, a complete independently recorded offer ledger, and stock repeats on the same placement. [Fixture receipt](results/kimi-agentx-winning-decode-attempt-fixture.json)

The sealed packet also runs a separate replay that advances only delivery of the completion report. It tests stock turns that opened before the report. With all eight return marks on the scheduler clock, Lean can use the last mark as the readiness boundary. Otherwise the original pull and report bracket each foreign return. The ten-offer fixture retained the pre-report batch and found **one** crossing with a spare slot and **zero** when the batch was full or the last same-clock rank returned after the batch opened. Suppressing the early turn left a sequence gap and withheld the placement. [Before-report replay and controls](results/kimi-agentx-decode-capacity-fixture.json)

The same fixture now covers a final rank return stamped at the exact time the early turn opens. Lean rejects an explicit placement at that turn because the timestamp cannot show readiness came first. The replay credits zero crossings and the optimistic bound still allows one. This keeps the tie from counting as an observed opportunity or prematurely ruling out the optimization.

Another completed offer can tighten that interval. If the target returns before the reference on the same remote rank, the target must have returned by the time the scheduler saw the reference's completion report. If the reference returns first, the reference's pull start bounds the target from below. Lean checks strict order within the same worker clock and process, the same decode engine and scheduler process, and native reports expecting eight ranks. It uses the latest upper bound across the eight ranks to place an offer and the latest lower bound to test whether placement is even possible. The split-host fixture recovered **one** earlier admission with a qualifying reference and ruled out the earlier batch with a lower bound after that batch opened. Equal timestamps left the placement unresolved. This replay holds receive timing and the stock sequence fixed. Measuring first-token latency or goodput requires the live comparison. [Rank-clock evidence and controls](results/kimi-agentx-decode-capacity-fixture.json) · [Lean checks](../DynamoVerification/DecodeAdmissionCapacity.lean)

#### Check the traced run against the two stock repeats

All three arms now pin the AgentX corpus to the same revision and verify the source digest. They also request completion token IDs and retain hashes of the exact request bytes, ordered completion tokens, and finish reason. The token-ID response field is common to the three arms, so the comparison establishes an operating point with that diagnostic enabled. The archived samples cannot supply that same output evidence. In the Lyris preflight, check the effective host setup of the original platform recipe. SRT replaces its site-wide defaults when a recipe declares `host_setup`. Carry forward any site setup and teardown so the inventory is the only added host command.

Place each Slurm result under `stock-before`, `observed`, or `stock-after`. Include `job_event.json`, `benchmark.log`, `profile_export.jsonl`, `profile_export_aiperf.json`, the two journal directories `dyno-lean-http-sends` and `dyno-lean-agentx-outputs`, and the `host_setup_<node>.out` logs written before the workers start. Each host setup prints its job, node, and GPU UUIDs. The archived SRT event leaves the GPU count empty, and whole-node allocations may omit it from Slurm accounting. From the login node, save the completed job's accounting row in each arm directory.

```sh
sacct -X -n -P -j "$job" --format=JobIDRaw,State,NNodes,NodeList%2000,AllocTRES%2000 > slurm-accounting.psv
```

Run the check against the packet used for all three jobs.

```sh
python3 -B -m experiments.check_kimi_agentx_observer_bracket \
  --packet /path/to/packet --runs /path/to/arms --output /path/to/observer-bracket.json
```

The checker binds each launch to the native job and phase clocks. It requires the same physical GPUs in all three arms and compares the warmup and profiling body multisets, ordered completion tokens and reasons, and per-offer HTTP send offsets. Repeated logical turns pair in wire order. The traced arm must stay within the stock-to-stock p90 and p99 send-time differences and within the two stock client p90 measurements for TTFT and mean inter-token latency. Only an accepted bracket supports reading the traced stock numbers as representative of the untraced stock runs at that operating point. The live trace still supplies the separate frontend TTFT and decode capacity measurements. [Bracket controls](results/kimi-agentx-observer-bracket-fixture.json)
