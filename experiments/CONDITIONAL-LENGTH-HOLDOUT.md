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
