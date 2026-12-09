# Lean-generated tests for Dynamo

An engineer writes a small state model of how a component should behave. Lean enumerates sequences allowed by that model. A native adapter runs those sequences through Dynamo, and Lean compares Dynamo's observed state after each step with the model's expected state.

```mermaid
flowchart LR
  M["Lean state model"] --> G["Generate action sequences"]
  G --> R["Run Dynamo's Rust slot tracker"]
  R --> C["Lean checks each observed transition"]
  C --> S["Test result and replayable counterexample"]
  S --> A["Engineer or agent fixes the behavior"]
  A --> R
```

The first model covers one slot-tracker request on one worker. A new booking gets a new attempt ID. Expiry and free may arrive for any previously issued ID. The generator explores rebooking, late events, duplicate events and different action orders. A stale expiry must leave the new booking alone. Expiry is local, and only a matching free may publish a replica release. One state model covers these combinations without a separately authored test for each sequence.

The second model uses two workers. A request can finish or expire on worker 1 and be booked again on worker 2. An expiry or free must match **both** the worker and the attempt ID. Lean checks the returned outcome, the current booking, active-request counts on both workers, and which worker's free events Dynamo publishes to replicas.

```mermaid
sequenceDiagram
  participant R as Dynamo slot tracker
  participant A as Worker 1
  participant B as Worker 2
  R->>A: Book attempt 1
  A-->>R: Expire attempt 1
  R->>B: Book attempt 2
  A-->>R: Expiry names attempt 2 on worker 1
  Note over R,B: Keep attempt 2 booked on worker 2
```

## Run it

Build the Lean checker and Rust adapter as described in the [README](README.md). Then run from the repository root.

```sh
python3 -B -m experiments.generated_tests --depth 6
python3 -B -m experiments.generated_tests --depth 8 --json
python3 -B -m experiments.generated_tests --component slot-routing --depth 6 --json
```

The existing test suite runs **328** single-worker sequences and **1,664** two-worker sequences. The larger standalone runs passed **8,272** single-worker sequences at depth eight and **12,992** two-worker sequences at depth six on the pinned Dynamo checkout. The generator explores bounded sequential schedules. Wider concurrent interleavings, additional components, and upstream CI integration are open.

## Consume the result in an agent loop

`--json` returns `dyno-lean-test-report` with a version, build revision, case counts and up to five counterexamples, shortest first. Each counterexample carries the first differing step, expected and observed values when available, and a `replay` object. Save that object alone to a JSON file and rerun it.

```sh
python3 -B -m experiments.generated_tests --replay counterexample.json
```

Exit code **0** means every case passed, **1** means a model divergence, **2** means the harness could not run, and **3** means some observations could not be checked. An agent can fail a change on any nonzero exit and retain the report with the patch. A human can run the same command without `--json` and read the first disagreements directly.

The KVCR adapter uses the same workflow on KVCR's Python transfer thread. Lean emits seven wait schedules. The adapter runs the stock and candidate loops with a controlled native completion and real pipe and peer socket input. The JSON receipt includes the captured event order and both source digests. The portfolio check reruns the Lean verdict and independently recalculates the benchmark result from saved timings. [KVCR replay command and timing scope](experiments/KVCR-CAMPAIGN.md#waking-the-kvcr-transfer-thread)

## Run the CI presets

The CI command runs both native Rust families and checks the expected Dynamo revision, generator coverage, and executable digests. The short pre-merge preset covers **1,992** schedules. The nightly preset covers **21,264**. The command writes one JUnit result per family, a structured `bundle.json`, per-family reports, and standalone JSON replays for any counterexamples it retains.

```sh
dynamo_revision=$(git -C vendor/dynamo rev-parse HEAD)
report_root=$(mktemp -d)
python3 -B -m experiments.harness_ci --preset pre-merge \
  --expected-revision "$dynamo_revision" --output "$report_root/pre-merge"
```

A fork CI job should populate `vendor/dynamo` with the actual commit under test in a fresh checkout. Build the Rust adapter there and pass that commit as `--expected-revision`. Pin the Dyno-Lean revision separately. The ordinary Dyno-Lean submodule revision is suitable for a local demo. Dynamo PR checks need the candidate's source and artifacts. Keep the JUnit and replay artifacts even when the command exits nonzero. The generated transfer suite has separate TensorRT-LLM source pins and runs in its own qualification job.

## Hackathon demo

The clean checkout passed all 8,272 cases. A separate build applied a [deliberate regression](experiments/patches/slot-lifecycle-stale-expiry-demo.patch) so a late expiry used the current booking ID. It failed **3,066** cases. The first counterexample has four actions. Book attempt 1, expire it, book attempt 2, and deliver the old expiry for attempt 1 again. Lean expects attempt 2 to stay booked. The changed build clears it. The four-action replay passed on clean Dynamo and failed on the changed build. [Native run and replay evidence](experiments/results/generated-slot-lifecycle.json)

For a short demo, show the same case on the two binaries.

```sh
jq '.firstCounterexample.replay' experiments/results/generated-slot-lifecycle.json > .lake/slot-counterexample.json
python3 -B -m experiments.generated_tests --replay .lake/slot-counterexample.json
python3 -B -m experiments.generated_tests --replay .lake/slot-counterexample.json --native <isolated-mutant-binary>
```

A second [deliberate regression](experiments/patches/slot-routing-wrong-worker-demo.patch) makes expiry look up the worker from the current booking whenever the attempt ID matches. It passed all 8,272 single-worker sequences and failed **3,738 of 12,992** two-worker sequences. In the diagram's four-action replay, the checker expected one active request on worker 2 and observed zero on both workers. The replay passed on the pinned build and failed on the changed build. [Native run and replay evidence](experiments/results/generated-slot-routing.json)

```sh
jq '.rebookingCounterexample.replay' experiments/results/generated-slot-routing.json > .lake/slot-routing-counterexample.json
python3 -B -m experiments.generated_tests --replay .lake/slot-routing-counterexample.json
```

Keep the existing hand-written tests for integration behavior and as independent examples of the intended rules. The generated suite can take over individual sequence families once it covers the relevant production behavior and its failures are easy for maintainers and agents to reproduce.

## Generated KV transfer failures

A GPU read can still be writing into destination memory when a later descriptor fails to build. The pool must keep the original lease until every submitted transfer reaches a terminal state. Lean generates faults across up to four transfer batches. The adapter executes the pinned pool's load and release path and the real Python mover, using CPU byte arrays and controllable transport handles to inject the faults.

| Build under test | Cases passed on each source pin | What the failures exercise |
| --- | ---: | --- |
| Stock GLM c640 and Rubin GLM AgentX source | 384 / 618 | Later descriptor construction or a transient completion poll interrupts an earlier read |
| Local descriptor fix | 520 / 618 | A transient poll exception still escapes before the lease is drained |
| Local descriptor and poll drain fix | 618 / 618 | The injected poll throws once, then eventually reports a terminal result |

These are synthetic fault observations from the two pinned Python implementations. Native NIXL fault behavior and permanent poll failures need separate tests. The runner can export a JSON report or replay one saved fault plan. The local `drain-fixed` variant is applied in memory for the fixture. [Generated transfer evidence](experiments/results/generated-kv-read-drain.json)

```sh
python3 -B -m experiments.generated_kv_tests --source rubin --variant drain-fixed \
  --mover <pinned-nixl.py> --adapter <pinned-kv_pool_adapter.py> --json
```

## Generated KVCR recovery faults

The same generate, execute, and check pattern now runs against the pinned KVCR checkout. Lean emits a corrupt-record sequence and varies when the writer attaches and whether it checks the shared invalid flag. Two real mappings observe the same pool file. The checker reports whether each writer obeyed the fail-closed policy and records the cursor values for replay. This witness is part of the KVCR campaign check when its pinned checkout and dependencies are installed.

```sh
python3 -B -m experiments.generated_kvcr_journal --output .lake/kvcr-journal-test
```

[KVCR campaign and raw evidence](experiments/KVCR-CAMPAIGN.md)

## Fit into Dynamo development and operations

Start at component boundaries where the expected behavior can be written down and observed. For example, a decode attempt can start only after the handoff that belongs to it is ready. A model can name the attempts and generate different orders of readiness, cancellation, timeout, and retry. The adapter runs those orders through the real control path and records which attempt actually starts. The same model can guide a deterministic CPU check, a CPU Mocker integration run, and a hardware trace check. Each level checks what its adapter can observe.

| Where it runs | What it checks | Where a result goes |
| --- | --- | --- |
| Dynamo PR CI | Small, repeatable suites for changed components on CPU. Build the adapter against the Dynamo commit being tested and compare native events with the Lean model. Run alongside the Rust tests or the CPU `gpu_0` pytest jobs. | JUnit summary for CI, versioned JSON and standalone replays for developers and agents. Start as a reporting job in a private fork. Consider a required check after timing, stability, and ownership are established. |
| Post-merge and nightly | Longer schedules and cross-component scenarios using native processes and Dynamo Mocker. Use the backend and hardware dimensions already in the pytest suite for tests that need vLLM, SGLang, TensorRT-LLM, multiple ranks, or Kubernetes. | Archive the seed or action sequence, engine and Dynamo revisions, trace schema, outcomes, and observed coverage. Preserve which cases involved real GPU work. |
| Performance experiments | Check request identity, output quality, offered workload, and invariants for both builds. Measure TTFT, ITL, and qualified goodput on matched real serving runs. | Keep the correctness verdict alongside the matched performance receipt, including flat and negative results. |
| Staging and incidents | Sample the relevant request events through Dynamo's existing OpenTelemetry export. Replay a bounded, sanitized event ledger offline. Require enough evidence to join requests to attempts, workers, and ranks. | Report a clear violation when a complete trace proves it. Mark missing evidence inconclusive. Turn a reproduced incident into a small synthetic case for CI. |

[Dynamo pre-merge workflow](https://github.com/ai-dynamo/dynamo/blob/8d8c6cf864e9e361cbb82e9c879a99119069ee4d/.github/workflows/pre-merge.yml#L577-L586) · [Test markers and runner guidance](https://github.com/ai-dynamo/dynamo/blob/8d8c6cf864e9e361cbb82e9c879a99119069ee4d/tests/README.md) · [Shared CPU and GPU test workflow](https://github.com/ai-dynamo/dynamo/blob/8d8c6cf864e9e361cbb82e9c879a99119069ee4d/.github/workflows/shared-test.yml#L555-L574) · [Dynamo observability](https://docs.nvidia.com/dynamo/kubernetes/operations/observability)

The first distributed integration can reuse Dynamo's existing two-router replica lifecycle test. Extend it with a generated replay of repeated frees, stale attempts, and worker withdrawal. The slot-tracker CPU suite exercises one request per schedule with manually ordered calls. The existing two-router test adds real propagation through the selected request plane. [Slot-tracker integration fixture](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/tests/router/test_slot_tracker_e2e.py#L460) · [Worker withdrawal fixture](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/tests/runtime/test_worker_withdrawal_e2e.py#L88)

For incident replay, export only the fields the model needs. Use incident-local opaque identities plus event order, clock and restart information, and coverage markers. Dynamo's `request_end` trace can include client-provided agent headers. Produce the synthetic replay inside the incident's access boundary, then share that replay with CI. Retain enough causal edges to run the same failure on both the suspected and a known-good build. [Dynamo request trace schema](https://github.com/ai-dynamo/dynamo/blob/e78fed08a42ecde86725f316bb15991086b98f75/docs/fern/pages/reference/observability/request-traces.mdx#L108-L128)

### Expand component coverage

| Component | First rule worth checking | Execution path |
| --- | --- | --- |
| Router, admission queue, and worker accounting | Cancellation, expiry, retry, and worker replacement each release the correct attempt exactly once. Calls that arrive late preserve newer work. | Native Rust fixtures first, then the router and frontend with Mocker workers. |
| KV index and request routing | Eviction or worker reset invalidates an earlier reuse claim. A cache-aware route counts only the blocks reported for its selected rank and version. | Native event replay, then a two-worker Mocker or model-backed integration test. |
| Prefill/decode handoff and KV transport | An asynchronous read reaches a terminal state before its lease or destination memory can be released. Decode starts from the intended request, attempt, and rank. | CPU fault injection into the pool and connector, then a small real multi-GPU check through prefill and decode. |
| Engine adapters and schedulers | Admission and cancellation preserve request identity across retries and rank events. A scheduled batch stays within the budget for that engine and configuration. | Separate adapters and workload fixtures for vLLM, SGLang, and TensorRT-LLM. Include real GPU traces for scheduling and output claims. |
| Planner and Kubernetes operator | Repeated reconciliation preserves the desired allocation. During a rollout, a retiring worker receives no new assignment once its drain condition takes effect. | The operator's existing `envtest` and `kind` lanes, then staged deployments for traffic and recovery. |
| Frontend and serving API | An offer has a single terminal outcome. Interrupted streams and backend failures retain identity and clean up the matching attempt. | HTTP/SSE integration with Mocker, then backend-specific real-output checks. |

Track coverage per rule, adapter, and workload. A model proof describes what follows from the model's rules. A generated run checks the executions it actually observes. Together they help reduce repetitive scenario authoring while preserving tests of deployment, concurrent timing, real output quality, and performance.
