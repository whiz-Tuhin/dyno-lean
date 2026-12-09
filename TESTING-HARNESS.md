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
