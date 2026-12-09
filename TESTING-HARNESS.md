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

## Run it

Build the Lean checker and Rust adapter as described in the [README](README.md). Then run from the repository root.

```sh
python3 -B -m experiments.generated_tests --depth 6
python3 -B -m experiments.generated_tests --depth 8 --json
```

The depth-six run exercises **328 sequences** and runs through the existing test suite. The depth-eight run exercises **8,272 sequences**. All passed on the pinned Dynamo checkout. The generator explores bounded sequential schedules. Wider concurrent interleavings, additional components, and upstream CI integration are open.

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

Keep the existing hand-written tests for integration behavior and as independent examples of the intended rules. The generated suite can take over individual sequence families once it covers the relevant production behavior and its failures are easy for maintainers and agents to reproduce.
