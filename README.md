# Dyno-Lean

Dyno-Lean checks NVIDIA Dynamo protocol traces and matched serving benchmarks. It uses CPU replay to screen changes, Lean to verify request accounting and invariants, and GPU runs to measure what improves serving.

The [Dynamo engineering pitch](DYNAMO-PITCH.md) covers the measured findings, the generated testing harness, and a proposed adoption pilot.

Start with the [experiment explainer](explainer.md) for a plain-language walkthrough of what Dyno-Lean tests and how to read the results.

New to proof assistants? [Learn Lean through Dyno-Lean](LEARN-LEAN.md) starts with runnable examples and connects them to the current serving experiments.

See the [router campaign](experiments/ROUTER-CAMPAIGN.md) for the measured results, candidate branches, and next matched benchmark.

The [KVCR campaign](experiments/KVCR-CAMPAIGN.md) checks recovery and peer data movement directly in the KV Cache Runner repository.

## Upstream baseline

`vendor/dynamo` pins NVIDIA Dynamo's public `main` at `e78fed08a42ecde86725f316bb15991086b98f75`, verified on December 4, 2026. The Rust adapter links that source directly. The checked-in CPU replay fixture uses Python orchestration from the same commit, the public `1.8.0.dev20261204` Dynamo and runtime wheels, and the AISim version pinned by upstream. The manifest records the exact loaded file hashes. [Upstream commit](https://github.com/ai-dynamo/dynamo/commit/e78fed08a42ecde86725f316bb15991086b98f75) · [Replay manifest](dynosim/manifest.json)

## Build and test

Clone recursively. Install the versions in `lean-toolchain` and `rust-toolchain.toml` with Elan and Rustup. Build the Rust adapter before running the test suite so its dependencies are available for offline replay tests.

```bash
git clone --recurse-submodules https://github.com/whiz-Tuhin/dyno-lean.git
cd dyno-lean
lake build
cargo build --locked --manifest-path rust-adapter/Cargo.toml
python3 -B -m unittest discover -s tests -v
```

### Replay real Rust traces

For a test suite generated from the Lean model, run `python3 -B -m experiments.generated_tests --depth 6` after building Lean and the Rust adapter. Use `--json` for automation and `--replay` to rerun a saved counterexample. The existing Python suite runs this generated case family alongside the hand-written tests. [Testing harness](TESTING-HARNESS.md)

```bash
cargo run --quiet --locked --manifest-path rust-adapter/Cargo.toml -- --sweep-jsonl > .lake/lifecycle.jsonl
.lake/build/bin/dyno-lean replay-batch .lake/lifecycle.jsonl
```

The sweep covers stale and current expiry and free calls, duplicate releases, and re-admission across four replacement depths. It observes sequential calls to Dynamo's slot tracker and tests local replica enqueueing. The checker reports one verdict per JSONL line. Disagreement yields `rejected`, malformed input yields `invalid_input`, and declared capture loss or an event-count mismatch yields `inconclusive`. [Trace checker](DynamoVerification/Trace.lean) · [Rust adapter](rust-adapter/src/main.rs)

### Check prefill-to-decode handoff traces

Run `.lake/build/bin/dyno-lean check-handoff workload.json observations.json`. Both JSON files use `schemaVersion: 1`. The workload has `kind: "handoff-workload"` and a `requests` array with `id`, `expectedBlockKeys` in prefix order, and `maxReservations` per request. The observations use `kind: "handoff-observations"` and pair each `id` with `captureComplete` and its `events` in capture order. Each event carries `timeNs`, `attempt`, and one of `reserve`, `localReady`, `issue`, `complete`, `launchDecode`, `finishDecode`, `cancel`, `retire`, or `release`. A residency observation (`localReady`), DMA issue (`issue`), or DMA completion (`complete`) carries the logical block index as `block`. Residency and completion carry the observed `blockKey` for comparison with the workload. Local residency does not count as a DMA issue.

The checker joins observations to the workload, rejects decode from an incomplete prefix or inactive attempt, and requires every reservation to drain and release. Capture loss yields an inconclusive verdict. The telemetry adapter must establish attempt identity, extract block keys independently from the completion source, and put timestamps on a comparable clock. This is a per-request lifecycle check. GPU idle time and throughput still come from measured traces. [Handoff model](DynamoVerification/HandoffReplay.lean) · [Campaign experiment](experiments/DYNAMO-FRONTIER.md#aria-experiment-for-the-prefill-to-decode-handoff)

### Compare changes to Dynamo and an engine together

Run `.lake/build/bin/dyno-lean check-codesign workload.json observations.json` on the baseline, Dynamo-only, engine-only, and joint runs. The workload fixes both factor identities, the offered requests in order, the GPU count, the observation window, and the latency budgets. Each arm supplies a terminal outcome for every scheduled request, including failures, cancellations, and timeouts. The checker recomputes how many requests meet the budgets and how much of the joint effect remains after subtracting the two individual effects. The runner is responsible for measuring output quality and verifying that the labeled builds actually ran. [Experiment guide and replay results](experiments/DYNAMO-FRONTIER.md#dynamo--engine-experiment)

### Check schedules and rewards

```bash
.lake/build/bin/dyno-lean check-schedule dynosim/pipeline-workload.json dynosim/pipeline-schedule.json
python3 -B reward/fixed_schedule.py --manifest dynosim/pipeline-reward-manifest.json < dynosim/pipeline-schedule.json
```

The unit-pipeline and parameterized envelope models check feasibility and completion bounds under explicit service and capacity rules. An attainable bound is an optimum for the stated model. The fixed verifier pins an operator-supplied challenge hash and feasible witness. It emits a binary candidate reward or a null reward for verifier failure. [Envelope proof](DynamoVerification/Envelope.lean) · [Fixed verifier](reward/fixed_schedule.py)

The optional [NeMo Gym resource](reward/gym_plugin/resources_servers/dyno_lean/configs/dyno_lean.yaml) targets Gym 0.7.0. Add the clone root to `PYTHONPATH` and `reward/gym_plugin` to `NEMO_GYM_EXTRA_ROOTS`. Configure absolute paths to the trusted manifest and checker. Infrastructure failures are masked, with the null reward preserved in the structured verdict.

## Repeat the CPU experiments

Use Python 3.12 on Linux for the pinned wheels. The next command places the replay modules from the exact Dynamo checkout ahead of the packages from the installed wheels.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --extra-index-url https://pypi.nvidia.com/ -r requirements-dynosim.txt
PYTHONPATH="$PWD/vendor/dynamo/components/src" .venv/bin/python -B -m dynosim.capture --output-dir .lake/new-dynosim-capture
```

The native capture and the Lean witness use different service models. The frozen native simulator completes three requests by 5 ms. Lean checks two completions by slot five in its serial, one-slot handoff model. These results are CPU simulation and formal model evidence. [Experiment commands](experiments/README.md) · [Native rows](dynosim/native-per-request.jsonl)

## Compare router code candidates

The KV-transfer experiment builds the pinned router code and an isolated patch, checks both arms with Lean, and captures paired CPU timings. Its report includes the measured suffix-sort gain and the regression from a different candidate. [Experiment commands and results](experiments/README.md#compare-dynamo-kv-transfer-candidates)

## Advance the Dynamo pin

```bash
git submodule update --remote --depth 1 vendor/dynamo
git -C vendor/dynamo rev-parse HEAD
cargo build --manifest-path rust-adapter/Cargo.toml
lake build
python3 -B -m unittest discover -s tests -v
```

Review changes in upstream Rust, simulator APIs, and package pins before committing the new submodule revision. Refresh the simulator fixture and its recorded checksums when the replay producer changes. Keeping the exact commit in the submodule makes every Dyno-Lean revision reproducible.
