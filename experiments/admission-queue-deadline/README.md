# Explicit deadline at capacity release

This bounded CPU experiment compares the pinned `dynamo-admission::PolicyQueue` with the Lean transition model in [`DynamoVerification/AdmissionQueue.lean`](../../DynamoVerification/AdmissionQueue.lean). It uses one explicitly deadline-bearing request on an exact worker lane and checks four cases: a deadline one nanosecond before or exactly at the virtual capacity release, with the expiry callback or the capacity callback processed first.

Run the comparison and save the native JSON capture:

```bash
python3 experiments/admission-queue-deadline/check.py \
  --output experiments/admission-queue-deadline/native.json
```

The checker compiles/runs the Rust adapter against `vendor/dynamo`, runs the Lean oracle, checks the pinned Dynamo revision and clean tracked source state, then compares the scenario rows. `native.json` records the observed Rust rows and source revision. The Rust unit tests are the same four queue paths:

```bash
cargo test --locked --offline --manifest-path rust-adapter/Cargo.toml \
  --bin admission-queue-deadline
```

## Observation

`take_expired` removes an explicit deadline at or before `now`. If that callback runs before the capacity recheck, both the just-before and at-release requests expire and nothing dispatches. If the capacity recheck runs first, `pop_next` can dispatch either request; it has no `now` argument and the later expiry callback finds no queued entry.

| Deadline relative to release | Expiry callback first | Capacity callback first |
|---|---|---|
| 1 ns before | expires | dispatches |
| exactly at | expires | dispatches |

This exposes event-order sensitivity at the queue API boundary. It does not establish which callback wins in a running scheduler or whether a downstream worker begins inference before a deadline. Queue expiry and capacity rechecks are supplied separately by the caller.

## Limits

- The time points are synthetic `tokio::time::Instant` values; the harness does not sleep or benchmark.
- The test covers one request, one class, one exact lane, and a direct queue capacity recheck. It does not run the scheduler actor or its timer/event loop.
- The result says nothing about inference latency, throughput, multi-worker fairness, GPU behavior, or performance gains.

The captured run in [`native.json`](native.json) is local CPU evidence only.
