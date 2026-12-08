# Guarded short-load ARM64 build

Start with the checked 4083444 packet from `../conditional_length/prepare.sh` and the archived native/Lean replay. Use the project's Lean toolchain on PATH.

```bash
bash experiments/ops/conditional_short_load/prepare.sh \
  .lake/gb300-conditional-length-build-v2 \
  experiments/results/conditional-short-load-replay.json \
  .lake/new-short-load-build
```

The builder verifies the complete original packet, both source patches, replay helpers, Cargo lock and the regenerated 32-case Lean oracle against the observed decisions in each order. It seals the patched 4083444 source tree and timing overlay, rebuilds the scheduler validation crate as well as worker selection, and verifies the imported frontend parser and native module in the serving image. The two enabled configs require the same decode guard of 0.25. Only `experimental_short_prefill_load` requires prefill load above 0.05. The default remains disabled with `isl_bounding`.

After copying to an owner-private ARM64 stage and verifying `inputs.sha256`, the compile-only launcher takes the existing runtime root and the sealed packet directory. Its `same-wheel-recipe.json` records the common pair of wheel digests, both configuration readbacks, source stack, oracle output and evidence hashes. Later serving requires matching actual physical worker registrations and exact output checks.

## Calibrated serving holdout

The guarded serving experiment uses the same shuffled 720 offers, frozen split outputs, allocation denominator of 42 GPU-seconds per arm and A/A calibration as 4083517. Two static starts precede static → guarded load → guarded load → static. Both workers retain 512-token scheduling budgets. Prepare the local ABBA packet with the checked build receipt.

```bash
python3 -B -m experiments.prepare_conditional_length_serving \
  .lake/agent-campaign/gb300-conditional-routes/4083256/captures/plan.json \
  .lake/gb300-conditional-length-holdout-v1 \
  experiments/results/gb300-conditional-short-load-build-4083729.json \
  .lake/new-guarded-short-load-abba --sequence abba
```

The regular calibrated collector recognizes independent trackers named `gb300-conditional-short-load-abba.json` and `gb300-conditional-short-load-baab.json`. It keeps the experimental policy distinct from the previous stock-load comparison. All 360 long requests must go through the physical prefill worker in every arm. Each comparison must include short offers on both candidate paths and at least one matched short offer that went local under static and remote under the guarded policy. Different GPU UUID inventories are required for the independent order. The exact-output check and the four contrasts exceeding the larger observed absolute A/A drift remain part of the two-allocation gate.

Native INFO dispatch spans identify physical paths. The guarded packet enables DEBUG only for the conditional-bypass module on the frontend in all six starts. The checked log binds each selected-worker decision to the native request ID and physical trace. Each pair must contain a short offer that used the local path in static and used the remote path with an explicitly idle prefill worker under the guarded rule. Missing telemetry, an explicitly unknown worker state, and a decode veto supply no idle-prefill evidence. The receipt reports the match count and decision coverage. Timing results apply to this logging configuration. A performance claim at default logging needs its own matched confirmation.
