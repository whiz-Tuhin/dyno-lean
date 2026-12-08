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
