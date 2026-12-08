# Fixed-seed Rubin scheduler diagnostic

Job 1509525 recorded the same exact native output in all four explicit seed-42 offers across two cold starts on one Rubin tray. Default-seed output also repeated across starts, and it differed from the seed-42 output at token two. Slurm ended the allocation as `PREEMPTED` after both starts. The independently checked capture is the source of the fixed-seed token digest for this packet. [Source receipt](../../../../results/vera-rubin-native-output-controls-1509525.json)

This packet runs one isolated 983,040-token prompt per start on the same four GPUs. Both cold starts use the tested image, DeepSeek V4.1 Flash checkpoint, TP4, DSpark with six draft tokens, an 8,192-token batch budget, seed 42, temperature zero, eight output tokens and prefix caching disabled. Both record exact emitted EngineCore output tokens using the source experiment's observer. Only the second records scheduler returns and joins each positive return to the worker output consumed by `Scheduler.update_from_output`. The verifier requires all eight output tokens to match the sealed seed-42 digest in both starts. Raw output tokens stay in the private run directories. A cross-tray reference mismatch makes the result inconclusive even if the two new starts agree.

The return ledger records empty and positive steps. The positive-step join checks that the worker output names the issued request and that the consumed scheduler output retains the issued count. The Prometheus bucket and sum deltas use the same isolated offer. They are reported separately from the issuance count and totals, which can include speculative work. This measures the scheduler and the worker-output boundary. A CUDA launch timestamp or submission-to-device latency needs the extracted EngineCore or execution source and a separate probe. One cold start per mode cannot estimate probe overhead or establish a serving or AgentX gain.

Prepare a fresh private stage from the retained capture and its original local manifest.

```bash
python3 -B experiments/ops/vera-rubin/scheduler-steps/fixed-seed/prepare.py \
  .lake/rubin-scheduler-output-source/scheduler.py \
  .lake/agent-campaign/vera-rubin-native-output-controls/1509525 \
  .lake/rubin-output-check.usTKWmE7/packet \
  .lake/rubin-fixed-seed-issued
```

The launcher takes the stage, pinned image, pinned checkpoint, and `inputs.sha256` digest. It needs one exclusive four-GPU ARM64 Rubin node for both cold starts. The earlier native-output controls used a 65-minute allocation. Their eight measured requests took about 18.5–24.7 seconds each. Worker/model startup dominates the wall reservation.

Recheck a retained complete pair with the staged `check.py STAGE JOB_DIRECTORY on`. If only the first start finished, `check.py STAGE JOB_DIRECTORY off` checks the partial control without a paired verdict.
