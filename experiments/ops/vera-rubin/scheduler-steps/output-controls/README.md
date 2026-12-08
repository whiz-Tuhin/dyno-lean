# Rubin native output controls

At 8,192 batched tokens, cold starts on Rhea jobs 253479 and 254864 returned different visible text for the same 983,040-token prompt. The later 8,192 result agreed with the earlier 16,384 result. Exact native tokens were not recorded, and the two same-setting runs used different nodes. [Checked earlier captures](../../../../results/vera-rubin-visible-output-variation-254864.json)

This diagnostic makes two sequential cold starts on the same four Rubin GPUs. Each start offers the same four isolated requests with identical prompt IDs, temperature zero, and an eight-token output limit. The starts reverse the order of default and explicit seed 42 as `[default, 42, 42, default]` and `[42, default, default, 42]`. Both retain DSpark and use an 8,192-token scheduler budget. Both disable prefix caching so replaying an identical prompt does not substitute a cache hit for prefill. The packet does not make a budget or performance comparison.

The sealed patched scheduler records the emitted native token vector immediately before `EngineCoreOutput`. The checker joins it to exactly one client offer and a successful Dynamo dispatch. It verifies the actual seed and runtime settings, loaded scheduler hash, token count, finish reason, and same ordered physical GPUs. Lean checks all eight diagnostic completions with a 480-second timeout. The content-free receipt compares native vectors within one process and across cold starts, records the first differing positions, and identifies any equal native vectors with different visible text. Raw worker and frontend artifacts stay in private storage.

If output varies within a start, cold start or node placement alone cannot explain it. If only the explicit seed repeats exactly, the seed is a candidate for a frozen scheduling-control run. If both seed groups are stable on this tray, the experiment supplies a same-tray exact reference under its conditions. Independent GPU performance claims still require repeated same-setting controls and a reversed workload comparison before any optimization is scored.

```bash
python3 -B experiments/ops/vera-rubin/scheduler-steps/output-controls/prepare.py \
  .lake/rubin-scheduler-output-source/scheduler.py .lake/rubin-native-output-controls
```

Stage the output directory on Lustre. Pass the private stage, pinned image, pinned checkpoint and SHA-256 of `inputs.sha256` to `launch.sbatch`. Request one exclusive Rubin node for both cold starts. All four GPU IDs must match across the starts. Collect the resulting job's `inputs.sha256`, `output-plan.json`, `gpus.csv`, and each start's `native.jsonl`, `trials.jsonl`, `gpu-uuids.txt`, `probe_results.json`, `worker.log`, and `frontend.log` over the private job evidence path.

```bash
python3 -B experiments/ops/vera-rubin/scheduler-steps/output-controls/check.py \
  .lake/rubin-native-output-controls .lake/rubin-output-captures/job-$JOB_ID \
  --lean .lake/build/bin/dyno-lean
```

The desk collector reads the verified submission from `.lake/agent-campaign/vera-rubin-native-output-controls.json`. With `--watch`, it checks Slurm every 45 seconds and archives the checked terminal receipt alongside the original submission. A preempted allocation with all four client trials in each start is eligible for the same full native verification. Its receipt keeps the Slurm terminal state. Job 1509525 passed that recovery check with all eight offers. The seed modes each repeated exactly on the same tray and changed the native sequence at position two when compared with each other. [Checked Hecate receipt](../../../../results/vera-rubin-native-output-controls-1509525.json)
