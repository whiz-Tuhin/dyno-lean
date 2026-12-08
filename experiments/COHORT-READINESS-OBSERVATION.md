# GB300 mixed-context readiness observation

## Checked GB300 result

Jobs `4095206` and `4095210` matched all **2,880** outputs and joined **928** instrumented offers to the same native attempt from KV receipt to first positive issue. Across those offers, p95 from scheduler-observed KV receipt to promotion was **1.10 ms**, and p95 from promotion to the first eligible visit was **0.010 ms**. P95 from eligibility to first issue was **24.98 ms** for short requests and **3.80 ms** for long requests. Each percentile describes its own distribution. [ABBA](results/gb300-cohort-readiness-observe-abba-4095206.json) · [BAAB](results/gb300-cohort-readiness-observe-baab-4095210.json) · [Checked pair](results/gb300-cohort-readiness-observe-pair-4095206-4095210.json)

The recorder changed measured serving behavior beyond the observed off/off range. The largest absolute change was **7 qualifying requests versus 4** in the controls, and **6.64 ms at p95 first token versus 4.78 ms** in the controls. The timing identifies a pre-issue interval to test with lighter instrumentation. Its size in the uninstrumented workload remains unverified. The experiment scored no performance gain.

The step audit found that **302 of 464** short offers and **58 of 464** long offers waited one extra scheduler step. Every delayed offer had an opposite-cohort forward in the eligibility step. A lighter repeat will record the first waiting eligibility and first positive issue, and use request IDs already in the runtime to join those events offline. [Step audit](results/gb300-cohort-readiness-step-audit-4095206-4095210.json) · [Repeat design](COHORT-READINESS-REPEAT.md)

## Experiment design

This run measures where the ready-policy first-token tail accumulates. Both probe settings use the same ready scheduler, split P512/D512 workers, guarded graph configuration and shuffled 24 requests/s Qwen3-8B workload. Each allocation includes two probe-off controls and a four-start crossover. The second allocation reverses which setting starts first. All 240 requests must match the frozen client tokens in every start. In each probe-on arm the checker joins all 240 requests to distinct native attempts on the verified physical route and verifies the event chain on the 232 selected offers after the fixed eight-offer prefix.

The recorded times cover when the scheduler learns of a successful KV receipt, promotes the waiting request, visits the native eligibility check, and issues the first positive token. These are EngineCore host events. The interval begins at the scheduler-observed receipt and ends at finalized issue. Measuring actual transfer completion or CUDA submission requires separate evidence. Optional per-step counters report distinct native eligibility checks reached by each cohort, with budget and waiting-allocation flags. Opposing active residents and visits do not determine what an unselected cohort could actually dispatch.

Stage a fresh private copy of the checked shuffled packet.

```bash
python3 -B -m experiments.prepare_cohort_readiness \
  .lake/gb300-qwen8b-shuffled-length-batches-v1 \
  .lake/gb300-cohort-readiness-observe-v2
```

The default packet records request events only. Use `--visits` with a fresh output directory to collect the aggregate visit counts. The staged `abba/launch.sbatch` and `baab/launch.sbatch` take the established Lyris runtime root, respective private stage and explicit verified Qwen3-8B checkpoint. The model shard and both package manifests are read back during collection.

The watcher reads `.lake/agent-campaign/gb300-cohort-readiness-observe.json`. Each `runs` entry contains `jobId` and `remoteRoot`. `remoteRoot` is the established Lyris runtime root followed by `codesign-<jobId>`. With one job tracked, the unsubmitted order stays pending. The watcher reuses the user's existing Lyris SSH connection.

```json
{
  "kind": "gb300-cohort-readiness-observation",
  "cluster": "lyris-campaign",
  "stage": "/absolute/path/to/.lake/gb300-cohort-readiness-observe-v2",
  "runs": {}
}
```

```bash
python3 -B -m experiments.collect_cohort_readiness --watch
```

The watcher writes the compact `gb300-cohort-readiness-observe-status.json` next to the tracker. It keeps the full captured trial and single-allocation verification under `gb300-cohort-readiness-observe/<order>/<job>/`, and the full pair under `gb300-cohort-readiness-observe/paired/<abba-job>-<baab-job>/results.json`. `check_failed` is a separate collector state from a failed Slurm allocation. A checked pair reports timing by length cohort and compares any probe effect against probe-off control movement. The pair is an observation and has no performance reward.

Recheck already archived evidence directly.

```bash
python3 -B -m experiments.check_cohort_readiness \
  .lake/gb300-cohort-readiness-observe-v2 \
  .lake/agent-campaign/gb300-cohort-readiness-observe/abba/ABBA_JOB/captures \
  .lake/agent-campaign/gb300-cohort-readiness-observe/baab/BAAB_JOB/captures
```
