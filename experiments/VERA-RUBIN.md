# Vera Rubin Dynamo campaign

This track measures Dynamo on Vera Rubin with production-scale models. AgentX and AgentPerf v2 have their own workload rules and metrics. General serving candidates must also transfer to a workload held out from tuning. Keep the GPU allocation, model revision, precision, engine build, inputs, and quality policy fixed within each pair.

The [priority model experiments](PRIORITY-MODELS.md) track the current Kimi K3.1 Pro, MiniMax M4, GLM-5 and DeepSeek V4.1 Flash work, including the staged Kimi decode placement comparison.

| Track | First comparison | Evidence required |
| --- | --- | --- |
| DeepSeek V4.1 Flash bring-up | One Rubin tray, one TP4 vLLM worker behind Dynamo. Confirm the sealed image, model, GPU placement and natural generation on a bounded request set. | Completed HTTP requests, loaded versions and GPU inventory. This qualifies the runtime for a matched serving pair. |
| AgentX tuning | Kimi K3.1 Pro on its established multi-node Rubin layout. Start from a known completed recipe and compare a single scheduling or prefill-budget change near the same operating point. | Native AgentX results, identical test policy and scoring, actual serving and allocated GPUs, and repeat order reversed. Record any synthetic acceptance setting so a run cannot be mistaken for natural output quality. |
| AgentPerf v2 tuning | DeepSeek V4.1 Flash on the model's authorized reference trace and versioned runner. Hold fixed tool waits, actual tool execution mode, lane assignment, model build, offered trace, and sampling. | Official workload and metric version, complete per-request accounting, throughput and interactivity at the same workload conditions. Keep proxy runs labeled as serving or workload-replay checks. |
| General router and engine gains | Start with prefix placement and prefill/decode scheduling. Hold out another trace distribution, load, model or engine as appropriate to the hypothesis. | Compare against a tuned incumbent and A/A variation. Count transfers, useful tokens, first-token latency and inter-token tails. Require independent confirmation before reporting a general gain. |

| Model expansion | Single-factor mechanism | Independent check |
| --- | --- | --- |
| Qwen3.8-Flash-Next | Shorter prefill affinity on a two-prefill/two-decode configuration. Count changed placements and added recomputation on returning sessions. | Compare against the pinned Rubin baseline, repeat on an adjacent load, and distinguish the Rubin result from the GB300 competitive gap. |
| GLM-5.3 full | SGLang chunks of 8,192 versus 4,096 tokens at the same total prefill capacity, after qualifying the Rubin Dynamo recipe. | Compare AgentX and authorized AgentPerf v2 workloads and retain native scoring and quality. |
| Muse Spark Open | Change only the one-tray SGLang prefill/decode scheduling interval. Independently compare prefill placement at equal GPU cost. | Confirm the direction at another load and show engine stage, client TTFT, and decode ITL evidence. |

## First Hecate run

Slurm job `1500611` completed in 14 minutes and one second. Four NVIDIA VR NVL72 GPUs served DeepSeek V4.1 Flash through a TP4 vLLM worker behind Dynamo. The launcher verified the model config and shard index. The endpoint became ready after about 789 seconds, and the two natural chat requests completed with 25 and 64 output tokens. This is a serving qualification at a 32,768-token context limit. The matched AgentX and AgentPerf v2 comparisons each need their own client, workload, serving capacity and scoring checks. [Smoke receipt](results/vera-rubin-deepseek-smoke-1500611.json) · [Slurm launcher](ops/vera-rubin/launch.sbatch) · [Client probe](ops/vera-rubin/runner/probe.py)

In the same smoke, the TP0 worker logged 166.2 GiB available to KV cache. The engine reported 6,752,110 token slots and a raw capacity estimate of 206.06 simultaneous 32,768-token contexts. At the reported pool size, six full 1,048,576-token contexts would fit by token count alone. The engine's capacity and the AgentX c16 workload mix need separate measurement at the actual context, runtime, and model settings. The scoped first AgentX comparison changes only `max-num-batched-tokens` from 8,192 to 16,384 on a pinned, qualified Rubin worker.

For another qualification, stage `launch.sbatch` and `runner/` together on Lustre. Generate `inputs.sha256` for the launcher and each runner file in use. Pass the private stage, shared Vera Rubin SquashFS, and checkpoint directory as the three launcher arguments. The job records GPU inventory and writes the model, worker, and probe receipts under `job-<Slurm ID>`. Require a completed allocation, four visible Rubin GPUs and both completed responses before advancing this configuration to a comparative run.

## Long-context qualification on Rhea

Rhea job `253158` uses the earliest estimated allocation among the checked Rhea and Hecate account and partition choices, `backfill` under `coreai_comparch_inferencex`. The sealed image's SHA-256 matched the Hecate copy, and the checkpoint configuration and index matched before submission. The `long-context` profile sets a 1,048,576-token context limit and permits 16 live sequences. It first verifies short natural responses, then checks a single 983,040-token offer and a separate wave of 16 overlapping raw-token requests with 2,048 to 65,536 prompt tokens. The test answers whether this configuration serves those workloads with the expected token accounting. [Live qualification state](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#vera-rubin)

## Batch-budget comparison interrupted on Rhea

Job `253479` was preempted after capturing the first two of four starts. The 8,192- and 16,384-token configurations completed the same 17 offers on the same tray. Nine of the 17 visible responses matched exactly. The reverse order and identical-setting repeat were lost, so the run cannot attribute the output differences or establish a performance gain. [Checked partial receipt](results/vera-rubin-batch-budget-253479-partial.json)

The native `iteration_tokens_total` samples also fail the proposed scheduler-budget check. In the isolated 983,040-token request, both starts recorded five histogram samples with a total of 983,048 tokens. Five scheduler steps capped at 8,192 or 16,384 could account for at most 40,960 or 81,920 tokens, respectively. The series cannot certify individual capped scheduler steps in this experiment. A follow-up should capture token issuance directly at the scheduler boundary and reconcile the trace with total completed work. Repeat the same setting once to estimate output variability before interpreting the candidate's visible differences. [Checked counters and input hashes](results/vera-rubin-batch-budget-253479-partial.json)

The new untapped 8,192-token control in job `254864` completed the same 983,040-token prompt with eight output tokens. Its full visible output matched the earlier 16,384-token start and differed from the earlier 8,192-token start. The 8,192-token executions used separate nodes and fresh starts. The control gate stopped before the scheduler probe ran. A future comparison needs repeated stock outputs within a fixed placement or a prespecified quality score that can handle native output variation. [Three checked captures](results/vera-rubin-visible-output-variation-254864.json)

The same-tray Hecate control in job `1509525` saved both cold starts before preemption. Lean accepted all **eight** diagnostic requests. Default seed and explicit seed 42 each produced a single native token sequence across the two fresh starts, but the two sequences differed starting at **token two**. The workload used temperature zero, DSpark, and disabled prefix caching. Fix the seed and validate the native reference before interpreting a scheduler comparison. This diagnostic measured repeatability on one four-GPU tray. [Checked native output controls](results/vera-rubin-native-output-controls-1509525.json)

### Fixed-seed scheduler returns on Hecate

Job `1513534` completed two cold starts on the same tray with an 8,192-token limit and seed 42. Both starts matched the previously sealed native token sequence. In the observed start, all **126** positive scheduler returns joined to worker output. The largest return issued **8,187 tokens**. The Prometheus histogram reported **five** samples for the same request. It cannot verify per-return caps in this configuration. [Checked returns and native tokens](results/vera-rubin-fixed-seed-issued-1513534.json)

Lean checked that **983,075** issued tokens under an **8,192** token cap require at least **121** positive returns. The measured schedule used **126**, five above this count bound. The bound holds for the fixed amount of issued work. It leaves dependencies, the duration of each step, and attainable wall-clock time open. The run scored no performance gain. [Resource capacity proof](../DynamoVerification/ResourceFloor.lean)

The next Hecate job, `1522651`, runs **8,192 → 16,384 → 8,192** on one Rubin tray. All three cold starts use the same scheduler observer, seed, prompt and checkpoint. The higher budget must issue at least one return above 8,192 tokens to count as exercised. The client first-text difference must beat both baseline starts and exceed their drift before it is worth repeating. The check preserves any output or capacity failure, and Lean independently reconstructs the positive-return count and its lower bound from the observed steps. This diagnostic tests whether the larger chunks help an isolated long prompt. Scored AgentX still requires its own matched run at the native workload point. [Packet and interpretation](ops/vera-rubin/scheduler-steps/fixed-seed/README.md) · [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#vera-rubin)

Rhea accepted the same fixed-seed packet as job `267590` on `backfill` on December 9. The copy of the container on Rhea matched the original sealed SHA-256, and the launcher rechecks the checkpoint metadata, input manifest, and image on the allocated node. Hecate job `1522651` is held as a backup for the Rhea submission. The existing collector follows the Rhea job and checks the three arms after Slurm completes. [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#vera-rubin)

The first Rhea control reached first text in **24.73 seconds** over **126 positive scheduler returns**. The 16,384-token candidate reached first text in **20.12 seconds** over **66 returns**. Lean confirmed that both arms stayed within budget and issued **983,075 tokens**. Both native traces record seed 42. The first control exactly matched the archived Hecate **default-seed** output, and the candidate exactly matched the archived **seed-42** output. The two sequences first differed at token two. Rhea preempted the job before its second control completed. The archived parity failure and missing ending control prevent a qualified gain or a conclusion about same-tray repeatability. [Partial native receipts](results/vera-rubin-native-reference-prefix-267590.json) · [Lean crossover gate](../DynamoVerification/RubinBudgetCrossover.lean)

## AgentX cold-prefill crossover

The bounded native AgentX qualification on Hecate completed four warmup requests and four profiling requests. The profiling requests used up to **1,961 uncached prompt tokens** each. The two cold warmup requests needed **65,755 and 314,827 uncached tokens** and took **4.027 and 11.300 seconds** to their first token. The native client issued those two requests within **0.081 ms** of one another. These observations identify where the token budget can matter. [Redacted native reference](results/vera-rubin-agentx-primer-reference-1509346.json)

Hecate job `1526515` uses the qualified Dynamo and vLLM serving stack, pinned public traces, and the same 16 GSM8K and three authored quality checks. It runs **8,192 → 16,384 → 8,192** on the same four Rubin GPUs, restarting the server between arms. The launcher verifies the previous qualification's manifest before preparing the arms and changes just the explicit batch budget in the worker command. The reducer reads back that budget from the worker and keeps the native request IDs as hashes alongside cache usage and timing.

```mermaid
flowchart LR
    A[8,192-token control] --> B[16,384-token candidate]
    B --> C[8,192-token repeat]
    A --> D[Match the same two cold primer offers]
    B --> D
    C --> D
    D --> E[Compare first-token time with control drift]
```

Lean checks that the same two long, uncached offers stayed in the same arrival window and that each completed with one token. It also checks the observed budgets, serving quality smoke, replay completion and physical GPU IDs. For each offer, the 16,384-token result must beat both 8,192-token measurements by more than their difference to count as faster beyond drift. The profiling records are retained separately. This experiment can qualify a latency effect on these two cold requests. Official AgentX scoring, steady-state goodput and scheduler-return counts require separate evidence. [Launcher](ops/vera-rubin/agentx-qualification/primer-budget.sbatch) · [Private dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-agentx-primer-budget)

Job `253158` completed in 14 minutes and 35 seconds. The check confirmed four Rubin GPUs, the logged 1,048,576-token context limit, completion of the 983,040-token prompt, and all 16 completions in the separate concurrency wave. The 16 requests were simultaneously outstanding on the client for 1,144.58 ms. This qualifies the configuration for longer-context comparisons. [Checked result](results/vera-rubin-long-context-253158.json)

Dyno-Lean checks fixed-offer deterministic replays, request accounting, and conformance where the necessary runtime events exist. For native benchmark runs with variable completion lengths, keep the benchmark's own quality and score as authoritative. Record each Slurm job's state, inputs, and receipt before interpreting a result. [Whole-system campaign](DYNAMO-FRONTIER.md#measure-distance-to-a-serving-limit) · [Private live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#vera-rubin)
