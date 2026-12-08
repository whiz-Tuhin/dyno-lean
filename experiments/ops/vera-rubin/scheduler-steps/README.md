# Rubin scheduler-return diagnostic

Job 253479 reported five Prometheus iteration samples totaling 983,048 tokens during one isolated 983,040-token prompt in each of two completed starts. The same 17 visible responses agreed 9 times across the starts. This diagnostic tests what the scheduler actually issued at the original 8,192 setting. It uses one four-GPU DeepSeek V4.1 Flash aggregate replica, the exact original model, image, startup requests, DSpark options, prompt, eight-token output limit and HTTP completion method. [Partial result](../../../results/vera-rubin-batch-budget-253479-partial.json)

Read-only extraction directly from Rhea’s measured image confirmed the source identities below. The nearby dsight-vLLM checkout differed in both the scheduler and the input processor. Development used the extracted scheduler.

| Module under vllm/v1 | SHA-256 | Observed boundary |
| --- | --- | --- |
| core/sched/scheduler.py | b61fe4a8599fcafd8f35f644326b3926d36fc5aea1b73e9be754785fc1ff86ae | At lines 1362–1363 the scheduler sums issued tokens and checks the effective cap. Line 1525 returns the output. Lines 2162–2170 condition attaching prefill statistics on a generated token, pooling output or request stop. |
| core/sched/async_scheduler.py | 38d296e77e4d612e696241c67298eb1ca9b6a48b483cd33d35495bf31691032e | The async scheduler inherits this scheduling method. The runtime preflight checks method identity. |
| engine/async_llm.py | 6305fcd464e3d76267fe0e28c68e0f16390850715e37fa4f6ab4030b02418646 | The output handler creates iteration statistics only when logging is enabled and the engine output contains requests. |
| metrics/loggers.py | e0c91a1685c1df72efb24b8278b3239372458110b98c8e7bf87bd342a8e71602 | The Prometheus iteration histogram consumes the reported output statistics. |
| engine/input_processor.py | a3b1578b1960a8ce33f419c4c117993ac5032e5e698a3d6388a7e4855f7897af | Lines 329–337 retain the external ID and optionally append eight random characters to form the internal ID. |

## Packet and checks

```bash
python3 experiments/ops/vera-rubin/scheduler-steps/prepare.py \
  .lake/rubin-scheduler-output-source/scheduler.py \
  .lake/agent-campaign/vera-rubin-batch-budget/253479/captures/job-253479/1-8192/long-context.json \
  .lake/new-rubin-scheduler-issue

python3 -B experiments/ops/vera-rubin/scheduler-steps/qualify.py \
  .lake/new-rubin-scheduler-issue \
  .lake/agent-campaign/vera-rubin-batch-budget/253479/captures/job-253479/1-8192
```

The prepared launch takes the private stage, image and checkpoint paths in the same order as the original Rubin launcher. Request one four-GPU ARM64 Rubin tray for two sequential cold starts. Job 253479 was preemptible and took about 40 minutes to retain two complete starts and begin the third. Each completed diagnostic start saves evidence before the next begins. The first, untapped 8,192 start must reproduce the historical visible text, token counts, prompt and termination before the second, tapped 8,192 start can launch. A disagreement preserves the control receipt and ends the diagnostic. A single repeat checks agreement on this one offer. It cannot estimate a distribution of output variability.

Only the second start mounts the scheduler with one observer call before its unique return. A bounded process-local buffer keeps every return, including zero-issued steps. Each row records sequence, clock, configured batch width, effective native cap, native total and per-request issued counts. An acknowledged local socket brackets the isolated offer and exports the ledger after completion. The checker rejects overflow, inconsistent counts, missing sequence numbers, mismatched imports, competing requests, ambiguous native IDs and clock errors. Native request identity is joined through the external HTTP offer ID, frontend dispatch, same aggregate worker, backend ingress and scheduler request length.

The first warmup return starts the control thread and hashes the actual loaded scheduler method and observer. The hot path takes a lock, reads clocks and appends data proportional to the number of issued request IDs. The receipt includes enclosed observer-thread CPU time per return and the client duration in both starts. Snapshot serialization occurs after the timed request. These figures describe a diagnostic on one offer. They cannot establish a budget-related throughput change.

If more scheduler returns than histogram samples occur while all issued values fit their effective cap, the observed streams count different events. Any issue above the effective cap or mismatch in the off/on visible output prevents use as evidence for the next budget comparison. A different effective cap from the configured 8,192 remains a recorded finding. Issued totals include speculative work and may differ from prompt plus completed output tokens. No GPU completion, KV transfer time, exact output token vector, official AgentX score or AgentPerf score is measured here.

## Rhea result

Job 254864 on rhea0123 completed the untapped 8,192 start. The same 983,040 token IDs produced eight completed tokens with length termination. Its visible text digest `786e9b4c…` differed from the original 8,192 start’s `7864d0bd…` and equaled the original 16,384 start’s `786e9b4c…`. The two 8,192 observations used different cold starts and different nodes. This supplies a same-setting counterexample to treating the original visible difference as a stable effect of the budget. It leaves the source of the variation unresolved.

The untapped histogram again had five samples and a sum of 983,048 tokens. The output gate stopped the allocation at 14m18s before the instrumented worker launched. The issued-step probe remains locally qualified. Its hardware result and a budget comparison remain open. [Checked untapped receipt](../../../results/vera-rubin-scheduler-issue-254864.json)
