# Dynamo admission and engine scheduling

## Source review

The Hub's release calendar and Quick Updates are community views. The stable artifact inventory is Dynamo `v1.7.1` at `c3420db`. Its backend pins are vLLM 0.33.0, SGLang 0.5.23, and TensorRT-LLM 1.4.0rc2. Public `main` was `2ca07f6` at the time of this review, with default CUDA engine pins vLLM 0.34.0, SGLang 0.5.23, and TensorRT-LLM 1.4.0rc5. The replay below uses the existing pinned simulator fixture at `e78fed0` with Dynamo development wheels and AISim 0.15 development binaries. [Hub updates](https://ai-dynamo.org/#updates) · [Stable release](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1) · [Main engine image configuration](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/container/context.yaml)

The Hub has separate dashboards for published deployment performance and AISim fidelity against GPU measurements. Use the former for comparable deployment recipes and the latter to choose a hardware-calibrated simulation model for ranking candidates. [Deployment performance](https://ai-dynamo.org/hub/dashboard/model-perf.html) · [AISim accuracy](https://ai-dynamo.org/aisim/)

The existing framework checks sequential lifecycle traces, projection depth, hashing observations, KV transfer choice and order, and sampler output. Its scheduling bounds and fixed rewards apply to explicit discrete service models. Native component timing and the live CPU Mocker comparisons provide performance evidence for the workloads they ran. [Experiment index](README.md) · [Serving comparisons](LIVE-SERVING.md)

| Scheduler | Decisions to capture | First experiment to try |
| --- | --- | --- |
| [vLLM V1](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L716-L742) | Effective step token budget, scheduled work per request, KV allocation and preemption | Pair Dynamo queue admission with engine token budget under mixed long prefill and short decode load. Join scheduler iterations and observed completions by request attempt. |
| [SGLang](https://github.com/sgl-project/sglang/blob/297e54fd105e974cdf401e5b4d20253a22c16f90/python/sglang/srt/managers/schedule_policy.py#L607) | Prefill chunk size, page reservations, cache hit length, and retraction | Vary chunk size and cache-aware queue order on repeated-prefix workloads. Track recompute after retraction and inter-token latency of concurrent decodes. |
| [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/blob/d4314fac700084dddd87118c0570dc5732df2e1e/tensorrt_llm/_torch/pyexecutor/scheduler/scheduler_v2.py#L612) | Capacity admission, context/decode microbatches, pause and recompute | Select the exact scheduler backend and policy before comparing GPU packing, paused requests, and tail latency. |

Stable Dynamo includes deadline-ordered router queues, KV fetch hints, cross-pool routing, live Planner retuning, and multinode Sidecar recovery. A TTFT target used to order an EDF queue does not by itself imply expiration. Tests should record explicit deadlines, queue policy and expiration mode. [Dynamo v1.7.0 features](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.0) · [Current admission profile](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/admission/src/profile.rs#L24-L89)

## CPU replay

Use the pinned simulation environment from the repository [build instructions](../README.md). The runner attaches Dynamo's native KV router to two modeled aggregated workers and replays a fixed stream. It varies the router queue threshold and the simulator's engine-specific token knob. The SGLang model uses `sglang.chunked_prefill_size`. The vLLM and TensorRT-LLM models use `max_num_batched_tokens` and share an AISim scheduler core with backend-specific policies. Fixed forward-pass times and cache-disabled synthetic requests define this experiment. [AISim scheduler dispatch](https://github.com/ai-dynamo/aisim/blob/93105851352b5801bc9b542b7c0592fd977fa62d/crates/core/src/engine/scheduler/rank.rs#L180-L193) · [AISim SGLang prefill model](https://github.com/ai-dynamo/aisim/blob/93105851352b5801bc9b542b7c0592fd977fa62d/crates/core/src/engine/scheduler/sglang/prefill.rs#L34-L64)

```bash
lake build
PYTHONPATH="$PWD/vendor/dynamo/components/src" DYN_LOG=error .venv/bin/python \
  -B -m experiments.engine_queue_budget \
  --output .lake/engine-budget-standard
PYTHONPATH="$PWD/vendor/dynamo/components/src" DYN_LOG=error .venv/bin/python \
  -B -m experiments.engine_queue_budget \
  --output .lake/engine-budget-double-rate --arrival-interval-ms 0.5
```

The [Lean checker](../DynamoVerification/EngineReplay.lean) takes a separate offered workload and a completion ledger. It checks the exact request IDs and requested token counts, chronological timestamps, and the number of requests reaching both TTFT ≤30 ms and mean inter-token latency ≤3 ms. Mean inter-token latency uses first and last token timestamps with the number of output intervals. The runner requires the Lean count to match the native replay's summary and saves raw per-request rows and their digests. Queue outcomes come from native routing records. The checker sees completed request records, so engine token-budget enforcement, preemption, and queue behavior remain separate evidence.

Each cell repeats the same 48 offered requests five times. Values below are SLO-qualified completions per run, including the range where a count varied. All 120 replays completed all offers, and Lean matched the native score for all 5,760 completions. All misses came from TTFT, with every completion meeting the mean inter-token latency target. [Paired settings and per-run results](results/engine-queue-budget.json)

| Engine model | Arrival interval | 32, queue disabled | 32, threshold 0.35 | 96, queue disabled | 96, threshold 0.35 |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 1 ms | 22 | 10 | 48 | 30 |
| vLLM | 0.5 ms | 16–17 | 10 | 46 | 20 |
| SGLang | 1 ms | 48 | 48 | 48 | 48 |
| SGLang | 0.5 ms | 30 | 30 | 48 | 48 |
| TensorRT-LLM | 1 ms | 24 | 16 | 48 | 48 |
| TensorRT-LLM | 0.5 ms | 18 | 12 | 48 | 48 |

With a 96-token budget at the higher offered rate, the vLLM settings with threshold 0.35 queued 44 requests and qualified 20. The corresponding TensorRT-LLM setting also queued 44 requests and qualified 48. None of the SGLang settings entered the router queue, even when the smaller prefill chunk reduced qualification. Equal-cost worker choices can vary with the same arrival seed, so compare the distribution across repeats and record the selected workers. The replay ranks configurations under fixed modeled service times. Identical work submitted at a larger batch size can take more time per step on hardware. [Replay reproducibility](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/mocker/src/replay/offline/README.md)

## Where to extend Dyno-Lean

1. **Join Dynamo admission and engine iterations.** Start with a timed-event differential test of the actual [`PolicyQueue`](https://github.com/ai-dynamo/dynamo/blob/2ca07f6057ab3ad1a38023952a69be1ed47991c9/lib/router/admission/src/queue.rs) against a Lean model, using controlled clock offsets, explicit deadlines, cancellation and capacity transitions. Then record stable request and attempt IDs, worker generation, effective per-step capacity, and issued versus committed work at the real engine. Check budgets and reservation cleanup across cancel, preempt, and retry. Under a calibrated service model, a feasible schedule and a separately proved resource bound can establish how far a candidate is from the model's optimum. A matched real-engine run should measure goodput, p99 TTFT and inter-token latency, and recompute under fixed offered load.
2. **Add a verifier alongside Planner live retuning.** Score complete offered-request ledgers on a held-out window and account for GPU-seconds and startup delay. Retuning already searches router and Planner knobs. Dyno-Lean can provide a reproducible decision record and a check on the declared budget before testing new settings. [Planner configuration and retuning](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/planner/planner-guide)
3. **Exercise KV fetch hints and recovery.** Join router hints with engine transfer completion, local prefix availability and worker generation. Check fallback on eviction or stale source state. For a GPU A/B, measure useful bytes, recompute avoided, and tail latency under identical topology and cache warmth. [Router configuration](https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/configuration-and-tuning)
4. **Model Global Router and Sidecar failover.** Check routing after a pool retires and request-attempt cleanup across a worker restart. Record output continuity and recovery goodput for each injected outage. Use the supported retry contract for the tested path. [Global Router design slides](https://ai-dynamo.org/slides/global-router.html) · [Released Sidecar features](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.0)
