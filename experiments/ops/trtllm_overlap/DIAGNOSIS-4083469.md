# GB300 TensorRT-LLM prefill overlap, job 4083469

Slurm completed the job on `theia0009`. All four arms completed all 720 offers with the expected native prefill scheduler mode. Prefill overlap had no exact-SLO gain in the first pair and lost 10 in the second. The exact-output gate failed because the last two arms, including stock A2, diverged from the isolated TRT-LLM reference. The matched p95 TTFT was 25.57 ms higher with overlap in the first pair and 33.45 ms higher in the second. [Checked receipt](../../results/gb300-trtllm-prefill-overlap-4083469.json)

| Arm | Prefill mode | Exact token mismatches | Exact requests meeting SLO | Matched p95 TTFT | Matched p95 mean ITL |
| --- | --- | ---: | ---: | ---: | ---: |
| A1 | Stock | 0 | 720 | 76.31 ms | 1.26 ms |
| B1 | Overlap | 0 | 720 | 101.87 ms | 1.27 ms |
| B2 | Overlap | 16 | 693 | 124.61 ms | 29.48 ms |
| A2 | Stock | 8 | 703 | 91.16 ms | 28.85 ms |

The latency cohort consists of the 704 offers whose eight-token vectors matched in all four arms. Counts include every offer. The SLO admits an exact completion when offered-arrival TTFT is ≤150 ms, mean ITL ≤30 ms and terminal response ≤400 ms. Dispatch p95 was 75, 107, 148 and 112 μs in arm order. Both exact native modes had 354–373 guarded rows with positive context tokens and queued context requests.

## Token drift

Each suspect case has one 64-token raw prompt, an eight-token output cap and 15 distinct scheduled offer IDs in each arm. It is repeated once every 48 positions, roughly 0.667 s. Reconstructing the JSON body from the sealed plan and shipped runner produces one body digest for each case across all 15 repetitions. The same body options were used for the isolated reference, which returned one exact vector per case on both passes. Body identity is reconstructed from the sealed input and the shipped body builder. The loaded HTTP and worker logs bind each repeated offer to one prefill and one decode request on the qualified runtime.

| Source case | Offer ordinal sequence, one-based | B2 changed | A2 changed | First different token |
| --- | --- | --- | --- | ---: |
| `request-17-r00` | `18 + 48k`, `k=0…14` | Ordinals 354–690 at 4.903–9.569 s | Ordinals 546–690 at 7.569–9.569 s | 8 |
| `request-21-r00` | `22 + 48k`, `k=0…14` | Ordinals 358–694 at 4.958–9.625 s | Ordinals 550–694 at 7.625–9.625 s | 3 |

Within B2 both cases returned the reference for the first seven occurrences, then one alternative vector for every remaining occurrence. A2 switched after eleven. At each of the eight shared divergent offer IDs the exact alternative vector equals the one in B2. The 46 other cases, including all 256-token prompts, remained exact. Every divergent offer had two blocks of prefill overlap according to the router log. The router reports the same full-overlap count for both short-prompt cases after initial cache population, so this field cannot identify an engine-side cache or numerical cause.

Stock A2 demonstrates that changing prefill scheduler mode is unnecessary for these alternate token vectors to appear. The earlier switch in B2 alone cannot distinguish a scheduler contribution from temporal or workload state within the allocation. The raw artifact lacks request-local KV consumption, scheduled batch membership and the competing logits at the divergent step.

## TTFT boundaries

All 720 offers per phase join across the client, frontend and two workers. The frontend `X-Request-Id` identifies the client offer. Its receipt log provides the Dynamo UUID, which joins both worker `Engine ID map` rows. The two worker logs agree on the disaggregation ID, and the observed worker instances agree with the launch. The installed handler emits the map immediately after submitting to the engine. The prefill worker terminal marks the end of its response stream. The decode route terminal ends the full stream. The clock join uses the earlier client first-token event for TTFT. [Worker submit log location](../../../vendor/dynamo/components/src/dynamo/trtllm/request_handlers/handler_base.py#L1420) · [Route stream terminal](../../../vendor/dynamo/lib/runtime/src/pipeline/network/egress/route_span.rs#L345)

For any same-host UTC log event, relative microseconds equal its UTC timestamp in µs minus `offeredUtcNs / 1000`. The client captures first token independently relative to `offeredMonotonicNs`. Wall and monotonic elapsed intervals agree within 0.26 µs across the four windows. The p95 residual between client receipt-to-first-token and the frontend's own TTFT is 0.37–0.49 ms. Quoted paired medians below take the difference within each request before computing the median.

| Boundary, matched cohort | A1 p50 | B1 p50 | B2 p50 | A2 p50 | Paired B1−A1 p50 | Paired B2−A2 p50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill worker ingress → engine submit | 0.576 ms | 0.554 ms | 0.593 ms | 0.648 ms | −0.026 ms | −0.057 ms |
| Prefill engine submit → worker terminal | 38.287 ms | 63.837 ms | 66.078 ms | 38.154 ms | +25.654 ms | +27.870 ms |
| Prefill worker terminal → frontend route terminal | 0.109 ms | 0.112 ms | 0.093 ms | 0.117 ms | 0.000 ms | −0.019 ms |
| Decode engine submit → client first token | 24.478 ms | 24.735 ms | 30.036 ms | 24.756 ms | +0.013 ms | +3.431 ms |
| Offered arrival → client first token | 57.390 ms | 83.576 ms | 99.894 ms | 63.624 ms | +25.865 ms | +33.650 ms |

The repeated prefill-side shift is downstream of the Dynamo handler's submission call. It is close to one native prefill host loop. The guarded native host-step p50 is 25.04–26.43 ms and batch-matched GPU-forward p50 is 22.12–23.22 ms. The overlap executor processes an earlier batch's output in a later loop. The observed wall interval contains waiting and result processing, so these records do not establish one particular per-request engine event or a GPU kernel regression. The later decode tail varies even with prefill stock. A2's matched first-to-last-token p95 is about 202 ms versus 8.8 ms for A1, and its decode-submit-to-first-token p95 rises from 26.65 to 43.53 ms. [Overlap executor loop](https://github.com/NVIDIA/TensorRT-LLM/blob/v1.4.0rc2/tensorrt_llm/_torch/pyexecutor/py_executor.py#L5890)

## Falsifiable stock repeat

Use one exclusive GB300 node and the exact pinned TRT image, Qwen checkpoint, role configs, prefill metrics path and two GPU ordinals from 4083469. Run four independent fresh-process stock phases, all with stock prefill and the existing fixed decode setting. Preserve the original smoke, eight warmups and all 720 sealed offers at 72/s in each phase. Preserve all native token IDs, one timestamp per received token chunk and the existing HTTP-to-engine joins. After each measured window, run `request-17-r00` and `request-21-r00` with the unchanged 64-token controls `request-19-r00` and `request-23-r00` at concurrency one, outside the loaded capture and before tearing down that phase. Repeat the four isolated probes once in reverse order. This post-window check leaves the loaded chronology and warmup intact.

Before inspecting the results, define reproducible stock drift as the same alternate token vector for one of the two prespecified cases in at least two offers in each of at least two fresh stock phases. Require 720 bound outcomes in every phase and native stock-mode engagement. Exact isolated probes after those phases would support a load-dependent reproduction. A clean four-phase stock repeat would fail to reproduce the observed transition on this sample. A different alternate vector or a single affected phase leaves reproducibility unresolved. Record stock-only prefill submit-to-terminal and decode token-gap spread alongside the original 25.65–27.87 ms paired median prefill offset. The experiment leaves the overlap setting fixed and tests whether the observed stock failure repeats.

Run the offline join from the checkout root to reproduce these tables and the exact case hashes.

```bash
python3 -B -m experiments.diagnose_trtllm_prefill_overlap
```

The join verifies the plan, launch, reference and every phase artifact before reading them. It writes paired timing distributions, queue and cache summaries, and the individual divergent positions to [the diagnostic JSON](../../../.lake/agent-campaign/scouting/2026-12-07-gb300-trtllm-4083469-analysis.json).
