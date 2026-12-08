# One frozen SGLang prompt diverges during graph decode

The GB300 crossover jobs 4093902 and 4093905 ran SGLang 0.5.19 behind Dynamo. They replayed the same 720 offered requests in each of four comparison arms and two eager controls per job. Both eager controls and every eager comparison arm agreed exactly with the frozen output tokens. Three of the four graph arms diverged, with one, three, and one mismatches. Both graph-enabled workers recorded full CUDA graph replay during their measured decode windows. [ABBA result](results/gb300-sglang-decode-graph-abba-4093902.json) · [BAAB result](results/gb300-sglang-decode-graph-baab-4093905.json) · [Checked pair](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)

Every mismatch was the same 64-token prompt, the 18th of 48 frozen prompts. The first four generated tokens matched. The fifth differed, then the generation continued from that new token and produced the same alternate eight-token output on all five mismatches. The request body uses greedy decoding, temperature zero, eight output tokens and `ignore_eos` enabled. [Request body and capture](live_engine_codesign.py) · [CPU audit](sglang_token_drift.py)

```text
same prompt → same reference for the first four generated tokens
                                  │
                          generated token 5
                             /           \
                  frozen reference     alternate token
                             │           │
                    tokens 6–8 follow  tokens 6–8 follow
                    the usual prefix   the changed prefix
```

A graph replays a captured sequence of GPU operations. A running sequence occupies a slot in the decode batch. The graph may have reserved more slots than the scheduler currently needs. The distinction matters because graph replay can change the path a request takes even with the same prompt and no change to greedy sampling.

The audit verifies the per-arm capture hashes, every scheduled offer and its token hash, and the runtime worker logs and graph counter snapshots. A supplementary join from the frontend log links the client request ID to the internal Dynamo context and selected worker. The sealed worker ingress and submission logs link that context to a worker rank and an SGLang request ID. This maps all 720 offers in every graph arm. The frontend log is outside the launch seal. The worker join and overlap analyses supplement the checked output verdict. [Audit implementation](sglang_token_drift.py)

| Local worker log rank | Offers of the frozen prompt in graph arms | Mismatches |
| --- | ---: | ---: |
| 0 | 27 | 0 |
| 1 | 33 | 5 |

The five mismatching streams overlapped a peak of 9–10 other simultaneously emitting streams on their own worker. The audit computes overlap from the client-visible interval between the first and last observed tokens. Matching streams can also overlap. A scheduler can advance peers in different steps even when their output streams overlap. The worker logs periodically record request counts and a graph boolean but lack the member IDs and the exact fifth-token step. The recorded GPU UUIDs describe each whole allocation, while the worker runtime records only the CUDA ordinal. [Graph observer](sglang_decode_graph.py) · [CPU audit](sglang_token_drift.py)

```text
Client capture                 Frontend        Worker ingress
offer ID, first/last token  →  context UUID →  log rank, SGLang request ID
                                                       │
                                           missing per-step join
                                                       │
                                             decode batch at token 5
```

## Reproduce the CPU audit and stage the diagnostic

Run the audit and stage its follow-up from the repository root.

```bash
python3 -m experiments.sglang_token_drift audit
python3 -m experiments.sglang_token_drift stage --output .lake/sglang-drift-diagnostic
```

The stage command produces `audit.json`, a `burst-plan.json` of frozen HTTP request bodies and reference token vectors, and an input manifest. The plan records the original job, plan and capture hashes. It contains eight waves at each of five offered concurrency levels. Each wave sends the frozen target together with zero, seven, eight, eleven or fifteen peers drawn from the original frozen prompts. The client waits for each wave to finish before starting the next. The levels around eight test a potential capture-size boundary in the original graph configuration, which captured 8 and 12 slots. The actual batch shape still needs engine instrumentation. [Graph configuration](sglang_decode_graph.py) · [Diagnostic builder](sglang_token_drift.py)

For a future GPU diagnostic, expose two loopback Dynamo frontends, with one SGLang worker per frontend and the original model, image, prefill and KV limits. Configure one worker for eager decode and the other for full graph decode. Run the same packet again after exchanging the GPU assignments with fresh workers. Capture the model runner's actual successful decode mode, logical batch size and physical graph bucket for each step. At the scheduler, log the SGLang request ID and next generated-token position for each real member, with a step identifier shared with the model runner. Include the physical GPU UUID and keep warmup outside the measurements. These fields link a generated token from the target offer to its actual batch. [Pinned graph launch](prepare_sglang_graph_smoke.py)

```bash
packet=.lake/sglang-drift-diagnostic
manifest=$(sha256sum "$packet/inputs.sha256")
python3 -m experiments.sglang_token_drift run \
  --packet "$packet" --manifest-sha256 "${manifest%% *}" \
  --eager-port 8000 --graph-port 8001 > "$packet/client-observations.json"
```

The client runs eager, graph, graph and eager against the configured ports. Treat those labels as requested modes until the per-step evidence verifies them. Compare graph and eager outputs to the immutable eight-token reference separately in each realized batch and padding condition. A mismatch on a confirmed singleton would show that peers are unnecessary. A mismatch only with peers identifies a candidate condition to reproduce with pinned batches and a GPU swap. An exact targeted pass has limited power to rule out drift and does not clear the original all-offer quality gate. The original fixed-load crossover must pass after a candidate fix before using its ITL changes as a serving claim. [Checked pair](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)
