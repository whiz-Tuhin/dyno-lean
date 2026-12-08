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

The client-only command can drive two independently configured localhost frontends. It runs eager, graph, graph and eager against the given ports. Use the instrumented packet below when determining which batch generated a particular token.

```bash
packet=.lake/sglang-drift-diagnostic
manifest=$(sha256sum "$packet/inputs.sha256")
python3 -m experiments.sglang_token_drift run \
  --packet "$packet" --manifest-sha256 "${manifest%% *}" \
  --eager-port 8000 --graph-port 8001 > "$packet/client-observations.json"
```

## Trace the batch that generated token five

The instrumented packet uses the checked container image, model configuration, Dynamo wheels, KV capacity and graph modes. It starts fresh one-GPU workers in separate passes. GPU 0 runs eager then graph and GPU 1 runs graph then eager in the ABBA packet. The BAAB packet reverses both orders. Each pass repeats each offered concurrency eight times. A second allocation may place the CUDA ordinals on different physical GPUs, so the readback reports the GPU UUID observed by each worker. [Packet builder](prepare_sglang_step_trace.py)

The instrumented TP worker observes the actual return from the model forward. It associates the ordered scheduler request IDs and CPU-side sequence lengths with that step. For non-speculative decode, the next generated-token ordinal is the sequence length minus the prompt length plus one. A replay on nine logical requests may use a 12-slot graph. The trace records the actual replay key and bucket, and verifies that the independent ModelRunner mode counters saw the same number of forwards. Warmup precedes the trace window. [Step observer](sglang_step_trace.py) · [Readback](check_sglang_step_trace.py)

```text
TP worker's actual model forward return
    ├── ordered SGLang request IDs + CPU sequence lengths → token positions
    ├── observed replay key → actual graph bucket
    └── CUDA device UUID → same physical GPU for eager and graph
```

The private stage is built from six exact SGLang source files extracted from the checked image. Their SHA-256 hashes and the image hash are recorded in the builder and sealed in each packet. The model runner overlay builds byte-for-byte as it did for jobs 4093902 and 4093905. Only the staged TP worker adds a new hook inside SGLang. The patched Dynamo launcher retains the checked startup geometry and moves from two live workers to one per diagnostic pass. The image and wheels are checked again by the staged launch script. [Exact source digests and staged configuration](prepare_sglang_step_trace.py)

Rebuild with the six exact image source files arranged under the specified source directory.

```bash
python3 -m experiments.prepare_sglang_step_trace \
  --base .lake/gb300-sglang-decode-graph-v2/abba \
  --source "$pinned_sglang_srt_source" \
  --burst .lake/gb300-sglang-token-drift/4093902-4093905 \
  --output .lake/sglang-step-trace-new-abba --sequence abba
```

After the staged launch has a complete result, verify it against the packet manifest and the actual job ID.

```bash
python3 -m experiments.check_sglang_step_trace \
  --captures "$capture_directory" --stage "$private_stage_directory" \
  --manifest-sha256 "$sealed_stage_manifest_sha256" --job-id "$slurm_job_id"
```

Look for the same alternate token vector at a verified singleton, at a verified multi-request batch, or only in a specific real-size and graph-bucket combination. A singleton mismatch would show that the divergence can occur with no peers. The observer and burst pattern may affect which requests land in each batch. A targeted exact pass has limited power to rule out drift, and clearing the original all-offer quality gate still requires a matched fixed-load crossover after a candidate fix. [Checked pair](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)

### The controlled GPU swaps kept the reference tokens

Jobs `4094222` and `4094229` completed **1,472 eager and 1,472 graph offers**, with **zero token differences** in either mode. The sensitive prompt matched **160/160** times per mode. The native capture verified that graph decode actually advanced the fifth token in **32 nine-request batches using a 12-slot graph**, in addition to singleton and other batch sizes. Each allocation ran eager and graph on both physical GPUs, and the two jobs used disjoint nodes. [ABBA job](results/gb300-sglang-step-trace-abba-4094222.json) · [BAAB job](results/gb300-sglang-step-trace-baab-4094229.json) · [Checked result](results/gb300-sglang-step-trace-pair-4094222-4094229.json)

Nine active requests fit inside the fixed 12 slots, leaving three empty slots. That shape alone did not reproduce the changed token. The original run used two simultaneous workers and continuous arrivals. Run its original schedule with the same per-step observer so we can see which request IDs, positions, and graph slots actually coincide when the token changes again. The original all-offer verdict stays inconclusive.
