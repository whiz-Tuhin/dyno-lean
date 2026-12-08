# GB300 conditional routing and exact output

For the 720-offer shuffled workload in 4083517, changing the physical route reproduces the same two output sequences previously seen with fixed aggregate and fixed split serving. All 2,880 outputs in the four comparison arms matched the historical sequence for their observed route. Both load-policy arms missed the frozen split reference on 15 offers. Their missed offer IDs are disjoint, and together they cover all 15 repetitions of each of two distinct 256-token inputs. Every other input matched both references. The two static arms and both static calibration arms each matched all 720 frozen references. The complete record includes the exact IDs, prompt digests, output vectors and source capture hashes. [Diagnostic receipt](results/conditional-topology-output-4083517.json) · [Original six-arm receipt](results/gb300-conditional-length-abba-4083517.json)

| Input | Local or aggregate, first tokens | Remote split, first tokens | First differing position | Isolated 4081927 |
| --- | --- | --- | --- | --- |
| request-08 | 198, 198 | 271, 40 | 1 | Same eight-token sequence for each topology on all four repetitions |
| request-20 | 198, 198 | 198, 220 | 2, after 198 | Same eight-token sequence for each topology on all four repetitions |

The original single-request 4081927 used these exact prompt token arrays. Traffic contention and the new routing policy are unnecessary to reproduce the difference. Establishing which engine operation first diverges requires more information than the final output token IDs. The frozen split-reference gate still fails. [Isolated measurement](results/gb300-ttft-pair-4081927.json) · [Earlier loaded measurement](results/gb300-loaded-itl-pair-4082335.json)

## What the existing endpoints expose

Both physical routes return client-visible token scores from the decoder's token-output handler. Its shared generation code serializes selected and top-k scores. The split prefill handler separately serializes its generated token IDs, handoff parameters and usage. It omits the producer's distribution. The Rust router passes the nonterminal prefill handoff and prompt-token accounting into the decode request. The HTTP token distribution therefore cannot establish what the split prefill producer selected internally. [Decoder serialization](../vendor/dynamo/components/src/dynamo/vllm/handlers.py#L3569) · [Prefill serialization](../vendor/dynamo/components/src/dynamo/vllm/handlers.py#L4620) · [Rust handoff](../vendor/dynamo/lib/router/host/src/prefill_router/admission.rs#L154)

The opt-in source prototype taps the same `AsyncLLM.generate` method on both roles immediately before it yields a vLLM `RequestOutput`. It copies token IDs, integer-keyed selected and alternative logprobs, ranks, chunk boundaries, generation parameters, request IDs and process identity. These values have passed through vLLM's output processor. They are sampled-token logprobs, and their interpretation depends on the engine's configured logprobs mode. The file exists only as a privately prepared source candidate. [Source tap](vllm_topology_output_probe.py) · [Pinned-generation fixture](qualify_topology_output_probe.py) · [Local fixture receipt](results/conditional-topology-output-probe-fixture.json)

A CPU fixture ran the pinned generator body against independent synthetic P and D queues. It checked six complete offer/role streams, empty chunks, absent scores on off controls, selected and alternative scores on top-five requests, and the equality by identity of every yielded object. Reversing the independently recorded process identities was rejected. Device values and scores in this test are synthetic. Runtime imports and actual worker/GPU assignments still require on-node verification.

The original request omits logprobs. Adding `logprobs: 5` changes the engine's effective sampling options on both roles. The router clones those options and caps the producer at one token. The tapped worker code preserves its input objects. On hardware, each path needs the original off control followed by its on request, with the same eight output tokens before attempting a margin comparison. A returned distribution can omit a losing token. Record that case as censored instead of manufacturing a margin. [Producer request construction](../vendor/dynamo/lib/router/host/src/prefill_router/mod.rs#L779) · [vLLM sampling options](../vendor/dynamo/components/src/dynamo/vllm/handlers.py#L750)

## Conditions for a hardware diagnostic

Use concurrency one, the identical held-out model and wheel, fixed P512/D512, prefix caching disabled, the two original prompts and one stable 256-token control. The generator writes the three exact token-array payloads and their SHA-256 digests. Retain max output eight, temperature zero and ignore EOS. Keep the same physical decode GPU for aggregate-local and split, and record engine arguments, model digest, precision, effective logprobs mode and topology. Diagnostic sampling and synchronous per-chunk output preclude performance scoring.

Bind each tap's loaded source digest, process PID, visible device and node GPU UUID to the independently observed native worker registration, then join its request ID through the registered frontend dispatch and the HTTP offer ID. For each expected request require complete outputs from the actual D process and, for each split request, the P process. Check group membership, chunk completeness, a single successful physical dispatch per role, native NIXL handoff evidence, unchanged exact final output and top-k settings. Preserve unknown or duplicate attempts for review. Source and CPU fixture alone leave live producer provenance unverified.

For request-08, compare P's first token and scores to local D's first token and scores at exactly the same prompt, then compare split D's first result. If P agrees with local while split D diverges, the first observed disagreement is downstream of the producer's reported choice. If P already diverges, the difference is visible at P's output. For request-20, split P emits only token one. Compare its choice there and compare local D versus split D at position two after the shared generated token 198. P has no second-position distribution for this generation. Either comparison can localize the first observed difference. Establishing a KV corruption, kernel error or correct model answer requires additional evidence.

To reproduce locally, use fresh output directories.

```bash
python3 -B -m experiments.diagnose_conditional_output \
  .lake/agent-campaign/gb300-conditional-length-abba/4083517/captures \
  .lake/agent-campaign/gb300-itl-loaded/4082335-captures \
  .lake/agent-campaign/gb300-ttft-pair/4081927-captures \
  .lake/new-topology-output-payloads

python3 -B -m experiments.qualify_topology_output_probe \
  .lake/gb300-kv-ready-source.gEAMQS .lake/new-topology-output-probe
```
