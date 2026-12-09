# Kimi prefill placement during a burst

The archived Kimi K3.1 Pro AgentX run on GB300 recorded prefill arrival, first scheduling, completion, and reused tokens for 31,345 requests across 32 ranks. In the 20-second burst starting at 9:46:25 a.m. Pacific, **316 of 1,453 requests reused zero tokens**. They accounted for **22.67 million of 26.35 million uncached input tokens, or 86.0%**. One rank alone received 2.45 million uncached tokens, about three times the per-rank mean across the burst. The observed p90 from arrival at prefill to prefill completion was **71.63 s**. The archive contains completed request records from an older Kimi vLLM configuration. [SOLIS burst analysis](</home/tkhare/Inference/submissions-context/tasks/nvlink-vs-rdma-pd-disagg/cross-rack/step3/repo/notes/serving/engine_fixes_v4.md:190>) · [Checked replay receipt](results/kimi-k31-gb300-cold-prefill-replay.json)

```text
Offer arrives
  ├─ Found a reusable prefix, or its cache state is unknown → keep existing placement
  └─ Confirmed no reusable prefix on the existing placement
       ├─ Pool is below the pressure threshold → keep existing placement
       └─ Pool is over the threshold → move only if a peer can start sooner by the margin
```

Prefill builds the KV cache from the input prompt. A warm request can reuse much of that work. A cold request has to compute the whole prompt, so moving one can relieve the busiest rank without paying to rebuild an already cached prefix. A move still consumes capacity on the destination. In the replay, moving cold requests before the burst made the cache-hit p90 **2–35% worse** across eight settings even though none of those warm requests moved. They were waiting behind different cold neighbors.

The pressure-gated candidate keeps the original placement until at least half of the ranks have more than twelve seconds of modeled work waiting. It also requires the alternate rank’s start to beat the existing rank by more than 50 ms under the replay rule. Over eight fixed-rate settings it made **zero moves before the burst** and reduced **modeled** burst p90 by **11.7–24.4%**. The recorded-placement model itself predicted **100.83–229.09 s**, above the observed 71.63 s in every setting. The model serializes token work within each rank and uses the archived reuse result as an oracle. It lacks the actual engine’s batch execution, shared collectives, asynchronous cache reads and live placement information. The 12-second threshold is a setting to test after calibration. [Replay inputs, variants and outputs](results/kimi-k31-gb300-cold-prefill-replay.json)

Lean recomputes the two placements on the exact same arrivals and token counts. It proves that a move has zero cached tokens in the model and that the destination’s start beats the model’s margin. It also proves that every request with any cached prefix keeps its recorded rank. These checks preserve the policy’s intended behavior across the replay. Location and freshness of a live prefix still need evidence from the real serving stack. [Lean replay and proofs](../DynamoVerification/ColdPrefillReplay.lean)

## Hardware experiment

Start with a shadow run on a current, pinned Dynamo Kimi configuration. Record what the routing path knew before dispatch and compare it by exact request ID to what the engine actually reused. Read the prefill backlog from the ranked scheduler load snapshots and calibrate it against measured queue time. Require fresh cache evidence from the relevant local and shared tiers before identifying an offer as safe to move. If the shadow record associates an apparent cold offer with a prefix actually reused, leave that decision on the existing placement until the observation can distinguish it. [Dynamo scheduler load snapshots](../vendor/dynamo/lib/router/host/src/scheduler_load.rs) · [Ranked capture](KIMI-DECODE-WAIT.md#kimi-vllm-rank-local-capture)

Use one fixed AgentX rung and hold the image, topology, drafter, acceptance, prefix policy and offered requests constant. Compare the current placement against one pressure-gated cold placement change, with stock repeats to measure burst variability. Time prefill completion and client TTFT, and report prefix reuse, decode ITL, and SLO-qualified completions per allocated GPU-second. Require a burst benefit beyond stock repeat variation and preserve the warm cohort’s latency and completion rate. A current stack that spreads the burst evenly or lacks timely miss evidence gives a reason to park the routing change.

For a small exercise, put a cold request on a rank with 15 seconds of work waiting and give a peer five seconds. Now add a warm request arriving on the peer one second later. Compute its wait before and after moving the cold request if the cold prompt takes six seconds of service. The warm request’s placement can stay fixed and still get slower.

```sh
python3 -B -m experiments.audit_kimi_cold_prefill /path/to/ht1_burst_prefill.csv \
  --source-revision 5f368e82a9600bfa29a691a27179e85ac1896902 \
  --output /tmp/kimi-cold-prefill.json
```
