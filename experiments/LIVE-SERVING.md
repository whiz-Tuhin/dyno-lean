# Live Dynamo serving comparisons

This experiment starts the real Dynamo HTTP frontend, KV router, and scheduler with CPU Mocker workers. It measures streamed HTTP requests and frontend CPU on the local workstation. Model compute and output tokens come from Mocker.

## Reproduce

Build two native `dynamo._core` libraries for the same upstream revision and Python interpreter with the same features and release profile. Put each library at `dynamo/_core.abi3.so` beneath a separate arm directory. Pass the shared upstream Python sources and dependency paths as `--pythonpath`. The runner checks the path and digest of the actual library before each trial.

```bash
python3 -B -m experiments.live_http_ab \
  --python "$DYNAMO_PYTHON" --pythonpath "$DYNAMO_PYTHONPATH" \
  --baseline "$BASELINE_ARM" --candidate "$CANDIDATE_ARM" \
  --model "$PWD/examples/live-mocker-tokenizer" \
  --dynamo-revision 5539b33dd328b4d25b0a933d3f261de28a0fb884 \
  --output .lake/live-http-ab --pairs 4 --concurrency 16 --requests 1800 --warmup 240
```

Choose allowed, disjoint cores with `--frontend-cpus`, `--worker-cpus`, and `--client-cpus`. Both arms use the same baseline Mocker binaries. The runner starts a fresh loopback stack with file discovery, uses a fixed closed-loop token-ID workload, and records every request. Each successful stream must contain a generated token, a finish reason, the fixed output-token count, and `[DONE]`. Router histogram counts identify live block hashing. Frontend CPU time comes from process ticks. Separate `--smoke-only --trace` runs can check picker eligibility without tracing the timed comparisons.

## Measured comparisons

All arms were built from upstream `5539b33`. Each row used four alternating pairs, with 1,800 measured requests per arm and four output tokens per request. All 57,600 measured requests completed with the expected token counts. Every request recorded one block-hashing histogram observation. The [paired results](results/live-http-serving.json) include build digests, configurations, and per-trial metrics.

| Candidate | Workload | Requests/s | Frontend CPU/request | TTFT p95 |
| --- | --- | ---: | ---: | ---: |
| [Text hash](patches/skip-text-hash-scratch.patch) | 16 tokens | −0.1% | 0.0% | +1.6% |
| [Text hash](patches/skip-text-hash-scratch.patch) | 512 tokens, 384 shared | +0.2% | +1.4% | −1.7% |
| [Terminal slot tracking](patches/skip-terminal-projection-active-set.patch) | 64 fully shared tokens, 8 workers | −0.7% | +1.6% | +1.2% |
| [Picker normalization](patches/fuse-picker-normalization.patch) | 64 tokens, 32 shared, 8 workers | −1.6% | +0.7% | +2.5% |

Changes are medians of candidate/baseline ratios within each pair. This pilot establishes no serving speedup. Picker throughput was lower in three of four pairs. Separate untimed traces recorded unpinned eight-row selections for all 24 measured requests in each picker arm, plus 16 warmup requests per arm. The slot test exercised live scheduling with slot tracking and the same fully shared prompt. It did not count invocations of the specific terminal-projection branch.

The test used one logical CPU for the frontend, the default Dynamo request logging, and token IDs supplied directly by the client. Frontend CPU differences of about one percent are near process-tick resolution at this sample size. The workload bypasses text tokenization and zero model GPU resources were used.

## Picker repeat with RAM-backed logs

The repeat reused the same baseline and picker binaries, eight workers, 32 client lanes, and the same 64-token prompts with 32 shared tokens. It used eight alternating pairs, 3,600 measured requests per arm and 256 warmup requests. All 57,600 measured requests completed with exactly four output tokens and one block-hashing observation each. [Paired results and provenance](results/live-picker-tmpfs.json)

Trial files and process logs stayed on tmpfs during timing. Both arms used `--dynamo-log 'error,request_span=error'` and still emitted one route completion log per request. The pinned source enables `request_span` after applying the supplied filter, so log formatting remained part of the workload.

Median paired throughput moved by +0.16%, with four of eight pairs faster. Frontend CPU per request moved by +0.78%, and time to first token p95 rose 0.82%. Time to first token p99 was 6.8% lower at the paired median and lower in five of eight pairs, with changes ranging from 15.7% lower to 20.9% higher. Median frontend occupancy was about 31% of one logical core in both arms. The workload gives a latency and throughput comparison below frontend CPU saturation.

## KV continuation patch through the HTTP request path

On December 7, the [exact candidate](patches/skip-dominated-continuation-offers.patch) and its unmodified baseline both used Dynamo `e78fed08`. Eight alternating A/B pairs at 500 offered requests/s completed 51,200 measured requests. Four A/A pairs at the same rate supplied the noise check. The real Dynamo HTTP frontend and router used six deterministic CPU workers and synthetic device and pinned-host KV events. The fixture holds whole-prefix sources and suffix-only sources at two destination frontiers. Workers returned four tokens and received peer-fetch hints on at least 98.65% of measured requests per arm. The benchmark did not time GPU execution or copy KV bytes, and did not count the exact guard in the timed binaries.

| Median across A/B arms | Baseline | Candidate | Median paired change |
| --- | ---: | ---: | ---: |
| Frontend CPU per request | 323.44 µs | 323.44 µs | −0.48% |
| TTFT p95 | 2.528 ms | 2.538 ms | +0.39% |
| Full response p95 | 2.880 ms | 2.834 ms | −0.90% |
| SLO goodput | 500 requests/s | 500 requests/s | 0% |

The 10.07% constructor gain measured with 256 continuations did not show up in this six-worker serving fixture. The A/B frontend CPU change was within the A/A range of −0.97% to +4.85%. Every measured request met both the 50 ms TTFT and 65 ms response limits, and the maximum client dispatch p99 was 0.67 ms. Lean accepted all 16 comparison ledgers and all eight control ledgers. The test establishes parity at the offered rate. Sustainable capacity and performance with an actual engine and byte transfer require separate measurements. [Constructor receipt](results/kv-transfer-continuation-guard-cpu.json) · [A/B receipt](results/live-kv-transfer-ab-500.json) · [A/A control](results/live-kv-transfer-aa-500.json)

To reproduce, use the same paired runner with `--transfer-fixture --prompt-tokens 224 --offered-rps 500 --requests 3200 --warmup 128 --concurrency 64 --ttft-slo-ms 50 --e2e-slo-ms 65` on separate CPUs for the frontend, workers, and client. The receipt records build digests and every trial's metrics.

### Qualify the workload at higher rates

The 800 offers/s stock calibration qualified all 5,200 measured offers. A separate stock repeat delivered all 4,096 measured responses but only **2,065** met both SLOs. Dispatch delay p99 rose from **0.30 ms** in calibration to **33.73 ms**. The single source worker, which needs no peer fetch, served **858 of 4,352** total requests in the failed repeat, up from **106–120 of 4,352** in the other stock starts at that rate. The experiment stopped at the route-coverage gate, before comparing the patch. At 1,600 offers/s the best 192-connection pilot completed about **864 requests/s** and only **21 of 5,200** met both SLOs. More parallel clients let us separate delayed offers from service latency and observe the change in routing.

For a matched run at 650 offers/s, add `--client-processes 4 --concurrency 192 --requests 4096 --warmup 256 --offered-rps 650 --transfer-fixture --prompt-tokens 224 --ttft-slo-ms 50 --e2e-slo-ms 65 --lean .lake/build/bin/dyno-lean`. The client uses a single offer clock and evenly stripes ordinals across the four processes. Each response reports Dynamo's native request ID, which joins the measured offer with the worker that handled it and the fetch hint it received. This checks measured traffic directly, including requests that received no hint. Lean checks the fixed offer count, timing budgets and exact four-token output and finish reason. Use `--aa --pairs 4` to measure stock variation, then `--candidate <candidate-arm> --pairs 6` on the same CPUs. Both arms use the same request annotations and worker journal.

### Matched result at 650 offers per second

All **81,920** measured offers across four A/A and six A/B pairs returned the expected four token IDs and met both latency limits. At least **99.78%** of the measured offers in every start received a fetch hint. Client dispatch-delay p99 stayed below **0.96 ms**. The paired median frontend CPU change was **−0.003%**, with lower CPU in three of six comparison pairs and stock variation as large as **7.59%**. Paired p95 time to first token moved **+0.41%** and p95 full response **+0.84%**, both within stock variation. SLO-qualified goodput was **650 requests/s** in each arm. [Matched comparison and controls](results/live-kv-transfer-http-650.json) · [Request ledgers for Lean replay](results/live-kv-transfer-http-650-ledgers.jsonl.gz)

The constructor saving again stayed below the serving fixture's measurement resolution. This comparison covers a real Dynamo HTTP frontend and router with synthetic residency events and CPU workers. The request join measures peer-fetch hints. A workload with real KV byte transfers and a count from the exact constructor branch would answer where the patch can save useful work.

To replay one candidate ledger, extract its `leanInput` field and give the file to `.lake/build/bin/dyno-lean check-live-serving`.

```sh
ledger=$(mktemp)
gzip -dc experiments/results/live-kv-transfer-http-650-ledgers.jsonl.gz |
  jq -c 'select(.mode == "ab" and .pair == 1 and .arm == "candidate") | .leanInput' > "$ledger"
.lake/build/bin/dyno-lean check-live-serving "$ledger"
rm "$ledger"
```

## GPU showcase

Use AgentX with the public Weka replay or AgentPerf with the authorized trajectory set. Run matching baseline and candidate arms for each model on the same GB300 allocation with the same engine image, workload, node and GPU placement, concurrency, and warmup. Pin the actual imported ARM64 Dynamo library for every arm. Report request validity, throughput per GPU, TTFT, ITL, and the router measurements that confirm the changed path.

The first two models selected for launch validation are DeepSeek V4.1 Flash and Qwen3.6-35B-A3B. The former has a one-node AgentX reference. The latter has a documented GB300 Dynamo configuration with multiple replicas available within one node. Transfer suffix measurement requires a separate transfer-capable worker deployment with real continuation intervals.
