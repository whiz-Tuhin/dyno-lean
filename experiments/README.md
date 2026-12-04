# Local experiment commands

Run from the repository root after `lake build` and the locked Rust adapter build. Use a fresh output path for each run.

```bash
python3 -B -m experiments.lifecycle_loop --output .lake/lifecycle-loop.json
PYTHONPATH="$PWD/vendor/dynamo/components/src" .venv/bin/python -B -m experiments.transfer_envelope --output .lake/transfer-envelope.json
PYTHONPATH="$PWD/vendor/dynamo/components/src" .venv/bin/python -B experiments/dynosim-sweep/run.py --output-dir .lake/dynosim-sweep
```

The lifecycle runner checks bounded sequential calls through the actual Rust slot tracker. The transfer experiment reports native completions and SLO qualifiers and checks separate Lean witnesses across handoff, worker, and horizon settings. The native factorial varies arrival spacing, decode replicas, and decode sequence limits. Each native result records its loaded Python source and binary provenance. Keep virtual-time simulation results, model bounds, and measured deployment results under their respective assumptions.

## Compare Dynamo KV transfer candidates

Run on Linux from the repository root after `lake build`. Choose an allowed CPU with low competing load. Each command builds release binaries from the pinned Dynamo submodule and an isolated checkout with the selected patch applied.

```bash
python3 -B -m experiments.compare_transfer --cpu 0 --output .lake/transfer-stream
python3 -B -m experiments.compare_transfer --cpu 0 --output .lake/transfer-suffix \
  --patch experiments/patches/sort-kv-transfer-suffix.patch
```

The stream patch offers roots in encounter order and buffers continuations. The suffix patch leaves the leading roots in place, then stable-sorts the remaining slice. Dynamo's scheduler constructs an owned vector with roots before continuation candidates, so the root-leading mixed input is the production-shaped workload. The other workloads cover all roots, interleaved roots, and all continuations. The experiment times the public summary constructor using owned vectors, with fixture preparation, lookup checks, and final summary drops outside the timing window. It writes raw paired samples, source and binary hashes, and both Lean verdicts.

Lean proves both ordering models produce the full stable-sort order, so any stateful bucket update receives the same sequence. The executable checker independently validates the chosen worker and returned prefix for distinct workers of a common type and no topology or attachments. The release A/B requires identical observations on the generated corpus. Dynamo's upstream scheduler suite covers additional behaviors such as attached cache owners and intersecting topology scopes. [Ordering proofs](../DynamoVerification/TransferOrder.lean) · [Choice oracle](../DynamoVerification/TransferChoice.lean)

The comparison uses 16 alternating-order pairs per case, a baseline pilot targeting at least 50 ms of constructor time per sample, and a paired bootstrap interval for the median candidate/baseline ratio. These measurements cover the constructor on one CPU. To assess deployment impact, measure how often the constructor runs, what source distributions reach it, and what fraction of router CPU it consumes.

## KV transfer results on Dynamo e78fed08

The suffix patch cut median constructor time by about 9% at 64 sources and 7% at 256 sources for the root-leading mixed input. Both gains repeated in an independent run on the same core. At one source and on all-continuation inputs, the first run was within about 2% of baseline. The stream patch was slower on all 13 cases in the first run, including about 91% more time on the 256-source root-leading case.

Both patches passed all 397 Dynamo KV-hint and scheduler unit tests. Both experimental arms returned identical choices and prefixes across five cases and 33 queries, and Lean accepted the observations independently. The comparison ran on one Intel Core Ultra 9 285K core using standalone Rust release builds. The inputs use one worker type with synthetic source counts. The measured gains apply to the KV transfer summary constructor for those inputs. [Paired samples](results/kv-transfer-cpu.json)

## Decode sizing in the fixed-service replay

The native CPU simulator completed all 64 requests in each case below. The latency target was TTFT ≤20 ms and ITL ≤2 ms. The results repeated across all three runs at each setting.

| Offered requests/s | Decode workers × sequence slots | Requests meeting both targets | p95 TTFT | Simulated goodput |
| ---: | --- | ---: | ---: | ---: |
| 500 | 1 × 1 | 4/64 | 362 ms | 7.8 requests/s |
| 500 | 1 × 4 or 4 × 1 | 64/64 | 2 ms | 474.1 requests/s |
| 1,000 | 2 × 4 or 4 × 4 | 64/64 | 2 ms | 888.9 requests/s |

The configured sequence limit and replica count can substitute for one another at some points in this fixed-service model. The measured phase breakdown shows decode admission queueing disappearing in the rows where every request meets the targets. The model uses fixed service times, so a GPU capacity comparison must account for how batch size changes those times.
