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

## Compare Dynamo request hashing

Run on Linux with the Lean checker built. The default candidate skips the scratch allocation for little-endian text without multimodal metadata and returns early when no complete window fits. It retains the existing scratch behavior for requests with multimodal metadata.

```bash
python3 -B -m experiments.compare_hashing --cpu 0 --output .lake/request-hash
python3 -B -m experiments.compare_hashing --cpu 0 --output .lake/request-hash-lazy \
  --patch experiments/patches/lazy-request-hash-scratch.patch
```

The matrix covers public text and EAGLE block hashing, fused keyed sequence hashing, and sparse multimodal block hashing. The adapter builds a reference by explicitly serializing each canonical window, ordering multimodal IDs, and folding the keyed chain. Lean proves the window count is equivalent to the full-window bound and compares both observed hash streams against that reference. A mismatch reports the first case, stream, and window. The paired runner also requires that both builds emit identical observations and checksums. [Window proof](../DynamoVerification/HashLayout.lean) · [Text-path patch](patches/skip-text-hash-scratch.patch)

Dynamo's upstream `request_hash` benchmark exercises `Request::into_blocks`, which uses a separate implementation. The paired matrix targets the changed router functions directly. It records CPU time for the selected operation on one synthetic input at a time.

### CPU results

Both candidates passed 43 upstream Dynamo hashing tests. Lean accepted both hash streams across nine inputs and 15 complete windows for each build. The paired run used one x86-64 core, standalone release builds, and 16 pairs per case. Allocation counts come from a separate invocation for each sample.

| Request | Text-path candidate CPU time | Allocation calls |
| --- | ---: | ---: |
| Public text, 16 tokens | 9% lower | 2 → 1 |
| Keyed sequence, 16 tokens | 10% lower | 2 → 1 |
| Public text, 512 tokens | 5% lower | 2 → 1 |
| Sparse multimodal, 512 tokens | Within 1% of baseline | 4 → 4 |
| EAGLE, 2,048 tokens | 2% higher | 2 → 1 |

The broader lazy-allocation patch slowed 512- and 2,048-token sparse multimodal inputs by roughly 3–4% in two runs. The text-path patch kept those cases within about 1.5% of baseline. Its small EAGLE regression at 2,048 tokens remains a follow-up, along with serving measurements and big-endian runtime verification. [Text-path paired samples](results/request-hash-cpu.json)

## Slot-tracker projection

The projection campaign pairs a Lean oracle and synthetic allocation measurements with Dynamo's deadline-driven Active Sequences replay. [Campaign status, commands, and results](PROJECTION-CAMPAIGN.md)

## Default worker-picker sampling

Run on Linux after `lake build` to compare the temperature-enabled picker.

```bash
python3 -B -m experiments.compare_picker --cpu 7 --output .lake/worker-picker
```

The candidate divides each weight by the sum as the cumulative scan reaches it. The sum and the order of arithmetic and comparisons stay the same for every reached row. The source-level benchmark compiles the exact sampler from each Dynamo checkout, with deterministic weights, fixed draws, and reused buffers. Its early, middle, and late draws expose how much of the pass the candidate can skip.

The Lean proof equates eager normalization with division during traversal for the same ordered binary64 weights and draw. The executable checker compares the observed row against that model, including threshold equality and the last-row fallback. The full-policy benchmarks cover the production selection and lifecycle entry points. Temperature zero uses a separate minimum-cost path. [Lean model](../DynamoVerification/Picker.lean) · [Dynamo patch](patches/fuse-picker-normalization.patch)

### Full-policy results

The official Criterion runs used public Dynamo `607e59b69c36`. Its picker source is byte-identical to the recorded submodule's picker, so the direct experiment uses the repository pin. Both official arms passed 66 library and 21 default-policy tests. The official run alternated four separate-process pairs on one x86-64 P-core. Both release builds used optimization level 3, LTO disabled, and 16 codegen units.

At temperature 0.7, the candidate was **1.25% slower at eight worker IDs** and **1.92% slower at 64**, using the median of paired Criterion slope ratios. Each was slower in all four pairs. The larger cases moved between about 1% faster and 1% slower. The eight-worker temperature-zero guard was 1.44% slower, and all lifecycle medians stayed within 1%. The official fixtures use two picker rows per worker ID.

The x86-64 baseline used vector division for eager normalization. The candidate uses scalar division at reached rows. That helps explain why skipping divisions for a fixed early draw can look better in the isolated sampler. The full-policy results support keeping this as a measured experiment. [Official raw samples and build provenance](results/worker-picker-policy.json)

The direct sampler comparison ran 16 pairs per cell and matched all 10 observed choices in both builds. Early draws were about 4–12% faster across the row counts. The 64-row late draw was 12% slower. The eight-row uniform case was about 29% faster. These cases use fixed draws and time the sampler body. [Direct paired samples](results/worker-picker-cpu.json)

## Live serving

The HTTP experiment pairs independently built Dynamo frontends against the same worker build and verifies output completion and router activity. [Commands and measured results](LIVE-SERVING.md)

## Dynamo admission and engine scheduling

The CPU replay varies Dynamo's queue threshold and modeled engine token budgets. Lean independently checks the offered and completed request ledgers and recomputes SLO-qualified completions. [Cross-system source review, commands, and results](ENGINE-SCHEDULING.md)

The direct queue comparison runs the pinned native `PolicyQueue` through a deadline and capacity-release boundary with both callback orders. [Native capture and Lean comparison](admission-queue-deadline/README.md)

## Unattended experiment rounds

The workstation timer launches a designer, executor, and reviewer. The runner keeps a live status artifact, benchmark thread draft, and per-round evidence. [Control the loop and find results](CAMPAIGN-LOOP.md)
