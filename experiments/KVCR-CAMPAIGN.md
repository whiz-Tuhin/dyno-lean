# Dyno-Lean experiments on KVCR

KV Cache Runner lets an inference worker reuse attention state from host memory, disk, or peers. This campaign tests KVCR's own code separately from Dynamo's router. The recovery journal records which KV blocks are available in host memory and on disk. If the primary process crashes, a Guard can rebuild its index from those records. [KVCR baseline `4efd043`](https://github.com/ai-dynamo/kvcr/tree/4efd043359cfa6971125f105cb4a8604c7a28479)

Each change has a local KVCR branch and a reproducible patch in this repository. Compare each branch against the same stock KVCR revision. Dynamo and the serving engine are separate factors for future serving comparisons.

## Active KVCR repository experiments

| Experiment | What would count as progress |
| --- | --- |
| Native vLLM disk admission | At 192 requests/s on Rhea, compare `allow_g3_reads=true` and `false` on the same patched KVCR and vLLM sources. Verify the live configuration, exact output tokens, productive baseline restores and paired goodput above same-build drift. The fixture is single-worker and has no peer traffic. |
| Guard disk continuity | Reproduce the upstream handback TODO with an unchanged file and a same-file overwrite. Any fix must avoid wrong bytes after an unverifiable handback and preserve the valid host entries. Measure the number of warm disk hits lost if recovery falls back to recomputing. |
| Short POSIX reads | Inject a truncated read in native delivery and verify the failure, partial destination bytes, claim retirement and ability to close. Mixed host/disk requests must still deliver the host block. |
| Peer delivery CPU | Change a single hot-path step and qualify it on real UCX transfers. Require exact data and measure matched stock drift before claiming a gain. |

### What carries over to the priority-model sweep

The one-worker Qwen3-0.6B run is a calibration for disk admission. Its prefixes were 256 or 768 tokens and its disk tier was a Lustre POSIX file. Frontier models can spend more GPU time recomputing a prefix and can read KV from peer GPUs or host memory while other GPU work runs. Measure the restore time on the critical path and the extra prefill work caused by recomputing. Both costs depend on prefix length, load, the actual cache tier, and available overlap. Keep hardware, offered requests, drafter, acceptance mode, and output checks fixed within a pair. [Model sweep and benchmark priorities](PRIORITY-MODELS.md)

| Existing workstream | Experiment that transfers |
| --- | --- |
| Kimi K3.1 Pro GB300 AgentX | Preserve the drafter at the existing comparison point. The audited vLLM stack uses Mooncake, where zero external tokens can mean a real miss, transport failure, or no lookup. Reuse the lookup and ready-to-first-GPU checks before testing a placement change. Measure whether balanced prefill reduces the queue or just loses usable cache. [Kimi workstream](KIMI-COLD-PREFILL.md) · [Competitive DFlash comparison](https://nvidia.slack.com/archives/C0AMFBS39E3/p1796629167486859) |
| Full GLM-5.3 GB300 AgentX | On the pinned 48-GPU c640 TensorRT-LLM baseline, separate exposed pool read time from attention work. The archive contains 60,674 long, cache-heavy offers. Use the staged matched peer-read overlap comparison only when real overlap is present and join the same offers to GPU issue and TTFT. The native transport in this recipe uses host memory and peer transfers across four InfiniBand rails. [Archive and staged comparator](PRIORITY-MODELS.md#glm-53-c640-archive-points-to-prefill-first) · [Reference recipe](https://github.com/SemiAnalysisAI/InferenceX/pull/5399) |
| Muse Spark Open Rubin AgentX | Reuse a clean Rhea or Hecate trace near the targeted interactivity point. Periodic host stalls reproduced in standalone TensorRT-LLM on RapLab. First measure how much cache or queue wait is exposed on a clean site. Advance a placement test only if the delay recurs on the same scheduled offers. [Muse workstream](PRIORITY-MODELS.md#highest-priority-comparisons) · [Host stall reproduction](https://nvidia.slack.com/archives/C09NAK85FCJ/p1796698323451459) |

The Guard and short-read correctness findings apply to the KVCR paths that reproduced them, independent of checkpoint. The short-read patch is gated to its tested NIXL backend. The size of the Qwen serving effect is specific to its load and cache geometry. We have zero matched frontier-model serving gains attributable to this KVCR policy so far.

| KVCR revision | Change | Verified boundary |
| --- | --- | --- |
| `4efd043` | Stock checkout | Public `main` verified on December 9, 2026 |
| `50a1859` | Read a journal record through one scoped view | Recovery CPU on x86 and Rubin ARM64, native Guard promotion and first warm read on x86 |
| `f32d46c` | Reuse validation of repeated layouts during index adoption | CPU adoption and first warm read over NIXL UCX loopback |
| `18ab64c` | Read one named source piece through the published index | Peer handler through simulated submission, and separate correctness replays |
| `35b6b5d` | Select one uniform disk piece by its slot index | CPU planning, plus exact bytes over real NIXL POSIX |
| `7ed3459` | Take a single free DRAM slot directly | Public deposit CPU and completion with real NIXL UCX on one x86 host |
| `ed176a9` | Reduce G2 capacity bookkeeping on the claim-safe branch | Pinned vLLM adapter caller CPU and local UCX completion at headroom and full occupancy |
| `e14f5fd` | Listen for new work while an existing transfer is pending | Local and peer wake semantics, with inconclusive public delivery timing |
| `a289687` | Retire terminal G3 reads after native release | NIXL 1.5.0 Linux AIO on x86, native deliver and fetch faults plus mixed POSIX and UCX |
| `8a71a6f` | Discard unverifiable G3 addresses at Guard handback | Six native POSIX and UCX recovery pairs on x86, including legacy snapshots and repeat promotion |

```mermaid
sequenceDiagram
    participant W as Primary process
    participant R as Shared journal ring
    participant G as Recovery guard
    W->>R: Write record bytes
    W->>R: Publish end of complete record
    G->>R: Acquire published cursor
    R-->>G: Read and check bytes
    G->>R: Acknowledge consumed bytes
    Note over W,R: Acknowledged space can now be reused
    G->>G: Apply record to recovery index
```

The published cursor says how far the primary has written. The consumed cursor says how far the guard has copied. The guard must validate the available bytes before acknowledging a record. The primary can reuse that space as soon as it sees the acknowledgement.

## Why we dropped cursor caching

Checking the published cursor on every record costs a native atomic load. We tried reading it once per group of records. Astra paused the broad version after a reset replay returned an old record. It then ran a fault replay against the [bounded Guard-only version](patches/kvcr-journal-rejected-bounded-cursor.patch). The reviewer introduced a bad shared cursor just after the guard applied the first valid record. The stock guard detected the invalid cursor and discarded the recovery index. The bounded version advanced far enough for that invalid cursor to appear plausible and accepted 62 stale records from an earlier run. We shelved both implementations.

## Candidate with one view per record

The candidate keeps the published-cursor checks exactly where they were. It opens one temporary view of the mapped bytes, reads the six-byte header from that view, and copies the full validated record before returning its space to the primary. The wrapped body uses the existing two-part copy. The first copy-reduction attempt used separate slices through KVCR's aligned mapping wrapper. A paired run on the aligned mapping found it slowed the guard by 2.87% in bursts and 3.51% with one frame at a time.

[Lean's layout theorem](../DynamoVerification/KvcrJournalLayout.lean) checks the alignment argument. The ring starts after a 4,096-byte header, its length is a multiple of eight, and the consumed cursor is eight-byte aligned. Therefore six bytes of header always fit before the ring ends. The Python candidate still retains the defensive wrap branch. The proof covers these arithmetic facts. The native harness separately checks actual key and payload bytes and mirrors.

The [benchmark runner](kvcr_journal_bench.py) pins a producer and consumer to separate CPUs, attaches each process to the same file descriptor using KVCR's real attachment API, and exercises the real Guard polling body. The writer publishes 8,192 unique G2/G3 records through a 12 KiB ring, which forces repeated wraparound. Every run verifies the decoded recovery index against the full input and checks final cursors. Arms alternate AB and BA. This is an x86 recovery CPU experiment. It times the journal and mirror work. Process startup and Dynamo serving throughput require separate runs.

| Mapping and trial | 64-frame bursts | One frame at a time |
| --- | ---: | ---: |
| Aligned mapping, primary | −13.17% | −11.31% |
| Aligned mapping, repeat on different cores | −9.36% | −10.86% |
| Aligned mapping, stock versus stock | +1.70% | −1.45% |
| Plain mmap, holdout | −1.18% | −2.54% |

Each row uses ten pairs and reports the median change in time per frame. Negative values are faster. We have reproducible aligned-mapping gains on this x86 host. The plain mmap holdout showed a smaller effect. [Raw pairs and source digests](results/kvcr-journal-single-view.json)

An independent [edge-case replay](kvcr_journal_edge_replay.py) matched stock and candidate on 8,220 checks each across the two mappings. It varied frame layout and corrupt input, kept parsing errors alive during mapping close, overwrote freed bytes before the reader returned, and exercised retained readers across reset. The campaign also added the exact Guard cursor fault above to the replay. Stock and the single-view candidate passed on both mapping types. The bounded cursor patch failed with the expected 62 stale records.

## What happens after the journal is invalid

Lean emits four cases that vary when the writer attaches and whether it checks the shared invalid flag before publishing. Each case runs against two independent mappings of a real KVCR pool. The reader sees a damaged record and marks the journal invalid. An already attached stock writer still accepts a frame and advances the published cursor from 16 to 32 bytes. A writer that attaches later sees the flag and refuses. The reader has already stopped recovery, so the observed effect is extra work on an invalid journal.

Checking the flag before every publish rejected the extra frame in the fixture. The separate producer screen took 21.5% more time per frame with that check. A cheap or explicit invalidation notification is a better candidate to test before adding a new atomic load to every publication. [Lean plans and native results](results/generated-kvcr-journal.json)

Run the comparison from Dyno-Lean with KVCR's locked dependencies installed and two checkouts at the pinned revision. Apply the [view patch](patches/kvcr-journal-single-view.patch) to the candidate checkout.

```sh
<kvcr-venv>/bin/python -B -m experiments.kvcr_journal_bench <stock> <candidate> --cpus 18 19
```

Run a stock-versus-stock control by passing the stock checkout twice. `--base-pages` uses a pool smaller than a huge page and records the actual mapping type. The aligned run sizes its mapping from Linux's reported huge page size, which can vary with the base page size.

The stock and candidate also passed KVCR's two existing real-process failover tests. The test kills its primary, waits for Guard promotion, checks the expected hit and miss, then verifies exact bytes in a real NIXL UCX read. Both one-pool and two-pool cases passed over loopback on x86. This validates the recovery path for those fixtures. Failover latency and serving goodput remain open. [Native failover receipt](results/kvcr-journal-native-promotion.json)

### Vera Rubin ARM64 repeat

Rhea job `264243` used the same source revisions and hash-locked wheels in a prebuilt ARM64 image. Linux reported 64 KiB base pages and KVCR used a 512 MiB aligned mapping for the aligned comparison. Each row used ten AB/BA pairs of 8,192 records and verified the full recovered index. The aligned repeat used a different pair of physical cores on the same host. Stock and candidate also matched in the reset, corrupt-frame, and buffer-lifetime replays.

| Mapping and trial | 64-frame bursts | One frame at a time |
| --- | ---: | ---: |
| Aligned mapping, primary | −17.95% | −12.14% |
| Aligned mapping, repeat | −17.97% | −12.45% |
| Aligned mapping, stock versus stock | −0.13% | +0.14% |
| Base-page mmap | −5.44% | −3.78% |

The primary aligned run went from 3,772 to 3,092 ns/frame in bursts. The test exercises recovery CPU work. It leaves model-serving goodput and the time until a real request can resume for a separate failover experiment. [ARM64 launcher](ops/kvcr-journal-arm64.sbatch) · [Raw benchmark pairs](results/kvcr-journal-arm64-264243.json) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/lean#kvcr)

## What a peer sees after the primary dies

KVCR has to do three things before another worker can read a warm block. It confirms the primary has died, finishes reading committed journal records, then builds the live index and starts the backup agent. A faster journal only helps the part where there are unread records.

```mermaid
sequenceDiagram
    participant P as Primary KVCR process
    participant G as KVCR Guard
    participant R as Peer with a registered buffer
    P->>G: Deposit 8,192 distinct host blocks
    Note over P,G: Kill the primary with SIGKILL
    G->>G: Confirm death and drain outstanding journal records
    G->>G: Adopt the recovered blocks and start the backup
    R->>G: Request the final committed block
    G-->>R: Deliver its 4 KiB through NIXL UCX
```

The [runner](kvcr_guard_failover.py) uses actual KVCR deposits, the real Guard, and a real NIXL UCX loopback transfer. It pre-registers the destination before the kill and issues the read on the Guard's serving event. The peer starts with a sentinel in its destination. After timing ends, the harness checks every committed key, the absence of an extra key, and the exact transferred payload. The caught-up arm waits for the journal reader to reach the writer. The full-backlog arm deliberately holds the background mirror before the kill and leaves the production promotion drain active. These scenarios bracket two journal states and do not estimate how often either occurs in production.

[The Lean checker](../DynamoVerification/KvcrGuardFailover.lean) reads the observed events and returned bytes. It requires death before recovery, adoption before serving, and serving before a successful peer read. It checks the expected journal cursor relationship and block count, verifies every word in the probe buffer, and rejects unmatched pair order or journal workload. Injecting an early completion timestamp, a stale word, a wrong backlog cursor, or a false hit causes rejection.

| Journal at primary death | Time from kill to first verified peer read | Median paired change | Stock-versus-stock drift |
| --- | ---: | ---: | ---: |
| Already caught up | 105.66 → 103.66 ms | −1.51% | −1.10% |
| All records pending | 185.30 → 174.61 ms | −5.41% | −0.88% |

Each row has ten AB/BA pairs and ten stock-versus-stock pairs on the same x86 host. In the full-backlog case, the fence-and-drain phase fell from 80.94 to 68.28 ms, with a median paired improvement of 14.99%. Making the cache index available to serve still took about 72 ms. In the caught-up case, the first-read difference was close to control drift. Lean accepted 40 native candidate-comparison observations and 40 stock-control observations. [Candidate raw pairs](results/kvcr-guard-failover-single-view.json) · [Stock control](results/kvcr-guard-failover-stock-control.json)

```sh
UCX_TLS=self,tcp <kvcr-venv>/bin/python -B -m experiments.kvcr_guard_failover \
  <stock> <candidate> --cpus 17 18 19 --output /tmp/kvcr-failover.json
.lake/build/bin/dyno-lean check-kvcr-guard-failover /tmp/kvcr-failover.json
```

This measures recovery and one post-promotion peer read on one CPU host. A serving trial needs a real engine request, a recovering cache owner, and matched offered load to establish time to first token or goodput.

## Guard layout validation

When the Guard builds the live index, it checks each recovered block against the current pool layout. Thousands of blocks can have the same layout. The [layout-cache candidate](patches/kvcr-guard-validated-layouts.patch) remembers already validated layouts during one adoption while preserving each block's slot checks. It stops caching after the seventeenth distinct layout.

The isolated slot-adoption routine improved by 14.4–14.9% with 1–16 repeating layouts. A 64-layout case was flat. The reviewer matched allocator order, source addresses, eviction rankings, and malformed-input behavior. The same candidate reduced the complete adoption phase by 3.25–3.78% in the real-process crossover. The first warm read improved by 1.02–1.99%, within the range seen in the stock control. This makes the change an adoption improvement with an inconclusive peer-read effect. [Differential and routine timings](results/kvcr-guard-layout-cache-screen.json) · [Native failover pairs](results/kvcr-guard-failover-layout-cache.json)

The follow-up gives all 8,192 keys distinct router hashes. The earlier fixture used the last key byte and grouped those keys into 256 hash buckets. With unique hashes, the adoption phase improved by 3.61% with a caught-up Guard and 6.14% with a full journal backlog. Kill to first verified warm read improved by 0.56% and 2.06% respectively. Stock-control changes were −0.49% and −1.15% on the same endpoint. Neither warm-read result met the 5% advancement bar. Lean accepted all 80 native observations and rejected a trial that claimed only 256 hash buckets. An initial stock control shared one pinned core with another experiment briefly, so the reported control is the isolated repeat. [Unique-hash candidate pairs](results/kvcr-guard-layout-unique-hashes.json) · [Isolated stock control](results/kvcr-guard-unique-hashes-stock-control.json)

## Peer lookup for a single layer

When a peer asks for one layer of a cached block, KVCR already has an index from unique layer labels to source slots. The [lookup candidate](patches/kvcr-peer-single-piece.patch) uses that mapping directly and keeps existing fallback and claim handling. [Lean's model](../DynamoVerification/KvcrPeerLayout.lean) shows that the indexed lookup chooses the same bytes when the published index agrees with the layout. Its examples cover slot zero, another valid slot, absent labels, and repeated labels. The native claim and wire replays check that assumption against the Python code and check that mixed misses preserve completion and claim accounting.

For requests covering 31 pages with one requested layer out of 64 available layers, the historical per-run tail estimate from peer-handler entry to fake NIXL submission went from 80.57 to 69.84 µs. The median paired improvement was 17.96%, with all ten pairs faster. The original calculation selected observation 30 of 32. Nearest-rank p95 selects 31. A separate source-claim fixture reported 26.76 to 12.35 µs. The 41-page control requested one bare piece for each page and had an inconclusive handler effect. The next transfer trial uses a genuine multipart control and retains individual latency samples. [Handler pairs](results/kvcr-peer-single-piece-submit.json) · [Claim pairs and 1,705 differential cases](results/kvcr-peer-single-piece-claims.json) · [Correctness checks](results/kvcr-peer-single-piece-correctness.json)

```sh
PYTHONPATH=<stock>/src:<stock>/tests/unit <kvcr-venv>/bin/python -B \
  experiments/peer_one_piece_submit_screen.py --candidate <lookup-candidate>
```

A focused native replay checks what happens when one peer request names several blocks. KVCR reports a missing key as a miss. If that key is present with a pending fill, KVCR instead returns control to the caller without taking a claim. The [Lean model](../DynamoVerification/KvcrPeerPartialClaims.lean) calculates which request positions should claim a source and how many claims the whole batch can add. Five captured cases per arm matched. Lean rejected a wrong source slot, a pending key reported as absent, and a claim left active after release. The KVCR portfolio job reruns this check when both local checkouts are available. [Checked stock and candidate receipt](results/kvcr-peer-partial-claims.json)

```sh
<kvcr-venv>/bin/python -B experiments/kvcr_peer_partial_claims.py <stock> \
  /tmp/kvcr-peer-claims.json --candidate <lookup-candidate>
.lake/build/bin/dyno-lean check-kvcr-peer-partial-claims /tmp/kvcr-peer-claims.json
```

The transport crossover exercised actual NIXL UCX completion over TCP loopback. Every request started with sentinel bytes in its destination. We checked the returned bytes after every completion and used nearest-rank p95 over 100 observations per arm. Across four alternating pairs, one-layer p95 moved from 122.90 to 136.91 ms, a **14.23% paired increase**, with all four pairs slower. The stock-versus-stock median change was −6.11%, with wide variation. A fresh one-layer repeat showed **+2.90%**, with paired changes from −6.07% to +13.17%. The three-layer control also had changes in both directions. The local claim optimization stays on its branch because it missed the completion gate. Earlier exploratory runs reused destination contents and are excluded from these results. [Corrected loopback receipts](results/kvcr-peer-single-piece-native-ucx.json)

```sh
UCX_TLS=self,tcp <kvcr-venv>/bin/python -B experiments/kvcr_peer_native_ucx.py \
  --stock <stock> --candidate <lookup-candidate> --out /tmp/kvcr-peer-ucx.json \
  --cpus 21 22 23 --pairs 4 --calls-per-trial 100
```

## G3 sparse read planning

When KVCR stores a block on disk, it divides the block's pieces into slots of a fixed size. Some blocks store many layers, and a request may need only one of them. Stock builds a list of all pieces and their slots, then picks the requested piece. The [candidate](patches/kvcr-g3-sparse-read.patch) can use the matched layer index directly when the block has one slot per piece.

```mermaid
flowchart LR
    R[Request one named layer] --> M[Match its index in the stored layout]
    M --> C{One slot per piece?}
    C -->|Yes| I[Select the slot at that index]
    C -->|Other layouts| S[Group slots by each piece width]
    I --> P[Build the same file and offset descriptor]
    S --> P
```

[Lean proves the indexing rule](../DynamoVerification/KvcrG3Slots.lean). Every piece occupies at least one slot. Therefore, if the total slot count equals the piece count, every piece occupies exactly one slot and the preceding pieces occupy exactly as many slots as there are pieces before the requested index. KVCR validates total bytes and slot geometry during recovery. The native tests separately check that the resulting file descriptors lead to the expected bytes and that requests release their claims.

Ten alternating pairs on one x86 core moved median planning time for 31 cached keys and one named layer out of 64 from **323.05 µs to 87.76 µs**, a **72.81% paired improvement**. A second core reproduced **72.32%**. The stock-versus-stock change was **+0.12%**. Planning a full 64-layer read changed by **+0.36%** on both cores, and reordered two-layer requests changed by at most **+0.59%**. Timings stop when KVCR hands off the constructed operation. Both builds passed all 55 upstream G3 tests. [Raw timings and source digests](results/kvcr-g3-sparse-read.json)

A separate public `KVCR.deliver` check used real NIXL POSIX reads from three striped files on tmpfs. Each build returned the same 36,864 bytes across three requests for layers 0, 35, and 63 and released every claim.

### Physical NVMe crossover

We timed the public `KVCR.deliver` call through completion using NIXL POSIX asynchronous I/O and three `O_DIRECT` files on a WD_BLACK SN850X NVMe SSD. Each request read one 4 KiB layer from each of 31 recovered keys. The test held one request outstanding and rotated across all 64 layers of an 8.1 MB working set. It compared the same byte patterns and file extents within each crossover and allocated fresh files for each repeat. Across all three runs, 15,360 deliveries returned exactly the expected bytes and released every claim. Process I/O counters matched the 1,950,351,360 bytes requested. [Native completion pairs, byte counts, and source digests](results/kvcr-g3-native-nvme.json)

| Crossover | Public completion p50 | Median paired p50 change | Public completion p95 | Pairs with faster p95 |
| --- | ---: | ---: | ---: | ---: |
| Primary | 1.610 → 1.402 ms | −12.85% | 1.684 → 1.480 ms | 9/10 |
| Fresh-file repeat, moved caller | 1.618 → 1.405 ms | −12.94% | 1.767 → 1.461 ms | 8/10 |
| Independent rerun from the archived script | 1.609 → 1.413 ms | −12.58% | 1.720 → 1.465 ms | 9/10 |

All 30 stock/candidate pairs improved p50. The median change in each stock-versus-stock control was within 0.15%. Tail latency varied more.

A separate 256-key holdout expanded the working set to 64 MiB and each delivery to 1 MiB. In five matched pairs, median completion fell from **7.923 to 6.347 ms**, a **20.39% paired improvement**. Paired p95 improved **18.78%**, and the stock-versus-stock median changed **+0.63%**. Every one of the 1,280 deliveries returned the expected bytes. [Larger working set and raw I/O counters](results/kvcr-g3-native-nvme.json)

### Multiple reads in flight

The runner pre-registers a disjoint destination for each outstanding delivery and joins completions to their expected layer by operation handle. It poisons the destination before issuing a read and compares every returned byte before releasing the destination for reuse. The same source block can carry several active claims. The runner checks that all claims drain at the end. Lean verified each layer sequence, assignment and release time, observed depth, and physical read-byte count. It rejected a destination reassigned before verification, a wrong layer, a missing completion, and a short physical read count. [Lean checker](../DynamoVerification/KvcrNvmeQueueDepth.lean)

| Keys per delivery | Maximum deliveries in flight | Paired p50 change | Paired verified throughput change |
| --- | ---: | ---: | ---: |
| 31 | 1 | −13.02% and −12.99% | +15.61% and +14.94% |
| 31 | 4 | −1.15% and +3.00% | +10.33% and +3.62%, with individual pairs moving both ways |
| 31 | 16 | −38.77% and −36.84% | +71.29% and +80.17% |
| 256 | 4 | −47.45% and −46.94% | +84.73% and +82.63% |
| 256 | 16 | −43.98% and −44.36% | +73.97% and +79.38% |

The 31-key sweeps used ten alternating pairs per run. The 256-key holdouts used five, reversed depth order, and moved the API caller to a different core on the repeat. At 16 in flight for 31 keys, the first run went from **267 to 461 MB/s** of verified payload. Completion p95 improved by 37.13% and 38.09%. Its stock-versus-stock throughput changes were −0.09% and +0.21%. All ten comparisons returned the expected data across **35,840 timed deliveries**. The device counters corroborated **9.27 GB** of reads. The throughput clock includes byte verification and final claim drain. This is a closed-loop experiment on one local SSD. GPU-serving latency and goodput remain unmeasured. [Paired metrics](results/kvcr-g3-nvme-depth.json) · [Compressed raw ledgers](results/kvcr-g3-nvme-depth-ledgers.jsonl.gz)

Set `--queue-depth 4` or `--queue-depth 16` on the NVMe runner. Each line of the raw archive is one receipt. Select its `ledgerLine` from the paired metrics and pass it to `.lake/build/bin/dyno-lean check-kvcr-nvme-depth` as a JSON file. The KVCR portfolio check replays the sealed ledgers with Lean without repeating the disk workload.

The current vLLM connector uses whole-row descriptors and supplies a useful control. The experimental SGLang direct linker documents layer-wise delivery from DRAM. Reaching this G3 path from the linker requires a test that spills a layer to G3, reads it after G2 eviction, and observes the G3 byte counter. The published quickstart exercises the DRAM path. [KVCR vLLM quickstart](https://github.com/ai-dynamo/kvcr/blob/4efd043359cfa6971125f105cb4a8604c7a28479/docs/quick-start-vllm.md) · [KVCR SGLang quickstart](https://github.com/ai-dynamo/kvcr/blob/4efd043359cfa6971125f105cb4a8604c7a28479/docs/quick-start-sglang.md)

### Does physical locality explain depth four?

We preserved the same logical layer requests and permuted the physical NVMe slots for each key. Each shape used four matched pairs, two layout seeds, and separate stock-versus-stock controls. With 31 keys and four deliveries in flight, completion p50 moved **+4.26%** in the original fixed-stride layout and **−3.15%** with independently shuffled slots per key. The p95 estimates moved **−7.39%** and **−6.62%**. At depth 16, completion p50 improved **38.04%** and **39.32%**. The small depth-four experiment still leaves the serving benefit open. Lean accepted all eight ledgers, covering **4,096 verified deliveries** and **520,093,696 bytes** corroborated by physical read counters. [Locality evidence](results/kvcr-g3-nvme-locality.json)

The quickstart linker permits four outstanding deliveries. The PR head inspected on December 9, `36161d7`, raises the window to **64** and changes how the owner waits for work. Both versions accept warm DRAM and remote G2 at lookup. [Quickstart linker](https://github.com/linhu-nv/sglang/blob/b671a0a1e306e9da44313dccf36a458ccd304ded/python/sglang/srt/mem_cache/storage/kvcr/kvcr_direct_linker.py) · [SGLang PR](https://github.com/sgl-project/sglang/pull/54916) · [Inspected PR head](https://github.com/linhu-nv/sglang/blob/36161d7ed684de5fbbb534db4797cbe4701e24c8/python/sglang/srt/mem_cache/storage/kvcr/kvcr_direct_linker.py)

### Can the SGLang linker reach the sparse SSD path?

The [replay](kvcr_sglang_g3_reachability.py) deposits two pages with distinct layer payloads. The second deposit forces the first page out of G2 through KVCR's real FIFO spill policy. Public `query` reports the first page on disk, the second in DRAM and an unseeded third as missing. Both SGLang lookup implementations find the DRAM page and skip the spilled page. Both runtime constructors reject the `g3` option. The harness runs the selected SGLang methods against a real KVCR client without initializing an SGLang model worker. [Pinned runtime](https://github.com/linhu-nv/sglang/blob/36161d7ed684de5fbbb534db4797cbe4701e24c8/python/sglang/srt/mem_cache/storage/kvcr/runtime.py)

```mermaid
flowchart LR
    S[KVCR spills a two-layer page to SSD] --> Q[SGLang lookup skips the page]
    S --> F[Diagnostic calls SGLang confirmation directly]
    F --> H[Confirmation reads both layers into DRAM]
    S --> D[Public KVCR requests one layer]
    D --> P[KVCR reads one layer and leaves the page on SSD]
```

Direct public KVCR delivery reads **4,096 bytes** and leaves the page disk-resident. Forcing the unmodified SGLang confirmation to process that same key fetches both labels, reads **8,192 bytes**, and restores the page into DRAM. Both checks verify exact payloads and drain every claim. Lean checks the positive DRAM and negative missing controls, both tiers, the complete confirmation layout, and the byte counters across the two revisions. GPU-direct qualification requires the runtime to expose a compatible G3 backend, lookup to admit the spilled page, and confirmation to retain it on disk until layer delivery. [Lean checker](../DynamoVerification/KvcrSglangG3.lean) · [KVCR GDS documentation](https://github.com/ai-dynamo/kvcr/blob/4efd043359cfa6971125f105cb4a8604c7a28479/docs/dev-guide.md)

The same 31-key host fixture at the new **64-delivery** window reproduced its gain on different cores. Every trial uses NIXL POSIX, physical NVMe, and DRAM destinations. Each run uses eight alternating pairs and eight stock-versus-stock pairs.

| Crossover | Median completion p50 | Paired p50 change | Stock-to-stock p50 change | Verified throughput change |
| --- | ---: | ---: | ---: | ---: |
| Primary | 18.77 → 11.71 ms | −37.51% | −1.23% | +80.51% |
| Fresh files and different cores | 18.45 → 11.81 ms | −36.13% | +0.30% | +80.45% |

All 16 matched p50 pairs improved. Lean accepted **16,384 deliveries** across the matched and stock controls, corroborated by **2.08 GB** of physical reads. SGLang serving latency remains open. The next hardware gate is a spill followed by one exact G3-to-GPU layer read on the target storage and NIXL `GDS_MT` stack, before testing a linker change with a matched model workload. [Checked result](results/kvcr-sglang-g3-reachability.json) · [Raw NVMe ledgers](results/kvcr-sglang-g3-depth-ledgers.jsonl.gz)

Rhea job `270922` isolates the GPU half of that gate. It uses the already checked ARM64 image, installs an exact two-layer disk index, and requests the two layers in reverse order into separate GPU slots. cuFile compatibility mode is disabled. It checks each returned byte, leaves the page disk-resident and records the actual scratch filesystem and any native GDS counters. The host spill above separately qualifies the eviction path. [Rubin launcher](ops/kvcr-serving-arm64/gds_sparse.sbatch) · [Private dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

The job reached CUDA on `rhea0153` and loaded the pinned KVCR and NIXL. Creating `GDS_MT` failed with cuFile **5001 (`DRIVER_NOT_INITIALIZED`)** before the first read. The selected scratch mount was Lustre, and the node's advertised features identify its rack without identifying a GDS-capable configuration. This result identifies a driver initialization failure for this Rubin allocation. A direct-path rerun needs an allocation where `cuFileDriverOpen` first succeeds with compatibility disabled. [Native failure receipt](results/kvcr-rubin-gds-sparse-probe-270922.json) · [NVIDIA error enum](https://nvidia.github.io/cuda-python/cuda-bindings/13.3.2/module/generated/cuda.bindings.cufile.OpError.html)

### Can pinned host staging get the first layer to CUDA earlier?

The Rubin staging experiment compares a full-page KVCR POSIX read against issuing one POSIX read per layer. Both arms use the same pinned host registration and CUDA upload code. The test replays eight disk-resident keys with 16 pieces each. One workload requests the first GPU layer and one requests all 16. The layer-wise arm allows four reads to overlap and keeps each staging slot occupied until CUDA reports completion. Whole-page staging begins upload after its full disk read. Both policies verify every GPU byte, preserve the disk residency and retire the G3 claims.

The collector calculates paired GPU-ready times for the first layer and all requested layers, with six stock controls and six AB/BA pairs per workload. Lean checks that the disk read completes before each CUDA copy, that no copy outlives its slot, and that both policies did the recorded file work. The first submission `271038` stopped at UCX setup before timing. Its corrected retry `271133` enables `cuda_copy` in the pinned runtime. The timing boundary includes native POSIX transfer and CUDA copy into VRAM. SGLang scheduling and model forward still need an integrated comparison. [Launcher](ops/kvcr-serving-arm64/gds_sparse.sbatch) · [Native crossover](ops/kvcr-serving-arm64/g3_staged_crossover.py) · [Lean checker](../DynamoVerification/KvcrStagedGpu.lean)

The corrected run completed on a Vera Rubin NVL72 GPU. Lean accepted all **48 arms** and **408 GPU layer completions**. Every copied byte matched the expected fixture, and all G3 claims were released. Percent changes below are medians of the six paired changes.

| Work required | GPU-ready metric | Whole page | Layer-wise | Paired change |
| --- | --- | ---: | ---: | ---: |
| First layer only | First layer ready | 5.64 ms | 2.77 ms | −44.7% |
| All 16 layers | First layer ready | 6.14 ms | 3.37 ms | −43.0% |
| All 16 layers | Last layer ready | 6.17 ms | 9.44 ms | +56.1% |

The first-only arm reduced native file descriptor bytes from **8 MiB to 512 KiB**. The 16-layer arms each requested **8 MiB**. In every pair, the candidate made the first layer available earlier. It completed all 16 layers earlier in only one of six pairs. The median stock-versus-stock changes were within 1%. This makes early first-layer delivery a useful capability for callers that can begin work before the remaining layers arrive. A two-read candidate can test whether batching the remaining 15 layers preserves the head start without the full-restore penalty. [Checked metrics](results/kvcr-rubin-g3-staged-271133.json) · [Native evidence](results/kvcr-rubin-g3-staged-271133-raw.tar.gz)

### An early first layer and a batched tail

Attention runs one layer at a time. A disk restore can make the first layer available while the remaining layer data is still on its way. Dispatching 16 separate disk operations adds overhead. The two-read policy sends layer zero first and puts layers 1–15 in a single second operation. Both reads can be in flight, and each has its own pinned host span. The GPU copy holds that span until CUDA signals completion.

```mermaid
flowchart LR
    G3[KVCR disk tier] --> A[Read layer 0]
    G3 --> B[Read layers 1 through 15 together]
    A --> C[Copy layer 0 into GPU memory]
    B --> D[Copy remaining layers into GPU memory]
```

Rhea job `271291` tested all 16 layers on one Vera Rubin NVL72 GPU with NIXL POSIX, Lustre scratch, and CUDA uploads from pinned memory. Every arm requested the same 8 MiB of KV data. All three comparisons used six balanced pairs.

| Policy versus whole page | First layer ready | All layers ready | Pairs faster for all layers |
| --- | ---: | ---: | ---: |
| Whole-page repeat | +0.7% | +0.8% | 2/6 |
| Separate reads for every layer | −37.7% | +86.4% | 0/6 |
| First layer, then one batched read | **−52.5%** | **−12.1%** | **5/6** |

For the two-read comparison, the arm medians were **5.22 → 2.58 ms** for the first layer and **5.25 → 4.75 ms** for all layers. The headline percentages use the change within each pair. Lean accepted all **36 arms** and **576 layer completions** and rejected traces with overlapping staging slots, a CUDA copy before observed disk completion, a short read, or a tail posted only after the first read completed. The independent payload check compared the GPU result to its known byte pattern. [Checked metrics](results/kvcr-rubin-g3-batched-271291.json) · [Native evidence](results/kvcr-rubin-g3-batched-271291-raw.tar.gz)

The repeat used the same checksummed packet on a different Rubin node (`271359`, `rhea0033`). The two-read policy was **26.6% faster to the first layer** in the median pair and **25.7% faster to all layers**, with 5/6 and 4/6 pairs improving, respectively. The whole-page repeat changed by about −2.1% for both endpoints. Separate reads per layer again hurt full completion, by 49.6%. Lean accepted another 36 arms and 576 layer completions. The next serving test needs an engine adapter that can start model work at first-layer availability. [Repeat metrics](results/kvcr-rubin-g3-batched-271359.json) · [Repeat native evidence](results/kvcr-rubin-g3-batched-271359-raw.tar.gz)

### SGLang must wait for every layer before full graph replay

Eager SGLang reads KV through a memory accessor that waits for the layer it is about to use. Full CUDA graph replay skips those Python accessors. In the pinned linker revision, the full graph and an external-body graph both wait for just the final layer's future. KVCR completes its transfers independently, so that future can resolve while earlier layer buffers still hold their old contents. [Graph wait in the public PR](https://github.com/linhu-nv/sglang/blob/36161d7ed684de5fbbb534db4797cbe4701e24c8/python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py#L2696-L2707) · [Linker completion counter](https://github.com/linhu-nv/sglang/blob/36161d7ed684de5fbbb534db4797cbe4701e24c8/python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py#L86-L160)

The CPU source replay made layer 15 complete before layers 0 and 1. In both stock graph cases the reader returned two poisoned buffers before their writes. The final load still reported success after the remaining transfers completed. The local SGLang candidate waits for each independent future before graph replay. Both corrected graph controls blocked until all three buffers contained the expected data. The eager control still read layer 0 before the other two were released. Lean proves why the final layer alone cannot justify an all-layer read and checks which bytes the reader saw. [Candidate patch](patches/sglang-kvcr-prefill-graph-readiness.patch) · [CPU source receipt](results/kvcr-sglang-graph-g3-cpu.json) · [Lean theorem and checker](../DynamoVerification/KvcrSglangGraph.lean)

Rhea job `271461` reproduced the result on one Vera Rubin GPU with native KVCR POSIX reads from Lustre, uploads from pinned host memory and a captured CUDA graph that reads the three observed buffers. Lean accepted eight arms. The two stock graph branches read stale bytes, both fixed branches returned the exact expected bytes, and both eager arms read layer zero before the tail was issued. Both in-order graph controls returned the expected bytes. The replay extracts the production wait methods from pinned SGLang source and uses a diagnostic graph. A full model run is still needed to measure TTFT and goodput. [Native GPU result](results/kvcr-sglang-graph-g3-271461.json) · [Native receipts](results/kvcr-sglang-graph-g3-271461-raw.tar.gz)

### Does vLLM save time by restoring a disk-resident prefix?

The pinned vLLM `KVCRSecondaryTierManager` already admits G3 hits. It restores an entire KV block into the primary host tier, and vLLM then copies it to GPU memory. On the qualified Qwen3-0.6B runtime, each 64-token block moves 7 MiB. The new Rhea pilot compares that path with letting vLLM recompute an available disk-resident prefix. Both policies run one native KVCR query and keep DRAM and peer hits eligible. Only the candidate translates a confirmed G3 hit into a miss. [Experiment policy](kvcr_g3_admission.py) · [vLLM offloading configuration](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)

The four rounds keep the same 256- and 768-token prefixes and run in restore, recompute, recompute, restore order. The pilot fills a 32-slot G2 pool and lets KVCR spill to a 256-slot POSIX tier. After each seed, native history identifies the exact keys. After the intervening requests, the collector checks that the same keys are present on disk and absent in G2. Lean checks that each returning offer produces the same token IDs and that native disk bytes and engine prompt-token sources agree. This job measures isolated client TTFT with key-history capture enabled. It establishes the path for a later matched-load goodput test. [Serving probe](kvcr_g3_returning_turn.py) · [Lean checker](../DynamoVerification/KvcrG3Returning.lean) · [Dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Job `271517` loaded the model and published the first seed's four DRAM keys. It exited at the first measurement checkpoint because the packet held an older snapshot helper. Job `271604` uses the corrected helper and the same model, offered requests, and treatment. The launcher now checks that interface before starting the model. [Startup and retry receipt](results/kvcr-g3-returning-turn-271517.json)

Job `271604` completed on Vera Rubin with Lustre-backed G3 and the pinned Dynamo/vLLM stack. Lean accepted all **16 probes**. Both policies started with the same disk-resident prefix and produced identical output token IDs in every pair. Restore read 64 blocks totaling **448 MiB** across eight probes. Recompute read zero G3 blocks and was faster in all eight pairs.

| Disk-resident prefix | Restore median TTFT | Recompute median TTFT | Median paired change |
| --- | ---: | ---: | ---: |
| 256 tokens | 32.27 ms | 22.84 ms | −10.02 ms |
| 768 tokens | 46.60 ms | 22.14 ms | −24.60 ms |

These timings cover isolated returning requests on Qwen3-0.6B with key-history capture enabled. The full comparison under offered load should hold disk residency and cache churn fixed, disable history logging after calibration, and measure whether recompute raises GPU contention or changes SLO-qualified goodput. Prefix length, model size, and storage bandwidth can change the tradeoff. [Checked serving result](results/kvcr-g3-returning-turn-271604.json) · [Native metrics and key history](results/kvcr-g3-returning-turn-271604-raw.tar.gz)

#### Disk restore under fixed offered load

Rhea retry `272112` offers the same 120 requests at 96 requests/s in each of six rounds. The workload contains 60 cold requests, 30 returns with a 256-token prefix and 30 returns with a 768-token prefix. Each returning offer has a unique seeded prefix. All 480 seed blocks must be present in G3 and absent from G2 before timing. The 448 MiB primary staging tier holds 64 chunks, and each round first serves 180 unrelated churn chunks to displace the seeds from the GPU and primary tier. Two restore rounds establish same-build variation. The remaining four compare both treatment orders. The original job `271757` stopped before measuring offers because its sealed client lacked the token-ID capture option. The retry contains the corrected helper and checks its signature before launching the worker.

The worker acknowledges that native key-history recording has stopped before the offer clock starts. Lean checks that all arms begin with the same disk keys, that the actual transfer bytes agree with engine token accounting, and that every offer is counted against the fixed 100 ms first-token and 250 ms completion limits. A response error counts as late. The promotion gate requires exact output IDs from every offer, credited reuse in each restore round, and goodput improvement beyond stock-control drift in both directions. The receipt also reports on-time counts by prefix length so an aggregate increase cannot hide a change among returning requests. [Load driver](kvcr_g3_loaded.py) · [Lean gate](../DynamoVerification/KvcrG3Loaded.lean) · [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

The retry completed all 720 offers. Bypassing disk reduced first-token p90 by **30.03 ms** and **28.44 ms** in the two treatment orders. On-time completion went from **118 to 120** and **117 to 120**. Every recovered SLO completion came from the 768-token cohort. The two bypass rounds recorded zero completed G3 deliveries. The paired restore rounds delivered 476 and 500 disk blocks and credited 9,472 and 11,520 external prompt tokens.

The comparison is diagnostic. Every returning request matched output IDs across all six rounds. The second token of one cold offer differed between the same-build controls, and another cold offer differed in one treatment pair. The exact-output gate withheld the serving gain. [Checked diagnostic](results/kvcr-g3-loaded-272112.json) · [Raw offers and native counters](results/kvcr-g3-loaded-272112-raw.tar.gz)

Rhea job `272277` repeats the same prompt mix, cache geometry, offer clock, and arm order with vLLM batch invariance enabled in every worker. The packet verifies the pinned Triton backend supports that mode, and the serving worker records its mode when it seals the priming history. The same full-output and goodput gates apply. This isolates a possible source of output drift. Performance measured in this repeat applies to the batch-invariant runtime. [Launcher](ops/kvcr-serving-arm64/calibrate.sbatch) · [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/)

The batch-invariant repeat passed the exact-output and goodput gates. All 720 offers completed with matching output IDs. Both restore arms served disk data and credited reused prompt tokens. Both bypass arms recorded zero completed G3 deliveries. The same-build movement was **−0.064 on-time requests per allocated GPU-second**. Every SLO completion recovered by bypass came from the 768-token cohort.

| Matched order | On-time goodput per allocated GPU-second | First-token p90 | On-time offers |
| --- | ---: | ---: | ---: |
| Restore then bypass | 21.13 → 23.48 (+11.10%) | 75.05 → 43.78 ms | 115 → 120 |
| Bypass then restore | 22.88 → 23.59 (+3.10%) | 72.56 → 42.50 ms | 118 → 120 |

Lean verified the paired workload, native tier accounting, exact output IDs, and improvement in both orders beyond the stock drift. This result uses Qwen3-0.6B at 96 requests/s on one Vera Rubin node with batch invariance and Lustre-backed G3. The serving worker used one GPU on a four-GPU allocation. [Checked result](results/kvcr-g3-loaded-batch-invariant-272277.json) · [Raw offers and native counters](results/kvcr-g3-loaded-batch-invariant-272277-raw.tar.gz)

Jobs `272429` and `272431` repeat that six-round comparison at 32 and 192 requests/s. The low-rate holdout tests whether a latency improvement still recovers on-time responses when the worker has spare capacity. The higher-rate holdout tests whether recomputing competes with other requests for GPU time. Lean checks both on-time counts over the fixed offers and drain-inclusive goodput, so a shorter tail after the last offer alone cannot qualify as more on-time work. [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Both holdouts passed the exact-output and storage checks. All 2,160 responses from the three batch-invariant runs matched the corresponding output IDs at 96 requests/s. Every bypass arm recorded zero completed G3 reads.

| Offered requests/s | First-token p90 reduction in the two orders | On-time offers in the two orders |
| ---: | ---: | --- |
| 32 | 19.50 ms / 21.11 ms | 120 → 120 / 120 → 120 |
| 96 | 31.27 ms / 30.05 ms | 115 → 120 / 118 → 120 |
| 192 | 47.05 ms / 40.72 ms | 110 → 120 / 114 → 120 |

At 32 requests/s the lower latency left on-time goodput at the offered ceiling. At 192 requests/s the two stock controls differed by five on-time requests. The gains of ten and six both cleared that variation. Goodput over the fixed offer window rose from 44.0 and 45.6 to 48.0 on-time requests per allocated GPU-second. Including drain time, it rose **14.37%** and **19.69%**. The 192 requests/s holdout ran on a different Rubin node, so compare each treatment against its stock arm on that allocation. [32 requests/s](results/kvcr-g3-loaded-batch-invariant-32-272429.json) · [192 requests/s](results/kvcr-g3-loaded-batch-invariant-192-272431.json)

#### Excluding disk from lookup inside KVCR

The adapter experiment treats a disk result as a miss. A worker can have a disk copy and a peer hint for the same key. Stock KVCR returns the disk copy before considering a fresh hint, so a caller that rejects that result can recompute a prefix it could still fetch from the peer.

```mermaid
flowchart LR
    A["Key on disk and available on a peer"]
    A --> B["Adapter drops the disk result"]
    B --> C["Miss → recompute"]
    A --> D["KVCR lookup excludes disk"]
    D --> E["Eligible peer → reuse"]
```

The local KVCR candidate `d0033f5` adds an opt-in `query(..., allow_g3=False)` keyword. The policy skips the disk branch before source selection. Lean proves that excluding disk never selects disk and preserves every default decision that already selects another outcome for the same starting state. It generates 64 cases covering local hits and fills, disk residency, pending invalidation, fresh and previously selected hints, and expired hints. The fixture runs real KVCR lookup and hint handling with a controlled transport. In the one case where the adapter would hide an eligible peer, the candidate kept that choice. A peer choice persists for that request. If the hint then fails, delivering in the same scope fails without touching the destination. Discarding the hint lets a default lookup see disk again. An unscoped explicit disk request delivered the expected bytes after a veto. The KVCR unit suite passed 951 tests with one skipped. A serving comparison of the new API needs a workload with remote hints and disk residency. [KVCR patch](patches/kvcr-g3-query-admission.patch) · [Lean model](../DynamoVerification/KvcrG3QueryAdmission.lean) · [Observed cases](results/kvcr-g3-query-admission.json)

#### Carry the disk exclusion through vLLM delivery

A key can hit in DRAM during lookup and move to disk before vLLM submits the load. The local vLLM branch `6ea11be` sets `allow_g3_reads` once and passes the same choice to both KVCR calls. KVCR branch `b9f5e18` applies that choice when it selects the actual source for delivery. Default reads still use disk. Deposits can still spill to G3.

```mermaid
sequenceDiagram
    participant V as vLLM
    participant K as KVCR
    V->>K: Lookup with disk excluded
    K-->>V: Key is in DRAM
    Note over K: Capacity pressure moves the key to disk
    V->>K: Deliver with the same exclusion
    K-->>V: No eligible source, destination untouched
```

The local replay drove the actual vLLM methods and a real KVCR client over POSIX and UCX loopback. It verified exact bytes from disk in the default arm and from a valid peer in the opt-in arm. The post-lookup spill and an expired peer both returned a failed delivery without a disk read or a change to the destination. Lean checked four delivery cases and three constructor checks. The KVCR suite passed 951 tests with one skipped. The next serving comparison must verify how the full scheduler handles a failed late load. [KVCR delivery patch](patches/kvcr-g3-read-policy.patch) · [vLLM adapter patch](patches/vllm-kvcr-g3-read-policy.patch) · [Native replay](results/kvcr-vllm-g3-read-policy.json)

An independent replay found a boundary for the strict policy. With opportunistic lookup disabled, a local hit later spilled to disk and strict delivery reached a peer that had advertised a different key. The private candidate `653b961` checks the requested key before starting a peer delivery. In the matched replay, the base dispatched one ineligible peer load. The candidate dispatched zero, started no disk read, and left the destination untouched. Both versions still returned exact bytes from an eligible peer and from default disk restore. The mixed-key run verified the advertised key could load when opportunistic lookup was off and both keys could load when it was on. Lean checked the native POSIX read descriptors, peer dispatches and destinations. The full serving scheduler's response to the late failed load is still open. [Patch](patches/kvcr-g3-strict-peer-eligibility.patch) · [Checked result](results/kvcr-vllm-peer-eligibility.json) · [Raw replay](results/kvcr-vllm-peer-eligibility-raw.tar.gz)

Completed Rhea job `272593` used the real patched KVCR and vLLM sources in both arms. The connector flag changed at 192 requests/s on the Qwen3-0.6B workload. Lean checked 720 offer outputs, productive baseline reuse, and zero disk reads in both bypass arms. [Checked result](results/kvcr-g3-loaded-native-policy-272593.json) · [Raw run](results/kvcr-g3-loaded-native-policy-272593-raw.tar.gz)

| Pair, restore → bypass | Client p90 TTFT | Offers meeting both SLOs | On-time offers per allocated GPU-second |
| --- | ---: | ---: | ---: |
| Forward | 94.81 → 45.59 ms | 111 → 120 | 38.78 → 45.82 |
| Reverse | 108.00 → 44.15 ms | 98 → 120 | 33.17 → 45.85 |

The unchanged restore arms moved by 12 on-time offers, larger than the nine-offer delta in the forward comparison. The run reproduces the first-token direction with the native connector. It leaves the goodput gain inconclusive under the predeclared drift gate. A separate forced eviction with an active remote peer is needed to exercise the new peer boundary in full serving.

The peer claim projection screen tried reducing three Python passes to one. It checked 582 real UCX deliveries and 73.9 MB of exact bytes. The candidate's paired median p95 completion changed by −12.69%, within the wide −46.92% to +42.88% stock-to-stock range. Source-method median CPU rose from 317.6 to 351.8 µs. The campaign shelved the candidate. [Matched result](results/kvcr-peer-hit-projections.json) · [Raw pairs and replay](results/kvcr-peer-hit-projections-raw.tar.gz)

## When disk recovery hands back someone else's data

A KV cache index maps a key to a location such as disk slot zero. The slot can hold a different block after another process writes to it. The Guard preserves the index while its original process is gone. A replacement primary needs evidence that the slot still belongs to the original key.

```mermaid
sequenceDiagram
    participant P as Old primary
    participant G as Guard
    participant W as Second KVCR writer
    participant D as Same disk file
    participant R as Replacement
    P->>D: Save block A at slot zero
    P->>G: Journal key A at slot zero
    Note over P,G: Primary dies and Guard promotes
    W->>D: Overwrite slot zero with block X
    G->>R: Hand back key A at slot zero
    R->>D: Read slot zero
    D-->>R: Return block X
```

On the stock revision, the same 4,096-byte disk file kept its inode in both runs. With the intervening writer, the replacement reported success for the old key and returned all 4,096 foreign bytes. The host-resident key returned the same correct bytes in both runs. The experiment used real KVCR service processes, leases, promotion and replacement handback, with the upstream file-backed test transport. [Pinned test](kvcr_guard_disk_generation.py) · [Checked byte receipts](results/kvcr-guard-disk-generation.json)

Lean checks the original and foreign byte digests and the unchanged file identity in the two receipts. It also proves that missing or unequal file generations cannot authorize recovery under the modeled rule. [Lean model](../DynamoVerification/KvcrGuardDiskGeneration.lean)

The private fallback drops disk addresses after handback or graceful release and when loading an older snapshot. It keeps complete host copies and preserves refusal of a known hash collision. In six matched native runs, stock returned foreign bytes after all three intervening writes. The candidate safely missed on all six disk-only requests and left their destinations untouched. This also displaced three valid disk hits when the file was unchanged. All six replacement host reads and four Guard UCX reads were exact. Lean checked the bytes, persisted addresses, collision behavior and repeated takeover. The candidate suite passed 953 tests with one skipped. The fallback trades disk reuse for integrity until there is a verified generation protocol. Mixed-version rollout and remote inventory refresh still need qualification. [Candidate patch](patches/kvcr-guard-disk-fallback.patch) · [Checked result](results/kvcr-guard-disk-fallback.json) · [Native replay, logs and raw arms](results/kvcr-guard-disk-fallback-raw.tar.gz)

## When a short disk read leaves KVCR unable to shut down

The reader asked for 64 pages from a disposable file truncated to 12 pages. The kernel copied those 12 pages and left the destination's remaining 52 pages untouched. After the public failure, stock KVCR still held a native transfer and a claim on the disk slot, so shutdown refused to proceed. A caller also needs to know when it can safely reuse the destination buffer because an outstanding I/O operation can still write into it.

The private candidate recognizes a terminal backend error only after NIXL 1.5.0 Linux AIO accepts the read. It waits for native release before retiring the claim. In three matched replays, the candidate reported one failed entry, reused the destination for exact bytes with a different pattern and shut down cleanly. The mixed UCX and POSIX request preserved its successful host-memory result. A fourth targeted replay forced the first release attempt to fail. Lean verified one live handle, one live claim and zero public completions until release succeeded. [Patch](patches/kvcr-g3-posix-short-read.patch) · [Native reproducer](kvcr_posix_short_read.py) · [Lean verdict](results/kvcr-posix-short-read-cleanup.json) · [Raw arms and suite log](results/kvcr-posix-short-read-cleanup-raw.tar.gz)

The full KVCR unit suite passed 960 tests with one skipped. This repair qualifies for the pinned Linux AIO backend on x86. Other NIXL releases and storage backends still take the conservative path. The current Rubin serving runtime uses NIXL 1.5.2. Its Linux AIO implementation changed how it handles a partial completion, so we need a separate native fault qualification before enabling the repair there. [NIXL release source comparison](https://github.com/ai-dynamo/nixl/compare/v1.5.0...v1.5.2)

### KVCR read planning for uniform disk slots

The stock read planner reconstructs the disk slots for every piece in each key, then selects the requested pieces. With one disk slot per piece, the layer's position in the layout is already its position in the slot list. Lean proves this for any valid sequence of selected pieces, including a reordered sequence. KVCR still runs its existing matching logic for repeated or missing labels and retains the general planner when pieces occupy different numbers of slots. [Local candidate patch](patches/kvcr-g3-batched-slots.patch) · [Lean theorem](../DynamoVerification/KvcrG3Slots.lean)

The first version reused a loop for single-piece reads and was about 7% slower than the existing single-piece fast path in two runs. The revised candidate kept the single-piece path and applied direct indexing to the remaining uniform reads. Across ten matched pairs on each of two CPU cores, it cut native Python read-operation construction by **29.5%** for eight keys and 15 layers, **21–22%** for 31 keys and 64 layers, and **62%** for a two-layer reordered read from a 64-layer layout. The single-piece control moved **+0.05%** on both cores. Stock-versus-stock medians stayed within 0.23%. The captured descriptor sequences were identical across six shapes. Public-API checks compared bytes and drained the claims with KVCR's test backend. The KVCR unit suite passed 951 tests with one skipped. This timing covers the CPU planner through operation construction. [Checked CPU results](results/kvcr-g3-batched-slots.json) · [Raw timings](results/kvcr-g3-batched-slots-raw.json.gz)

The native follow-up sends requests for 15 named layers from eight keys, with 64 layers stored per key on a WD_BLACK SN850X. The same candidate ran against its single-piece parent, with balanced same-build and stock/candidate pairs. The experiment verified every byte through the public `KVCR.deliver` completion and reconciled **8,704** deliveries with **4.28 GB** of physical reads. With eight deliveries in flight, paired completion p50 improved **10.8%, 11.7%, and 12.7%**. Verified throughput improved **8.6%, 10.6%, and 11.2%**. The repeats moved the CPU and one also shuffled disk slots. At one delivery in flight, paired p50 moved **−0.5% and −1.4%**, within the variation seen across same-build controls. At depth eight, p95 moved in both directions. A serving test needs an engine workload that issues these multi-piece reads at a comparable depth. [Checked NVMe result](results/kvcr-g3-batched-nvme.json) · [Raw ledgers](results/kvcr-g3-batched-nvme-ledgers.jsonl.gz)

```sh
<kvcr-venv>/bin/python -B experiments/kvcr_g3_sparse_screen.py <stock> <g3-candidate> \
  --cpu 14 --comparison AB --output /tmp/kvcr-g3-ab.json
UCX_TLS=self,tcp UCX_NET_DEVICES=lo <kvcr-venv>/bin/python -B \
  experiments/kvcr_g3_posix_smoke.py <g3-candidate> /tmp/kvcr-g3-posix.json
UCX_TLS=self,tcp UCX_NET_DEVICES=lo <kvcr-venv>/bin/python -B \
  experiments/kvcr_g3_nvme.py <stock> <g3-candidate> \
  --storage-root <ext4-nvme-scratch> --cpus 14 15 16 --output /tmp/kvcr-g3-nvme.json
```

### Joining adjacent POSIX reads

When KVCR registers pools with unequal block sizes, a large block can occupy many disk slots. If those slots are consecutive in one file, one read can fill the same continuous destination as a sequence of smaller reads. The candidate `7391155` joins each such piece on the POSIX host-memory path and retains the existing claim, completion, and deadline handling. Lean proves that combining adjacent source and destination spans preserves the ordered slot mapping. The checker expands the actual NIXL descriptors and compares them with the fixture layout.

```mermaid
flowchart LR
    D["One file · adjacent disk slots"]
    D -->|"Stock · one read per slot"| S["Same destination bytes"]
    D -->|"Candidate · one read for the span"| S
```

| Public delivery | Stock p50 | Candidate p50 | Median paired change |
| --- | ---: | ---: | ---: |
| Four dense disk keys, first run | 5.93 ms | 1.32 ms | −77.69% |
| Four dense disk keys, repeat | 6.09 ms | 1.32 ms | −78.30% |
| Four dense disk keys and one DRAM key | 6.08 ms | 1.36 ms | −77.52% |

The x86 tests used one delivery in flight on a WD_BLACK SN850X. Each disk key contained one 64-slot piece and one one-slot piece. The native disk descriptors fell from 260 to 8. The mixed case copied its DRAM key through real UCX loopback and verified every key and byte. Lean accepted 5,120 disk-only and 640 mixed deliveries for the one-file candidate. [Single-file patch](patches/kvcr-g3-posix-coalesce.patch) · [Lean checker](../DynamoVerification/KvcrPosixCoalesce.lean) · [Disk-only receipt](results/kvcr-g3-posix-coalesce-one-file.json) · [Mixed receipt](results/kvcr-g3-posix-coalesce-mixed.json)

The first version added work to the striped path and its paired p50 increased 8.81% and 17.97%. The one-file version checks file count before scanning slots. Its striped p50 moved +2.27% and −2.35%, with larger swings in stock-only controls. Fragmented and one-slot cases showed no reproducible gain. An injected short file read left an unresolved native transfer and disk claim in both implementations. The existing Rubin vLLM workload uses a single pool size, so the next hardware comparison needs a real adapter with unequal pool sizes and measured dense disk placement. [Initial striped comparison](results/kvcr-g3-posix-coalesce-experimental.json) · [Short-read fault receipt](results/kvcr-posix-short-read.json)

#### SGLang HiCache trailing checkpoints

SGLang can require several recent pages of sliding-window state before it resumes from a cached prefix. The pinned HiCache adapter counts DRAM hits in that window. The native replay made KVCR spill one checkpoint to disk and retain the next in DRAM. Stock HiCache returned no usable boundary. The branch `11c8edb` also accepts committed local disk state and returned boundaries 1 and 2. With a missing middle checkpoint or a peer hint for that checkpoint, the branch returned boundaries 1 and 3. Lean checks the observed tiers and independently evaluates each trailing window.

Using the same HiCache delivery path and two unequal host pool sizes, KVCR submitted **five disk descriptors** before coalescing and **two** after. Both read **20,480 bytes**, returned exact destination bytes, and drained both claims. The replay injects a native POSIX-backed KVCR client under the pinned SGLang methods. Full model serving requires a validated HiCache disk configuration and real host-pool registration alignment on the target machine. [SGLang patch](patches/sglang-kvcr-hicache-g3-checkpoints.patch) · [Native crossover](results/kvcr-hicache-g3-checkpoints.json) · [Lean replay](../DynamoVerification/KvcrHiCacheCheckpoint.lean)

### Single-descriptor G2 deposits

A separate prototype avoided generic indexing for a transfer containing just one descriptor. The helper itself used 23.6% less time. In six native public-API pairs, completion p50 for a 4 KiB deposit changed +0.07%, within the +0.10% change seen across stock controls. Both arms verified every returned buffer. The candidate stays shelved because the gain was too small to distinguish at the public API. [Raw paired timings](results/kvcr-g2-single-descriptor-native.json.gz)

## Waking the recovery Guard

While a primary holds the pool, the standby Guard usually waits up to one millisecond before looking for new journal records. The writer can finish a record just after the Guard starts this wait. An `eventfd` is a Linux counter that a writer can increment after it commits a record. The counter remains readable until the Guard drains it, including when the writer signals just before the Guard enters the wait. Multiple signals can accumulate in one counter read. The shared journal cursor still determines which records are committed.

```mermaid
sequenceDiagram
    participant W as Primary writer
    participant J as Shared journal
    participant E as Linux eventfd
    participant G as Recovery Guard
    W->>J: Publish the complete record
    W->>E: Increment the counter
    E-->>G: Wake immediately or stay readable
    G->>E: Read and clear the counter
    G->>J: Check and apply committed records
    Note over J,G: A timeout also checks the journal if the signal is lost
```

We first tested a smaller [production-code patch](patches/kvcr-guard-short-wait.patch) that polls sooner after a partial drain. Clustered p95 improved **7.25%**, below the **20%** gate, and isolated p95 increased **2.73%**. The candidate stays on its experimental branch. All 80 KVCR Guard, journal, protocol, and integration tests passed on that branch.

The [eventfd fixture](kvcr_guard_poll.py) uses two CPU-pinned processes, actual shared KVCR journal mappings, the production Guard command loop, and its recovery mirror. It signals after every publication and keeps the existing one-millisecond timeout as fallback. The fixture changes the wait primitive and runs without control commands or a live lease. Both runs used the same KVCR revision with six alternating pairs per workload and a stock-versus-stock control. All **64,512 records** across those two runs and their controls were applied exactly once in order, with matching decoded records and drained cursors.

| Arrival pattern | Primary p95 | Repeat p95 | Median paired change across both runs |
| --- | ---: | ---: | ---: |
| Isolated records | 1.056 → 0.127 ms | 1.045 → 0.363 ms | −88.15%, −64.67% |
| Trains of 12 | 1.052 → 0.075 ms | 1.046 → 0.076 ms | −92.95%, −92.73% |
| Bursts of 64 | 1.205 → 1.010 ms | 1.230 → 1.000 ms | −17.07%, −35.70% |

The timer covers entry to `RecoveryJournal.publish` through application to the Guard's mirror. The paired p95 percentages are the median of changes within each pair. Isolated stock-control p95 moved −6.65% and −4.21%. Bursts had wider variation. Producer wall times were noisy in the stock control, so a sustained matched run must establish syscall cost and throughput before considering a default change. [Recorded pairs and raw ledger digest](results/kvcr-guard-wake-screen.json)

**What Lean contributed.** Lean generated nine schedules and checked real cursor, counter, record-application, and timeout observations. In the problematic schedule, the writer remembers an older consumed cursor, the Guard drains the last record, and the writer commits the next one. A policy that signals only when its remembered cursor says the journal was empty skips that signal. The Guard's notification-only probe blocks even though the journal has a committed record. The same replay showed that timeout polling recovered a commit whose notification was deliberately lost, coalesced signals applied each record once, and a stale signal after a quiescent reset could not make the old record reappear. [Lean oracle](../DynamoVerification/GeneratedKvcrGuardWake.lean) · [Native replay](generated_kvcr_guard_wake.py) · [Raw case captures](results/generated-kvcr-guard-wake.json)

The production protocol still needs a way to hand the descriptor to a compatible writer, service control commands alongside journal events, and retire the descriptor with the correct lease. The next experiment should measure writer thread CPU per published record and exercise real release, peer progress, and promotion while commands and notifications compete.

```sh
<kvcr-venv>/bin/python -B -m experiments.kvcr_guard_poll <stock> <stock> \
  --eventfd --cpus 14 15 --pairs 6
<kvcr-venv>/bin/python -B -m experiments.generated_kvcr_guard_wake \
  --kvcr-source <stock> --output /tmp/kvcr-wake-captures.json
```

## Next experiments

| Experiment | What Dyno-Lean checks | What we measure |
| --- | --- | --- |
| G2 deposit | A single piece takes the first slot in its own pool and retains its full label. The pinned vLLM store fixture also checks FIFO eviction and exact bytes when the pool stays full. | Compare the allocator candidate against its claim-safe parent on Rubin at matched offered load. The real serving calibration has qualified full-pool eviction. |
| Returning-turn restore | A request restores the correct prefix from the current owner and writes only to its own destination. Delayed completions cannot commit after fallback. | With a warm prefix and a fixed offered trace, measure first-token latency, qualified goodput, bytes restored, and GPU time spent recomputing. Vary the cache pressure and prefix length to find where restoring stops paying off. |
| Guard index adoption | Repeated layout validation can reuse a result only for the same complete ordered layout. Each recovered key must still validate its own slot IDs and claim its own slots. | Profile the remaining index adoption cost after the unique-hash holdout. A ≥5% paired improvement on a caught-up Guard is the bar for a recovery-latency claim. |
| Dynamo serving failover | A guard promotes exactly the fully committed cache index. Kill the producer during a frame and reject truncated or old records. | Recovery duration, recovered blocks, and how many requests resume without a cold prefill. |
| Guard wakeup | The journal remains authoritative across a missed signal, a stale count, and reset. The next production replay must check command priority and per-lease descriptor cleanup. | The local fixture shows lower publish-to-mirror delay. Measure sustained publisher CPU and command, death, and promotion tails with production descriptor handoff. |
| Peer source lookup | A named part must use its own slot. A single named lookup into repeated labels stays ambiguous, and a mixed hit/miss batch obeys the existing claim rules. | Attribute the local TCP tail to source claim, transport progress, and completion separately. Require ≥5% lower paired p95 on the target workload before a serving trial. |
| G3 sparse reads | Selecting a stored piece must preserve its file, slot, offset, byte count, and requested order. Repeated and missing labels must follow existing fallback rules. A concurrent delivery owns its destination until its bytes are verified. | Qualify an engine adapter that exposes first-layer readiness, then compare TTFT, inter-token time, and goodput. The SSD comparison covers up to 64 simultaneous public deliveries. |
| Peer KV fetch versus recompute | A request uses KV only once the transfer has committed to its own attempt. A retry cannot claim an earlier attempt's blocks. | Tail TTFT and qualified goodput under short and long prefixes, with cache hit rate and actual bytes restored recorded for both arms. |

### Waking the KVCR transfer thread

KVCR uses a dedicated thread to move cache blocks. New local requests write to a wake pipe, and new peer messages reach a ZeroMQ socket. When an existing transfer is pending and a poll makes no progress, stock KVCR sleeps for 1 ms without listening to either source. The [candidate](patches/kvcr-active-progress-wake.patch) uses the existing wake-aware wait in that branch with the same 1 ms timeout. Native completions that send no notification still get a poll after the timeout.

```mermaid
sequenceDiagram
    participant A as Request A
    participant P as KVCR progress thread
    participant B as Request B
    A->>P: Start cache transfer
    Note over P: Native transfer is still pending
    B->>P: Enqueue a new request and signal the pipe
    Note over P: Stock waits for its sleep to end. Candidate can wake on the signal.
    P->>P: Read new work and poll pending transfers
```

[Lean](../DynamoVerification/KvcrActiveWake.lean) generates seven schedules, including a wake before the wait, a new request or peer message during it, an unsignaled completion, stale and coalesced notifications, and shutdown. The native replay drives the real progress loop. The timing arm instead runs two KVCR agents and real NIXL UCX over loopback. It poisons independent output buffers, requires one native peer transfer per offer, and checks all returned bytes. The 7 MiB row matches the Rubin Qwen fixture's cache block size. A separate witness counts subsequent offers that arrived during an active wait. We require a repeatable reduction of at least 5% in later-request p95 beyond same-build variation, with no regression in the isolated control or material progress CPU increase, before advancing. [Native benchmark](kvcr_active_wake_native.py)

Each crossover has six alternating pairs and six stock-versus-stock pairs. Every offer reads four 7 MiB rows from its peer. The probe runs one isolated offer per wave or four staggered offers with separate destination buffers. The primary and repeat use different groups of three CPU cores. The benchmark verified 2,880 timed deliveries and observed 846 of 864 later witness offers during active waits.

| Local NIXL UCX comparison | Median later-offer p95, hint to completion | Median paired p95 change | Stock-to-stock change | Progress-thread CPU change |
| --- | ---: | ---: | ---: | ---: |
| Primary | 47.67 → 52.92 ms | +14.27% | +13.10% | +0.96% |
| Different cores | 51.18 → 49.70 ms | −2.17% | +9.27% | +1.94% |

The candidate stays on its private branch. The p95 direction changed between runs and the stock controls varied more than the measured improvement. The timer starts before the hint and ends when the caller sees completion. Both peers use the same revision. The witness measures arrival during a target wait. An additional trace would need to identify which signal interrupted which thread before attributing any timing change to a wakeup. The hardware-supported sparse G3 candidate remains a stronger next target. [Native timings](results/kvcr-active-wake-native.json.gz)

```sh
python3 -B -m experiments.kvcr_active_wake_replay --stock-source <stock> \
  --candidate-source <candidate> --python <kvcr-venv>/bin/python \
  --output /tmp/kvcr-wake-replay.json
<kvcr-venv>/bin/python -B -m experiments.kvcr_active_wake_native <stock> <candidate> \
  --cpus 17 18 19 --rows 4 --waves 12 --pairs 6 --output /tmp/kvcr-wake-primary.json
```

## G2 slots for one-piece deposits

G2 is KVCR's host-memory tier. Each pool keeps a queue of empty slots. A deposit such as `swa:l1` needs the next slot in `swa`, while a deposit that spans several pools must check that every pool can satisfy its share before taking any slots. [Public KVCR baseline](https://github.com/ai-dynamo/kvcr/tree/4efd043359cfa6971125f105cb4a8604c7a28479)

```mermaid
flowchart LR
    D[Deposit names a set of pieces] --> C{One piece with a free slot in its pool?}
    C -->|Yes| F[Take the first slot and keep the piece label]
    C -->|Other cases| P[Check the needed slots and run eviction if required]
    F --> N[NIXL copies the bytes]
    P --> N
```

The [candidate](patches/kvcr-g2-single-slot.patch) skips multi-pool accounting for the first case. [Lean's allocation model](../DynamoVerification/KvcrG2Allocation.lean) proves that the direct pop returns the same label, slot, and remaining FIFO queues as the general free-slot model. It generates 126 cases per arm covering bare and named pieces, different queue contents, empty and mixed layouts, and a pending capacity operation. Both native implementations matched those cases. Stock and candidate also passed all 201 focused KVCR tests per arm, including capacity eviction.

The [runner](kvcr_g2_single_slot.py) measured the caller's CPU from entry to return of public `KVCR.deposit`, and wall time from entry to observing completion. Each trial used six timed batches of 128 new keys after two warmup batches. Both eight-pair crossovers alternated arm order and included separate stock-versus-stock controls. NIXL UCX copied 4 KiB per piece. The runner checked all results, expected bytes in FIFO slot order, and untouched memory in the unused pool. This covered **196,608 deposits and 1 GiB** of checked data across both comparisons and their controls. [Summary](results/kvcr-g2-single-slot.json) · [Raw captures and timings](results/kvcr-g2-single-slot-raw.json.gz)

| Deposit shape | Caller CPU per key, paired change | Completion wall time, paired change |
| --- | ---: | ---: |
| One bare piece | −25.84%, −25.40% | −8.85%, −10.33% |
| One named piece | −25.17%, −24.61% | −8.50%, −9.47% |
| Two pieces in distinct pools | +2.86%, +2.92% | −2.45%, +1.47% |

One bare piece went from **4.69 to 3.50 µs of caller CPU per key** in the first crossover. All 16 candidate pairs used less caller CPU for both one-piece shapes. The largest median caller-CPU drift in the one-piece stock controls was 0.93%. The mixed-pool increase repeated, so the patch stays on its campaign branch. The timed fixture uses free slots throughout. An engine comparison needs both the real admission mix and measurements after pools reach steady occupancy.

### vLLM store with free slots and steady eviction

The vLLM v0.35.0 adapter emits one unnamed piece for each stored block. The pinned SGLang Direct Linker instead forwards the list of pieces built by its cache layout, so a multi-piece page takes the general allocation path. [vLLM store adapter](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/kvcr/manager.py#L538-L557) · [SGLang offload preparation](https://github.com/linhu-nv/sglang/blob/b671a0a1e306e9da44313dccf36a458ccd304ded/python/sglang/srt/mem_cache/storage/kvcr/kvcr_direct_linker.py#L918-L961)

The [vLLM store fixture](kvcr_vllm_deposit_pressure.py) runs the public release's digest-pinned `submit_store` and completion methods against real KVCR and NIXL UCX loopback. It supplies synthetic vLLM jobs and a FIFO policy. Each batch deposits 16 distinct 64 KiB blocks. The headroom arm has space for all 192 blocks. The eviction arm has 32 slots, fills them in the two warmup batches, then evicts one old block for every new block. Each crossover uses eight alternating stock/candidate pairs and eight stock-versus-stock pairs. The repeat uses different cores. Timed runs disable the allocation observer. A separate run records every selected slot and evicted key for Lean. [Summary and source digests](results/kvcr-vllm-deposit-pressure.json) · [Raw timings and witnesses](results/kvcr-vllm-deposit-pressure-raw.json.gz)

| Pool at store submission | Paired caller CPU change | Paired completion wall-time change |
| --- | ---: | ---: |
| Free slots | −22.68%, −26.17% | −4.88%, −5.89% |
| Steady FIFO eviction | +1.06%, +0.83% | −2.18%, −0.46% |

Caller CPU fell in all 16 candidate pairs with free slots. With eviction it stayed near stock control drift, and completion improved in only five of eight pairs on each set of cores. Both implementations returned the correct completions and exact bytes across 24,576 deposits in the timing trials and warmups. Lean separately checked 1,536 slot allocations and 640 FIFO evictions across the four observed arms. The result isolates the store adapter on a CPU host. The rate of free-slot stores under a serving workload is still unknown.

A [separate follow-up patch](patches/kvcr-g2-rejected-pool-name-reuse.patch) reused parsed pool names in the general path. Mixed-pool caller CPU increased 4.99% and 3.21%, compared with stock drift of +0.15% and −0.04%. Lean still accepted its allocation cases. The patch remains shelved because its timings failed the mixed-pool check.

### A policy callback can invalidate a pending eviction

A successful public `fetch` gives the caller a reference to a slot and a claim that protects its bytes until release. KVCR's policy hooks can call back into KVCR on the same thread. Stock selected a victim, ran the hook, and then trusted the original selection even when the hook had just fetched that victim.

```mermaid
sequenceDiagram
    participant A as G2 allocator
    participant P as Eviction policy
    participant F as Public KVCR fetch
    A->>P: Ask whether key A can be evicted
    P->>F: Fetch key A while deciding
    F-->>P: Return a live claim on A's slot
    P-->>A: Drop decision
    Note over A: Stock overwrites A's slot<br/>Candidate sees the new claim and leaves A in place
```

The [native replay](kvcr_eviction_claim.py) used public policy hooks and actual NIXL bytes. Stock overwrote the claimed slot and rejected its release in all four cases. The [candidate](patches/kvcr-g2-eviction-claim.patch) rechecks victims after decisions and before committing, detaches the entire chosen group before removal hooks, and reserves the incoming slots before those hooks can reenter. Lean checked when the incoming deposit must fail, when another victim permits it to succeed, when a removal hook must see a miss, and when retry succeeds after release. Each expected outcome fixes the observed bytes and cache residency. The full local KVCR unit suite passed with 951 successes and one skip on this candidate. [Claim receipt](results/kvcr-eviction-claim.json) · [Lean checker](../DynamoVerification/KvcrG2Allocation.lean)

The correctness candidate added **10.30% and 8.29%** caller CPU in two eight-pair steady-eviction crossovers. Headroom caller CPU moved −0.17% and +1.32%. The stock caller-CPU controls under eviction moved +0.57% and −0.66%. A [follow-up](patches/kvcr-g2-eviction-claim-recheck.patch) skips the final owner-thread recheck when no policy callback ran after selection. It passed the same four native cases and still cost **7.15% and 7.56%** caller CPU at steady eviction, against stock control moves of +0.04% and +0.80%. Both patches stay on private campaign branches. A separate [pool shortage bookkeeping candidate](patches/kvcr-g2-rejected-eviction-refresh.patch) moved eviction caller CPU −0.50% and +0.08% and missed the performance gate. [Raw paired timings](results/kvcr-eviction-claim-raw-timings.json.gz)

### Reusing policy metadata for local DRAM

KVCR calls its policy with a snapshot of a block’s residency and access history. When a block lives only in local DRAM or has yet to be placed, the [metadata candidate](patches/kvcr-g2-eviction-claim-metadata.patch) reuses the corresponding immutable tier set. Framework-held and disk-backed combinations still build the set from the current record. Lean proves that the common cases return the same tier labels. The native replay mutates a single record through all eight residency combinations, checks its policy-visible fields against Lean, and runs all four claim-lifetime regressions on the combined branch. The complete KVCR unit run passed 951 tests with one skipped. [Metadata and claim witnesses](results/kvcr-tier-metadata.json)

| Steady-eviction baseline | Paired caller CPU change | Paired completion wall-time change |
| --- | ---: | ---: |
| Previous claim fix | −2.73%, −0.99% | −1.97%, +7.54% |
| Upstream KVCR | +7.28%, +4.75% | +0.82%, +1.28% |

Both baselines had eight alternating pairs per core assignment and a separate same-build control. The caller CPU change against the previous fix was smaller on the repeat, where the same-build control moved +1.38%. Completion results do not support a speedup. The combined candidate still costs more caller CPU than upstream in the full-pool fixture. [Raw timing pairs](results/kvcr-tier-metadata-raw.json.gz)

### Less allocation bookkeeping for a one-piece request

A cache deposit asks for space to put bytes. If a request names just `swa:l1`, it needs one slot in the `swa` pool. The previous allocator counted a whole layout even for that one piece. The [candidate](patches/kvcr-g2-single-pool-demand.patch) records the demand directly. It takes the first free slot when one exists. At full occupancy it uses the existing victim and claim checks. It also builds the set of pools still short in one loop after each policy callback. A callback can change free slots in a different pool, so the loop still checks every requested pool.

```mermaid
flowchart LR
    D[Deposit a single cache piece] --> P[One slot in the piece's pool]
    P --> S{Slot free?}
    S -->|Yes| A[Take the first free slot]
    S -->|No| V[Ask the eviction policy about a victim]
    V --> R[Recompute the shortage using current free slots]
    R --> C[Verify the victim has no active claim before reusing its slots]
```

Lean proves that counting a singleton layout yields one slot in the named pool and zero in every other pool. It also proves that the simple refresh loop lists the same deficient pools as the full filter, using the free counts after the callback. Separately, the native runners record the actual selected slots and evictions and check the copied bytes. Lean accepted **3,072 allocation observations and 1,280 FIFO evictions**. The candidate also preserved all four public callback claim schedules that fail on upstream. Both shape comparisons matched 126 Lean-generated layout and capacity cases per arm. [Lean model](../DynamoVerification/KvcrG2Allocation.lean) · [Checked receipt](results/kvcr-g2-single-pool-demand.json)

| Full-pool baseline | Paired caller CPU change | Paired local completion change |
| --- | ---: | ---: |
| Upstream KVCR `4efd043` | −10.47%, −10.36% | −7.59%, −7.02% |
| Previous claim-safe build `8e8fb55` | −14.75%, −13.74% | −8.85%, +7.23% |

Each figure uses eight alternating pairs. Caller CPU fell in all 32 candidate pairs. Against upstream, the first crossover went from **18.55 to 16.61 µs per stored key**. Same-build CPU controls for full occupancy stayed within 0.61%. The pinned vLLM adapter submits synthetic batches of 16 distinct 64 KiB keys, and actual NIXL UCX moves and verifies the bytes on one x86 host. Against upstream, submission CPU with free slots fell 25.83% and 24.21%.

The free-slot mixed-pool holdout showed **+2.38% and +0.88%** caller CPU and **+13.61% and −1.46%** local completion time against the prior fix. These two runs leave mixed-pool completion open. The full KVCR unit suite finished with 951 passed and one skipped on an unrestricted repeat. The initial run pinned to three cores failed a Guard service restart test that passed on the repeat. [Raw timings, controls, and native observations](results/kvcr-g2-single-pool-demand-raw.json.gz)

### Sustained pressure across both DRAM pools

The follow-up fills two 256-slot pools before timing public `KVCR.deposit` batches. Each new mixed key stores one 4 KiB piece in `swa` and another in `full`. A correct eviction retires the same old key from both pools and reuses its two slots for the new key. Two single-pool shapes check that a busy pool leaves the other one untouched. Both crossovers compared against the prior claim-safe build `8e8fb55` with eight alternating pairs and eight same-build control pairs each.

| Full-pool deposit shape | Paired caller CPU change | Paired local completion change |
| --- | ---: | ---: |
| One bare piece | −16.29%, −15.51% | −9.51%, −9.41% |
| One named piece | −16.49%, −15.50% | −13.20%, −11.20% |
| Two pieces in distinct pools | −5.51%, −5.58% | −2.11%, −4.34% |

Mixed-pool caller CPU fell in all 16 candidate pairs. The first crossover went from **19.04 to 18.05 µs per key**, and same-build CPU drift was below 0.45%. The same-build completion controls moved −1.81% and −7.64%, leaving the mixed-pool completion effect unresolved. This result justifies carrying the patch into an engine crossover to test whether the CPU savings carry through to serving.

Each native trial checked the exact bytes at the expected storage offsets after every batch and looked for misses on the FIFO victims. Separate untimed captures record free slots in both pools, the chosen output slots, and the evicted key. Lean checked **12,288 allocations and 9,216 evictions** across the two core assignments and rejected a wrong slot in the second pool, a stale victim, and an unexpected change in the unused pool. The timed comparisons and controls verified **196,608 deposits and 1 GiB** of data, including warmup. [Mixed-pressure receipt](results/kvcr-g2-mixed-pressure.json) · [Raw paired timings and Lean observations](results/kvcr-g2-mixed-pressure-raw.json.gz)

```sh
<kvcr-venv>/bin/python -B -m experiments.kvcr_g2_single_slot <prior-fix> <candidate> \
  --baseline-revision 8e8fb55e40406de016b1e4333327d210a5ecf46b \
  --cpus 13 14 --pairs 8 --steady-eviction --output /tmp/kvcr-mixed-primary.json
```

### Rubin serving runtime preflight

Rhea job `268790` imports the ARM64 vLLM 0.35.0 release pinned by the KVCR quickstart. It retries job `268753`, which downloaded the layers and was killed by its 64 GiB Slurm memory limit during squashfs creation. The retry caps squashfs memory at 16 GiB, uses four import processors, and requests 256 GiB from Slurm. The vLLM image and all five wheels have the same digests as the first run. The three KVCR wheels share the same Dynamo nightly, NIXL version, and vLLM adapter. Comparing the prior claim fix against the final build isolates the allocator change. [Retry input hashes](results/kvcr-serving-arm64-packet.json) · [Runtime probe](ops/kvcr-serving-arm64/probe.py)

The job imports the worker entry point and runs a small CUDA operation for each wheel. Rhea allocates one exclusive node and the probe uses its first visible GPU. A passing result qualifies the runtime for a serving run. The later serving comparison needs a workload that distinguishes spare G2 capacity from steady eviction, with the offered request ledger, actual G2 fills and evictions, and goodput measured in both arms. [Slurm launcher](ops/kvcr-serving-arm64/preflight.sbatch) · [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/)

Slurm completed `268790` in **5 minutes 34 seconds**. All three builds imported the pinned worker, adapter, and exact source files, and each completed a CUDA operation on Vera Rubin NVL72. The dependency installation reported resolver warnings for LMCache and botocore dependencies. The import and CUDA checks cover the intended stack, and the separate serving calibration exercises model load and the engine path. [Checked CUDA and import receipt](results/kvcr-serving-arm64-preflight-268790.json)

### Checking that a serving workload reaches G2 eviction

A full cache gauge can tell us that slots are occupied. It cannot tell us whether a steady stream of new requests forced the cache to replace any existing entries. The calibration replays KVCR's own `KVCR_KEY_HISTORY` records from one worker and compares the reconstructed resident set size with native occupancy snapshots after warmup and after all measured stores finish. In the sustained-eviction case, the pool must be full at both snapshots and the measured window must evict at least as many keys as it has slots. In the headroom case, the measured window starts with spare slots and sees zero evictions.

Lean accepted two local captures for each setting across upstream and candidate. Both builds admitted 160 measured keys in each setting. Each full-pool capture recorded 160 `capacity_eviction` removals, and each headroom capture recorded zero. Lean rejected a missing event, a victim that was never resident, and a final gauge inconsistent with the history. These are native NIXL loopback transfers through the pinned vLLM adapter methods with synthetic jobs. The same gate needs a separate calibration on the actual serving workload. Use detailed key-history logging for that calibration ahead of the timed comparison, since it hashes keys and writes records on the path being measured. [Checked calibration](results/kvcr-serving-pressure-qualification.json) · [Compressed native witnesses](results/kvcr-serving-pressure-qualification-raw.json.gz)

The first serving job, `268868`, stopped during engine startup because the image assembler rejected Triton's native `sm_107a` target. Job `269039` successfully used the public CUDA 13.4.3 ARM64 assembler for a standalone kernel. vLLM still invoked the image's `/usr/local/cuda/bin/ptxas` when it booted. Retry `269091` mounts the pinned executable at that path and verifies the mount by its bytes. It compiles an `sm_107a` kernel and runs a Triton kernel on the allocated GPU before startup. The runner and collector keep both checks distinct from the serving workload evidence. [NVIDIA CUDA redistribution manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.4.3.json) · [Calibration launcher](ops/kvcr-serving-arm64/calibrate.sbatch)

The Triton probe on `269091` exposed a second compiler selection. The installed Triton backend uses `ptxas-blackwell` for GPU architectures at or above 100. Job `269113` mounts the pinned assembler at both locations, sets both Triton path settings, and checks the resolved compiler hash after importing Dynamo and FlashInfer. It uses the same vLLM image and checkpoint. [Triton compiler configuration](https://nvidia.github.io/CompileIQ/stable/triton_example.html)

Job `269113` compiled and ran the native Triton kernel and verified all 32 GPU return values. The worker loaded the model and then stopped at a different line in FlashInfer, where the image did not have the required TRTLLM-GEN context kernel for its attention layout. Job `269227` uses `TRITON_ATTN` in both cache profiles and records the worker's selected backend. This run qualifies cache pressure with Triton attention. [Checked compiler and GPU probe](results/kvcr-rubin-triton-269113.json) · [vLLM attention backend documentation](https://docs.vllm.ai/en/stable/design/attention_backends/)

Job `269227` completed 20 real Dynamo warmup requests on Rubin. Native KVCR reported **90 unique ready keys**, and its single-worker metric file reported **90 allocated slots, 934 free slots, and zero in-flight operations**. The merged HTTP metrics endpoint returned duplicate `in_flight_ops` samples and stopped the calibration before the measured phase. Retry `269310` reads the isolated worker's Prometheus multiprocess registry and saves that exposition at each checkpoint. The parser recovered the expected counts from the retained native gauge file. [Warmup and metric evidence](results/kvcr-engine-warmup-269227.json)

The calibration runs the stock Dynamo and vLLM serving stack using the quickstart's public Qwen3-0.6B checkpoint at revision `c1899de289a04d12100db370d81485cdf75e47ca`. This small model qualifies the runtime and cache path. The launcher restarts the server between 1,024-slot and 32-slot G2 profiles and issues 20 warmup and 32 measured requests per profile. The checker joins hashed outputs and prompts, the metrics from the current worker, and the native hash history. Each profile must pass the corresponding Lean occupancy and eviction gate before the backend code comparison. [Live status](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/)

Job `269310` passed both profiles on Vera Rubin. The two runs returned matching output and prompt ledgers for all 52 offers in each profile. The worker recorded the following G2 events during the measured window. [Checked result](results/kvcr-engine-calibration-269310.json) · [Native logs and metric scrapes](results/kvcr-engine-calibration-269310-raw.tar.gz)

| G2 slots | Occupied at start → end | Admissions | Capacity evictions |
| ---: | ---: | ---: | ---: |
| 1,024 | 90 → 234 | 144 | 0 |
| 32 | 32 → 32 | 162 | 162 |

### Matched serving comparison on Rubin

Rhea jobs `269436` and `269437` compare the claim-safe parent `8e8fb55` with the allocator candidate `ed176a9`. They run opposite arm orders on separate allocations. The first job starts with two parent runs to measure same-build variation. Each round starts fresh, fills 32 G2 slots, and sends 256 fixed offers at 32 requests/s. It uses the calibrated Dynamo and vLLM stack with the same Qwen3-0.6B checkpoint. Key-history logging is off for timing. The timed runs still record native cache occupancy and write volume to detect a change in the work each variant performs. [Launcher](ops/kvcr-serving-arm64/calibrate.sbatch) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/)

The collector matches the request and ordered output-token digests across all rounds. Lean checks that every scheduled offer completes with the required token count and tallies requests that deliver a first token within 500 ms and finish within 1 second. The report includes p90 first-token and completion times and SLO-qualified requests per allocated GPU-second. The run uses one GPU of a four-GPU allocation. This controlled allocator experiment precedes an AgentX or AgentPerf v2 workload.

Both crossovers finished. Every round recorded **3,070 G2 fills and 22,533,898,240 bytes written** in the measured window. All **2,560 offers** met both latency limits. The request bytes and the ordered output-token IDs matched across both allocations.

| Comparison | First-token p90 change | Completion p90 change | Qualified goodput change |
| --- | ---: | ---: | ---: |
| Parent to candidate, ABBA `269436` | +0.04% | −0.28% | −0.03% |
| Parent to candidate, BAAB `269437` | +0.41% | +0.53% | −0.001% |
| Same parent build on `269436` | +2.91% | +2.84% | +0.002% |

Latency changes are smaller than the measured same-build drift, and qualified goodput stayed about 8.01 requests per allocated GPU-second. The allocator's measured CPU savings remain a component result. At this load both builds meet the targets for every offer, so the experiment leaves the maximum sustainable load open. The returning-turn experiment targets a different cost by measuring when a cache restore saves enough prefill to improve first-token latency. [ABBA receipt](results/kvcr-engine-timed-269436.json) · [ABBA raw runs](results/kvcr-engine-timed-269436-raw.tar.gz) · [BAAB receipt](results/kvcr-engine-timed-269437.json) · [BAAB raw runs](results/kvcr-engine-timed-269437-raw.tar.gz)

### Does restoring a returning prefix save time?

Rhea job `269606` uses the already-qualified Dynamo and vLLM runtime with stock KVCR. Each probe follows one seed request and twelve unrelated 960-token requests. The intervening traffic fills more than the GPU cache can hold while the 512-slot G2 tier has room to keep the seeded prefix. The restore arm seeds the probe's 256- or 768-token prefix. The cold arm seeds a different prefix of the same length. Both arms submit identical probe tokens and run on the same worker configuration. The experiment starts four fresh workers in cold, restore, restore, cold order. [Launcher](ops/kvcr-serving-arm64/calibrate.sbatch) · [vLLM KV offloading guide](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/)

```mermaid
flowchart LR
    A[Seed target or decoy prefix] --> B[Replace GPU and primary host entries with unrelated traffic]
    B --> C[Serve identical returning probe]
    C --> D[Compare exact output, prompt-token sources, and restored blocks]
    D --> E[Compare first-token latency once the expected path is verified]
```

Each probe gets a drained metric snapshot before and after the request. Lean checks the restored block and byte counts against vLLM's external, GPU-cached, and computed prompt-token counts. The wrong seed, a GPU-cache hit, or different output tokens makes the pair ineligible. This pilot measures isolated first-token latency. A goodput claim requires a subsequent fixed-offer run with returning turns competing for restore bandwidth and GPU time. [Lean checker](../DynamoVerification/KvcrReturningTurn.lean) · [Collector](collect_kvcr_returning_turn.py) · [Private dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Lean accepted all 16 probes. The cold runs computed every prompt token. The restore runs loaded all 4,096 expected prefix tokens across the eight probes. Every matched pair returned the same token IDs.

| Cached prefix | Cold median first token | Restore median first token | Median paired cost of restore | KVCR read per restore |
| ---: | ---: | ---: | ---: | ---: |
| 256 tokens | 25.07 ms | 29.92 ms | +6.45 ms | 28 MiB |
| 768 tokens | 23.55 ms | 35.68 ms | +10.96 ms | 84 MiB |

Restore was slower in all eight pairs. At 768 tokens, the median native KVCR delivery span was 8.01 ms and vLLM reported 13.18 ms from queue entry to first scheduling, versus 0.008 ms in the cold arm. Those measurements can include overlapping time. The cold median is lower for the 768-token traces than for the 256-token traces, so this pilot is a within-prefix comparison. It establishes a cost of restoring at these two points for Qwen3-0.6B and leaves the crossover point open. [Checked pilot](results/kvcr-returning-turn-269606.json) · [Native prompt and metric evidence](results/kvcr-returning-turn-269606-raw.tar.gz)

The follow-up should seed the **same** prefixes in both arms and use vLLM's per-request tier filter to skip G2 on selected returning probes. Keep GPU and primary-host cache reuse enabled. First qualify that the skip arm recomputes an available G2 prefix and preserves output. Then compare stock restore against selective restore at the same offered load, with a mixed-prefix holdout and a larger model. At higher load, restoring may save GPU work even when isolated first-token latency rises, so judge the policy using both tail latency and SLO-qualified goodput. [vLLM per-request load control](https://docs.vllm.ai/en/stable/features/kv_offloading_usage/#per-request-load-control)

### Selective restore with the same warm cache

Rhea job `269784` compares stock secondary-tier loading with an experimental vLLM scheduler policy. The policy applies an empty secondary-tier filter to prompts of up to **800 input tokens** when KVCR is the sole secondary tier. It honors an explicit tier filter. vLLM can still use its GPU cache and primary host tier, and it continues writing to KVCR. The cutoff follows the two widths tested in job `269606` and the fixed 32-token tail. The 1,024-token prefix is a holdout above that cutoff and should still restore in both arms. [Policy and scope](kvcr_selective_restore.py) · [Pinned vLLM scheduler](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py)

Four fresh workers run stock, selective, selective, stock. For each width both arms use the same seed, churn and probe tokens. The collector verifies the imported scheduler source digest and policy mode. Lean requires the short probes to change from full G2 restore to recompute, the long probes to retain G2 reuse, and all paired outputs to match. This is an isolated first-token comparison on Qwen3-0.6B. [Qualification checker](../DynamoVerification/KvcrReturningTurn.lean) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Lean accepted all 16 probes. The policy eliminated the four- and twelve-block reads on the 256- and 768-token prefixes, saving 28 and 84 MiB per probe. All eight 1,024-token probes restored 16 blocks each. The paired outputs matched exactly at all three widths.

| Prefix | Stock median first token | Selective median first token | Median paired change |
| ---: | ---: | ---: | ---: |
| 256 tokens | 34.48 ms | 24.97 ms | −9.51 ms |
| 768 tokens | 36.55 ms | 25.32 ms | −11.23 ms |
| 1,024 tokens | 37.60 ms | 41.56 ms | +2.73 ms |

The short probes improved in both arm orders. The long holdout shows a small timing increase despite matching native reads, and its four paired changes range from −2.86 to +8.03 ms. This leaves the long-tail impact and overall goodput open. The loaded comparison will keep the cutoff frozen, mix all three widths at fixed offered rates, and measure p90 TTFT by width alongside whole-run goodput. The stock-versus-stock control will establish how much long-prefix timing can move with the same setting. [Checked policy result](results/kvcr-selective-restore-269784.json) · [Native run evidence](results/kvcr-selective-restore-269784-raw.tar.gz)

### Selective restore under mixed load

Rhea jobs `269906` and `269907` offer **32 and 96 requests/s**, respectively. Each of six fresh worker rounds seeds 120 distinct prefixes, shuffles 40 requests of each prefix width with the same seed, and replaces the GPU and primary host cache entries with unrelated traffic. All 1,460 priming and churn blocks fit in the 2,048-slot KVCR tier. The first two rounds repeat stock to measure timing drift. The next four compare stock, selective, selective and stock. The 800-input-token cutoff stays fixed. [Run setup](kvcr_loaded_restore.py) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Lean checks each offered request against the fixed **100 ms first-token and 250 ms completion limits**, accounting for the client's scheduling delay. The collector also matches output-token digests across all six rounds, checks native KVCR data volume and vLLM token sources, and reports first-token p90 for each width. Goodput counts on-time requests per allocated GPU-second. The jobs use one GPU on a four-GPU allocation. These are synthetic returning turns on the same small model, so a larger-model or workload-specific promotion requires another comparison. [Evidence checks](collect_kvcr_loaded_restore.py)

The first stock rounds recorded **1,327** priming blocks at 32 requests/s and **1,379** at 96 requests/s. Across both rates all 12 rounds fell short of the 1,460-block gate. The first 96 requests/s round transferred 1,490 blocks through KVCR and vLLM credited 10,624 external prompt tokens, equivalent to 166 blocks. One other stock round at that rate transferred 1,890 blocks and credited 768 external tokens. The counters measure separate transfer and token-use events. vLLM also counted **179–214** primary-tier promotion allocation failures per stock round at 96 requests/s, compared with **9–34** at 32 requests/s. These count allocation attempts, so a request can account for more than one failure. [32 requests/s diagnostic](results/kvcr-loaded-priming-diagnostic-269906.json) · [96 requests/s diagnostic](results/kvcr-loaded-priming-diagnostic-269907.json) · [vLLM promotion source](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/manager.py)

The corrected jobs `269994` and `269996` keep the same offered requests, allocations, policies, and SLOs. Priming now waits for each successive native G2 occupancy checkpoint before issuing the next seed or churn request. This tests whether the earlier run reused primary host slots before every secondary store had landed. The timed phases still compare the stock pair and both policy orders. [Updated priming loop](kvcr_loaded_restore.py)

At 32 requests/s, all six rounds started with 1,460 seeded and churn blocks. Lean accepted all 720 offers, all responses met both latency targets, and the output-token ledgers matched. The policy reduced KVCR reads from **1,280 to 640 blocks** in each pair. It cut first-token p90 by **6.99–7.23 ms** for 256-token prefixes and **10.90–15.34 ms** for 768-token prefixes. The 1,024-token group moved **−0.18 and +0.46 ms**. Whole-run p90 first token improved **1.01–1.44 ms** against **+1.00 ms** of stock-to-stock movement. Completion p90 increased **4.60–4.91 ms**. Goodput moved **+0.019 requests per allocated GPU-second**, within the stock-to-stock movement of **0.020**. [Checked 32 requests/s result](results/kvcr-loaded-restore-269994.json) · [Native offers and metrics](results/kvcr-loaded-restore-269994-raw.tar.gz)

At 96 requests/s, all six rounds also started with 1,460 blocks, but a 1,024-token-prefix request timed out in the second stock control. Its round transferred **60,988 KVCR blocks** and vLLM credited **4,096 external tokens**, equivalent to 64 blocks. Both KVCR and vLLM independently counted **16,567 successful delivery or promotion jobs**. The other three stock rounds counted 155–195 each. The totals cover the whole round, so the next trace must identify which requests and keys caused repeated reads. The incomplete response precludes a matched latency or goodput result at this rate. [96 requests/s failure receipt](results/kvcr-loaded-response-diagnostic-269996.json) · [Native offers and metrics](results/kvcr-loaded-response-diagnostic-269996-raw.tar.gz)

Rhea job `270114` compared 128 MiB and 448 MiB of primary host staging at 96 requests/s using the stock policy in both arms. The buffers could hold 18 and 64 chunks. The 180 unrelated churn chunks exceeded both capacities. G2 capacity, prefixes, and offered load stayed fixed. Job `270047` stopped before serving because the launcher passed `capacity-96` to the numeric request-rate argument. The corrected manifest changes only that launcher. [Launcher](ops/kvcr-serving-arm64/calibrate.sbatch)

| Run order | Failed allocations, 128 → 448 MiB | Prompt tokens credited to KVCR, 128 → 448 MiB | Blocks read, 128 → 448 MiB |
| --- | ---: | ---: | ---: |
| 128 MiB then 448 MiB | 178 → 2 | 5,888 → 80,896 | 1,422 → 1,264 |
| 448 MiB then 128 MiB | 206 → 0 | 5,120 → 81,920 | 1,652 → 1,280 |

Every round started with all 1,460 expected G2 blocks, and all 720 offers completed. More staging eliminated nearly all allocation failures and increased credited reuse in both run orders. The output digests differed for one offer in the same-build control and for one and two offers in the two capacity comparisons. Both 448 MiB rounds agreed across all 120 outputs. The exact-output comparison rejected the six-round result, so the observed timing and goodput differences remain unqualified. The next trace should retain token IDs for the mismatched offers and join them with the requests' cache-promotion and engine-batch histories. [Capacity diagnostic](results/kvcr-loaded-response-diagnostic-270114.json) · [Native offers and metrics](results/kvcr-loaded-response-diagnostic-270114-raw.tar.gz) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

### Which offers repeat a cache read?

Rhea job `270223` repeated the same staging crossover with an observer. The engine identifies a returning offer by its exact synthetic prompt tokens. It records allocation failures, the keys submitted and completed for each promotion, the keys prepared for a GPU load, and the scheduler batches that include the offer. The client keeps the two output token IDs so a mismatch can be tied to its prefix width, cache history, and batch sizes. The observer records diagnostics and the uninstrumented comparison supplies the timing evidence. [Observer](kvcr_promotion_trace.py) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Lean requires a completion to refer to a submitted promotion for the same offer and a subset of its submitted keys. It counts a repeated copy only after the same offer has already recorded a successful copy of that key. A subsequent prepare-load describes what the engine asked to move toward the GPU. The engine's separate prompt-token counters record what it ultimately credited as reuse. The collector compares the trace totals against the two native metric streams before accepting the diagnosis. [Lean trace checker](../DynamoVerification/KvcrPromotionTrace.lean) · [Evidence collector](collect_kvcr_promotion_trace.py)

| Run order | Repeated same-offer copies, 128 → 448 MiB | All blocks copied, 128 → 448 MiB | Reused prompt tokens, 128 → 448 MiB |
| --- | ---: | ---: | ---: |
| 128 MiB then 448 MiB | 736 → 0 | 1,254 → 1,280 | 12,032 → 81,920 |
| 448 MiB then 128 MiB | 1,034 → 0 | 1,344 → 1,280 | 6,656 → 81,920 |

Lean accepted all six histories and the collector matched all 720 responses to native scheduler batches. Across the four stock 128 MiB rounds, **59–82%** of copied blocks were repeat copies for the same offer and key. In the first stock round, offers 57 and 59 repeated 492 and 432 copies while waiting. Each ultimately scheduled all 1,056 input tokens for recompute with no recorded prepare-load. Both 448 MiB rounds showed zero repeats and fully credited all 81,920 cached prompt tokens. The total copy count moved in both directions because more useful reads replaced repeat traffic. [Checked trace result](results/kvcr-loaded-promotion-trace-270223.json) · [Native trace and client outputs](results/kvcr-loaded-promotion-trace-270223-raw.tar.gz)

Offer 33 was the only output difference in the three traced comparisons. Its second token was `17` after full recompute in the 128 MiB arm and `715` after prefix reuse in the 448 MiB arm. The first decode step also changed from a three-request batch to a one-request batch. This exposes two factors to isolate in a follow-up. A fixed-capacity retry limit can test whether the engine avoids repeated copies with 128 MiB, while a controlled output replay can vary reuse and batch membership independently. [Offer 33 trace](results/kvcr-loaded-promotion-trace-270223.json)

### Can 128 MiB avoid the repeated-copy loop?

The candidate allows one initial KVCR staging reservation and one retry for each key in a request. When the engine later misses in primary staging and finds the key in KVCR again, reaching the limit sends it through the existing cache-miss path. A failed allocation leaves the request's allowance intact. A block already present or in flight in primary staging follows the stock lookup path before the candidate sees a promotion. The allowance lives on the request context, so it resets for a distinct request. [Candidate](kvcr_promotion_budget.py) · [Pinned vLLM lookup and reservation](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_offload/tiering/manager.py)

In the earlier 128 MiB trace, 43–81% of recorded copies per stock round were third-or-later copies for a request and key. That describes the old trace. The new schedule can change which requests overlap, which blocks they reuse, and how much they recompute. Lean proves the reservation step keeps the count at two or less and checks the observed allocator calls on interleaved requests and keys, including a failure before any reservation. [Lean budget proof and checker](../DynamoVerification/KvcrPromotionBudget.lean) · [Python replay](../tests/test_kvcr_loaded_restore.py)

Rhea job `270363` compared stock and bounded retries at 96 requests/s with the observer off. Both arms kept 128 MiB of primary staging, 2,048 G2 slots, and the same prompt schedule. The two stock rounds measured drift. The other four compared both run orders. The client recorded exact token IDs and applied the same offer and latency checks as the original crossover. Job `270388` repeats the comparison at 32 requests/s after the high-load Slurm run, to check whether the change preserves reuse and goodput at lower load. [Launcher](ops/kvcr-serving-arm64/calibrate.sbatch) · [Checks](collect_kvcr_loaded_restore.py) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

| Run order | Blocks copied, stock → bounded | Reused prompt tokens, stock → bounded | Failed allocations, stock → bounded |
| --- | ---: | ---: | ---: |
| Stock then bounded | 1,040 → 920 | 16,128 → 21,376 | 159 → 125 |
| Bounded then stock | 1,736 → 996 | 1,536 → 21,248 | 223 → 110 |

The bounded policy cut physical copies by **11.5% and 42.6%** at the same staging size. All 720 offers completed. Time to first token moved in different directions across the two pairs. The serving check also found a second-token difference on offer 97 in the stock-to-stock comparison and in both matched comparisons. Offer 33 differed in one matched pair. These effects leave the 96 requests/s goodput result unqualified. [Retry benchmark diagnostic](results/kvcr-loaded-promotion-budget-diagnostic-270363.json) · [Native offers and metrics](results/kvcr-loaded-promotion-budget-diagnostic-270363-raw.tar.gz)

At 32 requests/s, job `270388` passed the exact-output gate and Lean scored all 720 offers within both latency limits. The six rounds each read **1,280 blocks** and reused **81,920 prompt tokens**, with zero failed reservations. The first-token p90 changes were **−1.24 and +0.31 ms**, within the **2.70 ms** stock-to-stock movement. Goodput stayed near **8.00 qualified requests per allocated GPU-second**, with paired changes smaller than stock-to-stock movement. The two-reservation policy preserved lower-load cache reuse in this fixture. [Checked holdout](results/kvcr-loaded-promotion-budget-270388.json) · [Native holdout records](results/kvcr-loaded-promotion-budget-270388-raw.tar.gz)

### Which condition moves the second token?

On Rhea, job `270512` replays the exact prompt token IDs for offers 33 and 97. Each target has a companion with the same prefix length and a different prompt. Every fresh worker starts with the same four seeds and the same churn, with 448 MiB of host staging and 2,048 KVCR slots. The cold arm skips secondary lookup through vLLM's tier filter and the warm arm uses the stock filter. The paired arm admits both cohort members together in a fixed order. The solo arm waits for one to complete before offering the other. All four conditions run again in reverse order. [Replay driver](kvcr_output_isolation.py) · [Native observer](kvcr_promotion_trace.py)

| Factor to isolate | Keep fixed | Compare |
| --- | --- | --- |
| Cache reuse | Actual batch of one | Cold solo and warm solo |
| Cache reuse | Actual batch of two | Cold pair and warm pair |
| Batch membership | Prompt recomputation | Cold solo and cold pair |
| Batch membership | Measured prefix reuse | Warm solo and warm pair |

Lean verifies the actual scheduled request IDs, their order and token counts through prefill and the next decode step, and the per-cohort native cache counters. A paired HTTP submission only qualifies as a two-request cell when both requests reached the same GPU batches. The collector compares exact output IDs only when both sides have two realized repeats. If outputs vary within one condition, it reports that variation. These probes isolate hypotheses for the two prompts and use an admission observer, so they supply output evidence for the serving gate. [Lean checker](../DynamoVerification/KvcrOutputIsolation.lean) · [Live dashboard](https://dyno-lean-performance-campaign.nvidia.chatgpt.site/#rubin-kvcr-serving)

Job `270512` matched **14 of 16** cache-and-batch controls. Offer 33 returned `[13, 715]` in all eight rounds. Offer 97 returned `[11, 6326]` in both solo conditions and both cold-pair rounds. It returned `[11, 220]` in both warm-pair rounds. The GPU scheduler processed that offer's warm prefill alone and scheduled its decode step alongside its companion's prefill in both repeats. Cache reuse alone at batch size one and adding a second request on the cold path preserved both outputs. The warm batch-of-two comparison for offer 97 remains open, and the 96 requests/s retry trial remains unqualified for a serving gain. [Checked comparisons](results/kvcr-output-isolation-270512.json) · [Native batches, cache counters and tokens](results/kvcr-output-isolation-270512-raw.tar.gz)
