# Dyno-Lean experiments on KVCR

We are testing KVCR's recovery journal in its own repository. The journal records which KV blocks are available in host memory and on disk. If the primary process crashes, a guard can rebuild a small index from those records. The baseline is [KVCR commit `4efd043`](https://github.com/ai-dynamo/kvcr/tree/4efd043359cfa6971125f105cb4a8604c7a28479).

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

## Next experiments

| Experiment | What Dyno-Lean checks | What we measure |
| --- | --- | --- |
| Serving failover | A guard promotes exactly the fully committed cache index. Kill the producer during a frame and reject truncated or old records. | Recovery duration, recovered blocks, and how many requests resume without a cold prefill. |
| Guard wakeup | Recovery batches yield to pending control commands. A notified guard cannot miss committed work when it goes to sleep. | Publish-to-mirror delay and guard CPU at idle, with single arrivals, and in bursts. |
| Peer KV fetch versus recompute | A request uses KV only once the transfer has committed to its own attempt. A retry cannot claim an earlier attempt's blocks. | Tail TTFT and qualified goodput under short and long prefixes, with cache hit rate and actual bytes restored recorded for both arms. |
