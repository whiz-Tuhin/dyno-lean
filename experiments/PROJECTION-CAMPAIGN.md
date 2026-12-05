# Slot-tracker projection campaign

Baseline NVIDIA Dynamo `e78fed08a42ecde86725f316bb15991086b98f75`. Experiments run on the local workstation with the public Dynamo replay fixture. The pinned checkout is the baseline for every comparison.

| Work | Depends on | Status |
| --- | --- | --- |
| Build upstream Active Sequences and record baseline | Pinned source and public replay fixture | Upstream baseline release build passed. Independent terminal candidate build is active. |
| Design and implement a projection candidate | Dynamo projection and concurrency contracts | Fused-map and terminal-only patches built. Both passed 138 upstream tests. |
| Check projection traces with Lean | Independent rank and prefix model | Baseline and candidate snapshots accepted. Lean proof built. |
| Capture native projection traces and allocation measurements | Lean observation format | 22 snapshots and 88 rank rows captured per arm. |
| Verify and time the candidate | Baseline, candidate, and accepted traces | Synthetic comparisons complete. Terminal-only candidate is the primary open-loop arm. |
| Review evidence and publish privately | Correctness and timing results | Pending |

The Lean replay checks sequential snapshots. The open-loop benchmark separately exercises concurrent lifecycle activity and reports projection p99 and p99.9, generator validity, and operation counts.

## Reproduce the component comparison

Run on Linux from the private checkout after `lake build`. Choose an idle CPU in the process affinity mask.

```bash
python3 -B -m experiments.compare_projection --cpu 7 --output .lake/projection-terminal
python3 -B -m experiments.compare_projection --cpu 7 --output .lake/projection-fused \
  --patch experiments/patches/fuse-projection-overlap-scratch.patch
```

The runner builds the pinned baseline and each patch in independent release build directories. It checks byte-identical observations across successive bookings, duplicate prompts, frees, rank replacement, and empty and nonempty queries. Lean checks the maximum matching prefix per worker and data-parallel rank and verifies the additional active-block count. Dynamo exposes the additional count directly, so the adapter derives the observed overlap from that count and the query length. The adapter records the other load fields for differential equality across builds. [Snapshot model](../DynamoVerification/Projection.lean)

The fusion proof takes a fixed sequence of observed trie edges and proves that the separate active set and the fused pending sentinel report the same depths. It models the accumulator and its equal-cardinality shortcut. Each trie edge and the load table are read under separate guards in Dynamo. The open-loop experiment checks the candidate under concurrent read/write activity with the same scheduled work. [Sequential fusion proof](../DynamoVerification/ProjectionFusion.lean)

The synthetic matrix times repeated projections into reused storage at 8, 32, and 128 registered ranks. All-match and sparse-match terminate on the first edge. Deep narrowing builds successively longer registrations and exercises repeated pruning. Interior cutoffs insert the longest registration first so shorter registrations end inside its compressed edge. Miss and empty cases provide no-overlap controls. Allocation calls are counted separately from timing.

## Synthetic findings

The fused map reduced allocations from two to one on matching queries, but deep narrowing took 10–29% longer as the rank count increased from 8 to 128. True interior-cutoff cases took about 2–6% longer. This candidate is rejected for the tested shapes.

The terminal-only patch also reduced allocations from two to one on all-match queries. Its median paired time was about 4% lower across the three all-match rank counts. Deep narrowing was within 1% of baseline. Several 128-rank control intervals were wide, so these runs provide component evidence with unresolved serving impact. Both candidates matched all 88 Lean-checked rows and passed all 138 upstream component tests. [Raw synthetic samples](results/slot-tracker-projection-cpu.json)
