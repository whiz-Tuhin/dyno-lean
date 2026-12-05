# Slot-tracker projection campaign

Baseline NVIDIA Dynamo `e78fed08a42ecde86725f316bb15991086b98f75`. Experiments run on the local workstation with the public Dynamo replay fixture. The pinned checkout is the baseline for every comparison.

| Work | Depends on | Status |
| --- | --- | --- |
| Build upstream Active Sequences and record baseline | Pinned source and public replay fixture | Both independent upstream release builds completed. |
| Design and implement a projection candidate | Dynamo projection and concurrency contracts | Fused-map and terminal-only patches built. Both passed 138 upstream tests. |
| Check projection traces with Lean | Independent rank and prefix model | Baseline and candidate snapshots accepted. Lean proof built. |
| Capture native projection traces and allocation measurements | Lean observation format | 22 snapshots and 88 rank rows captured per arm. |
| Verify and time the candidate | Baseline, candidate, and accepted traces | Synthetic comparison and 11 upstream replay pairs complete. |
| Review evidence and publish privately | Correctness and timing results | Candidate tradeoffs reviewed and raw results archived. |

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

## Reproduce the open-loop replay

Prepare two independent Dynamo builds from this checkout. Run the timed comparison on an otherwise idle machine and choose CPU IDs of the same core class. The example uses backend CPUs 2–5 and disjoint issuer CPU 6.

```bash
candidate="$PWD/.lake/dynamo-projection-candidate"
mkdir -p .lake/tmp
export TMPDIR="$PWD/.lake/tmp"
git -C vendor/dynamo worktree add --detach "$candidate" HEAD
git -C "$candidate" apply "$PWD/experiments/patches/skip-terminal-projection-active-set.patch"
for checkout in "$PWD/vendor/dynamo" "$candidate"; do
  (cd "$checkout" && CARGO_TARGET_DIR="$checkout/target" cargo bench --locked \
    --package dynamo-bench --bench active_sequences_bench \
    --no-default-features --features active-sequences --no-run)
done
BACKEND_CPUS=2-5 ISSUER_CPU=6 LAUNCH_CPUS=2-6 \
  bash experiments/run_active_sequences_projection_ab.sh "$candidate"
```

The runner alternates arm order in separate processes, records the exact executable and fixture digests, and keeps the raw results and diagnostics under `.lake/projection-campaign/upstream-active-sequences` by default. The public fixture contains 1,000 source records and only three distinct first-block hashes. Its tail results describe a shared-prefix CPU replay and the tested schedule.

## Open-loop results

The terminal-only patch was compared with the pinned baseline in two independent timing windows of five and six alternating pairs. All 22 trials passed generator validity, kept up with the four-second schedule, issued and completed all 3,000 operations, and inspected all 128,000 rank projections. Each trial included 1,000 projection samples across 128 worker ranks.

| Metric | Median paired change | Candidate faster |
| --- | ---: | ---: |
| Projection service p99 | 26% lower | 10/11 |
| Projection service p99.9 | 44% lower | 10/11 |
| Add service p99 | 12% higher | 2/11 |
| Combined projection and add service p99 | 24% lower | 9/11 |
| Scheduled-to-completed p99 | 28% lower | 9/11 |
| Scheduled-to-completed p99.9 | 7% higher | 5/11 |

Each paired change uses candidate divided by its own baseline arm, with the median taken across all 11 ratios. Projection p99 improved in both timing windows. Add p99 increased by 22% in the first window and 8% in the repeat. Scheduled-completion p99.9 changed direction between windows. Projection p99.9 is the second-largest observation per trial at this sample count. [Raw upstream trials and paired statistics](results/slot-tracker-active-sequences.json)

The terminal-only patch improves projection service in this shared-prefix replay and remains an experimental candidate. It inserts result entries under a trie read guard, which makes mutation latency a relevant follow-up. The cause of the slower add p99 remains unverified. The fused patch remains rejected based on its reproducible regression under deep narrowing.

## Bounded snapshot candidate

The [bounded snapshot patch](patches/snapshot-terminal-projection-ranks.patch) copies at most 128 full ranks while holding the terminal first edge's read guard. It releases the guard before inserting those ranks into the result map. Cutoff entries retain their guarded depths. The existing active-set walk handles continuation and overflow.

The [Lean theorem](../DynamoVerification/ProjectionFusion.lean) equates the resulting overlap depth for each rank with the baseline on the same observed trie path. Its terminal case assumes the observed path ends when the guarded continuation check fails. This proves what to return for an observation. Native tests and concurrent replay determine whether the implementation observes the expected branches and how it affects writers.

The candidate passed all 139 tests in the pinned Dynamo slot-tracker crate. The added test checks the inline path at 128 full ranks and the fallback at 129, both with an interior cutoff. Concurrent replay timing for this revision is pending.

Collect first-edge terminal reasons, rank counts, cutoff counts, and snapshot versus overflow counts in a diagnostic build. Time separate builds without those probes. Compare the 128-rank shared-prefix case against 8- and 32-rank and low-overlap controls. Keep the arrival schedule fixed and record projection p99, add p99, scheduled-to-completed latency, and generator validity. The previous replay's add p99 regression makes both projection and mutation distributions necessary to assess this candidate.
