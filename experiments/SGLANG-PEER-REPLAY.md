# Test the SGLang token-five divergence with one peer changed

The continuous GB300 pair reproduced the earlier alternate eight-token output twice. Both occurrences were in job 4094398, on the same local worker and physical GPU, in a nine-request decode step that replayed a 12-slot graph. They shared ordered prompt ordinals `[11, 12, 13, 17, 18, 21, 22, 25, 26]` using zero-based ordinals from the frozen plan. The three oldest peers were generating token seven in one occurrence and token eight in the other. Four other targets with nine requests and a 12-slot graph were exact with different peers. These runs establish conditions to test and leave GPU causality open. [Continuous trace readback](check_sglang_loaded_step_trace.py)

The replay changes peer 21 to peer 23, a different frozen 64-token prompt requesting the same eight generated tokens. It leaves the target, the other seven peers, each admission group length, graph bucket configuration and worker geometry fixed. Each fresh worker runs eight original and substituted pairs for both oldest-peer positions. The reciprocal allocations reverse which GPU sees eager or graph mode first. [Seed verification and packet builder](prepare_sglang_peer_replay.py)

```text
All nine verified HTTP requests arrive and wait at the scheduler.

Release A  [11, 12, 13]
  after A generates token 3 or 4, release B [17, 18]
  after B's target generates token 3, release C [21 or 23, 22]
  after B's target generates token 4, release D [25, 26]

Candidate next decode step
  A [7, 7, 7] or [8, 8, 8]   B [5, 5]   C [3, 3]   D [2, 2]
```

The release logic uses CPU sequence lengths from actual successful decode forwards. It activates with the measured trace after warmup and rejects any unexpected prompt in that window. GPU execution must still demonstrate the requested recipe. A graph wave qualifies only when the target's fifth-token trace shows the exact ordered peers and token positions, nine logical rows and an actual 12-slot replay. Eager controls require the same membership and positions with no replay bucket. A paired contrast also requires the same generated prefix at that step for the target and all unchanged peers. Both variants are compared on the same GPU, in the same replay mode and with the same oldest-peer profile. [Scheduler admission and HTTP client](sglang_peer_replay.py) · [Readback and strict contrast](check_sglang_peer_replay.py)

Reproducing the known alternate in the original cohort and suppressing it with the substitution across qualified repetitions would implicate that peer in this diagnostic. Reproducing it in both variants would show the original peer is unnecessary under the matching conditions. The readback reports qualified denominators and retains unmatched waves. Exact outputs in a targeted run have limited power to rule out drift under the original continuous traffic, and this diagnostic preserves both failed all-offer serving verdicts.

## Build and read the private packet

Stage each sequence from the pinned SGLang source and the checked single-GPU packet. The builder independently rechecks jobs 4094397 and 4094398 from their raw captures before sealing the two source signatures and program.

```bash
for sequence in abba baab; do
  python3 -m experiments.prepare_sglang_peer_replay \
    --burst ".lake/gb300-sglang-step-trace/$sequence" \
    --source "$pinned_sglang_srt_source" \
    --output ".lake/sglang-peer-replay-rebuild/$sequence" \
    --sequence "$sequence"
done
```

The staged Slurm script takes the existing runtime root, staged directory and optional model directory. Once a job's capture is available locally, use its recorded manifest hash and job ID.

```bash
python3 -m experiments.check_sglang_peer_replay \
  --captures "$capture_directory" \
  --stage "$private_stage_directory" \
  --manifest-sha256 "$stage_manifest_sha256" \
  --job-id "$slurm_job_id"
```
