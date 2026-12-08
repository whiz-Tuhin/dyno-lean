# Change the SGLang graph bucket while holding nine decode requests fixed

Jobs 4094595 and 4094598 reproduced the known token-five alternate with both frozen peer choices in all 64 matched graph pairs. All 64 matched eager pairs produced the frozen output. The original peer at ordinal 21 was unnecessary for the divergence in that diagnostic. The next comparison keeps the complete original peer cohort and both staggered position profiles while changing the capture-size list. [Checked peer pair](results/gb300-sglang-peer-replay-pair-4094595-4094598.json) · [Peer replay](SGLANG-PEER-REPLAY.md)

| Graph arm | Explicit full-decode capture slots | Trial requirement for nine logical requests |
| --- | --- | --- |
| Standard | 1, 2, 4, 8, 12, 16 | Actual replay key uses 12 slots |
| Compact | 1, 2, 4, 8, 9, 12, 16 | Actual replay key uses 9 slots |

The pinned SGLang argument accepts explicit decode sizes. Its capture filter retains sizes that satisfy attention alignment and the request-pool bound. The replay uses the smallest retained bucket that fits the logical batch. The staged builder executes these exact source functions with single attention TP and CP ranks and a 16-request bound, yielding the two expected keys. Live execution still has to start successfully with the additional nine-slot graph. The observer records the actual native capture list, GPU UUID and replay key. [Pinned source hashes and CPU selection](prepare_sglang_graph_padding.py) · [Readback](check_sglang_graph_padding.py)

```text
same nine prompts, order, token positions and preceding token IDs
             ├── normal full graph capture list  →  12-slot target replay
             └── add size 9 to the capture list  →   9-slot target replay
```

Each reciprocal allocation runs both slot counts on each physical GPU, with a fresh worker per arm. Each arm runs 16 replay waves, eight for each oldest-peer position. Both arms must use full graph replay throughout the measured decode window. A wave qualifies only if the real target step has the requested position vector, peer order, logical size and actual bucket. Each paired contrast also requires equal generated prefixes for **all nine** requests at that step and equal earlier decode membership and bucket history. The readback reports lost matches and their reasons. [Packet builder](prepare_sglang_graph_padding.py) · [Readback and qualification](check_sglang_graph_padding.py)

Repeated known alternate outputs in twelve-slot graph replays and exact outputs in nine-slot replays would establish that the graph bucket or capture configuration affects this controlled result. Reproducing the alternate in both would establish that three extra slots are unnecessary here. These outcomes leave the individual kernel cause open. The original all-offer serving verdict remains in force. If nine-slot capture cannot initialize on the pinned GPU backend, the closest wider-bucket control uses the original list versus the same list with 12 removed, producing 12 versus 16 slots for the same nine logical requests. [Original serving gate](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)

## Adding the nine-slot capture restored the exact output

GB300 jobs `4094734` and `4094736` checked **64 of 64 scheduled pairs** across four serving GPUs on two nodes. Every 12-slot replay produced the known alternate starting at token five. Every nine-slot replay returned the exact frozen target output. All pairs matched the ordered requests, their positions and token prefixes, and the earlier decode geometry. Both arms used full CUDA graphs. [ABBA](results/gb300-sglang-graph-padding-abba-4094734.json) · [BAAB](results/gb300-sglang-graph-padding-baab-4094736.json) · [Checked pair](results/gb300-sglang-graph-padding-pair-4094734-4094736.json)

This isolates the graph bucket or capture configuration as a cause of the reproduced token difference. The experiment measures a controlled target step. The original loaded serving result remains inconclusive. The next qualification compares compact graphs and eager decode under the original 72 requests/s workload, with an isolated token reference and fresh same-setting controls for latency and goodput.

## Stage and read the test

The stage command rechecks the two completed peer replays before creating a private launch packet from their pinned configuration.

```bash
for sequence in abba baab; do
  python3 -m experiments.prepare_sglang_graph_padding \
    --source "$pinned_sglang_srt_source" \
    --output ".lake/sglang-graph-padding-rebuild/$sequence" \
    --sequence "$sequence"
done
```

The staged Slurm script takes the existing runtime root, staged directory and optional model directory. Use the completed capture and stage hashes for readback.

```bash
python3 -m experiments.check_sglang_graph_padding \
  --captures "$capture_directory" \
  --stage "$private_stage_directory" \
  --manifest-sha256 "$stage_manifest_sha256" \
  --job-id "$slurm_job_id"
```
