# Reproduce the SGLang token drift under continuous load

The two-worker GB300 trials exposed the same alternate eight-token output five times. Every difference started at generated token five for the same 64-token prompt. The later single-worker diagnostics ran on two physical GPUs with both eager and graph decode. All 2,944 offers matched their frozen outputs, including 32 target fifth-token graph steps with nine real requests in a 12-slot graph. The continuous diagnostic restores the original arrivals, two-worker routing and queue state to see which actual decode batches can reproduce the alternate output. [Original quality gate](results/gb300-sglang-decode-graph-pair-4093902-4093905.json) · [Checked device diagnostic](results/gb300-sglang-step-trace-pair-4094222-4094229.json)

Each order starts with two eager controls, then runs its original four comparison arms. Every arm retains the byte-identical 720-offer, 72 requests-per-second open-loop plan, a 10.5-second observation window, the pinned SGLang 0.5.19 image, the same model configuration and ARM64 Dynamo wheels, and the original worker settings. Each arm uses two independent single-GPU workers. The added per-process observer is byte-identical to the observer exercised by job 4094222. [Packet builder](prepare_sglang_loaded_step_trace.py)

```
client X-Request-Id → Dynamo context → worker ingress → SGLang request ID
                                                             ↓
target token 5  ←  observed model forward  ←  scheduler's ordered members
                         │
                         └── physical GPU UUID, logical batch size, actual graph bucket
```

The readback runs the original Lean all-offer checker and writes `original-quality/results.json`. A separate trace check verifies the sealed frontend and rank-specific worker logs and step snapshots. It links each observed target fifth token to the actual worker, GPU UUID, graph bucket and peer offers. Matching the known alternate hash reproduces the exact earlier divergence. This run can identify the conditions under which it appears. The observer can affect scheduling, and a matching trace does not isolate a kernel or numerical cause. [Trace readback](check_sglang_loaded_step_trace.py)

## Build and read the packets

Use the exact six image source files listed in the [packet builder](prepare_sglang_step_trace.py), laid out beneath the pinned source directory. The stage verifies those files, the checked burst observer and the original plan digest before writing each packet.

```bash
for sequence in abba baab; do
  python3 -m experiments.prepare_sglang_loaded_step_trace \
    --base ".lake/gb300-sglang-decode-graph-v2/$sequence" \
    --source "$pinned_sglang_srt_source" \
    --proven .lake/gb300-sglang-step-trace/abba \
    --output ".lake/loaded-step-trace-rebuild/$sequence" \
    --sequence "$sequence"
done
```

The staged Slurm script takes the existing runtime root, staged directory, and optional model directory. The original manifests authenticate the normal benchmark inputs. The additional manifest authenticates the mounted observer and the trace supplement.

Read back each order after both jobs finish and their captures are available locally.

```bash
python3 -m experiments.check_sglang_loaded_step_trace order \
  --captures "$capture_directory" \
  --stage "$private_stage_directory" \
  --manifest-sha256 "$stage_manifest_sha256" \
  --job-id "$slurm_job_id" \
  --output "$new_checked_directory"

python3 -m experiments.check_sglang_loaded_step_trace pair \
  --abba "$abba_checked_directory/step-results.json" \
  --baab "$baab_checked_directory/step-results.json"
```

The paired readback reports the previous serving verdict alongside the original gate applied to the new complete offers. An observed alternate output still fails the exact-token requirement. Keep matched measurements with the original gate when assessing any proposed fix. [Original pair](results/gb300-sglang-decode-graph-pair-4093902-4093905.json)
## The original continuous load reproduced the change

Jobs `4094397` and `4094398` completed all **8,640 offers** including the eager controls. In BAAB, two graph starts produced the same alternate continuation as the earlier SGLang comparison, starting at token five. Both changed requests ran on the same local worker and physical GPU in that allocation. Each belonged to a **nine-request batch replayed in a 12-slot graph**. All eager starts matched. The original all-offer quality gate returned **inconclusive** for the new pair. [ABBA](results/gb300-sglang-loaded-step-trace-abba-4094397.json) · [BAAB](results/gb300-sglang-loaded-step-trace-baab-4094398.json) · [Checked pair](results/gb300-sglang-loaded-step-trace-pair-4094397-4094398.json)

The two changed batches contained the same sequence of prompt identities, at different stages of generation within the first three peers. Four other instances of the target at token five in the same nine-request, 12-slot shape matched the reference and had different peers. The earlier controlled GPU swaps also matched at that shape. The new result narrows the reproduction to a specific observed peer pattern and output position. A controlled follow-up can vary which requests occupy those slots while checking that it actually recreated the recorded shape. This one allocation cannot establish a physical-GPU cause.
