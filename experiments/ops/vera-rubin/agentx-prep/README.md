# Rubin AgentX client and offline qualification

The public AgentX 1.0.14 wheel has SHA-256 `43707f5377ef8095d9afec60aab1ecc8782aa878d022e528332a0b793d56ceaf`. The run profile uses the full 393-trace Weka public corpus at `23f152f6f0f9399a85901b89a6458def0ef16729`. `weka.lock.json` pins the raw 1,847,151,435 bytes, the cached revision ref, the README, the Arrow metadata and all four Arrow shards. The Hecate packet links to the verified shared data and to the existing checkpoint. `checkpoint.lock.json` fingerprints the model config, shard index, and both tokenizer files. The full weight shards are referenced by the checkpoint path and index.

The preset uses concurrency 16, seed 42, a 3,600-second measurement window, start positions from 25% to 75% of a trajectory, ten warmup requests per lane, a 1,800-second warmup grace period, idle caps of 10 and 300 seconds, and first-turn prefix cache busting. The official client processes streamed chat completions with server token counts and `ignore_eos`. `profile.py` runs the actual AgentX CLI resolver and verifies the locked settings before execution.

## Validate without an endpoint

Start with an isolated Python 3.12 environment containing the exact hash-locked wheels. Set `packet` to the packet directory and `work` to a private writable directory:

```bash
hf=/lustre/fsw/coreai_comparch_aarwlt/itabrizian/hf_cache
model=/lustre/share/coreai_dlalgo_ci/artifacts/model/deepseek-ai_deepseek-v4.1-flash/hf/hf-dba1be0_orig
"$python" "$packet/profile.py" validate \
  --hf-root "$hf" --dataset-cache "$work/datasets" \
  --tokenizer "$model" --parse-tokenizer --validate-traces \
  --artifacts "$work/validate-artifacts" > "$work/preflight.json"
```

On Hecate, `prepare.sbatch` runs `prepare-arm.sh` using the previous ARM64 Rubin qualification image and mounting inputs read-only. The source archive for `crick==0.0.8` has SHA-256 `973b8315fdd72bdeb5fdf4d6b2f444753fc0ebd6380f38f8e1138f8ff8797d99`. The nine build-wheel hashes are in `requirements-build-cp312-aarch64.txt`. The compute job compiles the wheel offline, records its hash, syncs the complete runtime from wheels, runs `pip check`, verifies the C extension and validates all trace rows through the official dataset loader. It starts no server and requests no GPUs. The checkpoint shard index and tokenizer are read from the existing model cache.

## Prospective benchmark comparison

Set `A` to `--max-num-batched-tokens 8192` and `B` to `16384`. Pair A→B and B→A. Run both arms of each pair on the same physical TP4 Rubin node with fresh server processes. Before the first pair, seal one identical engine image, model, quality policy, decoding configuration, topology, power accounting, cache, and scheduler settings except the budget. Qualify long-context service for the full Weka corpus and confirm the client sees native streaming token counts, an accepted OpenAI-compatible serving profile, and the required quality evaluation. If the qualified server is private, treat its results as an internal comparison until its submission eligibility and benchmark rules have been confirmed.

After each server arm is ready, the client command is:

```bash
"$python" "$packet/profile.py" run \
  --hf-root "$hf" --dataset-cache "$work/datasets" --tokenizer "$model" \
  --url http://127.0.0.1:8000 --artifacts "$arm_artifacts"
```

The preset, trace corpus and seed set the same schedule policy for both arms. Agentic replay is closed loop. Completion speed can change how many turns finish in the 3,600-second window. Save native profile and submission-validity artifacts, native p90 inter-token latency and time to first token, output tokens/s/GPU, input plus output tokens/s/GPU, failures and truncation, and separately prove that both budget settings engage at the physical scheduler. Keep quality and any power claims tied to their own retained evidence.
