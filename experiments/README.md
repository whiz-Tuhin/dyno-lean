# Local experiment commands

Run from the repository root after `lake build` and the locked Rust adapter build. Use a fresh output path for each run.

```bash
python3 -B -m experiments.lifecycle_loop --output .lake/lifecycle-loop.json
PYTHONPATH="$PWD/vendor/dynamo/components/src" .venv/bin/python -B -m experiments.transfer_envelope --output .lake/transfer-envelope.json
PYTHONPATH="$PWD/vendor/dynamo/components/src" .venv/bin/python -B experiments/dynosim-sweep/run.py --output-dir .lake/dynosim-sweep
```

The lifecycle runner checks bounded sequential calls through the actual Rust slot tracker. The transfer experiment reports native completions and SLO qualifiers and checks separate Lean witnesses across handoff, worker, and horizon settings. The native factorial varies arrival spacing, decode replicas, and decode sequence limits. Each native result records its loaded Python source and binary provenance. Keep virtual-time simulation results, model bounds, and measured deployment results under their respective assumptions.
