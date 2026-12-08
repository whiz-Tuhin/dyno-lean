# Vera Rubin baseline qualification v2

Hecate job 1504261 collected four measured AgentX requests from one trace and warmup records from two traces. AgentX 1.0.14 omitted the EOS policy from its endpoint summary. The pinned client's validator log records that it injected `ignore_eos=true`. The sealed v1 verifier raised an exception before scoring. All three unsuccessful GSM8K answers reached the 1,024-token output cap. The other 13 and all three authored checks passed. [Original aggregate evidence](../../../results/vera-rubin-agentx-qualification-1504261.json)

The next qualification keeps the image, checkpoint, TP4 worker, 8,192-token scheduling budget, AgentX load, natural prompts, and strict answers fixed. It raises the natural-quality response cap to 4,096 and the corresponding per-request timeout to 150 seconds for every natural request. It keeps the 15/16 GSM8K and 3/3 authored gates. Use the same ceiling and timeouts in any later matched arms. This creates a fresh natural-quality protocol before the performance experiment.

The verifier requires explicit EOS evidence from the profile or the pinned validator. It reconciles the profile's measured request count with unique native records and publishes separate measured and warmup trace counts. It keeps time-limited and output-limited quality responses visible. The bounded replay tests the path to a matched AgentX experiment. Its native result is ineligible for submission.

```sh
python3 experiments/ops/vera-rubin/agentx-qualification-v2/prepare.py /tmp/rubin-agentx-v2
cd /tmp/rubin-agentx-v2
sha256sum --strict -c inputs.sha256
sha256sum inputs.sha256
```

Stage a copy at a fresh private Hecate path and retain that manifest digest with the launch receipt. The inherited launcher takes the remote stage and manifest digest as its two positional arguments. Use one tray with four Vera Rubin GPUs and the original pinned offline client prep. The launcher stops on any input mismatch and writes all native evidence to a new directory named for the Slurm job. Publish the compact checked receipt and keep the native files on Hecate.

After the 8,192-token baseline qualifies, establish repeat variation with fresh starts and bind a separate 8,192 versus 16,384 matched packet before comparing performance. Use a sustained native AgentX workload, the same prespecified quality protocol for both settings, and the same trace population requirements. Require direct scheduler accounting to show that the candidate actually issues larger prefill steps. The older Rubin proxy counters could not attest this.
