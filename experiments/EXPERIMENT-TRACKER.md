# Dynamo and Dyno-Lean experiment tracker

Each experiment has two outputs. Dynamo gets a measured result under a fixed workload. Dyno-Lean gets the checker, telemetry adapter, or resource model needed to reproduce and interpret that result.

| Experiment | State and evidence | Next milestone |
| --- | --- | --- |
| Dynamo admission × engine token budget | Dyno-Lean passed 120 archived Mocker arms. At the higher load, the vLLM model yielded 46 qualified offers with the engine-only setting and 20 with both settings. [Replay results](results/engine-codesign-replay.json) | Run all four conditions with real Dynamo and vLLM. Record queue decisions and engine scheduling for each attempt. After vLLM, measure an SGLang workload where the queue engages and repeat on TensorRT-LLM. |
| KV transfer patch | Exact Dynamo ARM64 pair built on GB300 job `4079104`. Job `4079204` qualified the vLLM and KVCR imports. The matched serving smoke was submitted as `4079326`. [Runbook](DYNAMO-FRONTIER.md#aria-experiment-for-the-prefill-to-decode-handoff) | Verify the worker and rank, the source and destination transfer counters, and the expected KV prefix. Then match the routing search shape that engages the patch and measure end-to-end goodput. |
| Dyno-Lean trace and comparison checks | `check-codesign` recomputes qualified counts from all scheduled offers and checks the four factor settings. The vLLM handoff callback probe covers stale and current attempt completion. [CLI guide](../README.md#compare-changes-to-dynamo-and-an-engine-together) · [Probe receipt](results/vllm-handoff-scheduler-probe.json) | Feed real runtime events into the per-attempt checker. Link hardware, build and workload digests, output quality, and checker verdicts to the same experiment record. |
