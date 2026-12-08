"""Capture the pinned worker's native iteration fields before Prometheus projection."""

from importlib.metadata import version
import inspect
import json
from pathlib import Path
import runpy
import sys
import time

from dynosim.capture import json_bytes, sha256


def boot(output: Path) -> None:
    import dynamo.trtllm.publisher as publisher
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.metrics.collector import MetricsCollector

    original = MetricsCollector.log_iteration_stats
    module_files = [inspect.getfile(item) for item in (publisher, PyExecutor, MetricsCollector)]
    sources = {Path(path).name: sha256(Path(path).read_bytes()) for path in module_files}
    (output / "metrics-source.json").write_bytes(json_bytes(
        {"tensorrtLlmVersion": version("tensorrt_llm"), "dynamoVersion": version("ai-dynamo"),
         "sourcesSha256": sources}))
    with (output / "native-prefill-iterations.jsonl").open("x", buffering=1) as stream:
        def observe_iteration(self, record):
            batch = record.get("inflightBatchingStats") or {}
            row = {key: record.get(key) for key in (
                "iter", "timestamp", "schedulerMode", "hostStepTimeMS", "gpuForwardTimeMS")}
            row.update(numCtxTokens=batch.get("numCtxTokens"),
                       numQueuedContextRequests=batch.get("numQueuedContextRequests"),
                       publisherReceivedMonotonicNs=time.perf_counter_ns())
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            return original(self, record)

        MetricsCollector.log_iteration_stats = observe_iteration
        runpy.run_module("dynamo.trtllm", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    output = Path(sys.argv.pop(1))
    boot(output)
