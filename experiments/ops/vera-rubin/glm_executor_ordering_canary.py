"""Exercise the production NVTX helpers with waits before a real CUDA graph replay."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch


def load_probe(name):
    fullname = f"tensorrt_llm.{name}"
    spec = importlib.util.spec_from_file_location(fullname, Path("/input") / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[fullname] = module
    spec.loader.exec_module(module)
    return module


def run(out):
    for key in ("DYNO_LEAN_GLM_PREFILL_TRACE", "DYNO_LEAN_GLM_PREFILL_NVTX", "DYNO_LEAN_GLM_GRAPH_LAUNCH_STREAMS"):
        os.environ[key] = "1"
    os.environ["DYNO_LEAN_GLM_TRACE_SCOPE"] = "ordering-canary"
    streams_probe = load_probe("dyno_lean_glm_graph_launch_marker")
    trace = load_probe("dyno_lean_glm_prefill")
    source, target, decoy = (torch.cuda.Stream() for _ in range(3))
    ready = torch.cuda.Event()
    value = torch.ones(4096, device="cuda")
    result = torch.empty_like(value)
    torch.add(value, 2, out=result)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=target):
        torch.add(value, 2, out=result)

    native_id = next(request for request in range(100) if trace.selected(request))
    request = SimpleNamespace(request_id=native_id, py_client_id=1, is_first_context_chunk=True, is_dummy=False)
    batch = SimpleNamespace(context_requests=[request])
    executor = SimpleNamespace(global_rank=0, iter_counter=0, is_warmup=True)
    (out / "app-ready").touch()
    while not (out / "work").exists():
        time.sleep(0.05)

    controls = ("matching", "other-stream", "different-forward")
    cases = []
    for trial in range(24):
        case = controls[trial % len(controls)]
        executor.iter_counter = trial
        waiting = decoy if case == "other-stream" else target
        with torch.cuda.stream(source):
            torch.cuda._sleep(30_000_000)
            ready.record()
        with trace.executor_ordering_wait(executor, batch) as marker:
            waiting.wait_event(ready)
        with torch.cuda.stream(target), trace.forward(executor, batch, None if case == "different-forward" else marker):
            graph.replay()
        torch.cuda.synchronize()
        cases.append({"control": case, "waitMarker": marker})

    streams = {name: streams_probe.stream_identity(stream.cuda_stream)
               for name, stream in (("source", source), ("target", target), ("decoy", decoy))}
    runtime = {"torchVersion": torch.__version__, "torchGitVersion": torch.version.git_version,
               "cudaVersion": torch.version.cuda, "streams": streams, "cases": cases}
    (out / "runtime.json").write_text(json.dumps(runtime) + "\n")
    if not (result == 3).all().item():
        raise ValueError("the graph did not produce the expected values")
    (out / "work-done").touch()
    while True:
        time.sleep(0.5)


if __name__ == "__main__":
    run(Path("/output"))
