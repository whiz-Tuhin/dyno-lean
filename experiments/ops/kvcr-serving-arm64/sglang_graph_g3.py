"""Replay pinned SGLang layer waits over deliberately reversed KVCR completions."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import platform
from queue import Queue
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from g3_staged_crossover import EXPECTED_CORE, KEYS, LAYER_BYTES, LAYERS, OWNER, PAGE, disk_fixture, payloads

REVISION = "36161d7ed684de5fbbb534db4797cbe4701e24c8"
SOURCES = {
    "counter": ("LayerWiseLoadCounter", None),
    "runner": ("PrefillCudaGraphRunner", "_wait_for_layer_loads"),
    "pool": ("MHAView", "get_key_buffer"),
}
CASES = ("full-last-first", "external-last-first", "full-in-order", "eager-head-first")
LAYERS_UNDER_TEST = (0, 1, LAYERS - 1)


def load_source(path, kind):
    class_name, method = SOURCES[kind]
    tree = ast.parse(path.read_bytes(), filename=str(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    node = cls if method is None else next(node for node in cls.body if getattr(node, "name", None) == method)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    source = ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[]))
    scope = {"Future": Future, "time": time, "external_prefill_body": lambda model: model.external_body}
    exec(compile(source, str(path), "exec"), scope)
    return scope[method or class_name]


def one_arm(case, counter_type, barrier, get_key, load, capture):
    ready = []
    layers = LAYERS_UNDER_TEST
    eager = case == "eager-head-first"
    initial = (0,) if eager else layers if case == "full-in-order" else (layers[-1],)
    withheld = tuple(layer for layer in layers if layer not in initial)
    counter = counter_type(LAYERS)
    index = counter.update_producer()
    counter.set_consumer(index)
    events = Queue()
    waits = []
    wait = counter.wait_until

    def observe_wait(layer):
        waits.append(layer)
        if not counter.futures[index][layer].done():
            events.put("parked")
        wait(layer)

    counter.wait_until = observe_wait
    # The skipped slots simulate already-resident layers. The three observed
    # slots are the ones a completed SGLang forward must never read early.
    for layer in range(LAYERS):
        if layer not in layers:
            counter.complete(index, layer)

    def mark(group):
        if group:
            load(group)
            for layer in group:
                ready.append(layer)
                counter.complete(index, layer)

    def consume():
        if eager:
            snapshot = capture(get_key, counter, True)
        else:
            pool = SimpleNamespace(layer_transfer_counter=counter)
            model = SimpleNamespace(external_body=object() if case.startswith("external") else None)
            runner = SimpleNamespace(_is_full_backend=case.startswith("full"),
                                     model_runner=SimpleNamespace(token_to_kv_pool=pool, model=model))
            barrier(runner)
            snapshot = capture(get_key, counter, False)
        events.put("captured")
        return snapshot

    mark(initial)
    with ThreadPoolExecutor(max_workers=1) as workers:
        def signal_error(error):
            if error.exception() is not None:
                events.put("failure")

        worker = workers.submit(consume)
        worker.add_done_callback(signal_error)
        try:
            first_event = events.get(timeout=8)
            if first_event == "failure":
                worker.result()
            mark(withheld)
            snapshot = worker.result(timeout=8)
        finally:
            # Resolve the extracted counter if setup fails while its reader is parked.
            counter.fail(index, RuntimeError("Incomplete diagnostic load"))
    landed = counter.finish(index)
    return {"case": case, "initiallyReady": list(initial), "completionOrder": ready, "waitedLayers": waits,
            "firstEvent": first_event, "landed": landed,
            "snapshotSha256": [hashlib.sha256(data).hexdigest() for data in snapshot]}


@contextmanager
def memory_fixture(payload):
    slots = [bytes([255]) * LAYER_BYTES for _ in range(LAYERS)]

    def load(group):
        for layer in group:
            slots[layer] = payload[layer]

    def capture(get_key, counter, eager):
        if eager:
            pool = SimpleNamespace(layer_transfer_counter=counter, start_layer=0, k_buffer=slots, _typed=lambda data: data)
            return [get_key(pool, 0)]
        return [slots[layer] for layer in LAYERS_UNDER_TEST]

    yield load, capture


@contextmanager
def gpu_fixture(path, payload):
    import torch
    from kvcr.types import MemoryRef

    length = LAYER_BYTES * LAYERS
    pinned = torch.empty(length + PAGE, dtype=torch.uint8, pin_memory=True)
    align = -pinned.data_ptr() % PAGE
    host = pinned[align:align + length]
    if not host.is_pinned() or host.data_ptr() % PAGE:
        raise ValueError("POSIX needs page-aligned pinned host staging")
    gpu = torch.full((LAYERS, LAYER_BYTES), 255, dtype=torch.uint8, device="cuda:0")
    observed = torch.empty((len(LAYERS_UNDER_TEST), LAYER_BYTES), dtype=torch.uint8, device="cuda:0")
    transfer_stream, forward_stream = torch.cuda.Stream(), torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=forward_stream):
        for destination, layer in enumerate(LAYERS_UNDER_TEST):
            observed[destination].copy_(gpu[layer])

    with disk_fixture(host, path, payload) as (api, keys, labels):
        groups = []

        def load(group):
            refs = {key: [MemoryRef(end_point_name=OWNER, label=labels[layer], element_index=layer * KEYS + index)
                          for layer in group] for index, key in enumerate(keys)}
            handle = api.deliver(refs)
            operation = api._core._g3._active[("g3_deliver", handle)]
            file_bytes = sum(desc.size for desc in operation.file_descriptors)
            if file_bytes != len(group) * LAYER_BYTES:
                raise ValueError("Unexpected native file descriptor bytes")
            deadline = time.monotonic() + 5
            while True:
                completed = list(api.poll_completed())
                if completed:
                    [(observed_handle, results)] = completed
                    if observed_handle != handle or set(results) != set(keys) or not all(x.success for x in results.values()):
                        raise RuntimeError("Unmatched native disk completion")
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Native disk read did not complete")
                time.sleep(.00005)
            with torch.cuda.stream(transfer_stream):
                for layer in group:
                    offset = layer * LAYER_BYTES
                    gpu[layer].copy_(host[offset:offset + LAYER_BYTES], non_blocking=True)
            transfer_stream.synchronize()
            groups.append({"layers": list(group), "fileBytes": file_bytes})

        def capture(get_key, counter, eager):
            torch.cuda.set_device(0)
            with torch.cuda.stream(forward_stream):
                if eager:
                    pool = SimpleNamespace(layer_transfer_counter=counter, start_layer=0, k_buffer=gpu, _typed=lambda data: data)
                    observed[0].copy_(get_key(pool, 0))
                else:
                    graph.replay()
            forward_stream.synchronize()
            return [row.cpu().numpy().tobytes() for row in (observed[:1] if eager else observed)]

        try:
            yield load, capture, groups
        finally:
            torch.cuda.synchronize()


def run(sources, gpu):
    result = {"kind": "kvcr-sglang-graph-g3", "schemaVersion": 1, "sglangRevision": REVISION,
              "pageBytes": PAGE, "keys": KEYS, "layers": LAYERS, "observedLayers": list(LAYERS_UNDER_TEST),
              "mode": "native-posix-cuda-graph" if gpu else "cpu-source-fixture", "sources": {}, "rows": []}
    if gpu:
        import torch
        from kvcr.runtime.core import _KVCRCore

        runtime = hashlib.sha256(Path(inspect.getfile(_KVCRCore)).read_bytes()).hexdigest()
        capability = list(torch.cuda.get_device_capability(0))
        if runtime != EXPECTED_CORE or capability != [10, 7] or PAGE != 65536:
            raise ValueError("Expected the qualified ARM64 KVCR / NVL72 stack")
        result.update(coreSha256=runtime, device=torch.cuda.get_device_name(0), capability=capability,
                      architecture=platform.machine(), nixlVersion=version("nixl"), kvcrVersion=version("kvcr"),
                      ucxTls=os.environ.get("UCX_TLS"), jobId=os.environ["SLURM_JOB_ID"])
    payload = payloads()
    with TemporaryDirectory(dir="/scratch" if gpu else None, prefix="kvcr-sglang-graph-") as temporary:
        data_file = Path(temporary) / "g3.data"
        pool = sources / "stock-pool.py"
        get_key = load_source(pool, "pool")
        result["sources"][pool.name] = hashlib.sha256(pool.read_bytes()).hexdigest()
        for impl in ("stock", "candidate"):
            counter, runner = (sources / f"{impl}-{kind}.py" for kind in ("counter", "runner"))
            for path in (counter, runner):
                result["sources"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            counter_type, barrier = load_source(counter, "counter"), load_source(runner, "runner")
            for case in CASES:
                if gpu:
                    with gpu_fixture(data_file, payload) as (load, capture, reads):
                        row = one_arm(case, counter_type, barrier, get_key, load, capture)
                    row["nativeReads"] = reads
                else:
                    with memory_fixture(payload) as (load, capture):
                        row = one_arm(case, counter_type, barrier, get_key, load, capture)
                    row["nativeReads"] = []
                result["rows"].append({"implementation": impl, **row})
    result.update(phase="complete", status="qualified")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    receipt = run(args.sources, args.gpu)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
