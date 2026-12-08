"""Decode-only graph flags and measured forward counters for pinned SGLang."""

import json
import os
from pathlib import Path
from threading import Thread

from dynosim.capture import json_bytes, sha256
from .vllm_nixl_receive_probe import patch_source


SOURCE_SHA256 = "b40efe0c7fb87d6f3baf5f9df3e755b9138247f82505183c564b4f8b1bc6663a"
MODEL_RUNNER_PATH = "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py"
CAPTURE_SIZES = (1, 2, 4, 8, 12, 16)
FIFO_ENV = "DYNO_LEAN_SGLANG_GRAPH_FIFO"
OUTPUT_ENV = "DYNO_LEAN_SGLANG_GRAPH_OUTPUT"
BEFORE = "sglang-decode-graph-before.json"
AFTER = "sglang-decode-graph-after.json"
MODES = ("NONE", "FULL")
enabled = FIFO_ENV in os.environ
_counters = None


def check_arguments(worker: list[str], candidate: bool, *, kv_pool_tokens: int) -> None:
    expected = {"--cuda-graph-backend-prefill": ["disabled"],
                "--cuda-graph-backend-decode": ["full" if candidate else "disabled"],
                "--max-total-tokens": [str(kv_pool_tokens)]}
    if candidate:
        expected["--cuda-graph-bs-decode"] = list(map(str, CAPTURE_SIZES))
    conflicts = {"--cuda-graph-config", "--disable-cuda-graph", "--disable-prefill-cuda-graph",
                 "--disable-piecewise-cuda-graph", "--disable-decode-cuda-graph", "--enforce-piecewise-cuda-graph",
                 "--enable-breakable-cuda-graph", "--cuda-graph-bs", "--cuda-graph-max-bs", "--cuda-graph-max-bs-decode"}
    if not candidate:
        conflicts.add("--cuda-graph-bs-decode")
    if (type(kv_pool_tokens) is not int or kv_pool_tokens <= 0
            or any(arg.partition("=")[0] in conflicts for arg in worker)):
        raise ValueError("conflicting or invalid SGLang graph and KV settings")
    for flag, values in expected.items():
        if worker.count(flag) != 1 or any(arg.startswith(flag + "=") for arg in worker):
            raise ValueError(f"expected exactly one {flag} in the SGLang worker arguments")
        index = worker.index(flag) + 1
        end = index + len(values)
        if worker[index:end] != values or (end < len(worker) and not worker[end].startswith("--")):
            raise ValueError(f"SGLang worker arguments differ from the sealed {flag}")


def decode_arguments(worker: list[str], candidate: bool, *, kv_pool_tokens: int) -> list[str]:
    arguments = [arg for arg in worker if arg != "--disable-cuda-graph"]
    arguments.extend(["--cuda-graph-backend-prefill", "disabled",
                      "--cuda-graph-backend-decode", "full" if candidate else "disabled",
                      "--max-total-tokens", str(kv_pool_tokens)])
    if candidate:
        arguments.extend(["--cuda-graph-bs-decode", *map(str, CAPTURE_SIZES)])
    check_arguments(arguments, candidate, kv_pool_tokens=kv_pool_tokens)
    return arguments


class DecodeGraphCounters:
    def __init__(self, fifo: Path, output: Path, prefill: str, decode: str):
        self.fifo, self.output = fifo, output
        self.prefill, self.decode = prefill, decode
        self.counts = (0, 0)
        Thread(target=self.snapshot, daemon=True, name="dyno-lean-sglang-graphs").start()

    def snapshot(self) -> None:
        for name in (BEFORE, AFTER):
            while True:
                with self.fifo.open("rb", buffering=0) as command:
                    marker = command.read(1)
                if marker == b"F":
                    break
                if marker:
                    return
            record = {"schemaVersion": 1, "workerPid": os.getpid(), "prefill": self.prefill, "decode": self.decode,
                      "counts": dict(zip(MODES, self.counts, strict=True))}
            path = self.output / name
            temporary = path.with_suffix(".tmp")
            temporary.write_bytes(json_bytes(record))
            temporary.replace(path)


def arm(graph) -> None:
    global _counters
    if _counters is not None:
        raise RuntimeError("the SGLang decode graph counters require one target model runner per worker")
    _counters = DecodeGraphCounters(Path(os.environ[FIFO_ENV]), Path(os.environ[OUTPUT_ENV]),
                                    graph.prefill.backend, graph.decode.backend)


def record(replayed: bool) -> None:
    # Model startup can run profiling forwards before the counter is armed.
    if _counters is not None:
        eager, full = _counters.counts
        _counters.counts = eager + (not replayed), full + replayed


def observed_delta(directory: Path, candidate: bool) -> dict[str, int]:
    before, after = [json.loads((directory / name).read_bytes()) for name in (BEFORE, AFTER)]
    for row in (before, after):
        if (row["schemaVersion"] != 1 or type(row["workerPid"]) is not int or row["workerPid"] <= 0
                or row["prefill"] != "disabled" or row["decode"] != ("full" if candidate else "disabled")
                or row["counts"].keys() != set(MODES)
                or any(type(value) is not int or value < 0 for value in row["counts"].values())
                or (not candidate and row["counts"]["FULL"])):
            raise ValueError("invalid SGLang decode counter snapshot")
    delta = {mode: after["counts"][mode] - before["counts"][mode] for mode in MODES}
    if before["workerPid"] != after["workerPid"] or min(delta.values()) < 0 or not sum(delta.values()):
        raise ValueError("inconsistent SGLang decode counter window")
    return delta


def instrument_runner(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("SGLang graph runner does not match the pinned GB300 source")
    imports = "from dataclasses import dataclass"
    startup = "        self.init_weight_exporter()\n\n    def init_startup_observability("
    finish = "        return output\n\n    def _maybe_execute_deferred_mamba_cow_and_clear("
    return patch_source(raw.decode(), (
        (imports, "from experiments import sglang_decode_graph as _dyno_graph\n" + imports),
        (startup, "        self.init_weight_exporter()\n"
                  "        if _dyno_graph.enabled and not self.is_draft_worker:\n"
                  "            if (self.device != 'cuda' or self.ps.tp_size != 1 or self.ps.pp_size != 1\n"
                  "                    or not self.spec_algorithm.is_none()):\n"
                  "                raise RuntimeError('SGLang decode graph counters require a single-rank CUDA target')\n"
                  "            _dyno_graph.arm(get_exec().graph.cuda_graph_config)\n\n"
                  "    def init_startup_observability("),
        (finish, "        if (_dyno_graph.enabled and self.device == 'cuda' and not self.is_draft_worker\n"
                 "                and forward_batch.forward_mode.is_decode() and forward_batch.batch_size):\n"
                 "            _dyno_graph.record(output.can_run_graph)\n" + finish),
    ), source.name)
