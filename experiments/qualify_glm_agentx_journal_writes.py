"""Compare AgentX journal append strategies at the archived GLM request count."""

import argparse
import ast
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from dynosim.capture import json_bytes
from .glm_agentx_send_capture import KIND, PHASE_KIND, append_journals
from .glm_fixed_offers import read_journals


ROOT = Path(__file__).resolve().parents[1]
BASELINE_REVISION = "460a4b76507c6eeeef891425ec4c74612c63c9f8"
SOURCE = "experiments/glm_agentx_send_capture.py"
JOB = "501"


def original_writer(directory):
    source = subprocess.check_output(["git", "show", f"{BASELINE_REVISION}:{SOURCE}"], cwd=ROOT)
    install = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "install")
    emit = next(node for node in install.body if isinstance(node, ast.FunctionDef) and node.name == "emit")
    scope = {"os": os, "json": json, "output": directory, "job_id": JOB, "prefix": "baseline", "KIND": KIND}
    exec(compile(ast.Module(body=[emit], type_ignores=[]), SOURCE, "exec"), scope)
    return scope["emit"]


def exercise(directory, emit, requests):
    directory.mkdir()
    began = perf_counter_ns()
    began_cpu = process_time_ns()
    emit({"kind": PHASE_KIND, "phase": "warmup", "originUnixNs": 10})
    emit({"kind": PHASE_KIND, "phase": "profiling", "originUnixNs": 20})
    for index in range(requests):
        emit({"requestId": str(index), "bodySha256": f"{index % 8:064x}", "sentUnixNs": 100 + index})
    cpu_ns = process_time_ns() - began_cpu
    wall_ns = perf_counter_ns() - began
    log, = directory.glob("*.jsonl")
    with log.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    sends, origins = read_journals(directory, JOB)
    if len(sends) != requests or origins != {"warmup": 10, "profiling": 20}:
        raise ValueError("the journal lost captured sends or phase origins")
    return {"wallNs": wall_ns, "cpuNs": cpu_ns, "journalSha256": digest}


def check_fork(directory):
    directory.mkdir()
    mirror = directory / "mirror"
    mirror.mkdir()
    emit, close = append_journals(JOB, directory)
    try:
        emit({"requestId": "parent", "bodySha256": "a" * 64, "sentUnixNs": 1})
        child = os.fork()
        if child == 0:
            try:
                emit({"requestId": "child", "bodySha256": "b" * 64, "sentUnixNs": 2})
                emit({"kind": PHASE_KIND, "phase": "profiling", "originUnixNs": 1}, mirror)
            except BaseException:
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(child, 0)
        if status != 0:
            raise ValueError("journal append failed in the forked client process")
        own_log, = directory.glob(f"*-{os.getpid()}.jsonl")
        child_log, = directory.glob(f"*-{child}.jsonl")
        if json.loads(own_log.read_bytes())["requestId"] != "parent" or json.loads(child_log.read_bytes())["requestId"] != "child":
            raise ValueError("parent and child journal records were mixed")
        if read_journals(mirror, JOB) != ({}, {"profiling": 1}):
            raise ValueError("the profiling phase mirror lost its event")
        with patch("os.write", return_value=0):
            try:
                emit({"requestId": "partial"})
            except OSError as error:
                if "short append" not in str(error):
                    raise
            else:
                raise ValueError("the recorder accepted a short write")
    finally:
        close()


def qualify(directory, requests):
    check_fork(directory / "fork")
    cases = []
    for pair, modes in enumerate((("original", "reused"), ("reused", "original"), ("original", "reused")), 1):
        for mode in modes:
            path = directory / f"{pair}-{mode}"
            if mode == "original":
                result = exercise(path, original_writer(path), requests)
            else:
                emit, close = append_journals(JOB, path)
                try:
                    result = exercise(path, emit, requests)
                finally:
                    close()
            cases.append({"pair": pair, "mode": mode, **result})
    if len({case["journalSha256"] for case in cases}) != 1:
        raise ValueError("the recorder changed captured journal bytes")
    medians = {mode: {field: int(median(case[field] for case in cases if case["mode"] == mode))
                      for field in ("wallNs", "cpuNs")} for mode in ("original", "reused")}
    return {"kind": "glm-agentx-journal-write-qualification", "schemaVersion": 1,
            "scope": "Matched recorder writes on the desk filesystem with synthetic HTTP body digests",
            "baselineRevision": BASELINE_REVISION, "sends": requests, "measurements": cases, "median": medians,
            "journalBytesIdentical": True, "forkIsolationChecked": True, "phaseMirrorChecked": True,
            "shortWriteRejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sends", type=int, default=99_357)
    args = parser.parse_args()
    if args.sends <= 0:
        parser.error("a positive send count is required")
    with TemporaryDirectory(prefix="glm-journal-", dir=args.output.parent) as directory:
        result = qualify(Path(directory), args.sends)
    args.output.write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
