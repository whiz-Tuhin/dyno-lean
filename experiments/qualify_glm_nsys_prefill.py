"""Qualify GLM's profiler join with emitted fixture marks and a real CUDA archive."""

import argparse
from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, digest, join, verify
from .glm_nsys_prefill import Range, Timeline, collect, ranges
from .qualify_glm_prefill_trace import build_adapter, clock, drive, probe_module
from .stage_glm_prefill_trace import ADAPTER, PROBE


def write_fixture(path, markers, *, graph_first=True):
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS (text TEXT, textId INTEGER, start INTEGER, end INTEGER,
                                      globalTid INTEGER, endGlobalTid INTEGER, eventType INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, globalTid INTEGER,
                                                      correlationId INTEGER, nameId INTEGER, returnValue INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER AS SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME;
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, globalPid INTEGER,
                                                     correlationId INTEGER, deviceId INTEGER, contextId INTEGER,
                                                     streamId INTEGER);
            INSERT INTO StringIds VALUES (10, 'cudaGraphLaunch_v10000'), (11, 'cudaLaunchKernel_v7000'),
                                         (12, 'cuLaunchKernelEx');
        """)
        for ordinal, (name, (_, pid, tid)) in enumerate(markers.items(), 1):
            when, thread, graph = 1000 * ordinal, pid << 24 | tid, graph_first and ordinal == 1
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?, NULL, ?, ?, ?, ?, 59)",
                       (name, when, when + 40, thread, thread))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?, ?, ?, ?, ?, 0)",
                       (when + 5, when + 20, thread, ordinal, 10 if graph else 11))
            if not graph:
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (?, ?, ?, ?, 12, 0)",
                           (when + 8, when + 17, thread, ordinal))
            # The graph's first child begins before the API returns. The eager kernel starts after the host range.
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, ?, ?, 0, 1, 7)",
                       (when + (17 if graph else 60), when + 75, pid << 24, ordinal))
        db.commit()


def perturb(path, name, statements, profiles, markers):
    with closing(sqlite3.connect(path)) as db:
        for statement in statements:
            db.execute(statement)
        db.commit()
    rows, coverage = collect(profiles, markers)
    if len(rows) != 1 or coverage.get(name) != 1:
        raise ValueError(f"expected one {name} and one valid marker: {coverage}")
    return coverage


def fixture(overlay, lean):
    import numpy as np

    os.environ.update(DYNO_LEAN_GLM_TRACE_SCOPE="glm-nsys-fixture", DYNO_LEAN_GLM_PREFILL_TRACE="1",
                      DYNO_LEAN_GLM_PREFILL_NVTX="1")
    source_clock, events, emitted = clock(), [], set()

    @contextmanager
    def native_range(name):
        emitted.add(name)
        yield

    torch = ModuleType("torch")
    torch.cuda = ModuleType("torch.cuda")
    torch.cuda.nvtx = NS(range=native_range)
    sys.modules["torch"] = torch
    sys.modules["torch.cuda"] = torch.cuda
    worker = probe_module(overlay / PROBE, "glm_nsys_worker_fixture", 701, source_clock, events)
    rpc = probe_module(overlay / PROBE, "glm_nsys_rpc_fixture", 702, source_clock, events)
    cls = build_adapter(overlay / ADAPTER, worker, source_clock, np)
    sampled = (native for native in range(1, 4096) if worker.selected(native))
    drive(cls, worker, rpc, source_clock, np, next(sampled), 101)
    drive(cls, worker, rpc, source_clock, np, next(sampled), 102, early_schedule=True)
    markers = {}
    rows, _ = join(events, {"server-101", "server-102"}, marker_identities=markers)
    forwards = [row for row in events if row["event"] == "forward"]
    if (len(rows) != 2 or set(markers) != emitted
            or not all(row["timestampNs"] < row["markerPushedNs"] for row in forwards)):
        raise ValueError("staged GLM forward markers did not match their corresponding rank events")
    host = next(iter(markers.values()))[0]
    with tempfile.TemporaryDirectory(prefix="glm-nsys-qualification-") as directory:
        path = Path(directory) / "fixture.sqlite"
        profiles = [(host, path)]
        write_fixture(path, markers)
        gpu, coverage = collect(profiles, markers)
        positive = verify(lean, gpu, kind="prefill-gpu-timing")
        if (coverage["joined"] != 2 or positive["details"]["graphLaunches"] != 1
                or positive["details"]["kernelBeganBeforeApiReturn"] != 1):
            raise ValueError("fixture lost a graph or asynchronous eager launch")
        bad = {**gpu[0], "kernelStartNs": gpu[0]["apiStartNs"] - 1}
        rejected = verify(lean, [bad], "rejected", kind="prefill-gpu-timing")
        controls = {}
        for label, statements in (
            ("profiler_identity_mismatch", ("UPDATE NVTX_EVENTS SET globalTid=globalTid+1 WHERE start=1000",)),
            ("launch_without_valid_kernel", ("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET globalPid=globalPid+(1<<24) WHERE correlationId=1",)),
            ("possible_earlier_unresolved_launch", ("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME "
                                                   "SELECT 1001,1003,globalTid,9,11,0 FROM NVTX_EVENTS WHERE start=1000",)),
        ):
            path.unlink()
            write_fixture(path, markers)
            controls[label] = perturb(path, label, statements, profiles, markers)
    return {"leanVerdict": positive, "profilerCoverage": coverage, "controls": controls,
            "emittedHostMarkerBrackets": len(forwards),
            "invertedDeviceTimeControl": rejected["reason"]}


def archive(sqlite_path, lean):
    with closing(sqlite3.connect(sqlite_path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        timeline = Timeline(db)
        cub = [timeline.first_kernel(mark) for mark in ranges(db, "cub::DeviceScan::InclusiveScan")]
        measured = [row for row, _ in cub if row is not None]
        graph = None
        for apis in timeline.by_thread.values():
            for call in apis:
                if not call.graph:
                    continue
                # The archive has no GLM marks. Bracket a real graph API using its recorded host boundaries.
                row, _ = timeline.first_kernel(Range("api-bracket", call.start, call.end, call.thread, call.thread))
                if row and row["graphLaunch"] and row["kernelStartNs"] < row["apiEndNs"]:
                    graph = row
                    break
    if not measured or graph is None:
        raise ValueError("archive lacks the NVTX and real graph controls")
    return {"sha256": digest(sqlite_path), "nativeScanMarkers": len(cub), "joinedNativeScanMarkers": len(measured),
            "nativeMarkerLeanVerdict": verify(lean, measured, kind="prefill-gpu-timing"),
            "realGraphApiWithConstructedRangeLeanVerdict": verify(lean, [graph], kind="prefill-gpu-timing")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    result = {"schemaVersion": 1, "kind": "glm-prefill-nsys-qualification", "fixture": fixture(args.overlay, args.lean),
              "archive": archive(args.archive, args.lean)}
    args.output.write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
