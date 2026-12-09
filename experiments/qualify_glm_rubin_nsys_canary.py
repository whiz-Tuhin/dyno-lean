"""Check the actual Nsight export from the pinned GLM image's Rubin canary."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, verify
from .glm_nsys_prefill import Timeline, ranges


JOB = "275359"
MANIFEST = "5cf9ad2db75e75f03c9234a10e5f8827d0c747decc125dcb90361a0b93ad5cfd"
IMAGE = ("nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@"
         "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4")
MARKER = "dyno_lean.c640_smoke.cuda_graph_consumer"


def check_capture_source(capture: Path, manifest: Path, job: str, manifest_sha: str) -> str:
    raw = manifest.read_bytes()
    if sha256(raw).hexdigest() != manifest_sha:
        raise ValueError("the smoke inputs are not from the sealed canary")
    names = [line.split("  ", 1)[1] for line in raw.decode().splitlines()]
    output = (capture / "inputs.log").read_text().splitlines()
    if output != ["inputs.sha256: OK", *(f"{name}: OK" for name in names)]:
        raise ValueError("the canary did not verify every submitted input")

    def control(path: str) -> dict:
        return json.loads((capture / "control" / path).read_bytes())

    ready = control("ready/canary-0.json")
    client = control("client.json")
    acks = [control(f"acks/{index:06d}/canary-0.json") for index in (1, 2)]
    log = (capture / "smoke.log").read_text()
    version = re.search(r"NVIDIA Nsight Systems version (\S+)", log)
    wrapper = re.search(r"DYNO_LEAN_GLM_CUDA_PROFILE (\d+) \S+ --session-new=(\S+)", log)
    if (IMAGE not in log or not version or not wrapper or wrapper.groups() != (job, ready.get("session"))
            or not ready.get("ok") or not all(ack.get("ok") for ack in acks)
            or client.get("completed") != 1 or client.get("active") is not False
            or "10.7" not in (capture / "gpus.csv").read_text()):
        raise ValueError("the native wrapper, acknowledgments or Rubin inventory differ")
    return version.group(1)


def check(capture: Path, manifest: Path, lean: Path) -> dict:
    version = check_capture_source(capture, manifest, JOB, MANIFEST)
    database = capture / "canary.sqlite"
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        markers = ranges(db, MARKER)
        discovered = Timeline(db, discover_symbols=True, markers=markers)
        launches = [discovered.matched_kernels(marker) for marker in markers]
        if len(markers) != 40 or any(unresolved or reason or len(matches) != 1
                                     for matches, unresolved, reason in launches):
            raise ValueError("the canary lost a graph marker or contained an ambiguous launch")
        graph_kernels = [matches[0][0] for matches, _, _ in launches]
        symbol, = set(kernel.symbol for kernel in graph_kernels)
        if not symbol or not all(kernel.graph_node for kernel in graph_kernels):
            raise ValueError("the canary export lacks the expected single graph child")

        timeline = Timeline(db, consumer_symbols={symbol}, markers=markers)
        joined = [timeline.first_kernel(marker, consumer=True) for marker in markers]
        if any(reason != "joined" or not row["graphLaunch"] for row, reason in joined):
            raise ValueError("a runtime graph launch could not be joined to its device node")
        rows = [row for row, _ in joined]
        table_names = ("NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_RUNTIME",
                       "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "CUPTI_ACTIVITY_KIND_CUDA_EVENT")
        counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in table_names}
        graph_trace = "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in tables
        waits = Counter()
        for key, value in timeline.event_waits.items():
            waits[key[-1]] += len(value)
    reported = json.loads((capture / "observations.json").read_bytes())
    if reported != {**{table: count for table, count in counts.items() if table != "CUPTI_ACTIVITY_KIND_CUDA_EVENT"},
                    "kernelRowsWithGraphNode": len(rows)} or sum(waits.values()) != 40:
        raise ValueError("the benchmark's table counts or linked CUDA wait API count changed")
    lean_result = verify(lean, rows, kind="prefill-gpu-timing")
    return {"schemaVersion": 1, "kind": "glm-c640-rubin-nsys-canary", "slurmJobId": JOB, "cluster": "Rhea",
            "scope": "native one-GPU CUDA graph and event smoke in the pinned GLM image on Rubin",
            "image": IMAGE, "nsysVersion": version, "inputManifestSha256": MANIFEST,
            "sqliteSha256": sha256(database.read_bytes()).hexdigest(), "tableCounts": counts,
            "observedKernelSymbol": symbol, "graphLaunchesJoined": len(rows), "graphLaunchActivityTable": graph_trace,
            "graphNodeStreams": dict(Counter(kernel.stream for kernel in graph_kernels)),
            "eventWaitStreams": waits,
            "readerLaunchesWithProvenExternalWait": sum(row["kvReader"]["externalEvent"] is not None for row in rows),
            "leanVerdict": lean_result, "nativeGlmServingCaptures": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(check(args.capture, args.manifest, args.lean)))
