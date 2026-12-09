"""Check the native CUDA launch stream against positive and negative wait controls."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, verify
from .glm_nsys_prefill import Timeline, ranges
from .qualify_glm_rubin_nsys_canary import IMAGE, check_capture_source


JOB = "275456"
MANIFEST = "33073c748998f08243283c54934333d39d5348c33b644f9c778200098a9fce52"
MARKER = "dyno_lean.c640_stream_canary/"


def check(capture: Path, manifest: Path, lean: Path) -> dict:
    version = check_capture_source(capture, manifest, JOB, MANIFEST)
    runtime = json.loads((capture / "runtime.json").read_bytes())
    source, target, decoy = (runtime["streams"][key] for key in ("source", "target", "decoy"))
    if source[0] != target[0] or decoy[0] != target[0] or len({source[1], target[1], decoy[1]}) != 3:
        raise ValueError("the canary needs three distinct streams in one CUDA context")

    database = capture / "canary.sqlite"
    rows, cases = [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        markers = sorted(ranges(db, MARKER), key=lambda mark: mark.start)
        expected = [f"{MARKER}{trial:02d}/{'same' if trial % 2 == 0 else 'other'}" for trial in range(24)]
        if [mark.text for mark in markers] != expected:
            raise ValueError("the canary did not capture the full alternating control sequence")
        symbols = Timeline(db, discover_symbols=True, markers=markers)
        graph_matches = []
        for marker in markers:
            matches, unresolved, reason = symbols.matched_kernels(marker)
            # The source stream also launches the delay kernel within the outer range.
            graph = [pair for pair in matches if pair[1].graph]
            if unresolved or reason or len(graph) != 1:
                raise ValueError("a canary marker lacks one exact graph child")
            graph_matches.append(graph[0])
        symbol, = {kernel.symbol for kernel, _ in graph_matches}
        if not symbol:
            raise ValueError("the exported canary kernel has no symbol")

        stock = Timeline(db, consumer_symbols={symbol}, markers=markers)
        anchored = Timeline(db, consumer_symbols={symbol}, markers=markers, graph_launch_stream_markers=True)
        for index, (marker, (kernel, call)) in enumerate(zip(markers, graph_matches, strict=True)):
            row, verdict = anchored.first_kernel(marker, consumer=True)
            baseline, stock_verdict = stock.first_kernel(marker, consumer=True)
            if verdict != "joined" or stock_verdict != "joined":
                raise ValueError("the exported graph child could not be joined by both collectors")
            reader = row["kvReader"]
            stamp = reader.get("launchStreamMarker")
            if stamp is None or (stamp["contextId"], stamp["streamId"]) != tuple(target):
                raise ValueError("an annotated graph launch did not identify the known host stream")

            same = index % 2 == 0
            expected_stream = (target if same else decoy)[1]
            waits = [(stream, ready, source_stream, event, generation)
                     for (thread, device, context, stream), entries in anchored.event_waits.items()
                     if (thread, device, context) == (call.thread, kernel.device, kernel.context)
                     for start, end, ready, source_stream, event, generation in entries
                     if marker.start <= start < end <= call.start]
            if len(waits) != 1 or waits[0][0] != expected_stream or waits[0][2] != source[1]:
                raise ValueError("the declared control wait was not independently observed on its expected stream")
            _, ready, _, event, generation = waits[0]
            linked = reader["externalEvent"]
            if same != (linked is not None) or (linked and (linked["eventId"], linked["eventSyncId"], linked["readyNs"])
                                                != (event, generation, ready)):
                raise ValueError("the collector credited a different wait or missed the launch-stream wait")
            rows.append(row)
            cases.append({"sameLaunchStream": same, "waitStreamId": expected_stream, "childStreamId": kernel.stream,
                          "eventReadyNs": ready, "graphApiEndNs": call.end, "kernelStartNs": kernel.start,
                          "stockLinked": baseline["kvReader"]["externalEvent"] is not None,
                          "annotatedLinked": linked is not None})
    checked = verify(lean, rows, kind="prefill-gpu-timing")
    return {"schemaVersion": 1, "kind": "glm-c640-rubin-graph-stream-canary", "slurmJobId": JOB,
            "scope": "native alternate-stream controls on one Rubin GPU in the GLM image",
            "image": IMAGE, "nsysVersion": version, "inputManifestSha256": MANIFEST, "runtime": runtime,
            "sqliteSha256": sha256(database.read_bytes()).hexdigest(), "cases": cases,
            "sameStreamWaitsLinked": sum(row["annotatedLinked"] for row in cases if row["sameLaunchStream"]),
            "otherStreamWaitsCredited": sum(row["annotatedLinked"] for row in cases if not row["sameLaunchStream"]),
            "stockWaitsLinked": sum(row["stockLinked"] for row in cases),
            "decoyReadyAfterKernel": sum(not row["sameLaunchStream"] and row["eventReadyNs"] > row["kernelStartNs"]
                                         for row in cases),
            "leanVerdict": checked, "nativeGlmServingCaptures": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(check(args.capture, args.manifest, args.lean)))
