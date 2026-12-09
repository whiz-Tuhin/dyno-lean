"""Join native pre-forward CUDA waits to the exact GLM-style forward that owns them."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, verify
from .glm_graph_launch_marker import ORDERING_WAIT_PREFIX, TORCH_CANARY_VERSION
from .glm_nsys_prefill import PREFIX, Timeline, ranges
from .qualify_glm_rubin_nsys_canary import IMAGE, check_capture_source


def check(capture, manifest, lean, job, manifest_sha):
    version = check_capture_source(capture, manifest, job, manifest_sha)
    runtime = json.loads((capture / "runtime.json").read_bytes())
    source, target, decoy = (runtime["streams"][key] for key in ("source", "target", "decoy"))
    controls = ("matching", "other-stream", "different-forward")
    if (runtime["torchVersion"] != TORCH_CANARY_VERSION or source[0] != target[0] or decoy[0] != target[0]
            or len({source[1], target[1], decoy[1]}) != 3
            or [case["control"] for case in runtime["cases"]] != list(controls) * 8):
        raise ValueError("the native canary did not exercise the sealed stream and ordering controls")

    database = capture / "canary.sqlite"
    rows, cases = [], []
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        markers = sorted(ranges(db, PREFIX + "ordering-canary/"), key=lambda mark: mark.start)
        waits = ranges(db, ORDERING_WAIT_PREFIX + PREFIX + "ordering-canary/")
        ordering = {mark.text.removeprefix(ORDERING_WAIT_PREFIX): mark for mark in waits}
        if len(markers) != 24 or len(ordering) != len(waits) or len(waits) != len(markers):
            raise ValueError("the profiler lost or duplicated a forward or ordering range")
        discovery = Timeline(db, discover_symbols=True, markers=markers)
        symbols = set()
        for marker in markers:
            matched, unresolved, reason = discovery.matched_kernels(marker)
            if reason or unresolved or len(matched) != 1 or not matched[0][1].graph:
                raise ValueError("the profiler did not identify exactly one graph kernel")
            symbols.add(matched[0][0].symbol)
        if len(symbols) != 1 or None in symbols:
            raise ValueError("the graph arms must produce the one expected kernel")
        timeline = Timeline(db, consumer_symbols=symbols, markers=markers, graph_launch_stream_markers=True)

        for trial, (marker, spec) in enumerate(zip(markers, runtime["cases"], strict=True)):
            control = spec["control"]
            wait = ordering[spec["waitMarker"]]
            linked_identity = control != "different-forward"
            row, reason = timeline.first_kernel(marker, consumer=True)
            if (reason != "joined" or not 0 <= wait.start < wait.end <= marker.start
                    or wait.thread != marker.thread or (spec["waitMarker"] == marker.text) != linked_identity):
                raise ValueError(f"control {trial} lost its ordered forward and wait identities")
            reader = row["kvReader"]
            stamp = reader.get("launchStreamMarker")
            if stamp is None or [stamp["contextId"], stamp["streamId"]] != target:
                raise ValueError("the real graph hook did not identify the receiving stream")
            receiver = (decoy if control == "other-stream" else target)[1]
            candidates = [(ready, event, sync) for (thread, _, context, stream), entries in timeline.event_waits.items()
                          if (thread, context, stream) == (marker.thread, target[0], receiver)
                          for start, end, ready, origin, event, sync in entries
                          if wait.start <= start < end <= wait.end and origin == source[1]]
            if len(candidates) != 1:
                raise ValueError("the intended CUDA wait was not observed inside its own range")
            ready, event, sync = candidates[0]
            linked = reader["externalEvent"]
            expected_marker = {"startNs": wait.start, "endNs": wait.end, "threadId": wait.thread,
                               "forwardMarkerId": spec["waitMarker"]}
            if (linked is not None) != (control == "matching") or (
                    linked and (linked["readyNs"], linked["eventId"], linked["eventSyncId"], linked["orderingWaitMarker"])
                    != (ready, event, sync, expected_marker)):
                raise ValueError("the checker credited an unrelated wait or lost the one marked for the graph")
            cases.append({"control": control, "waitStream": receiver, "waitReadyNs": ready,
                          "kernelStartNs": row["kernelStartNs"], "credited": linked is not None})
            rows.append(row)

    credited = Counter(case["control"] for case in cases if case["credited"])
    return {"schemaVersion": 1, "kind": "glm-executor-ordering-canary", "slurmJobId": job,
            "scope": "native wait controls on one Rubin GPU in the GLM image",
            "image": IMAGE, "nsysVersion": version, "inputManifestSha256": manifest_sha,
            "sqliteSha256": sha256(database.read_bytes()).hexdigest(), "streams": runtime["streams"], "cases": cases,
            "creditedByControl": {name: credited[name] for name in controls},
            "leanVerdict": verify(lean, rows, kind="prefill-gpu-timing"), "nativeGlmServingCaptures": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "manifest", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(check(args.capture, args.manifest, args.lean, args.job, args.manifest_sha)))
