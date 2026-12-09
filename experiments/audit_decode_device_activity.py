"""Check how much of a decode batch's CUDA span contains observed device activity."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .check_ranked_first_decode import ranked_markers, ranked_profiler_batches
from .vllm_decode_gpu_trace import BATCH, decode_batches
from .vllm_ranked_first_decode import MARKER


DEVICE_ACTIVITY = {"kernel": "launch", "gpu_memcpy": "memcpy", "gpu_memset": "memset"}


def joined_submission_gaps(activity, apis, origin):
    active_until = origin
    gaps = []
    for index, (left, right, operation, correlation) in enumerate(activity):
        if active_until < left:
            tied = index + 1 < len(activity) and activity[index + 1][0] == left
            matching = apis.get((correlation, DEVICE_ACTIVITY[operation]), ())
            if not tied and len(matching) == 1:
                (entry, exit_time), = matching
                if entry <= left:
                    gaps.append({"interval": {"startNs": active_until - origin, "endNs": left - origin},
                                 "apiEntryNs": entry - origin, "apiExitNs": exit_time - origin})
        active_until = max(active_until, right)
    return gaps


def activity_windows(events):
    ranked = any(event.get("ph") == "X" and event.get("cat") == "user_annotation"
                 and event.get("name", "").startswith(MARKER) for event in events)
    if ranked:
        marks, _, pid = ranked_markers(events)
        scope = "ranked-model-forward"
        batches = ranked_profiler_batches(events, marks, include_kernel_intervals=True)
    else:
        scope = "decode-step"
        batches, _ = decode_batches(events, include_kernel_intervals=True)
        pid = next((event["pid"] for event in events if event.get("ph") == "X"
                    and event.get("cat") == "user_annotation"
                    and event.get("name", "").startswith(BATCH)), None)

    by_device = defaultdict(list)
    apis = defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        args = event.get("args", {})
        correlation = args.get("correlation")
        if category in DEVICE_ACTIVITY:
            device = args.get("device", event.get("pid"))
            beginning = round(event["ts"] * 1000)
            ending = round((event["ts"] + event["dur"]) * 1000)
            if beginning < ending:
                by_device[device].append((beginning, ending, category,
                                          correlation if type(correlation) is int and correlation > 0 else 0))
        elif category in {"cuda_driver", "cuda_runtime"} and event.get("pid") == pid:
            if type(correlation) is int and correlation > 0 and event["dur"] >= 0:
                for operation in DEVICE_ACTIVITY.values():
                    if operation in event["name"].lower():
                        apis[(correlation, operation)].append(
                            (round(event["ts"] * 1000), round((event["ts"] + event["dur"]) * 1000)))
    indexes = {}
    for device, activity in by_device.items():
        activity.sort()
        indexes[device] = ([start for start, *_ in activity],
                           list(accumulate((end for _, end, *_ in activity), max)))

    windows = []
    for row in batches:
        if "deviceStartUs" not in row:
            continue
        start = round(row["deviceStartUs"] * 1000)
        end = round(row["deviceEndUs"] * 1000)
        device = row["device"]
        starts, max_ends = indexes[device]
        first = bisect_right(max_ends, start)
        last = bisect_left(starts, end)
        active = [(left, right, operation, correlation)
                  for left, right, operation, correlation in by_device[device][first:last] if right > start]
        overlap = [{"startNs": max(start, left) - start, "endNs": min(end, right) - start}
                   for left, right, *_ in active]
        kernels = []
        for left, right in row["correlatedKernelIntervalsUs"]:
            left_ns, right_ns = round(left * 1000), round(right * 1000)
            if left_ns < right_ns:
                kernels.append({"startNs": left_ns - start, "endNs": right_ns - start})
        windows.append({"batch": row["batch"], "spanNs": end - start,
                        "correlatedKernels": kernels, "observedActivity": overlap,
                        "submissionGaps": joined_submission_gaps(active, apis, start)})
    return scope, len(batches), windows


def audit(trace, checker):
    raw = trace.read_bytes()
    events = json.loads(gzip.decompress(raw) if trace.suffix == ".gz" else raw)["traceEvents"]
    scope, marked, windows = activity_windows(events)
    digest = sha256(raw).hexdigest()
    with TemporaryDirectory(prefix="dyno-device-activity-") as directory:
        path = Path(directory) / "activity.json"
        path.write_text(json.dumps({"schemaVersion": 1, "kind": "decode-device-activity",
                                    "sourceSha256": digest, "scope": scope, "windows": windows}))
        result = subprocess.run([str(checker), "check-device-activity", str(path)], capture_output=True,
                                text=True, timeout=60)
    verdict = json.loads(result.stdout)
    return {"kind": "decode-device-activity-audit", "schemaVersion": 1, "scope": scope,
            "rawTraceSha256": digest, "markedBatches": marked, "batchesWithoutDevice": marked - len(windows),
            "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.trace, args.checker.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["leanVerdict"]["status"] == "accepted" else 1)


if __name__ == "__main__":
    main()
