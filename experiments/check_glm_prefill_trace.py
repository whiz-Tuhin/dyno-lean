"""Join GLM prefill diagnostics and check rank-local intervals with Lean."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import tempfile

from dynosim.capture import json_bytes, sha256


MARKER = "DYNO_LEAN_GLM_PREFILL "
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROOT = Path(__file__).resolve().parents[1]
RANK_EVENTS = ("poolLoad", "poolPolled", "scheduled", "forward")


def read_events(paths):
    for path in paths:
        with path.open(errors="replace") as stream:
            for line in stream:
                if MARKER not in line:
                    continue
                line = ANSI.sub("", line).strip()
                if line.startswith("{"):
                    line = json.loads(line).get("message", "")
                if isinstance(line, str) and MARKER in line:
                    yield json.JSONDecoder().raw_decode(line.split(MARKER, 1)[1])[0]


def join(events, expected_requests=None):
    sequence_by_process = defaultdict(set)
    rpc = defaultdict(list)
    rank_requests = defaultdict(lambda: defaultdict(list))
    event_counts = Counter()
    for row in events:
        scope = row["scope"]
        process = scope, row["hostname"], row["pid"], row["processEpoch"]
        if (row.get("schemaVersion") != 1 or not scope or not row["hostname"]
                or row["sequence"] < 1 or row["sequence"] in sequence_by_process[process]):
            raise ValueError("invalid prefill recorder identity or duplicate sequence")
        sequence_by_process[process].add(row["sequence"])
        event = row["event"]
        event_counts[event] += 1
        if event == "rpc":
            rpc[(scope, row["clientId"])].append(row["requestId"])
        if event in ("poolLoad", "poolPolled"):
            rank_requests[(*process, row["rank"], row["nativeId"])][event].append(row)
        elif event in ("scheduled", "forward"):
            for request in row["requests"]:
                rank_requests[(*process, row["rank"], request["nativeId"])][event].append({**row, **request})

    if not event_counts or event_counts["limit"]:
        raise ValueError("missing capture or recorder event limit reached")
    if any(max(values) != len(values) for values in sequence_by_process.values()):
        raise ValueError("a process trace has dropped events")

    accepted = []
    seen_requests = set()
    reasons = Counter()
    profiled_markers = set()
    for (scope, _, _, _, _, _), group in rank_requests.items():
        # Batches can include requests that use only local cache or compute their entire prefix.
        if "poolLoad" not in group:
            continue
        reasons["recordedNativeLoads"] += len(group["poolLoad"])
        if len(group["poolLoad"]) != 1:
            reasons["repeatedNativeId"] += 1
            continue
        load = group["poolLoad"][0]
        if load["failed"] or not load["bytes"]:
            reasons["failedOrEmptyRead"] += 1
            continue
        if any(len(group[event]) != 1 for event in RANK_EVENTS):
            reasons["missingOrRepeatedBoundary"] += 1
            continue
        poll, schedule, forward = (group[event][0] for event in RANK_EVENTS[1:])
        if poll["failed"] or schedule["iteration"] != forward["iteration"] or schedule["clientId"] != forward["clientId"]:
            reasons["pollOrScheduleMismatch"] += 1
            continue
        matching_rpc = rpc[(scope, forward["clientId"])]
        if len(matching_rpc) != 1 or not matching_rpc[0] or (
                expected_requests is not None and matching_rpc[0] not in expected_requests):
            reasons["rpcJoinUnavailable"] += 1
            continue
        seen_requests.add(matching_rpc[0])
        if marker := forward.get("marker"):
            profiled_markers.add(marker)
        accepted.append({key: load[key] for key in ("queuedNs", "dequeuedNs", "slotReadyNs", "readFinishedNs")} | {
            "publishedNs": load["timestampNs"], "polledNs": poll["timestampNs"],
            "scheduledNs": schedule["timestampNs"], "forwardNs": forward["timestampNs"],
        })
    return accepted, {"events": dict(event_counts), "rankLoadCoverage": dict(reasons), "joinedRequests": len(seen_requests),
                      "nvtxMarkers": len(profiled_markers),
                      "expectedRequestsWithoutJoinedLoad": (len(expected_requests - seen_requests)
                                                             if expected_requests is not None else None)}


def verify(lean, rows, expected="accepted"):
    with tempfile.TemporaryDirectory(prefix="dyno-glm-prefill-") as directory:
        capture = Path(directory) / "prefill.json"
        capture.write_bytes(json_bytes({"schemaVersion": 1, "kind": "prefill-pool-timing", "rows": rows}))
        result = subprocess.run([str(lean), "check-prefill-pool-timing", str(capture)], text=True,
                                capture_output=True, timeout=60)
    verdict = json.loads(result.stdout)
    if verdict["status"] != expected or (result.returncode == 0) != (expected == "accepted"):
        raise ValueError(f"unexpected Lean verdict: {verdict}")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--server-ids", type=Path, required=True, help="JSON list from the independent frontend trace")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    ids = json.loads(args.server_ids.read_bytes())
    if (not isinstance(ids, list) or not ids or any(not isinstance(value, str) or not value for value in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("expected nonempty and unique Dynamo server IDs")
    rows, summary = join(read_events(args.logs), set(ids))
    args.output.write_bytes(json_bytes({"schemaVersion": 1, "kind": "glm-prefill-pool-timing", **summary,
                                        "leanVerdict": verify(args.lean, rows) if rows else None,
                                        "logsSha256": [sha256(path.read_bytes()) for path in args.logs],
                                        "serverIdsSha256": sha256(args.server_ids.read_bytes())}))


if __name__ == "__main__":
    main()
