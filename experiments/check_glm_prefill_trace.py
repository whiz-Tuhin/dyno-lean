"""Join GLM prefill diagnostics and check rank-local intervals with Lean."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from pathlib import Path
import re
import subprocess
import tempfile

from dynosim.capture import json_bytes, sha256
from .glm_nsys_prefill import PREFIX, collect


MARKER = "DYNO_LEAN_GLM_PREFILL "
ANSI = re.compile(r"\x1b\[[0-9;]*m")
ROOT = Path(__file__).resolve().parents[1]
RANK_EVENTS = ("poolLoad", "poolPolled", "scheduled", "forward")
TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")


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


def independent_attempt(event, host, attempts):
    header = TRACEPARENT.fullmatch(event.get("traceparent") or "")
    attempt = attempts.get((header[1], event["requestId"])) if header else None
    if (attempt is not None and header[2] == attempt["prefillSpanId"]
            and event["hostname"] == host and attempt["host"] == host):
        return attempt
    return None


def workspace_samples(windows, rpc, expected_requests, attempts=None):
    rows = []
    coverage = Counter()
    for (scope, host, *_), observations in windows.items():
        budgets = observations["workspace"]
        forwards = observations["workspaceForward"]
        if len(budgets) != 1:
            coverage["missingOrAmbiguousWorkspace"] += 1
            continue
        sample = budgets[0]
        matched = []
        for candidate in sample["candidates"]:
            if candidate["clientId"] is None:
                continue
            servers = rpc[(scope, candidate["clientId"])]
            if len(servers) != 1:
                continue
            event, = servers
            if attempts is None:
                request = event["requestId"] if event["requestId"] in expected_requests else None
            else:
                attempt = independent_attempt(event, host, attempts)
                request = attempt["externalId"] if attempt is not None else None
                if request is None:
                    coverage["candidateWithoutIndependentAttempt"] += 1
            if request:
                matched.append({"nativeId": candidate["nativeId"], "offerId": request})
        if not matched:
            coverage["noMeasuredRequest"] += 1
            continue
        issued = None
        if len(forwards) == 1 and sample["timestampNs"] <= forwards[0]["timestampNs"]:
            issued = forwards[0]["issued"]
            if sorted(issued) != sorted(sample["admitted"]):
                coverage["changedForward"] += 1
        else:
            coverage["unjoinedForward"] += 1
        coverage["rankSamplesWithMeasuredRequest"] += 1
        rows.append({key: sample[key] for key in (
            "workspaceCap", "tokenBudget", "generationEstimate", "candidates", "admitted")} |
            {"issued": issued, **({"measuredCandidates": matched} if attempts is not None else {})})
    return rows, dict(coverage)


def join(events, expected_requests=None, *, marker_identities=None, workspace_rows=None,
         attempts=None, linked_rows=None, device_anchors=None):
    sequence_by_process = defaultdict(set)
    rank_clocks = {}
    rpc = defaultdict(list)
    rank_requests = defaultdict(lambda: defaultdict(list))
    windows = defaultdict(lambda: defaultdict(list))
    event_counts = Counter()
    for row in events:
        scope = row["scope"]
        process = scope, row["hostname"], row["pid"], row["processEpoch"]
        if (row.get("schemaVersion") != 1 or not scope or not row["hostname"]
                or row["sequence"] < 1 or row["sequence"] in sequence_by_process[process]):
            raise ValueError("invalid prefill recorder identity or duplicate sequence")
        sequence_by_process[process].add(row["sequence"])
        if "prefillMonotonicClock" in row:
            clock = row["prefillMonotonicClock"]
            if row["sequence"] != 1 or (clock is not None and (not isinstance(clock, str) or not clock)):
                raise ValueError("invalid monotonic clock identity in prefill recorder")
            rank_clocks[process] = clock
        event = row["event"]
        event_counts[event] += 1
        if event == "rpc":
            rpc[(scope, row["clientId"])].append(row)
        if workspace_rows is not None and event in ("workspace", "workspaceForward"):
            windows[(*process, row["rank"], row["iteration"])][event].append(row)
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
    for (scope, host, pid, epoch, rank, _), group in rank_requests.items():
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
        candidates = rpc[(scope, forward["clientId"])]
        if len(candidates) != 1 or not candidates[0]["requestId"] or (
                expected_requests is not None and candidates[0]["requestId"] not in expected_requests):
            reasons["rpcJoinUnavailable"] += 1
            continue
        rpc_event = candidates[0]
        request = rpc_event["requestId"]
        if attempts is not None:
            offer = independent_attempt(rpc_event, host, attempts)
            if offer is None:
                reasons["independentAttemptUnavailable"] += 1
                continue
        seen_requests.add(request)
        if marker := forward.get("marker"):
            if not isinstance(marker, str) or not marker.startswith(PREFIX):
                raise ValueError("unexpected GLM profiler marker")
            profiled_markers.add(marker)
            if marker_identities is not None:
                identity = forward["hostname"], forward["pid"], forward["threadId"]
                if marker_identities.setdefault(marker, identity) != identity:
                    raise ValueError("one marker belongs to more than one host process or thread")
        accepted.append({key: load[key] for key in ("queuedNs", "dequeuedNs", "slotReadyNs", "readFinishedNs")} | {
            "publishedNs": load["timestampNs"], "polledNs": poll["timestampNs"],
            "scheduledNs": schedule["timestampNs"], "forwardNs": forward["timestampNs"],
        })
        if "peerGroups" in load:
            accepted[-1]["peerReads"] = {"localPeer": load["localPeer"], "bytes": load["bytes"],
                                        "groups": load["peerGroups"]}
        if load.get("leaseDeadlineNs") is not None:
            accepted[-1]["leaseDeadlineNs"] = load["leaseDeadlineNs"]
        if clock := rank_clocks.get((scope, host, pid, epoch)):
            accepted[-1]["monotonicClock"] = clock
        if marker and device_anchors is not None and forward.get("markerPushedNs") is not None:
            anchor = (host, forward["pid"], forward["threadId"], forward["timestampNs"], forward["markerPushedNs"])
            if device_anchors.setdefault(marker, anchor) != anchor:
                raise ValueError("one NVTX marker belongs to multiple host timing records")
            accepted[-1]["deviceMarker"] = marker
        if linked_rows is not None and attempts is not None:
            linked_rows.append((offer["externalId"], rank, accepted[-1]))
    summary = {"events": dict(event_counts), "rankLoadCoverage": dict(reasons), "joinedRequests": len(seen_requests),
               "nvtxMarkers": len(profiled_markers),
               "expectedRequestsWithoutJoinedLoad": (len(expected_requests - seen_requests)
                                                      if expected_requests is not None else None)}
    if workspace_rows is not None:
        rows, summary["workspaceCoverage"] = workspace_samples(windows, rpc, expected_requests or set(), attempts)
        workspace_rows.extend(rows)
    return accepted, summary


def verify(lean, rows, expected="accepted", *, kind="prefill-pool-timing"):
    with tempfile.TemporaryDirectory(prefix="dyno-glm-prefill-") as directory:
        capture = Path(directory) / "prefill.json"
        capture.write_bytes(json_bytes({"schemaVersion": 1, "kind": kind, "rows": rows}))
        result = subprocess.run([str(lean), f"check-{kind}", str(capture)], text=True,
                                capture_output=True, timeout=60)
    verdict = json.loads(result.stdout)
    if verdict["status"] != expected or (result.returncode == 0) != (expected == "accepted"):
        raise ValueError(f"unexpected Lean verdict: {verdict}")
    return verdict


def profile_path(raw):
    host, separator, path = raw.partition("=")
    if not separator or not host or not path:
        raise argparse.ArgumentTypeError("expected HOST=NSIGHT_SQLITE")
    return host, Path(path)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--server-ids", type=Path, required=True, help="JSON list from the independent frontend trace")
    parser.add_argument("--nsys", action="append", type=profile_path, default=[], help="HOST=NSIGHT_SQLITE, repeat as needed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    ids = json.loads(args.server_ids.read_bytes())
    if (not isinstance(ids, list) or not ids or any(not isinstance(value, str) or not value for value in ids)
            or len(ids) != len(set(ids))):
        raise ValueError("expected nonempty and unique Dynamo server IDs")
    markers = {}
    workspace_rows = []
    rows, summary = join(read_events(args.logs), set(ids), marker_identities=markers, workspace_rows=workspace_rows)
    gpu = {}
    if args.nsys:
        captured, coverage = collect(args.nsys, markers)
        gpu = {"profilerCoverage": coverage,
               "gpuLeanVerdict": verify(args.lean, captured, kind="prefill-gpu-timing") if captured else None,
               "nsightExportsSha256": [digest(path) for _, path in args.nsys]}
    args.output.write_bytes(json_bytes({"schemaVersion": 1, "kind": "glm-prefill-pool-timing", **summary,
                                        "leanVerdict": verify(args.lean, rows) if rows else None,
                                        "workspaceLeanVerdict": (verify(args.lean, workspace_rows, kind="prefill-workspace")
                                                                 if workspace_rows else None),
                                        **gpu, "logsSha256": [digest(path) for path in args.logs],
                                        "serverIdsSha256": sha256(args.server_ids.read_bytes())}))


if __name__ == "__main__":
    main()
