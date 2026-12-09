"""Bound what one profiling window per prefill worker could explain in archived GLM c640."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .glm_c640_profile_window import NS, REFERENCE


def maximum_intersections(intervals, duration_ns):
    # A window beginning at t can touch [start, end] exactly when start-duration <= t <= end.
    points = [(when, order) for start, end in intervals for when, order in ((start - duration_ns, 0), (end, 1))]
    active = peak = 0
    for _, order in sorted(points):
        active += 1 if order == 0 else -1
        peak = max(peak, active)
    return peak


def audit_coverage(archive, threshold_ns, durations):
    reference = json.loads(REFERENCE.read_bytes())
    extracted = archive / "extracted"
    client, trace = archive / "client.zip", extracted / "otel/traces.jsonl"
    digests = {name: audit.sha256(path) for name, path in (("client", client), ("trace", trace))}
    if any(reference["archivedInputSha256"][name] != digest for name, digest in digests.items()):
        raise ValueError("expected the pinned c640 client and OTel archive")
    outcomes, phases = audit.clients(client)
    paths = sorted(extracted.glob("*_prefill_w?.out"))
    worker_zero, = (path for path in paths if path.name.endswith("_prefill_w0.out"))
    logs = audit.prefill_logs(worker_zero, [path for path in paths if path != worker_zero])
    endpoints = audit.prefill_endpoints(logs)
    traces, _ = audit.traces(trace, outcomes)
    attempts = {}
    coverage, _ = audit.correlate(traces, outcomes, endpoints, attempts=attempts)
    if (len(logs) != 4 or len(outcomes) != reference["archivedProfiledRequests"]
            or len(attempts) != coverage.get("joined") or len(attempts) != reference["archiveAttemptBindings"]):
        raise ValueError("archived offers and independent worker bindings do not reconcile")

    above = {key for key, value in outcomes.items() if value["clientTtftNs"] > threshold_ns}
    by_worker = defaultdict(list)
    seen = set()
    for (trace_id, _), attempt in attempts.items():
        key = attempt["externalId"]
        if key in above:
            if key in seen:
                raise ValueError("a measured offer joins more than one prefill attempt")
            seen.add(key)
            span, = traces[trace_id][("engine.generate", "prefill")]
            by_worker[outcomes[key]["prefillWorker"]].append((span.start, span.end))
    missing = len(above - seen)
    rows = []
    for seconds in durations:
        candidates = {worker: maximum_intersections(by_worker[worker], seconds * NS) for worker in sorted(logs)}
        rows.append({"profileSecondsPerWorker": seconds, "maximumObservedCandidatesByWorker": candidates,
                     "upperCandidatesIncludingAllUnjoined": sum(candidates.values()) + missing})
    cutoff_rank = (90 * len(outcomes) + 99) // 100
    already_below = len(outcomes) - len(above)
    return {"scope": "archived nearest-rank threshold counterfactual, independent capture start per prefill worker",
            "archivedJobId": reference["archivedJobId"], "thresholdNs": threshold_ns, "measuredOffers": len(outcomes),
            "warmupOffersExcluded": phases["warmup"], "requiredOffersUnderOrAtThreshold": cutoff_rank,
            "alreadyUnderOrAtThreshold": already_below, "additionalOffersRequired": max(0, cutoff_rank - already_below),
            "unjoinedAboveThresholdOffersGrantedToUpperBound": missing, "rows": rows, "rawInputSha256": digests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--threshold-ns", type=int, default=8_110_000_000)
    parser.add_argument("--duration-secs", type=int, nargs="+", default=(15, 30, 45, 60, 90))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threshold_ns <= 0 or any(seconds <= 0 for seconds in args.duration_secs):
        parser.error("use a positive cutoff and positive window durations")
    args.output.write_bytes(json_bytes(audit_coverage(args.archive, args.threshold_ns, args.duration_secs)))
