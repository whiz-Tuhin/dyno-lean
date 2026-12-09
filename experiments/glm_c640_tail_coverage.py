"""Bound what one profiling window per prefill worker could explain in archived GLM c640."""

import argparse
from collections import defaultdict
from decimal import Decimal
from itertools import chain
import json
from pathlib import Path
from zipfile import ZipFile

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .glm_c640_profile_window import NS, REFERENCE


P90_TARGET_NS = 8_110_000_000


def maximum_intersections(intervals, duration_ns):
    # A window beginning at t can touch [start, end] exactly when start-duration <= t <= end.
    return maximum_starts((start - duration_ns, end) for start, end in intervals)[0]


def maximum_starts(intervals):
    points = [(when, order) for start, end in intervals for when, order in ((start, 0), (end, 1))]
    active = peak = 0
    best = None
    for when, order in sorted(points):
        active += 1 if order == 0 else -1
        if active > peak:
            peak, best = active, when
    return peak, best


def crossing_window(candidates, duration, measured, *, contain=False):
    """Find the best start for seeing enough prefill time to cross the TTFT target."""
    start, end = measured
    eligible = []
    for first, last, needed in candidates:
        if needed > min(duration, last - first):
            continue
        # With partial coverage the overlap must contain at least `needed` ns. With full
        # coverage, the original prefill must both start and end inside this window.
        low, high = (last - duration, first) if contain else (first + needed - duration, last - needed)
        low, high = max(start, low), min(end - duration, high)
        if low <= high:
            eligible.append((low, high))
    count, best = maximum_starts(eligible)
    return {"offers": count, "startRelativeToMeasuredNs": None if best is None else best - start}


def audit_coverage(archive, threshold_ns, durations):
    reference = json.loads(REFERENCE.read_bytes())
    extracted = archive / "extracted"
    client, trace = archive / "client.zip", extracted / "otel/traces.jsonl"
    digests = {name: audit.sha256(path) for name, path in (("client", client), ("trace", trace))}
    if any(reference["archivedInputSha256"][name] != digest for name, digest in digests.items()):
        raise ValueError("expected the pinned c640 client and OTel archive")
    outcomes, phases = audit.clients(client)
    with ZipFile(client) as archive:
        window = json.loads(archive.read(audit.PROFILE_WINDOW), parse_float=Decimal)
    measured_window = tuple(round(window[f"benchmark_{key}_time_unix"] * NS) for key in ("start", "end"))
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
    long_cache_rich = defaultdict(list)
    seen = set()
    for (trace_id, _), attempt in attempts.items():
        key = attempt["externalId"]
        if key in above:
            if key in seen:
                raise ValueError("a measured offer joins more than one prefill attempt")
            seen.add(key)
            span, = traces[trace_id][("engine.generate", "prefill")]
            row = outcomes[key]
            worker = row["prefillWorker"]
            by_worker[worker].append((span.start, span.end))
            prompt = row["reportedPrompt"]
            if prompt and prompt["tokens"] >= 65536 and 2 * prompt["cacheReadTokens"] >= prompt["tokens"]:
                long_cache_rich[worker].append((span.start, span.end, row["clientTtftNs"] - threshold_ns))
    missing = len(above - seen)
    shared_candidates = list(chain.from_iterable(long_cache_rich.values()))
    rows = []
    for seconds in durations:
        candidates = {worker: maximum_intersections(by_worker[worker], seconds * NS) for worker in sorted(logs)}
        overlapping = {worker: crossing_window(long_cache_rich[worker], seconds * NS, measured_window)
                       for worker in sorted(logs)}
        contained = {worker: crossing_window(long_cache_rich[worker], seconds * NS, measured_window, contain=True)
                     for worker in sorted(logs)}
        shared_overlap = crossing_window(shared_candidates, seconds * NS, measured_window)
        shared_contained = crossing_window(shared_candidates, seconds * NS, measured_window, contain=True)
        rows.append({"profileSecondsPerWorker": seconds, "maximumObservedCandidatesByWorker": candidates,
                     "upperCandidatesIncludingAllUnjoined": sum(candidates.values()) + missing,
                     "longCacheRichJoinedEnoughOverlapByWorker": overlapping,
                     "longCacheRichJoinedEnoughOverlap": sum(row["offers"] for row in overlapping.values()),
                     "longCacheRichJoinedFullPrefillByWorker": contained,
                     "longCacheRichJoinedFullPrefill": sum(row["offers"] for row in contained.values()),
                     "longCacheRichJoinedSharedStartEnoughOverlap": shared_overlap,
                     "longCacheRichJoinedSharedStartFullPrefill": shared_contained})
    cutoff_rank = (90 * len(outcomes) + 99) // 100
    already_below = len(outcomes) - len(above)
    return {"scope": "archived nearest-rank threshold counterfactual, independent capture start per prefill worker",
            "archivedJobId": reference["archivedJobId"], "thresholdNs": threshold_ns, "measuredOffers": len(outcomes),
            "warmupOffersExcluded": phases["warmup"], "requiredOffersUnderOrAtThreshold": cutoff_rank,
            "alreadyUnderOrAtThreshold": already_below, "additionalOffersRequired": max(0, cutoff_rank - already_below),
            "cohort": {"minPromptTokens": 65536, "minCacheReadPct": 50, "requiresIndependentAttemptJoin": True},
            "assumption": "Even eliminating all prefill time visible in the window must let each included offer "
                          "meet the threshold. Observed per-offer KV-reader advance is still required.",
            "unjoinedAboveThresholdOffersGrantedToUpperBound": missing, "rows": rows, "rawInputSha256": digests}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--threshold-ns", type=int, default=P90_TARGET_NS)
    parser.add_argument("--duration-secs", type=int, nargs="+", default=(15, 30, 45, 60, 90, 120, 180, 240))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threshold_ns <= 0 or any(seconds <= 0 for seconds in args.duration_secs):
        parser.error("use a positive cutoff and positive window durations")
    args.output.write_bytes(json_bytes(audit_coverage(args.archive, args.threshold_ns, args.duration_secs)))
