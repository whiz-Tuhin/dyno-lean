"""Bound what one profiling window per prefill worker could explain in archived GLM c640."""

import argparse
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dynosim.capture import json_bytes
from . import audit_glm_c640 as audit
from .check_glm_pair_witness import LEAN
from .glm_c640_profile_window import NS, REFERENCE
from .glm_phase_profile_control import seconds_ns
from .prepare_glm_c640_capture import BASELINE_SHA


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


def screen_settings(packet, component):
    manifest = json.loads(packet.read_bytes())
    if (manifest["kind"] != "glm-c640-capture-packet" or manifest["archivedConfigSha256"] != BASELINE_SHA
            or manifest.get("profileWindowBasis") != "agentx-profiling-phase"):
        raise ValueError("use the sealed c640 capture packet with a phase-relative offset")
    record = json.loads(component.read_bytes())
    if record["kind"] != "glm-nixl-native-consumer" or str(record["slurmJobId"]) != "275131":
        raise ValueError("use the checked Rubin native-consumer experiment")
    cell, = (cell for cell in record["cells"] if cell["bytesPerPeer"] == 2**30 and not cell["gated"])
    cap = max(row["consumerGainNs"] for row in cell["contrasts"])
    if not cell["openStreamCarryThrough"] or cap <= 0:
        raise ValueError("the native component experiment did not establish open-stream carry-through")
    return (seconds_ns(manifest["profileDelaySecs"]), seconds_ns(manifest["profileDurationSecs"]), cap,
            {"captureManifestSha256": audit.sha256(packet), "nativeComponentReceiptSha256": audit.sha256(component),
             "nativeComponentJobId": record["slurmJobId"]})


def audit_advance_screen(outcomes, prefill_spans, measured, settings, target, required, lean, input_path=None):
    offset, duration, component_cap, inputs = settings
    start = measured[0] + offset
    if offset < 0 or duration <= 0 or start + duration > measured[1]:
        raise ValueError("the selected capture window must fit in measured traffic")
    offers, candidates = [], []
    for key, row in outcomes.items():
        ttft = row["clientTtftNs"]
        cohort_budget = window_budget = 0
        if key in prefill_spans:
            first, last = prefill_spans[key]
            cohort_budget = last - first
            window_budget = max(0, min(last, start + duration) - max(first, start))
            if 0 < ttft - target <= cohort_budget:
                candidates.append((first, last, ttft - target))
        offers.append({"clientTtftNs": ttft, "joinedCohortBudgetNs": cohort_budget, "captureWindowBudgetNs": window_budget})

    def best(cap):
        return crossing_window((item for item in candidates if item[2] <= cap), duration, measured)

    minimum_best_cap = 0
    if required:
        eligible_caps = sorted({needed for _, _, needed in candidates})
        index = bisect_left(eligible_caps, required, key=lambda cap: best(cap)["offers"])
        minimum_best_cap = eligible_caps[index] if index < len(eligible_caps) else None
    caps = {component_cap, 250_000_000, 500_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000}
    if minimum_best_cap:
        caps.add(minimum_best_cap)
    caps = sorted(caps)
    payload = json_bytes({"schemaVersion": 1, "kind": "serving-advance-screen", "targetNs": target,
                          "capsNs": caps, "offers": offers})
    with TemporaryDirectory(prefix="dyno-glm-advance-screen-") as tmp:
        path = Path(tmp) / "screen.json"
        path.write_bytes(payload)
        receipt = json.loads(subprocess.check_output([str(lean), "check-serving-advance-screen", str(path)], timeout=120))
    if receipt["reason"] != "serving_advance_screen_checked" or receipt["details"]["screen"]["additionalCrossingsRequired"] != required:
        raise ValueError("Lean and archived offer counts disagree")
    if input_path is not None:
        input_path.write_bytes(payload)
    return {"scope": "Archived GB300 direct TTFT sensitivity with arrivals and other work held fixed",
            "selectedOffsetNs": offset, "windowDurationNs": duration, "nativeComponentContrastNs": component_cap,
            "minimumCapForAnyCommonWindowNs": minimum_best_cap,
            "reselectedCommonWindows": [{"capNs": cap, **best(cap)} for cap in caps],
            "leanInputSha256": sha256(payload).hexdigest(), **inputs, "leanVerdict": receipt}


def audit_coverage(archive, threshold_ns, durations, *, screen=None, lean=LEAN, lean_input=None):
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
    prefill_spans = {}
    for (trace_id, _), attempt in attempts.items():
        key = attempt["externalId"]
        row = outcomes[key]
        prompt = row["reportedPrompt"]
        eligible = prompt and prompt["tokens"] >= 65536 and 2 * prompt["cacheReadTokens"] >= prompt["tokens"]
        if key not in above and not (screen and eligible):
            continue
        span, = traces[trace_id][("engine.generate", "prefill")]
        if screen and eligible:
            if key in prefill_spans:
                raise ValueError("a measured offer joins more than one prefill attempt")
            prefill_spans[key] = (span.start, span.end)
        if key in above:
            if key in seen:
                raise ValueError("a measured offer joins more than one prefill attempt")
            seen.add(key)
            worker = row["prefillWorker"]
            by_worker[worker].append((span.start, span.end))
            if eligible:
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
    required = max(0, cutoff_rank - already_below)
    sensitivity = {}
    if screen is not None:
        sensitivity["directAdvanceScreen"] = audit_advance_screen(outcomes, prefill_spans, measured_window, screen,
                                                                 threshold_ns, required, lean, lean_input)
    return {"scope": "archived nearest-rank threshold counterfactual, independent capture start per prefill worker",
            "archivedJobId": reference["archivedJobId"], "thresholdNs": threshold_ns, "measuredOffers": len(outcomes),
            "warmupOffersExcluded": phases["warmup"], "requiredOffersUnderOrAtThreshold": cutoff_rank,
            "alreadyUnderOrAtThreshold": already_below, "additionalOffersRequired": required,
            "cohort": {"minPromptTokens": 65536, "minCacheReadPct": 50, "requiresIndependentAttemptJoin": True},
            "assumption": "Even eliminating all prefill time visible in the window must let each included offer "
                          "meet the threshold. Observed per-offer KV-reader advance is still required.",
            "unjoinedAboveThresholdOffersGrantedToUpperBound": missing, "rows": rows, "rawInputSha256": digests,
            **sensitivity}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--threshold-ns", type=int, default=P90_TARGET_NS)
    parser.add_argument("--duration-secs", type=int, nargs="+", default=(15, 30, 45, 60, 90, 120, 180, 240))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-packet", type=Path, help="packet.json for an archived direct-advance sensitivity screen")
    parser.add_argument("--native-component-receipt", type=Path, help="checked Rubin quiet-stream experiment to select a cap")
    parser.add_argument("--lean", type=Path, default=LEAN)
    parser.add_argument("--lean-input", type=Path, help="optionally preserve the exact sensitivity input for a replay")
    args = parser.parse_args()
    if args.threshold_ns <= 0 or any(seconds <= 0 for seconds in args.duration_secs):
        parser.error("use a positive cutoff and positive window durations")
    if (args.capture_packet is None) != (args.native_component_receipt is None) or (args.lean_input and not args.capture_packet):
        parser.error("supply both the capture packet and component receipt for the direct-advance screen")
    screen = screen_settings(args.capture_packet, args.native_component_receipt) if args.capture_packet else None
    result = audit_coverage(args.archive, args.threshold_ns, args.duration_secs, screen=screen, lean=args.lean,
                            lean_input=args.lean_input)
    args.output.write_bytes(json_bytes(result))
