"""Measure how native AgentX continuation credit constrains fixed arrivals."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import JOB, check, sha256 as file_sha256
from .check_glm_pair_witness import LEAN
from .glm_fixed_offers import MAX_SEND_TOLERANCE_NS, native_key, profile_metadata


COMMAND = "check-glm-arrival-replay"
ARCHIVED_CLIENT_SHA = "c3712b0a147f2ff920230312b554c73668b3898594c5207b280a6bd7c194b408"
EXPECTED = {"warmup": 7_085, "profiling": 92_272}
SERVICE_DELAYS_NS = [ms * 1_000_000 for ms in (0, 10, 25, 50, 100, 240, 500)]


def peak_in_flight(intervals):
    events = [(start, 1) for start, _ in intervals] + [(end, -1) for _, end in intervals]
    active = peak = 0
    for _, change in sorted(events):
        active += change
        peak = max(active, peak)
    return peak


def arrival_chains(metadata, expected):
    executions = defaultdict(dict)
    intervals = defaultdict(list)
    identities = set()
    for meta in metadata:
        phase, conversation, index = native_key(meta)
        execution, request = meta["x_correlation_id"], meta["x_request_id"]
        credit, start, end = (meta[key] for key in ("credit_issued_ns", "request_start_ns", "request_end_ns"))
        if (phase not in expected or meta["was_cancelled"] or meta["context_overflow_skip"]
                or not isinstance(execution, str) or not execution or not isinstance(request, str) or not request
                or request in identities or any(type(value) is not int for value in (credit, start, end))
                or not 0 < credit <= start < end or index in executions[execution]):
            raise ValueError("invalid, incomplete, or duplicate request in the archived AgentX export")
        identities.add(request)
        executions[execution][index] = (phase, conversation, credit, start, end)
        intervals[phase].append((start, end))
    observed_counts = {phase: len(values) for phase, values in intervals.items()}
    if observed_counts != expected:
        raise ValueError("the archive differs from its warmup and profiling offer counts")
    origin = min(start for values in intervals.values() for start, _ in values)
    links = Counter()
    chains = []
    for execution in sorted(executions):
        turns = executions[execution]
        if len({row[1] for row in turns.values()}) != 1:
            raise ValueError("an archived AgentX execution mixes conversations")
        current = []
        for index, (phase, _, credit, start, end) in sorted(turns.items()):
            dispatch = 0
            if predecessor := turns.get(index - 1):
                prior_phase, _, _, _, prior_end = predecessor
                if prior_end > start or (prior_phase, phase) == ("profiling", "warmup"):
                    raise ValueError("an observed continuation precedes its archived predecessor")
                dispatch = start - max(credit, prior_end)
                links[f"{prior_phase}->{phase}"] += 1
            elif current:
                chains.append(current)
                current = []
            current.append({"profiled": phase == "profiling", "startNs": start - origin,
                            "durationNs": end - start, "clientDispatchNs": dispatch})
        chains.append(current)
    evidence = {"archiveRequestCounts": observed_counts, "executionCount": len(executions), "contiguousChains": len(chains),
                "links": dict(links), "peakInFlightRequests": {key: peak_in_flight(v) for key, v in intervals.items()}}
    return chains, evidence


def recompute(chains, service_delay, tolerance, retain_dispatch):
    results = {phase: {"offers": 0, "lateOffers": 0, "maxDelayNs": 0} for phase in EXPECTED}
    for chain in chains:
        ready = 0
        for turn in chain:
            earliest = ready + (turn["clientDispatchNs"] if retain_dispatch else 0)
            wait = max(earliest - turn["startNs"], 0)
            stats = results["profiling" if turn["profiled"] else "warmup"]
            stats["offers"] += 1
            stats["lateOffers"] += wait > tolerance
            stats["maxDelayNs"] = max(stats["maxDelayNs"], wait)
            ready = turn["startNs"] + wait + turn["durationNs"] + service_delay
    return results


def check_arrival_chains(chains, lean, delays, tape=None):
    tolerance = MAX_SEND_TOLERANCE_NS
    payload = {"schemaVersion": 1, "kind": "glm-arrival-replay", "chains": chains,
               "sendToleranceNs": tolerance, "addedServiceNs": delays}
    verdict = check(lean, payload, "accepted", command=COMMAND)
    expected = [{"addedServiceNs": delay, "zeroClientDispatch": recompute(chains, delay, tolerance, False),
                "retainClientDispatch": recompute(chains, delay, tolerance, True)} for delay in delays]
    if expected != verdict["details"]["scenarios"] or any(
            count["lateOffers"] for mode in ("zeroClientDispatch", "retainClientDispatch")
            for count in expected[0][mode].values()):
        raise ValueError("Lean and the independent archived replay disagree on causal arrival times")
    raw = json_bytes(payload)
    if tape is not None:
        tape.write_bytes(raw)
    return {"leanInputSha256": sha256(raw), "sendToleranceNs": tolerance, "leanVerdict": verdict,
            "independentReplayMatched": True}


def qualify(client, lean, *, tape=None):
    client_digest = file_sha256(client)
    if client_digest != ARCHIVED_CLIENT_SHA:
        raise ValueError("use the archived client export from GB300 job 48819")
    chains, evidence = arrival_chains(profile_metadata(client), EXPECTED)
    return {"schemaVersion": 1, "kind": "glm-c640-arrival-replay", "referenceJob": JOB,
            "scope": "Archived client start and completion clocks; modeled same-execution continuation delays",
            "clientExportSha256": client_digest, **evidence, **check_arrival_chains(chains, lean, SERVICE_DELAYS_NS, tape)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tape", type=Path, help="save the derived timing-only Lean input")
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.client, args.lean, tape=args.tape)))


if __name__ == "__main__":
    main()
