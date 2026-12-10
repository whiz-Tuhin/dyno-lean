"""Compare whole-tape and per-worker GLM prefill joins at the archived offer count."""

import argparse
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import monotonic_ns

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_c640_prefill_attribution import join_full_prefill_workers, link_ranks
from .check_glm_prefill_trace import join, verify


ROOT = Path(__file__).resolve().parents[1]
LEAN = ROOT / ".lake/build/bin/dyno-lean"


def worker_events(worker, offers):
    host = f"host-{worker}"
    common = {"schemaVersion": 1, "hostname": host, "scope": f"glm-c640/501/{host}", "processEpoch": 1}
    for offer in offers:
        trace_id = f"{offer + 1:032x}"
        span_id = f"{offer + 1:016x}"
        index = offer // 4
        yield {**common, "pid": 10, "sequence": index + 1, "event": "rpc", "requestId": str(offer),
               "clientId": index, "traceparent": f"00-{trace_id}-{span_id}-01"}
        requests = [{"nativeId": index, "clientId": index}]
        for rank in range(4):
            base = {**common, "pid": 20 + rank, "rank": rank}
            sequence = 4 * index
            yield {**base, "sequence": sequence + 1, "event": "poolLoad", "nativeId": index, "failed": False,
                   "bytes": 8, "queuedNs": 5, "dequeuedNs": 7, "slotReadyNs": 12, "readFinishedNs": 32,
                   "timestampNs": 33, "localPeer": 0,
                   "peerGroups": [{"peer": 1, "tier": "gpu", "bytes": 4, "startNs": 12, "endNs": 20},
                                  {"peer": 2, "tier": "gpu", "bytes": 4, "startNs": 20, "endNs": 32}]}
            yield {**base, "sequence": sequence + 2, "event": "poolPolled", "nativeId": index, "failed": False,
                   "timestampNs": 35}
            yield {**base, "sequence": sequence + 3, "event": "scheduled", "requests": requests, "iteration": index,
                   "timestampNs": 37}
            yield {**base, "sequence": sequence + 4, "event": "forward", "requests": requests, "iteration": index,
                   "timestampNs": 42}


def fixtures(count):
    attempts = {(f"{offer + 1:032x}", str(offer)): {"externalId": str(offer), "host": f"host-{offer % 4}",
                 "prefillSpanId": f"{offer + 1:016x}"} for offer in range(count)}
    events = [(f"worker-{worker}", worker_events(worker, range(worker, count, 4))) for worker in range(4)]
    return attempts, events


def measure(mode, count):
    attempts, workers = fixtures(count)
    linked, workspace = [], []
    started = monotonic_ns()
    if mode == "whole-tape":
        _, summary = join(chain.from_iterable(events for _, events in workers), attempts=attempts,
                          linked_rows=linked, workspace_rows=workspace)
    else:
        summary = join_full_prefill_workers(workers, attempts, linked, workspace)
        summary.pop("byWorker")
    wall = monotonic_ns() - started
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    digest = sha256()
    for offer, rank, row in linked:
        digest.update(json_bytes([offer, rank, row]))
    if summary["joinedRequests"] != count or len(linked) != 4 * count:
        raise ValueError("a scale run lost an offer or rank")
    return {"mode": mode, "wallNs": wall, "peakRssKiB": rss, "summary": summary, "linkedSha256": digest.hexdigest()}


def check_tail(count):
    attempts, workers = fixtures(count)
    linked = []
    join_full_prefill_workers(workers, attempts, linked, [])
    outcomes = {str(offer): {"clientTtftNs": 100, "stages": {"serverTtftNs": 100, "prefillGenerateNs": 60,
                                                           "decodeGenerateNs": 12, "decodeAdmissionNs": 2}}
                for offer in range(count)}
    if link_ranks(outcomes, linked).get("offersWithAllFourRanks") != count:
        raise ValueError("the full synthetic tape did not join every rank")
    began = monotonic_ns()
    verdict = check(LEAN, {"schemaVersion": 1, "kind": "serving-trace-tail", "rows": list(outcomes.values())}, "accepted")
    elapsed = monotonic_ns() - began
    if verdict["details"]["nativePrefill"]["offersWithAllFourRanks"] != count:
        raise ValueError("the full Lean replay did not preserve every rank")
    return {"offers": count, "wallNs": elapsed, "reason": verdict["reason"],
            "nativePrefill": verdict["details"]["nativePrefill"]}


def qualify(count):
    attempts, fixture = fixtures(4)
    linked = []
    join_full_prefill_workers(fixture, attempts, linked, [])
    verdict = verify(LEAN, [row for _, _, row in linked])
    attempts, fixture = fixtures(4)
    worker, events = fixture[-1]
    fixture[-1] = worker, (row for row in events if row.get("rank") != 3)
    try:
        join_full_prefill_workers(fixture, attempts, [], [])
    except ValueError as error:
        if "all four ranks" not in str(error):
            raise
    else:
        raise ValueError("the host join accepted an absent rank")

    measurements = []
    expected = None
    for pair, modes in enumerate((("whole-tape", "per-worker"), ("per-worker", "whole-tape"),
                                  ("whole-tape", "per-worker")), 1):
        for mode in modes:
            result = json.loads(subprocess.check_output([sys.executable, "-B", "-m",
                "experiments.qualify_glm_prefill_host_scale", "--offers", str(count), "--measure", mode],
                cwd=ROOT, timeout=120))
            checked = result.pop("summary"), result.pop("linkedSha256")
            if expected is None:
                expected = checked
            elif checked != expected:
                raise ValueError("per-worker capture changed the joined timings or coverage")
            measurements.append({"pair": pair, **result})
    summary, digest = expected
    medians = {mode: {key: int(median(row[key] for row in measurements if row["mode"] == mode))
                      for key in ("wallNs", "peakRssKiB")} for mode in ("whole-tape", "per-worker")}
    tail = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "experiments.qualify_glm_prefill_host_scale",
                                               "--offers", str(count), "--check-tail"], cwd=ROOT, timeout=180))
    return {"schemaVersion": 1, "kind": "glm-prefill-host-scale-qualification",
            "scope": "Synthetic full-offer host event joins and serving-tail checks on one desk",
            "offers": count, "workers": 4, "ranksPerWorker": 4, "summary": summary, "linkedSha256": digest,
            "median": medians, "measurements": measurements, "rankFixtureLeanVerdict": verdict["reason"],
            "missingRankRejected": True, "fullLeanReplay": tail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offers", type=int, default=92_272)
    parser.add_argument("--measure", choices=("whole-tape", "per-worker"))
    parser.add_argument("--check-tail", action="store_true", help="run the full tape through the serving-tail Lean checker")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.offers < 4:
        parser.error("at least four offers are required")
    if args.measure:
        print(json.dumps(measure(args.measure, args.offers)))
    elif args.check_tail:
        result = json_bytes(check_tail(args.offers))
        if args.output:
            args.output.write_bytes(result)
        else:
            sys.stdout.buffer.write(result)
    elif args.output:
        args.output.write_bytes(json_bytes(qualify(args.offers)))
    else:
        parser.error("--output is required for a paired qualification")


if __name__ == "__main__":
    main()
