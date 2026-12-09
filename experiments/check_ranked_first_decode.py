"""Join the offered workload to rank-local Kimi profiler traces and check it in Lean."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .vllm_decode_gpu_trace import BATCH, MODEL_FORWARD, decode_batches, decode_marker, encode_marker
from .vllm_ranked_first_decode import MARKER, RECEIVE_MARKER


LAUNCH_MODES = {"full": "graph", "eager": "kernel", "piecewise": "mixed", "ubatch": "mixed"}


def rank_key(row):
    return row.get("decodeScope"), row["dpRank"], row["workerRank"]


def rank_payload(key):
    scope, dp, rank = key
    return {"dpRank": dp, "workerRank": rank, **({"decodeScope": scope} if scope is not None else {})}


def receive_boundaries(events, pid):
    boundaries = defaultdict(lambda: defaultdict(list))
    for event in events:
        if (event.get("ph") == "X" and event.get("cat") == "user_annotation"
                and event["pid"] == pid and event["name"].startswith(RECEIVE_MARKER)):
            marker = decode_marker(event["name"][len(RECEIVE_MARKER):])
            for attempt in marker["attempts"]:
                boundaries[attempt][marker["boundary"]].append(marker["observedNs"])
    return boundaries


def ranked_markers(events):
    marks = [(event, decode_marker(event["name"][len(MARKER):])) for event in events
             if event.get("ph") == "X" and event.get("cat") == "user_annotation"
             and event["name"].startswith(MARKER)]
    if not marks:
        raise ValueError("rank profile has no first-decode markers")
    identities = {(rank_key(row), row["pid"], row["workerClock"]) for _, row in marks}
    if len(identities) != 1 or any(event["pid"] != row["pid"] for event, row in marks):
        raise ValueError("rank markers do not identify one profiled worker process")
    rank, pid, _ = next(iter(identities))
    if len({(row["epoch"], row["batch"]) for _, row in marks}) != len(marks):
        raise ValueError("duplicate first forward on the same rank and batch")
    return marks, rank, pid


def ranked_profiler_batches(events, marks, *, include_kernel_intervals=False):
    # Reuse the legacy profiler correlation logic around the exact native
    # model-call marker. Convert each rank's local ordinal only for extraction.
    timed = [event for event in events if event.get("cat") in {"cuda_driver", "cuda_runtime", "kernel"}]
    for ordinal, (event, row) in enumerate(marks, 1):
        mode = LAUNCH_MODES[row["mode"]]
        timed.append({**event, "name": BATCH + encode_marker([ordinal, 0, []])})
        timed.append({**event, "name": MODEL_FORWARD + mode})
    timings, _ = decode_batches(timed, require_model_marker=True,
                                include_kernel_intervals=include_kernel_intervals)
    return timings


def rank_samples(events):
    marks, rank, pid = ranked_markers(events)
    receives = receive_boundaries(events, pid)
    timings = ranked_profiler_batches(events, marks)
    samples = {}
    seen = set()
    for timing in timings:
        _, row = marks[timing["batch"] - 1]
        for frontend, attempt, ready, receivers, tokens in row["members"]:
            key = frontend, rank
            if key in seen:
                raise ValueError("one frontend request joined more than one marked attempt on a rank")
            seen.add(key)
            if "deviceStartUs" not in timing:
                continue
            samples[key] = {
                "frontendId": frontend, "attemptId": attempt, "rank": rank_payload(rank),
                "epoch": row["epoch"], "batch": row["batch"], "receivers": receivers, "tokens": tokens,
                "readyNs": ready, "preparedNs": row["preparedNs"], "forwardNs": row["forwardNs"],
                "schedulerClock": row["schedulerClock"], "workerClock": row["workerClock"],
                "forwardProfilerNs": round(timing["schedulerUs"] * 1000),
                "launchProfilerNs": round(timing["launchUs"] * 1000),
                "kernelProfilerNs": round(timing["deviceStartUs"] * 1000),
                "kernelEndProfilerNs": round(timing["deviceEndUs"] * 1000),
            }
            receive = receives.get(attempt, {})
            pushed = receive.get("push-notifications", [])
            ready_on_rank = receive.get("connector-ready", [])
            if pushed and ready_on_rank:
                if len(pushed) != 1 or len(ready_on_rank) != 1:
                    raise ValueError("ambiguous NIXL push receive observations for a decode attempt")
                samples[key]["pushReceive"] = {
                    "notificationsNs": pushed[0], "connectorReadyNs": ready_on_rank[0],
                }
    return rank, samples, seen


def check(workload, traces, checker, *, require_push_receive=False):
    workload_raw = workload.read_bytes()
    expected = json.loads(workload_raw)
    expected_ranks = {offer["frontendId"]: {rank_key(rank) for rank in offer["ranks"]} for offer in expected["offers"]}
    captured, ranks, sources = {}, set(), []
    for path in traces:
        raw = path.read_bytes()
        trace = json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)
        rank, samples, seen = rank_samples(trace["traceEvents"])
        if rank in ranks:
            raise ValueError("expected one profiler capture per decode rank")
        if any(frontend in expected_ranks and observed not in expected_ranks[frontend] for frontend, observed in seen):
            raise ValueError("a selected frontend request appeared on an unexpected decode rank")
        ranks.add(rank)
        captured.update(samples)
        sources.append({**rank_payload(rank), "sha256": sha256(raw).hexdigest()})
    observations = []
    missing = []
    for offer in expected["offers"]:
        for rank in offer["ranks"]:
            key = offer["frontendId"], rank_key(rank)
            if key in captured:
                observations.append({"offerId": offer["offerId"], **captured[key]})
            else:
                missing.append({"offerId": offer["offerId"], **rank})
    verdict = check_receipt(workload_raw, {"schemaVersion": 1, "kind": "ranked-first-decode-observations",
                                           "requirePushReceive": require_push_receive,
                                           "samples": observations}, checker)
    return {"schemaVersion": 1, "kind": "ranked-first-decode-check", "workloadSha256": sha256(workload_raw).hexdigest(),
            "sources": sources, "missing": missing, "leanVerdict": verdict}


def check_receipt(workload_raw, observed, checker):
    with TemporaryDirectory(prefix="dyno-ranked-first-decode-") as directory:
        sealed = Path(directory) / "workload.json"
        sealed.write_bytes(workload_raw)
        inputs = Path(directory) / "observations.json"
        inputs.write_text(json.dumps(observed))
        result = subprocess.run([str(checker), "check-device-timeline", str(sealed), str(inputs)],
                                capture_output=True, text=True, timeout=60)
    return json.loads(result.stdout)


def check_native_events(workload, traces, checker):
    workload_raw = workload.read_bytes()
    captures, sources = [], []
    for path in traces:
        raw = path.read_bytes()
        obs = json.loads(raw)
        if obs.get("kind") != "ranked-native-forward" or obs.get("schemaVersion") != 1 or obs["invalid"] is not None:
            raise ValueError(f"{path.name} is missing a successful native capture: {obs.get('invalid')}")
        for batch in obs["batches"]:
            if (dispatch := batch["dispatch"]) is not None:
                dispatch["members"] = [
                    {"frontendId": frontend, "attemptId": attempt, "readyNs": ready, "receivers": receivers,
                     "tokens": tokens} for frontend, attempt, ready, receivers, tokens in dispatch["members"]
                ]
        captures.append(obs)
        sources.append({**rank_payload(rank_key(obs["rank"])), "sha256": sha256(raw).hexdigest(),
                        "clipped": obs["clipped"]})
    verdict = check_receipt(workload_raw, {"schemaVersion": 1, "kind": "ranked-native-forward-observations",
                                           "captures": captures}, checker)
    return {"schemaVersion": 1, "kind": "ranked-native-forward-check",
            "workloadSha256": sha256(workload_raw).hexdigest(), "sources": sources, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--require-push-receive", action="store_true",
                        help="require the two NIXL push receive markers on every expected decode rank")
    parser.add_argument("--native-events", action="store_true",
                        help="check rank-local CUDA event receipts instead of Torch profiler traces")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.native_events and args.require_push_receive:
        parser.error("native event receipts do not contain the NIXL push profiler markers")
    if args.native_events:
        result = check_native_events(args.workload, args.traces, args.checker.resolve())
    else:
        result = check(args.workload, args.traces, args.checker.resolve(),
                       require_push_receive=args.require_push_receive)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["leanVerdict"]["status"] == "accepted" else 1)


if __name__ == "__main__":
    main()
