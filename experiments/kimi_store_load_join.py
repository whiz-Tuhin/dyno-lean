"""Join a scheduler observation to one async load on each registered worker."""

from collections import defaultdict
from bisect import bisect_left, bisect_right
from itertools import accumulate
import json

from .prepare_ranked_first_decode import nonnegative
from .vllm_prefill_reuse_shadow import STORE_LOAD_MARKER, STORE_REPORT_MARKER, slots_digest


RANK_FIELDS = ("ppRank", "pcpRank", "tpRank")


def rank_of(record):
    rank = tuple(record[key] for key in RANK_FIELDS)
    if not all(map(nonnegative, rank)):
        raise ValueError("invalid store worker rank")
    return rank


def worker_registry(data):
    if data["schemaVersion"] != 1 or data["kind"] != "kimi-store-load-topology":
        raise ValueError("expected a version 1 Kimi store load topology")
    groups = {}
    for group in data["groups"]:
        scope, dp = group["scope"], group["engineDpRank"]
        ranks = {rank_of(rank): rank.get("outputIndex") for rank in group["workers"]}
        if (not isinstance(scope, str) or not scope or not nonnegative(dp) or (scope, dp) in groups
                or not ranks or len(ranks) != len(group["workers"])):
            raise ValueError("store workers need distinct coordinates in each registered prefill group")
        indices = [index for index in ranks.values() if index is not None]
        if indices and (group.get("receiveConnector") != "MooncakeStoreConnector"
                        or not all(map(nonnegative, indices))
                        or len(set(indices)) != len(ranks) or len(indices) != len(ranks)):
            raise ValueError("clock witnesses need a complete index map for the Mooncake receive outputs")
        groups[scope, dp] = ranks
    return groups


def marked_json(raw_logs, marker):
    for raw in raw_logs:
        for line in raw.decode().splitlines():
            if marker in line and line.lstrip().startswith("{"):
                wrapped = json.loads(line)
                line = wrapped.get("fields", {}).get("message", wrapped.get("message", ""))
            _, found, payload = line.partition(marker)
            if not found:
                continue
            row, _ = json.JSONDecoder().raw_decode(payload)
            yield row


def records(raw_logs, marker):
    for row in marked_json(raw_logs, marker):
        if (row["schemaVersion"] != 1 or not isinstance(row["scope"], str) or not row["scope"]
                or not isinstance(row["attemptId"], str) or not row["attemptId"]):
            raise ValueError("invalid Kimi store timing event identity")
        yield row


def load_events(raw_logs):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in records(raw_logs, STORE_LOAD_MARKER):
        if (row["phase"] not in {"submitted", "returned", "first_forward", "device_forward"} or not nonnegative(row["dpRank"])
                or not nonnegative(row["pid"]) or row["pid"] == 0):
            raise ValueError("invalid Kimi store load event")
        key = (row["scope"], row["dpRank"], row["attemptId"])
        grouped[key][rank_of(row)].append(row)
    return grouped


def report_events(raw_logs):
    grouped = defaultdict(list)
    for row in records(raw_logs, STORE_REPORT_MARKER):
        if not nonnegative(row["outputIndex"]) or not nonnegative(row["observedNs"]) or type(row["failed"]) is not bool:
            raise ValueError("invalid Kimi store receive report")
        grouped[row["scope"], row["attemptId"], row["outputIndex"]].append(row)
    return grouped


def matched_load(records):
    submits = [row for row in records if row["phase"] == "submitted"]
    returns = [row for row in records if row["phase"] == "returned"]
    if len(submits) != 1 or len(returns) != 1:
        return None
    request, result = submits[0], returns[0]
    if request["sameStep"] is not False or result["sameStep"] is not False:
        return None
    if any(request[field] != result[field] for field in ("pid", "clock", "submittedNs")):
        raise ValueError("store return does not match its submission and process")
    if not all(nonnegative(result[key]) for key in ("submittedNs", "startedNs", "returnedNs", "keys")):
        raise ValueError("store load timestamps and key count must be natural numbers")
    load = {key: result[key] for key in ("clock", "submittedNs", "startedNs", "returnedNs", "keys")}
    if "getBatches" in result:
        load["getBatches"] = result["getBatches"]
    if "loadedSlots" in result:
        if request.get("loadedSlots") != result["loadedSlots"]:
            raise ValueError("the store return does not match the submitted destination")
        load["loadedSlots"] = result["loadedSlots"]
        load["pid"] = result["pid"]
        if "readToken" in result:
            token = slots_digest([result[key] for key in ("scope", "attemptId", "tpRank", "pid", "clock",
                                                          "submittedNs", "returnedNs", "loadedSlots")])
            if result["readToken"] != token:
                raise ValueError("the Mooncake report token does not identify this worker return")
            load["readToken"] = token
        forwards = [row for row in records if row["phase"] == "first_forward"]
        if len(forwards) == 1:
            forward, = forwards
            identity = ("pid", "clock", "submittedNs", "loadedSlots")
            if any(forward[key] != result[key] for key in identity):
                raise ValueError("the first forward does not match the store load process and reservation")
            load["firstForward"] = {key: forward[key] for key in ("installedSlots", "hostIssueNs",
                                                                  "mode", "scheduledTokens")}
            device = [row for row in records if row["phase"] == "device_forward"]
            if len(device) == 1:
                observed, = device
                if any(observed[key] != forward[key] for key in (*identity, *load["firstForward"])):
                    raise ValueError("device stream brackets belong to a different host forward")
                load["firstForward"]["device"] = {key: observed[key] for key in (
                    "streamStartEnqueuedNs", "streamStartSeenNs", "streamEndSeenNs")}
    return load


def capture_join(groups, logs, report_logs=(), *, require_read_token=False):
    by_attempt = load_events(logs)
    reports = report_events(report_logs)
    joined_reports = set()

    def join(event):
        timing = event.get("timing")
        if not timing:
            return None
        scope, dp, attempt = event["scope"], event["engineDpRank"], event["attemptId"]
        expected = groups.get((scope, dp))
        if not expected:
            raise ValueError("native prefill attempt has no independently registered store workers")
        observations = by_attempt.get((scope, dp, attempt), {})
        if not set(observations) <= set(expected):
            raise ValueError("store load evidence came from a rank outside its prefill group")
        single_wait = sum(span["kind"] == "remotePending" for span in timing["spans"]) == 1
        workers = []
        for index, (rank, output_index) in enumerate(expected.items()):
            if transfer := matched_load(observations.get(rank, [])):
                key = scope, attempt, output_index
                candidates = reports.get(key, [])
                token = transfer.get("readToken")
                if (single_wait and len(candidates) == 1 and not candidates[0]["failed"]
                        and (not require_read_token or token is not None)
                        and candidates[0].get("readToken") == token
                        and timing.get("schedulerClock") == candidates[0]["clock"] and candidates[0]["clock"]):
                    if key in joined_reports:
                        raise ValueError("the same receive report joined multiple scheduler attempts")
                    joined_reports.add(key)
                    transfer["reportedNs"] = candidates[0]["observedNs"]
                    if token is not None:
                        transfer["reportedReadToken"] = token
                if "loadedSlots" in transfer:
                    transfer["tpRank"] = rank[2]
                workers.append({"index": index, **transfer})
        return {"expectedWorkers": len(expected), "loads": workers}

    return join


def add_causal_witnesses(rows):
    anchors = defaultdict(list)
    for row in rows:
        native = row["native"] or {}
        timing = native.get("timing")
        capture = native.get("storeTransfers")
        if not timing or not capture or not timing.get("schedulerClock"):
            continue
        waits = [span for span in timing["spans"] if span["kind"] == "remotePending"]
        if len(waits) != 1:
            continue
        for load in capture["loads"]:
            if load.get("reportedNs") is not None and load["clock"] and load["clock"] != timing["schedulerClock"]:
                reference = {"offerId": row["offerId"], "workerIndex": load["index"]}
                anchors[load["clock"], timing["schedulerClock"]].append((load, waits[0]["startNs"], reference))
    for group in anchors.values():
        submissions = sorted(group, key=lambda anchor: anchor[0]["submittedNs"])
        returns = sorted(group, key=lambda anchor: anchor[0]["returnedNs"])
        start_times = [anchor[0]["submittedNs"] for anchor in submissions]
        end_times = [anchor[0]["returnedNs"] for anchor in returns]
        strongest_lower = list(accumulate(submissions, lambda a, b: max(a, b, key=lambda x: x[1])))
        strongest_upper = list(accumulate(reversed(returns), lambda a, b: min(a, b, key=lambda x: x[0]["reportedNs"])))[::-1]
        for anchor in group:
            load, _, reference = anchor
            stamp = load["returnedNs"]
            # Across attempts require strict worker order. A tied timestamp need not
            # order two events. The target's direct messages supply its own bracket.
            start_index = bisect_left(start_times, stamp)
            end_index = bisect_right(end_times, stamp)
            lower = strongest_lower[start_index - 1] if start_index else anchor
            upper = strongest_upper[end_index] if end_index < len(returns) else anchor
            load["causalWitness"] = {
                "lower": lower[2] if lower[1] > anchor[1] else reference,
                "upper": upper[2] if upper[0]["reportedNs"] < load["reportedNs"] else reference,
            }
