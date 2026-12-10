"""Join a scheduler observation to one async load on each registered worker."""

from collections import defaultdict
import json

from .prepare_ranked_first_decode import nonnegative
from .vllm_prefill_reuse_shadow import STORE_LOAD_MARKER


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
        ranks = [rank_of(rank) for rank in group["workers"]]
        if (not isinstance(scope, str) or not scope or not nonnegative(dp) or (scope, dp) in groups
                or not ranks or len(ranks) != len(set(ranks))):
            raise ValueError("store workers need distinct coordinates in each registered prefill group")
        groups[scope, dp] = ranks
    return groups


def load_events(raw_logs):
    grouped = defaultdict(lambda: defaultdict(list))
    for raw in raw_logs:
        for line in raw.decode().splitlines():
            if STORE_LOAD_MARKER in line and line.lstrip().startswith("{"):
                wrapped = json.loads(line)
                line = wrapped.get("fields", {}).get("message", wrapped.get("message", ""))
            _, marker, payload = line.partition(STORE_LOAD_MARKER)
            if not marker:
                continue
            row, _ = json.JSONDecoder().raw_decode(payload)
            if (row["schemaVersion"] != 1 or row["phase"] not in {"submitted", "returned"}
                    or not nonnegative(row["dpRank"]) or not nonnegative(row["pid"]) or row["pid"] == 0
                    or not isinstance(row["scope"], str) or not row["scope"]
                    or not isinstance(row["attemptId"], str) or not row["attemptId"]):
                raise ValueError("invalid Kimi store load event")
            key = (row["scope"], row["dpRank"], row["attemptId"])
            grouped[key][rank_of(row)].append(row)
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
    return {key: result[key] for key in ("clock", "submittedNs", "startedNs", "returnedNs", "keys")}


def capture_join(groups, logs):
    by_attempt = load_events(logs)

    def join(event):
        timing = event.get("timing")
        if not timing:
            return None
        scope, dp, attempt = event["scope"], event["engineDpRank"], event["attemptId"]
        expected = groups.get((scope, dp))
        if not expected:
            raise ValueError("native prefill attempt has no independently registered store workers")
        records = by_attempt.get((scope, dp, attempt), {})
        if not set(records) <= set(expected):
            raise ValueError("store load evidence came from a rank outside its prefill group")
        workers = []
        for index, rank in enumerate(expected):
            if transfer := matched_load(records.get(rank, [])):
                workers.append({"index": index, **transfer})
        return {"expectedWorkers": len(expected), "loads": workers}

    return join
