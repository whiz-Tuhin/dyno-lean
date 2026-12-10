"""Collect decode-scheduler and NIXL returns for the same native AgentX attempts."""

from collections import defaultdict

from .kimi_store_load_join import marked_json
from .vllm_kimi_decode_handoff import MARKER


IDENTITY = ("decodeAttempt", "decodeEngine", "prefillAttempt", "prefillEngine")
SCHEDULER_FIELDS = (*IDENTITY, "clock", "pendingNs", "readyNs", "admittedNs", "firstResultNs", "externalTokens")
WORKER_FIELDS = (*IDENTITY, "clock", "tpRank", "dcpRank", "pid", "returnedNs")
DEVICE_FIELDS = (*IDENTITY, "clock", "tpRank", "dcpRank", "pid", "batch", "mode", "streamStartEnqueuedNs",
                 "streamStartSeenNs", "streamEndSeenNs")


def decode_handoffs(logs, frontend, *, device_forward=False):
    schedulers, workers, devices = defaultdict(list), defaultdict(list), defaultdict(list)
    turns = []
    for row in marked_json(logs, MARKER):
        if row.get("schemaVersion") != 1:
            raise ValueError("unsupported Kimi decode handoff record version")
        if row["phase"] == "worker":
            workers[(row["decodeEngine"], row["decodeAttempt"])].append({key: row[key] for key in WORKER_FIELDS})
        elif device_forward and row["phase"] == "device":
            devices[(row["decodeEngine"], row["decodeAttempt"])].append({key: row[key] for key in DEVICE_FIELDS})
        elif row["phase"] == "scheduler":
            scheduler = {key: row[key] for key in SCHEDULER_FIELDS}
            for key in ("stockTurn", "firstObservedTurnSeq", "firstPendingTurnSeq", "reportExpectedRanks"):
                if key in row:
                    scheduler[key] = row[key]
            schedulers[row["requestId"]].append(scheduler)
        elif row["phase"] == "turn":
            turns.append({key: value for key, value in row.items() if key not in ("phase", "schemaVersion")})
        else:
            raise ValueError("unknown Kimi decode handoff record")
    placements = {trace["request_id"]: (trace.get("worker") or {}).get("decode_worker_id")
                  for trace in frontend.values()}
    engines, endpoints, matched = defaultdict(set), defaultdict(set), {}
    for request, rows in schedulers.items():
        worker = placements.get(request)
        if len(rows) != 1 or type(worker) is not int or worker <= 0:
            continue
        row, = rows
        engine = row["decodeEngine"]
        engines[engine].add(worker)
        endpoints[worker].add(engine)
        matched[request] = worker, row
    by_request = {}
    for request, (worker, row) in matched.items():
        engine = row["decodeEngine"]
        if len(engines[engine]) != 1 or len(endpoints[worker]) != 1:
            continue
        key = engine, row["decodeAttempt"]
        rank_rows = workers.get(key, ())
        by_request[request] = {**row, "workers": sorted(rank_rows, key=lambda rank: rank["tpRank"])}
        if device_forward:
            by_request[request]["deviceForwards"] = sorted(devices.get(key, ()), key=lambda rank: rank["tpRank"])
    return by_request, turns
