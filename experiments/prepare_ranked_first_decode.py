"""Derive expected GPU ranks from sealed offers and Dynamo frontend dispatch evidence."""

import argparse
import json
from pathlib import Path

from dynosim.capture import sha256
from .check_handoff_isolation import frontend_trace
from .live_engine_codesign import load_plan


def nonnegative(value):
    return type(value) is int and value >= 0


def registered_ranks(topology):
    if topology["kind"] != "ranked-first-decode-topology" or topology["schemaVersion"] != 1:
        raise ValueError("expected a version 1 ranked-first-decode-topology")
    scopes, workers = set(), set()
    layouts = {}
    for worker in topology["workers"]:
        identity, scope = worker["dynamoWorkerId"], worker["decodeScope"]
        if not nonnegative(identity) or identity in workers or not isinstance(scope, str) or not scope or scope in scopes:
            raise ValueError("worker registrations require unique Dynamo IDs and capture scopes")
        scopes.add(scope)
        workers.add(identity)
        ranks = [(row["dpRank"], row["workerRank"]) for row in worker["ranks"]]
        if not ranks or len(ranks) != len(set(ranks)) or any(not all(map(nonnegative, rank)) for rank in ranks):
            raise ValueError("registered worker ranks must be distinct nonnegative integer pairs")
        for dp, rank in ranks:
            layouts.setdefault((identity, dp), []).append({"decodeScope": scope, "dpRank": dp, "workerRank": rank})
    return layouts


def prepare(plan_path, trace_path, topology_path, count):
    plan, plan_digest = load_plan(plan_path)
    if not 0 < count <= len(plan["requests"]):
        raise ValueError("the capture cohort must be a nonempty fixed prefix of the sealed plan")
    selected = {offer["id"]: offer for offer in plan["requests"][:count]}
    traces, evidence = frontend_trace(trace_path, selected)
    if traces.keys() != selected.keys():
        raise ValueError(f"completed frontend ledger covers {len(traces)}/{count} selected offers")
    raw_topology = topology_path.read_bytes()
    layouts = registered_ranks(json.loads(raw_topology))
    workload, identities = [], set()
    for offer_id in selected:
        row = traces[offer_id]
        frontend_id = row["request_id"]
        if not isinstance(frontend_id, str) or not frontend_id or frontend_id in identities:
            raise ValueError("selected offers must map to unique Dynamo frontend IDs")
        identities.add(frontend_id)
        placement = row.get("worker") or {}
        worker, dp = placement.get("decode_worker_id"), placement.get("decode_dp_rank")
        if not nonnegative(worker) or not nonnegative(dp) or (worker, dp) not in layouts:
            raise ValueError(f"{offer_id} has no independently registered decode placement")
        workload.append({"offerId": offer_id, "frontendId": frontend_id, "ranks": layouts[worker, dp]})
    return {"schemaVersion": 1, "kind": "ranked-first-decode-workload", "offers": workload,
            "sources": {"planSha256": plan_digest, "frontendTraceSha256": evidence["sha256"],
                        "topologySha256": sha256(raw_topology)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--frontend-trace", type=Path, required=True)
    parser.add_argument("--topology", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    workload = prepare(args.plan, args.frontend_trace, args.topology, args.count)
    args.output.write_text(json.dumps(workload, indent=2) + "\n")


if __name__ == "__main__":
    main()
