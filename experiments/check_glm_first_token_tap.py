"""Summarize same-clock first-token boundaries from a GLM c640 host trace."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import TRACEPARENT, read_events


def percentiles(values):
    values = sorted(values)
    return {f"p{p}Ns": values[(p * len(values) + 99) // 100 - 1] for p in (50, 90, 99)} if values else {}


def only(rows):
    return rows[0] if len(rows) == 1 else None


def summarize(events, job):
    if not job.isascii() or not job.isdecimal():
        raise ValueError("expected the numeric Slurm job ID of one host-trace arm")
    rpc = defaultdict(lambda: defaultdict(list))
    handoffs = defaultdict(list)
    imports = defaultdict(list)
    inventory = Counter()
    positions = set()
    for row in events:
        if row.get("schemaVersion") != 1 or row["scope"] != f"glm-c640/{job}/{row['hostname']}":
            raise ValueError("host trace contains records outside the requested job and host scope")
        position = row["scope"], row["pid"], row["processEpoch"], row["sequence"]
        if position in positions or row["event"] == "limit":
            raise ValueError("host trace contains duplicated events or reached a recorder limit")
        positions.add(position)
        event = row["event"]
        if not event.startswith("firstToken"):
            continue
        inventory[event] += 1
        if event == "firstTokenImport":
            imports[row["scope"], row["clientId"]].append(row)
            continue
        trace = TRACEPARENT.fullmatch(row.get("traceparent") or "")
        if trace is None:
            raise ValueError("first-token RPC observation has no valid trace context")
        if event == "firstTokenHandoff":
            handoffs[trace[1], row["contextId"]].append(row)
        else:
            key = (*position[:3], row["requestId"], row["clientId"], row["traceparent"])
            rpc[key][event].append(row)

    if not inventory:
        raise ValueError("host trace contained no first-token recorder events")
    coverage = Counter()
    cohorts = defaultdict(list)
    imported_to_result = []
    for (scope, _, _, _, client_id, header), observed in rpc.items():
        seen = only(observed["firstTokenEngineResult"])
        yielded = only(observed["firstTokenRpcYield"])
        if (seen is None or yielded is None or not seen.get("clock") or seen["clock"] != yielded.get("clock")
                or seen["tokenId"] != yielded["tokenId"] or seen["timestampNs"] > yielded["timestampNs"]):
            coverage["missingOrAmbiguousEngineToRpc"] += 1
            continue
        holdback, updates = yielded.get("holdbackTokens"), yielded.get("laterEngineUpdates")
        if type(holdback) is not int or type(updates) is not int or holdback < 0 or updates < 0:
            raise ValueError("the RPC formatter observation lacks holdback and engine-update counts")
        cohort = ("stopHoldbackConfigured" if holdback else "noStopHoldback", "laterEngineUpdate" if updates else "sameUpdate")
        cohorts[cohort].append(yielded["timestampNs"] - seen["timestampNs"])
        coverage["engineToRpc"] += 1
        coverage["rpcTokenCarriesText"] += int(yielded["carriesText"] is True)
        received = only(observed["firstTokenHandoffReceive"])
        if received is None or received["tokenId"] != seen["tokenId"]:
            continue
        trace = TRACEPARENT.fullmatch(header)
        prefill = only(handoffs[trace[1], received["contextId"]])
        if prefill is not None and prefill["tokenId"] == seen["tokenId"]:
            coverage["prefillHandoffToRpcTokenMatch"] += 1
        imported = only(imports[scope, client_id])
        if (imported is not None and imported["tokenId"] == seen["tokenId"]
                and received.get("clock") == imported.get("clock") == seen["clock"]
                and received["timestampNs"] <= imported["timestampNs"] <= seen["timestampNs"]):
            imported_to_result.append(seen["timestampNs"] - imported["timestampNs"])

    return {"schemaVersion": 1, "kind": "glm-c640-first-token-host-observations", "slurmJobId": job,
            "status": "engine_rpc_observed" if coverage["engineToRpc"] else "inconclusive",
            "eventCounts": dict(inventory), "coverage": dict(coverage),
            "engineToRpcByHoldbackAndUpdate": [
                {"holdback": holdback, "update": update, "requests": len(values), **percentiles(values)}
                for (holdback, update), values in sorted(cohorts.items())],
            "importToEngineResult": {"requests": len(imported_to_result), **percentiles(imported_to_result)},
            "measurementScope": "One instrumented host-trace arm. Intervals use a shared local monotonic clock. "
                                "The report does not attribute delay to holding back tokens or prove client token identity."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(summarize(read_events(args.log), args.job)))


if __name__ == "__main__":
    main()
