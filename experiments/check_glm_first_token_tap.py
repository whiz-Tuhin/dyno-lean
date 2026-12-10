"""Summarize same-clock first-token boundaries from a GLM c640 host trace."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import clients
from .check_glm_prefill_trace import TRACEPARENT, read_events
from .glm_agentx_first_content_capture import KIND as CLIENT_KIND
from .glm_fixed_offers import read_journals


def percentiles(values):
    values = sorted(values)
    return {f"p{p}Ns": values[(p * len(values) + 99) // 100 - 1] for p in (50, 90, 99)} if values else {}


def only(rows):
    return rows[0] if len(rows) == 1 else None


def reconcile_client(records, offers, sends, job):
    counts = Counter()
    kinds = Counter()
    seen = set()
    for row in records:
        request = row["requestId"]
        if (row["kind"] != CLIENT_KIND or row["jobId"] != job or not isinstance(request, str) or
                not request or request in seen):
            raise ValueError("invalid or duplicate AgentX first-content record")
        seen.add(request)
        profile = offers.get(request)
        if profile is None:
            counts["outsideProfile"] += 1
            continue
        if (row["ttftNs"], row["ttfoNs"]) != (profile["clientTtftNs"], profile.get("clientTtfoNs")):
            raise ValueError("the first-content journal disagrees with the native AgentX profile")
        counts["matchedProfile"] += 1
        counts["oneMatchingFrame"] += int(row["matchingFrames"] == 1)
        kinds[row["firstContentKind"]] += 1
        stop = row.get("stopSequences")
        digest = row.get("bodySha256")
        if digest is None or request not in sends:
            counts["withoutBoundWireBody"] += 1
            continue
        if digest != sends[request][1]:
            raise ValueError("the parsed AgentX body differs from the body sent by HTTP")
        if row.get("firstContentTokenIds"):
            if row.get("completionTokenIdsRequested") is not True or row["matchingFrames"] != 1:
                raise ValueError("first-content token IDs lack an opted-in body and a unique frame")
            counts["matchedDiagnosticTokens"] += 1
        if type(stop) is int and stop >= 0:
            counts["boundStopShape"] += 1
            counts["withStopSequence"] += int(stop > 0)
        else:
            counts["unknownStopShape"] += 1
    return {"profiledRequests": len(offers), **dict(counts), "contentKinds": dict(kinds)}


def read_content_journal(directory):
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                yield json.loads(line)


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
    parser.add_argument("--client-profile", type=Path, help="native AgentX profile ZIP for the host-trace run")
    parser.add_argument("--client-content", type=Path, help="first-content journal directory")
    parser.add_argument("--client-sends", type=Path, help="HTTP body journal directory")
    args = parser.parse_args()
    record = summarize(read_events(args.log), args.job)
    client = (args.client_profile, args.client_content, args.client_sends)
    if any(client):
        if not all(client):
            parser.error("client reconciliation requires the profile, first-content and HTTP send journals")
        offers, _ = clients(args.client_profile, include_first_output=True)
        sends, _ = read_journals(args.client_sends, args.job)
        record["clientContent"] = reconcile_client(read_content_journal(args.client_content), offers, sends, args.job)
    args.output.write_bytes(json_bytes(record))


if __name__ == "__main__":
    main()
