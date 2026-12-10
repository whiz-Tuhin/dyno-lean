"""Summarize same-clock first-token boundaries from a GLM c640 host trace."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check, clients, correlate, traces
from .check_glm_prefill_trace import TRACEPARENT, read_events
from .check_glm_pair_witness import LEAN
from .glm_agentx_first_content_capture import KIND as CLIENT_KIND
from .glm_fixed_offers import read_journals
from .glm_first_token_rank_tape import join_rank_tapes


RECEIVE_STAGES = {"firstTokenReceivePosted": "postedNs", "firstTokenLocalComplete": "localCompleteNs",
                  "firstTokenReceivePublished": "publishedNs", "firstTokenReceivePicked": "pickedNs"}
RECEIVE_LOCAL_READY = "firstTokenLocalReady"
RECEIVE_POLL_BRACKET = "firstTokenReceivePollBracket"
BEFORE_POST = {"firstTokenGenActivated": "activatedNs", "firstTokenGenAdmitted": "admittedNs",
               "firstTokenGenReleased": "releasedNs", "firstTokenGenPeerOpen": "peerOpenNs"}
EARLY_FENCE = "firstTokenGenEarlyFence"
RESPONSE_GATHER = "firstTokenResponseGather"
GATHER_OWNERS = "firstTokenGatherOwners"
GATHER_OWNERS_GAP = "firstTokenGatherOwnersGap"
RANK_TAPE = "firstTokenRankTimingTape"
RANK_TAPE_LOST = "firstTokenRankTimingLost"


def receive_stage_key(row):
    return tuple(row[field] for field in ("scope", "pid", "processEpoch", "nativeId", "contextId", "clientId", "clock"))


def joined_receive_stages(observed):
    result = {}
    for event, field in RECEIVE_STAGES.items():
        rows = observed.get(event, ())
        if not rows or (field != "localCompleteNs" and len(rows) != 1):
            return None
        # A locally complete receive may be observed again while another rank is pending.
        result[field] = min(row["timestampNs"] for row in rows)
    if rows := observed.get(RECEIVE_LOCAL_READY):
        result["localReadyNs"] = min(row["timestampNs"] for row in rows)
    if brackets := observed.get(RECEIVE_POLL_BRACKET):
        if len(brackets) != 1:
            raise ValueError("the first positive receive poll must be unique")
        result["pollBracket"] = {field: brackets[0][field] for field in (
            "fetchReturnedNs", "firstPollBeforeNs", "lastPendingBeforeNs",
            "completedPollBeforeNs", "completedPollAfterNs", "polls")}
    phases = {key: only(observed.get(event, ())) for event, key in BEFORE_POST.items()}
    if all(row is not None for row in phases.values()):
        result["beforePost"] = {key: row["timestampNs"] for key, row in phases.items()}
        if fences := observed.get(EARLY_FENCE):
            if len(fences) != 1:
                raise ValueError("early receive fence was observed more than once for the same attempt")
            result["beforePost"]["earlyFenceNs"] = fences[0]["timestampNs"]
    return result


def percentiles(values):
    values = sorted(values)
    return {f"p{p}Ns": values[(p * len(values) + 99) // 100 - 1] for p in (50, 90, 99)} if values else {}


def only(rows):
    return rows[0] if len(rows) == 1 else None


def reconcile_client(records, offers, sends, job, *, bound_tokens=None):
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
            if row.get("priorFramesMetadataOnly") is True:
                token = row["firstContentTokenIds"][0]
                if type(token) is not int or not 0 <= token < 2**32:
                    raise ValueError("invalid client first-content token ID")
                counts["verifiedFirstWirePositions"] += 1
                if bound_tokens is not None:
                    bound_tokens[request] = token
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


def independent_chain(prefill, observed, sources, imported, attempt, offer_token):
    received = only(observed["firstTokenHandoffReceive"])
    seen = only(observed["firstTokenEngineResult"])
    yielded = only(observed["firstTokenRpcYield"])
    if any(event is None or event["tokenId"] is None for event in (prefill, received, seen, yielded, imported)):
        return None
    before = TRACEPARENT.fullmatch(prefill["traceparent"])
    after = TRACEPARENT.fullmatch(received["traceparent"])
    if (before[1] != after[1] or before[2] != attempt["prefillSpanId"] or after[2] != attempt["decodeSpanId"] or
            prefill["requestId"] != received["requestId"] or not received.get("contextId")):
        return None
    native_context = received.get("nativeContextId")
    if not native_context or prefill.get("nativeContextId") != native_context or imported.get("contextId") != native_context:
        return None
    committed = only(sources[prefill["scope"], prefill["clientId"], prefill["contextId"]])
    if (committed is None or not committed.get("clock") or committed["clock"] != prefill.get("clock") or
            not received.get("clock") or any(e.get("clock") != received["clock"] for e in (imported, seen, yielded))):
        return None
    return {"offerId": attempt["offerId"], "traceId": after[1], "internalRequestId": received["requestId"],
            "prefillSpanId": before[2], "decodeSpanId": after[2], "contextId": received["contextId"],
            "tokenIds": [e["tokenId"] for e in (committed, prefill, received, imported, seen, yielded)] + [offer_token],
            "prefillClock": prefill["clock"], "decodeClock": received["clock"],
            "prefillResultNs": committed["timestampNs"], "prefillHandoffNs": prefill["timestampNs"],
            "decodeReceiveNs": received["timestampNs"], "decodeImportNs": imported["timestampNs"],
            "engineResultNs": seen["timestampNs"], "rpcYieldNs": yielded["timestampNs"],
            **({"formatter": yielded["formatter"]} if "formatter" in yielded else {})}


def check_local_release_ceiling(offers, chains, target, lean=LEAN):
    observed = {chain["offerId"]: chain for chain in chains}
    if len(observed) != len(chains) or observed.keys() - offers.keys():
        raise ValueError("clock-local chains do not belong to distinct profiled offers")
    rows = []
    for offer, profile in offers.items():
        stages = profile.get("stages")
        rows.append({"offerId": offer, "clientTtftNs": profile["clientTtftNs"], "clientTtfoNs": profile.get("clientTtfoNs"),
                     "decodeIntervalNs": stages["decodeGenerateNs"] if stages else None, "localChain": observed.get(offer)})
    payload = {"schemaVersion": 1, "kind": "serving-first-token", "targetNs": target, "offers": rows}
    return check(lean, payload, "accepted" if chains else "inconclusive", command="check-serving-first-token")


def summarize(events, job, *, attempts=None, bound_tokens=None, lean=LEAN, allow_rejected=False,
              release_profile=None, checked_chains=None, rank_timing=None):
    if not job.isascii() or not job.isdecimal():
        raise ValueError("expected the numeric Slurm job ID of one host-trace arm")
    if (attempts is None) != (bound_tokens is None):
        raise ValueError("the independent chain needs both backend attempts and bound client tokens")
    rpc = defaultdict(lambda: defaultdict(list))
    handoffs = defaultdict(list)
    imports = defaultdict(list)
    producer_gathers = defaultdict(list)
    gather_owners = defaultdict(list)
    tape_files = defaultdict(list)
    failed_tapes = set()
    root_sessions = set()
    root_ordinals = set()
    sources = defaultdict(list)
    receive_stages = defaultdict(lambda: defaultdict(list))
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
        if event in RECEIVE_STAGES or event in (RECEIVE_LOCAL_READY, RECEIVE_POLL_BRACKET, EARLY_FENCE) or event in BEFORE_POST:
            receive_stages[receive_stage_key(row)][event].append(row)
            continue
        if event == "firstTokenImport":
            imports[row["scope"], row["clientId"]].append(row)
            continue
        if event == RESPONSE_GATHER:
            producer_gathers[receive_stage_key(row)].append(row)
            continue
        if event in (RANK_TAPE, RANK_TAPE_LOST):
            rank = row.get("rank")
            if type(rank) is not int or not 0 <= rank < 32:
                raise ValueError("rank timing tape marker belongs to an invalid rank")
            if event == RANK_TAPE_LOST:
                failed_tapes.add(rank)
            else:
                expected = f"rank-{rank:02d}-{row['hostname']}-{row['pid']}.bin"
                if row.get("filename") != expected or Path(expected).name != expected:
                    raise ValueError("rank timing tape name does not match its recorded process")
                version, clock = row.get("format", 1), row.get("clock")
                if version not in (1, 2) or (clock is not None and (
                        not isinstance(clock, str) or not clock.startswith(f"{row['hostname']}/"))):
                    raise ValueError("rank timing tape has an unsupported format or clock")
                tape_files[rank].append((expected, version, clock))
            continue
        if event in (GATHER_OWNERS, GATHER_OWNERS_GAP):
            root_sessions.add(position[:3])
            ordinal = row.get("gatherOrdinal")
            if type(ordinal) is not int or ordinal <= 0 or (*position[:3], ordinal) in root_ordinals:
                raise ValueError("first-token root gather has a missing or duplicated ordinal")
            root_ordinals.add((*position[:3], ordinal))
            if event == GATHER_OWNERS_GAP:
                continue
            if (row.get("world") != 32 or type(row.get("iteration")) is not int or row["iteration"] < 0
                    or not isinstance(row.get("owners"), list) or not row["owners"]):
                raise ValueError("first-token root gather must identify a full TP world")
            for owner in row["owners"]:
                if not isinstance(owner, dict):
                    raise ValueError("first-token root gather contains an invalid response record")
                ids = owner.get("nativeId"), owner.get("clientId")
                ranks = owner.get("ranks")
                if (any(type(value) is not int or value < 0 for value in ids) or not isinstance(ranks, list)
                        or not ranks or any(type(rank) is not int or not 0 <= rank < 32 for rank in ranks)):
                    raise ValueError("first-token root gather contains an invalid request or contributor")
                gather_owners[ids].append({"world": 32, "rootOrdinal": ordinal, "rootIteration": row["iteration"],
                                           "contributors": ranks})
            continue
        if event == "firstTokenContextResult":
            sources[row["scope"], row["clientId"], row["contextId"]].append(row)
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
    producer_coverage = Counter()
    joined_gathers = {}
    owner_capture_complete = len(root_sessions) == 1 and not inventory[GATHER_OWNERS_GAP]
    for key, candidates in producer_gathers.items():
        scope, _, _, _, _, client, clock = key
        sample = only(candidates)
        imported = only(imports[scope, client])
        if (sample is None or imported is None or "nativeId" not in imported or receive_stage_key(imported) != key or not clock
                or imported["tokenId"] != sample["tokenId"]):
            producer_coverage["missingOrAmbiguousProducerImport"] += 1
            continue
        edges = [sample.get(field) for field in ("preparedNs", "gatherStartNs", "timestampNs")]
        if (any(type(value) is not int for value in (*edges, sample.get("rank"), sample.get("iteration")))
                or not imported["timestampNs"] <= edges[0] <= edges[1] <= edges[2]
                or sample["rank"] < 0 or sample["iteration"] < 0
                or sample.get("mode") not in {"local", "tp-gather", "all-gather"}):
            raise ValueError("the first-token response gather disagrees with its producing request")
        producer_coverage["matchedProducerImport"] += 1
        gather = {"preparedNs": edges[0], "startNs": edges[1], "doneNs": edges[2],
                  "rank": sample["rank"], "iteration": sample["iteration"], "mode": sample["mode"]}
        if "gatherOrdinal" in sample:
            ordinal = sample["gatherOrdinal"]
            if type(ordinal) is not int or ordinal <= 0 or sample["mode"] != "tp-gather":
                raise ValueError("first-token producer gather ordinal is invalid")
            gather["producerOrdinal"] = ordinal
            owner = only(gather_owners[sample["nativeId"], client]) if owner_capture_complete else None
            if (owner is not None and owner["rootOrdinal"] == ordinal and owner["rootIteration"] == sample["iteration"]
                    and owner["contributors"] == [sample["rank"]]):
                gather["uniqueOwner"] = owner
                producer_coverage["rootConfirmedUniqueOwner"] += 1
            else:
                producer_coverage["rootUnconfirmedOwner"] += 1
        if "transferQueue" in sample:
            queue = sample["transferQueue"]
            queued = queue.get("queuedNs") if isinstance(queue, dict) else None
            if type(queued) is not int or not edges[0] <= queued <= edges[1]:
                raise ValueError("first-token transfer queue is outside preparation and gather")
            gather["transferQueue"] = {"queuedNs": queued}
            if "mergedNs" in queue:
                merged = queue["mergedNs"]
                if type(merged) is not int or not queued <= merged <= edges[1] or sample["mode"] != "tp-gather":
                    raise ValueError("first-token transfer merge is outside its rank-synchronized response path")
                gather["transferQueue"]["mergedNs"] = merged
                producer_coverage["mergedTransferFlush"] += 1
            if "selectiveEligible" in queue:
                if type(queue["selectiveEligible"]) is not bool or "mergedNs" not in gather["transferQueue"]:
                    raise ValueError("first-token selective eligibility requires a checked transfer merge")
                gather["transferQueue"]["selectiveEligible"] = queue["selectiveEligible"]
        joined_gathers[key] = gather
    tape_hashes = {}
    if rank_timing is not None:
        sources = {rank: rows[0] for rank, rows in tape_files.items() if len(rows) == 1 and rank not in failed_tapes}
        files = {rank: name for rank, (name, _, _) in sources.items()}
        clocks = {rank: clock for rank, (_, version, clock) in sources.items() if version == 2}
        targets = {(row["producerOrdinal"], row["iteration"]) for row in joined_gathers.values()
                   if "uniqueOwner" in row and row.get("transferQueue", {}).get("selectiveEligible")}
        waits, tape_hashes = join_rank_tapes(rank_timing, files, targets, keep_partial=True, clock_rows=clocks)
        for gather in joined_gathers.values():
            queue = gather.get("transferQueue", {})
            if ("uniqueOwner" in gather and queue.get("selectiveEligible")
                    and (vector := waits.get((gather["producerOrdinal"], gather["iteration"]))) is not None):
                durations = [item[2] - item[1] if isinstance(item, tuple) else item for item in vector]
                producer = durations[gather["rank"]]
                if producer is not None and producer != gather["startNs"] - queue["mergedNs"]:
                    producer_coverage["rankTapeProducerDisagrees"] += 1
                elif None in durations:
                    gather["observedRankWaitNs"] = durations
                    producer_coverage["partialRankWaitsVerified"] += 1
                else:
                    gather["rankWaitNs"] = durations
                    producer_coverage["allRankWaitsVerified"] += 1
                    if all(isinstance(item, tuple) for item in vector):
                        gather["rankGatherStamps"] = [{"clock": clock, "mergedNs": merged, "startNs": start}
                                                      for clock, merged, start in vector]
                        producer_coverage["allRankClockStampsVerified"] += 1
    cohorts = defaultdict(list)
    formatter_wait, formatter_cost, post_format = [], [], []
    imported_to_result = []
    chains = []
    for (scope, _, _, request_id, client_id, header), observed in rpc.items():
        seen = only(observed["firstTokenEngineResult"])
        yielded = only(observed["firstTokenRpcYield"])
        if (seen is None or yielded is None or not seen.get("clock") or seen["clock"] != yielded.get("clock")
                or seen["tokenId"] != yielded["tokenId"] or seen["timestampNs"] > yielded["timestampNs"]):
            coverage["missingOrAmbiguousEngineToRpc"] += 1
            continue
        holdback, updates = yielded.get("holdbackTokens"), yielded.get("laterEngineUpdates")
        if type(holdback) is not int or type(updates) is not int or holdback < 0 or updates < 0:
            raise ValueError("the RPC formatter observation lacks holdback and engine-update counts")
        if "formatter" in yielded:
            edge = yielded["formatter"]
            first, sent = seen["timestampNs"], yielded["timestampNs"]
            if (not isinstance(edge, dict) or type(edge.get("inputNs")) is not int
                    or type(edge.get("doneNs")) is not int or type(edge.get("laterEngineUpdates")) is not int
                    or edge["laterEngineUpdates"] != updates or not first <= edge["inputNs"] <= edge["doneNs"] <= sent
                    or (updates == 0 and edge["inputNs"] != first)):
                raise ValueError("the first-token formatter interval conflicts with the yielding engine update")
            formatter_wait.append(edge["inputNs"] - first)
            formatter_cost.append(edge["doneNs"] - edge["inputNs"])
            post_format.append(sent - edge["doneNs"])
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
        if attempts is not None and (attempt := attempts.get((trace[1], request_id))) is not None:
            if (client_token := bound_tokens.get(attempt["offerId"])) is not None:
                chain = independent_chain(prefill, observed, sources, imported, attempt, client_token)
                if chain is not None:
                    if receive_stages and (stages := joined_receive_stages(
                            receive_stages.get(receive_stage_key(imported), {}))) is not None:
                        chain["receiveStages"] = stages
                    if (joined_gathers and "nativeId" in imported and
                            (gather := joined_gathers.get(receive_stage_key(imported))) is not None):
                        if gather["doneNs"] <= chain["engineResultNs"]:
                            chain["responseGather"] = gather
                            producer_coverage["joinedBeforeEngineResult"] += 1
                        else:
                            producer_coverage["gatherReturnOverlapsEngineResult"] += 1
                    chains.append(chain)

    report = {"schemaVersion": 1, "kind": "glm-c640-first-token-host-observations", "slurmJobId": job,
            "status": "engine_rpc_observed" if coverage["engineToRpc"] else "inconclusive",
            "eventCounts": dict(inventory), "coverage": dict(coverage),
            "engineToRpcByHoldbackAndUpdate": [
                {"holdback": holdback, "update": update, "requests": len(values), **percentiles(values)}
                for (holdback, update), values in sorted(cohorts.items())],
            "importToEngineResult": {"requests": len(imported_to_result), **percentiles(imported_to_result)},
            "measurementScope": "One instrumented host-trace arm. Each interval uses its recorder's local monotonic clock."}
    if formatter_wait:
        report["firstTokenFormatter"] = {"requests": len(formatter_wait), "waitingForEngineUpdate": percentiles(formatter_wait),
                                         "formatCall": percentiles(formatter_cost), "afterFormatToYield": percentiles(post_format)}
    if producer_gathers:
        report["responseGatherCoverage"] = dict(producer_coverage)
    if rank_timing is not None:
        report["rankTimingTapeSha256"] = tape_hashes
    if attempts is not None:
        payload = {"schemaVersion": 1, "kind": "serving-first-token-chain", "rows": chains}
        expected = ("accepted", "rejected") if allow_rejected else "accepted"
        report["chainLeanVerdict"] = check(lean, payload, expected if chains else "inconclusive",
                                          command="check-serving-first-token-chain")
        report["clientOffersWithBoundFirstWireToken"] = len(bound_tokens)
        if checked_chains is not None and report["chainLeanVerdict"]["status"] == "accepted":
            checked_chains.update((chain["offerId"], chain) for chain in chains)
    if release_profile is not None:
        offers, target = release_profile
        report["clockLocalReleaseCeiling"] = check_local_release_ceiling(offers, chains, target, lean)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--log", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--client-profile", type=Path, help="native AgentX profile ZIP for the host-trace run")
    parser.add_argument("--client-content", type=Path, help="first-content journal directory")
    parser.add_argument("--client-sends", type=Path, help="HTTP body journal directory")
    parser.add_argument("--trace", type=Path, help="native Dynamo OTLP trace JSONL for independent backend attempts")
    parser.add_argument("--release-target-ns", type=int, help="target for the unchanged-arrivals release-only ceiling")
    parser.add_argument("--expected-profiled-offers", type=int, help="required full profiled-offer count for target replay")
    parser.add_argument("--rank-timing", type=Path, help="native decode rank timing tape directory")
    args = parser.parse_args()
    client = (args.client_profile, args.client_content, args.client_sends)
    attempts, bound_tokens, content = None, None, None
    release_profile = None
    if args.release_target_ns is not None and (args.trace is None or args.release_target_ns <= 0
                                               or not args.expected_profiled_offers or args.expected_profiled_offers <= 0):
        parser.error("the release ceiling requires a native trace, a positive target, and the expected profiled-offer count")
    if args.trace is not None and not all(client):
        parser.error("the independent chain requires the profile, first-content and HTTP send journals")
    if any(client):
        if not all(client):
            parser.error("client reconciliation requires the profile, first-content and HTTP send journals")
        offers, _ = clients(args.client_profile, include_first_output=True)
        sends, _ = read_journals(args.client_sends, args.job)
        bound_tokens = {} if args.trace is not None else None
        content = reconcile_client(read_content_journal(args.client_content), offers, sends, args.job, bound_tokens=bound_tokens)
        if args.trace is not None:
            attempts = {}
            groups, _ = traces(args.trace, offers)
            correlate(groups, offers, {}, first_token_attempts=attempts)
            del groups
            if args.release_target_ns is not None:
                if len(offers) != args.expected_profiled_offers:
                    raise ValueError("the archived target replay must include the complete profiled population")
                release_profile = (offers, args.release_target_ns)
    record = summarize(read_events(args.log), args.job, attempts=attempts, bound_tokens=bound_tokens,
                       release_profile=release_profile, rank_timing=args.rank_timing)
    if content is not None:
        record["clientContent"] = content
    args.output.write_bytes(json_bytes(record))


if __name__ == "__main__":
    main()
