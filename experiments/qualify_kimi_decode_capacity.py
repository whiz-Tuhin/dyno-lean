"""Exercise the staged stock-turn hooks and replay overlapping earlier admissions."""

import argparse
import ast
from copy import deepcopy
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from . import vllm_kimi_decode_handoff as handoff
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .kimi_agentx_decode_join import decode_handoffs
from .qualify_kimi_decode_handoff import hooks
from .replay_kimi_decode_capacity import COMMAND, add_clock_anchors, check_capacity, maximum_crossing_cut, propose, stock_admission
from .stage_kimi_decode_handoff import PROBE, SCHEDULER, stage
from .stage_kimi_prefill_reuse import AGENTX_CONNECTOR_OUTPUT_SHA256, CONNECTOR_OUTPUT


def staged_turns(path):
    tree = ast.parse(path.read_bytes())
    setup, = (node for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and [ast.unparse(target) for target in node.targets] == ["dyno_lean_turn"])
    seal, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
             and ast.unparse(node.test) == "dyno_lean_turn is not None")
    return tuple(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec") for node in (setup, seal))


def capture(path, *, report=90, early_slots=1, last_rank_at=88, foreign_rank=False, omit_early=False):
    setup, seal = staged_turns(path)
    scheduler_hooks = hooks(path)
    names = ("A", "B")
    requests = {name: Record(request_id=name, num_preemptions=0, status="running", dyno_lean_decode_handoff={
        "requestId": name,
        "prefillAttempt": handoff.digest("prefill-" + name), "prefillEngine": handoff.digest("prefill-engine"),
    }) for name in names}
    child = type("NixlPullConnector", (), {"engine_id": "engine"})()
    connector = type("MultiConnector", (), {"_requests_to_connector": dict.fromkeys(names, 0), "_connectors": (child,)})()
    scheduler = Record(requests=requests, max_num_active_reqs=4, max_num_running_reqs=5, max_prefill_context_pages=1,
                       running=[object(), object(), object()], num_waiting_for_streaming_input=0,
                       _pause_state=Record(name="UNPAUSED"), connector=connector)
    environment = {"handoff": handoff, "self": scheduler,
                   "kv_connector_output": Record(failed_recving=(), expected_finished_count=8),
                   "scheduler_output": Record(total_num_scheduled_tokens=17), "token_budget": 5, "input_budget": 7,
                   "prefill_context_pages": 0, "preempted_reqs": (), "num_new_tokens": 5, "draft_slots": 2,
                   "context_pages": 1, "new_token_ids": [9], "output_is_stale": False, "num_external_computed_tokens": 63,
                   "RequestStatus": Record(FINISHED_ERROR="failed")}
    logs = []
    now = 80
    with (patch.object(handoff, "ENABLED", True), patch.object(handoff, "clock_domain", return_value="a" * 64),
          patch.object(handoff.os, "getpid", return_value=7), patch.object(handoff, "monotonic_ns", lambda: now),
          patch.object(handoff.LOGGER, "info", side_effect=lambda _, marker, body: logs.append(marker + body))):
        for request in requests.values():
            exec(scheduler_hooks["pending"], {**environment, "request": request})
        for rank in range(8):
            now = last_rank_at if rank == 7 else 88
            worker = Record(engine_id="engine", world_size=8, dcp_size=8, pcp_size=1, pp_size=1, tp_rank=rank, dcp_rank=rank)
            with (patch.object(handoff, "clock_domain", return_value=("b" if foreign_rank and rank == 7 else "a") * 64),
                  patch.object(handoff.os, "getpid", return_value=rank + 20)):
                handoff.worker_returns(worker, [(name, "prefill-engine", "prefill-" + name) for name in names])
        for seq in range(1, 5):
            if seq == (1 if report < 100 else 2):
                now = report
                for request in requests.values():
                    exec(scheduler_hooks["reported"], {**environment, "req": request})
            now = seq * 100
            scheduler.running = [object()] * (4 - early_slots if seq == 1 else 3)
            if omit_early and seq == 1:
                with patch.object(handoff, "clock_domain", return_value=None):
                    exec(setup, environment)
            else:
                exec(setup, environment)
            if seq >= 3:
                name = names[seq - 3]
                now += 5
                environment["request"] = requests[name]
                exec(scheduler_hooks["admitted"], environment)
            now = seq * 100 + 10
            exec(seal, environment)
            if seq >= 3:
                now += 10
                exec(scheduler_hooks["first_result"], environment)
        now += 10
        exec(setup, environment)
        if environment["dyno_lean_turn"] is not None:
            raise ValueError("the observer emitted an unused turn after all ready attempts were admitted")
    frontend = {name: {"request_id": name, "worker": {"decode_worker_id": 12}} for name in names}
    handoffs, turns = decode_handoffs(["\n".join(logs).encode()], frontend)
    return handoffs, turns


def check_before_report(path, lean):
    def run(early_slots=1, rank_at=90, foreign=False, omit_early=False):
        handoffs, turns = capture(path, report=150, early_slots=early_slots,
                                  last_rank_at=rank_at, foreign_rank=foreign, omit_early=omit_early)
        if [turn["seq"] for turn in turns] != ([2, 3, 4] if omit_early else [1, 2, 3, 4]):
            raise ValueError("the native observer did not retain coverage starting with the pending pull")
        rows = [{"offerId": f"stock-{i}", "frontendTtftNs": 500 + i} for i in range(8)]
        rows += [{"offerId": name, "frontendTtftNs": ttft, "native": {"decodeHandoff": handoffs[name]}}
                 for name, ttft in (("A", 1000), ("B", 980))]
        verdict = check_capacity(rows, turns, lean, before_report=True)["leanVerdict"]["details"]["replay"]
        return verdict, rows, turns

    spare, rows, turns = run()
    delayed_report = check_capacity(rows, turns, lean)["leanVerdict"]["details"]["replay"]
    full, _, _ = run(early_slots=0)
    late, _, _ = run(rank_at=120)
    tied, tied_rows, tied_turns = run(rank_at=100)
    split, split_rows, split_turns = run(rank_at=3_500, foreign=True)
    omitted, _, _ = run(omit_early=True)
    if tuple(x["additionalCrossings"] for x in (spare, delayed_report, full, late, split, omitted)) != (1, 1, 0, 0, 0, 0):
        raise ValueError("the same stock trace did not distinguish before- and after-report capacity")
    if (spare["recordedTurns"] != 4 or spare["offers"] != 10 or spare["crossingsNeeded"] != 1
            or (spare["projectedP90Ns"], delayed_report["projectedP90Ns"]) != (680, 780)
            or spare["crossingUpperBound"]["maxAdditionalCrossings"] != 1
            or full["crossingUpperBound"]["maxAdditionalCrossings"] != 0
            or late["crossingUpperBound"]["maxAdditionalCrossings"] != 0
            or tied["additionalCrossings"] != 0
            or tied["crossingUpperBound"]["maxAdditionalCrossings"] != 1
            or split["crossingUpperBound"]["maxAdditionalCrossings"] != 1
            or omitted["crossingUpperBound"]["unscoredLateOffersGranted"] != 2):
        raise ValueError("Lean credited missing readiness or used it to rule out a possible admission")
    # A fabricated placement at the tied turn must fail even if it bypasses the proposer.
    tied_offers = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"],
                    "stock": stock_admission(row, True)} for row in tied_rows]
    tied_claim = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": tied_offers,
                  "turns": tied_turns, "claims": [{"offerId": "B", "earlierSeq": 1}]}
    rejected = check(lean, tied_claim, "rejected", command=COMMAND)["reason"]
    return {"spareSlot": spare, "afterReportControl": delayed_report, "fullBatch": full, "lateRank": late,
            "splitClock": split, "missingTurn": omitted, "rankClockAnchors": check_rank_anchors(split_rows, split_turns, lean),
            "turnOpenCoincidesWithReady": {"replay": tied, "forcedPlacementRejected": rejected}}


def reference_offer(rows, *, pending, report, foreign_return, first_turn=1):
    # Add one independently completed offer without changing the ten stock TTFTs.
    candidate = deepcopy(rows[-1]["native"]["decodeHandoff"])
    candidate.update(pendingNs=pending, readyNs=report, firstPendingTurnSeq=first_turn,
                     firstObservedTurnSeq=first_turn, decodeAttempt=handoff.digest("decode-anchor"),
                     prefillAttempt=handoff.digest("prefill-anchor"))
    for rank in candidate["workers"]:
        rank.update(decodeAttempt=candidate["decodeAttempt"], prefillAttempt=candidate["prefillAttempt"],
                    returnedNs=report - 2 if rank["clock"] == candidate["clock"] else foreign_return)
    return [{**rows[0], "native": {"decodeHandoff": candidate}}, *rows[1:]]


def check_rank_anchors(rows, turns, lean):
    def replay(offers):
        return check_capacity(offers, turns, lean, before_report=True)["leanVerdict"]["details"]["replay"]

    upper_rows = reference_offer(rows, pending=80, report=95, foreign_return=4_000)
    upper = replay(upper_rows)
    lower = replay(reference_offer(rows, pending=105, report=140, foreign_return=3_200, first_turn=2))
    tied = replay(reference_offer(rows, pending=80, report=95, foreign_return=3_500))
    if (upper["additionalCrossings"] != 1 or upper["rankClockAnchors"]["reportedUpperBoundTightened"] != 2
            or lower["additionalCrossings"] != 0 or lower["crossingUpperBound"]["maxAdditionalCrossings"] != 0
            or tied["additionalCrossings"] != 0 or tied["crossingUpperBound"]["maxAdditionalCrossings"] != 1):
        raise ValueError("the checked rank-clock references did not distinguish known from possible earlier readiness")

    offers = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"], "stock": stock_admission(row, True)}
              for row in upper_rows]
    add_clock_anchors(offers)
    artifact = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": offers, "turns": turns,
                "claims": propose(offers, turns), "cut": maximum_crossing_cut(offers, turns)}
    expected = check(lean, artifact, "accepted", command=COMMAND)["details"]["replay"]
    if expected != upper:
        raise ValueError("independent replay disagreed about the earlier stock batch")
    controls = {}
    for name, field, value in (("differentWorkerClock", "clock", "c" * 64), ("differentWorkerPid", "pid", 9000),
                               ("equalReturnStamp", "returnedNs", 3500)):
        bad = deepcopy(artifact)
        bad["offers"][0]["stock"]["pendingPull"]["handoff"]["workers"][-1][field] = value
        controls[name] = check(lean, bad, "rejected", command=COMMAND)["reason"]
    bad = deepcopy(artifact)
    bad["offers"][0]["stock"]["schedulerPid"] += 1
    controls["differentSchedulerPid"] = check(lean, bad, "rejected", command=COMMAND)["reason"]
    bad = deepcopy(artifact)
    bad["offers"][0]["stock"]["pendingPull"]["handoff"]["reportExpectedRanks"] = 7
    controls["incompleteNativeAggregation"] = check(lean, bad, "rejected", command=COMMAND)["reason"]
    bad = deepcopy(artifact)
    bad["offers"][-1]["stock"]["pendingPull"]["bounds"]["latestNs"] = 94
    controls["forgedReturnBound"] = check(lean, bad, "rejected", command=COMMAND)["reason"]
    return {"earlierReportReference": upper, "laterPendingReference": lower, "tiedReturnUncredited": tied,
            "negativeControls": controls}


def native_aggregation(source):
    path = source / CONNECTOR_OUTPUT
    raw = path.read_bytes()
    if sha256(raw) != AGENTX_CONNECTOR_OUTPUT_SHA256:
        raise ValueError("the rank-clock fixture requires the pinned C56 completion aggregator")
    aggregator, = [node for node in ast.parse(raw).body if isinstance(node, ast.ClassDef) and node.name == "KVOutputAggregator"]
    tree = ast.parse("from __future__ import annotations")
    tree.body.append(aggregator)
    ns = {"chain": chain, "KVConnectorOutput": Record}
    exec(compile(tree, str(path), "exec"), ns)
    output = ns["KVOutputAggregator"].from_connector(Record(get_finished_count=lambda: None), 8)

    def worker(done):
        return Record(kv_connector_output=Record(expected_finished_count=0, finished_sending=None,
            finished_recving={"offer"} if done else None, kv_connector_stats=None, kv_connector_worker_meta=None,
            kv_cache_events=None, invalid_block_ids=set(), failed_recving=set()))

    first = output.aggregate([worker(rank < 7) for rank in range(8)]).kv_connector_output
    last = output.aggregate([worker(rank == 7) for rank in range(8)]).kv_connector_output
    if first.finished_recving or last.finished_recving != {"offer"} or last.expected_finished_count != 8:
        raise ValueError("the pinned aggregator did not withhold completion until the eighth worker reported")
    return {"sourceSha256": sha256(raw), "sevenReportsWithheld": True, "eighthReleased": True}


def qualify(source, lean):
    with TemporaryDirectory(prefix="kimi-decode-capacity-") as directory:
        overlay = Path(directory) / "overlay"
        manifest = stage(source, overlay)
        handoffs, turns = capture(overlay / SCHEDULER)
        before_report = check_before_report(overlay / SCHEDULER, lean)
    if len(turns) != 4 or len(handoffs) != 2 or [t["activeLeft"] for t in turns] != [1, 1, 1, 1]:
        raise ValueError("the staged hooks did not capture the stock scheduling sequence and its budgets")
    offers = [{"offerId": name, "frontendTtftNs": ttft,
               "stock": {**handoffs[name]["stockTurn"], **{key: handoffs[name][key] for key in
                         ("decodeEngine", "clock", "readyNs", "admittedNs", "firstResultNs", "firstObservedTurnSeq")}}}
              for name, ttft in (("A", 1000), ("B", 980))]
    packet = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": offers, "turns": turns}

    def replay(turn_rows, claims, status):
        return check(lean, {**packet, "turns": turn_rows, "claims": claims}, status, command=COMMAND)

    claims = propose(offers, turns)
    if claims != [{"offerId": "B", "earlierSeq": 1}]:
        raise ValueError("recorder and planner did not preserve the single active request slot")
    single = replay(turns, claims, "accepted")["details"]["replay"]
    flexible = [{**turn, "activeLeft": 2} for turn in turns]
    staggered = [{"offerId": "A", "earlierSeq": 1}, {"offerId": "B", "earlierSeq": 2}]
    both = replay(flexible, staggered, "accepted")["details"]["replay"]
    if single["additionalCrossings"] != 1 or both["additionalCrossings"] != 2 or both["projectedP90Ns"] != 800:
        raise ValueError("Lean scheduler placement did not reproduce the scripted crossings")

    def reject(turn_rows, choices):
        if replay(turn_rows, choices, "rejected")["reason"] != "invalid_kimi_decode_capacity_witness":
            raise ValueError("the rejected replay did not fail the capacity witness")

    reject(turns, staggered)  # Different starting batches still share an active slot.
    same_turn = [{"offerId": name, "earlierSeq": 1} for name in ("A", "B")]
    for field in ("tokensLeft", "inputsLeft", "pagesLeft"):
        # Relax the other limits so the named resource is the only binding one.
        relaxed = [{**turn, "tokensLeft": 10, "inputsLeft": 14, "pagesLeft": 2} for turn in flexible]
        relaxed[0][field] = flexible[0][field]
        reject(relaxed, same_turn)
    reject([turn for turn in flexible if turn["seq"] != 2], [staggered[0]])
    paused = deepcopy(flexible)
    paused[1]["unpausedNoPreemption"] = False
    reject(paused, [staggered[0]])
    reject(flexible, [staggered[0], staggered[0]])

    # The live collector only proposes admissions with all NIXL returns present.
    rows = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"], "native": {"decodeHandoff": {
        **handoffs[row["offerId"]], "workers": [{}] * 7}}} for row in offers]
    if check_capacity(rows, turns, lean)["leanVerdict"]["details"]["replay"]["assignedEarlierTurns"]:
        raise ValueError("an incomplete NIXL group obtained capacity credit")

    def verify_cut(cut_offers, cut_turns, status="accepted", cut=None):
        if cut is None:
            cut = maximum_crossing_cut(cut_offers, cut_turns)
        artifact = {**packet, "offers": cut_offers, "turns": cut_turns, "claims": [], "cut": cut}
        return check(lean, artifact, status, command=COMMAND)

    # Both candidates can use the first turn, but its one active slot can only
    # help one. Empty token budgets on later turns make the upper bound tight.
    limited = [{**turn, "tokensLeft": 0} if turn["seq"] in (2, 3) else turn for turn in turns]
    cut = maximum_crossing_cut(offers, limited)
    bound = verify_cut(offers, limited, cut=cut)["details"]["replay"]["crossingUpperBound"]
    if bound != {"checkedLateOffers": 2, "unscoredLateOffersGranted": 0,
                 "relaxedPlacementCrossings": 1, "maxAdditionalCrossings": 1}:
        raise ValueError("Lean did not cap two individually plausible crossings at one shared turn")
    bad_cut = {**cut, "sourceTurns": []}
    if verify_cut(offers, limited, "rejected", cut=bad_cut)["reason"] != "invalid_kimi_decode_capacity_witness":
        raise ValueError("a cut omitted the capacity of a reachable earlier turn")
    bad_matching = {**cut, "matching": same_turn}
    if verify_cut(offers, limited, "rejected", cut=bad_matching)["reason"] != "invalid_kimi_decode_capacity_witness":
        raise ValueError("the relaxed matching overbooked one decode turn")

    # A initially uses the first turn. B can use only that turn, so the residual
    # path must move A to a different turn to certify both crossings.
    alternate = [{**offers[1], "offerId": "A", "frontendTtftNs": 980},
                 {**offers[0], "offerId": "B", "frontendTtftNs": 1010}]
    alternate_cut = maximum_crossing_cut(alternate, turns)
    if alternate_cut["matching"] != [{"offerId": "A", "earlierSeq": 2}, {"offerId": "B", "earlierSeq": 1}]:
        raise ValueError("the residual path did not reassign A to admit B")
    augmented = verify_cut(alternate, turns, cut=alternate_cut)["details"]["replay"]["crossingUpperBound"]
    if augmented["maxAdditionalCrossings"] != 2 or augmented["relaxedPlacementCrossings"] != 2:
        raise ValueError("the relaxed placement failed to reassign a flexible offer")

    hold_stock_turns = [{**turn, "tokensLeft": 0} if turn["seq"] == 3 else turn for turn in turns]
    hold_cut = maximum_crossing_cut(alternate, hold_stock_turns)
    hold = verify_cut(alternate, hold_stock_turns, cut=hold_cut)["details"]["replay"]["crossingUpperBound"]
    if (hold["maxAdditionalCrossings"] != 1 or hold_cut["holdTurns"][0]["seq"] != 2
            or hold["mandatorySlotHold"] != {"pricedTurns": 1, "coveredLateOffers": 2,
                                            "uncoveredPossibleOffers": 0, "activeSlots": 1, "possibleCrossings": 1}):
        raise ValueError("different possible start turns overbooked an intervening active slot")
    hold_turn, = hold_cut["holdTurns"]
    if (verify_cut(alternate, hold_stock_turns, "rejected", cut={**hold_cut, "holdTurns": [hold_turn, hold_turn]})["reason"]
            != "invalid_kimi_decode_capacity_witness"):
        raise ValueError("Lean accepted duplicate hold pricing")
    if (verify_cut(alternate, hold_stock_turns, "rejected", cut={**hold_cut, "holdTurns": [{**hold_turn, "seq": 99}]})["reason"]
            != "invalid_kimi_decode_capacity_witness"):
        raise ValueError("Lean accepted hold pricing on a missing turn")
    same_sequence_other_engine = {**turns[1], "decodeEngine": "b" * 64, "activeLeft": 0}
    unrelated = {**hold_turn, "decodeEngine": same_sequence_other_engine["decodeEngine"]}
    foreign = verify_cut(alternate, [*hold_stock_turns, same_sequence_other_engine], cut={**hold_cut, "holdTurns": [unrelated]})
    if foreign["details"]["replay"]["crossingUpperBound"]["maxAdditionalCrossings"] != 2:
        raise ValueError("another decode engine's capacity was used to price these requests")

    # The nearest-rank p90 needs two of the four late attempts to cross. The
    # two far attempts have complete stock turns but never had enough time.
    threshold_offers = [
        {"offerId": f"fast-{i}", "frontendTtftNs": 500 + i, "stock": None} for i in range(16)
    ] + alternate + [
        {**row, "offerId": "far-" + row["offerId"], "frontendTtftNs": 3_000} for row in alternate
    ]
    threshold = verify_cut(threshold_offers, hold_stock_turns)["details"]["replay"]
    if (threshold["crossingsNeeded"] != 2 or threshold["crossingUpperBound"]["maxAdditionalCrossings"] != 1
            or threshold["crossingUpperBound"]["relaxedPlacementCrossings"] != 2):
        raise ValueError("the hold-bound fixture did not distinguish possible start turns from the p90 target")
    released = verify_cut(threshold_offers, [{**turn, "activeLeft": 2} for turn in hold_stock_turns])["details"]["replay"]
    if released["crossingUpperBound"]["maxAdditionalCrossings"] != 2:
        raise ValueError("the hold bound excluded feasible moves with two active slots")

    padding_relaxed = [{**turn, "tokensLeft": 1, "inputsLeft": 1, "pagesLeft": 0} if turn["seq"] == 1 else turn
                       for turn in limited]
    if propose(offers, padding_relaxed) or verify_cut(offers, padding_relaxed)["details"]["replay"]["crossingUpperBound"] != bound:
        raise ValueError("stock padding was incorrectly imposed on the optimistic crossing bound")

    uncovered = verify_cut(offers, turns[1:])["details"]["replay"]["crossingUpperBound"]
    if uncovered != {"checkedLateOffers": 0, "unscoredLateOffersGranted": 2,
                    "relaxedPlacementCrossings": 0, "maxAdditionalCrossings": 2}:
        raise ValueError("missing turn coverage was used to rule out a possible crossing")
    return {"schemaVersion": 1, "kind": "kimi-agentx-decode-capacity-fixture", "engineRevision": manifest["engineRevision"],
            "decodeObserverSha256": {path: manifest["overlaySha256"][path] for path in (PROBE, SCHEDULER)},
            "nativeReportAggregation": native_aggregation(source),
            "scope": "Pinned scheduler hooks with scripted stock batches and NIXL readiness",
            "singleSlotReplay": single, "twoSlotReplay": both,
            "overlappingActiveSlotAndSharedBudgetsRejected": True,
            "missingTurnPauseAndDuplicateOfferRejected": True, "partialRanksWithheld": True,
            "sharedTurnUpperBound": bound, "alternatePlacementUpperBound": augmented,
            "missingTurnUpperBound": uncovered, "invalidCutAndOverbookedMatchingRejected": True,
            "variablePaddingPreservedInUpperBound": True, "beforeReport": before_report,
            "mandatorySlotHold": {"staggeredStarts": hold, "twoCrossingsRequired": threshold,
                                  "twoSlotsControl": released["crossingUpperBound"],
                                  "duplicateAndUnknownHoldRejected": True, "foreignEngineCannotConstrain": True}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
