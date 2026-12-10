"""Exercise the staged stock-turn hooks and replay overlapping earlier admissions."""

import argparse
import ast
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_kimi_decode_handoff as handoff
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .kimi_agentx_decode_join import decode_handoffs
from .qualify_kimi_decode_handoff import hooks
from .replay_kimi_decode_capacity import COMMAND, check_capacity, maximum_crossing_cut, propose
from .stage_kimi_decode_handoff import SCHEDULER, stage


def staged_turns(path):
    tree = ast.parse(path.read_bytes())
    setup, = (node for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and [ast.unparse(target) for target in node.targets] == ["dyno_lean_turn"])
    seal, = (node for node in ast.walk(tree) if isinstance(node, ast.If)
             and ast.unparse(node.test) == "dyno_lean_turn is not None")
    return tuple(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec") for node in (setup, seal))


def capture(path):
    setup, seal = staged_turns(path)
    scheduler_hooks = hooks(path)
    engine = handoff.digest("engine")
    names = ("A", "B")
    requests = {name: Record(request_id=name, num_preemptions=0, status="running", dyno_lean_decode_handoff={
        "requestId": name, "decodeEngine": engine, "pendingNs": 80, "externalTokens": 63,
        "prefillAttempt": handoff.digest("prefill-" + name), "prefillEngine": handoff.digest("prefill-engine"),
    }) for name in names}
    scheduler = Record(requests=requests, max_num_active_reqs=4, max_num_running_reqs=5, max_prefill_context_pages=1,
                       running=[object(), object(), object()], num_waiting_for_streaming_input=0,
                       _pause_state=Record(name="UNPAUSED"))
    environment = {"handoff": handoff, "self": scheduler, "kv_connector_output": Record(failed_recving=()),
                   "scheduler_output": Record(total_num_scheduled_tokens=17), "token_budget": 5, "input_budget": 7,
                   "prefill_context_pages": 0, "preempted_reqs": (), "num_new_tokens": 5, "draft_slots": 2,
                   "context_pages": 1, "new_token_ids": [9], "output_is_stale": False,
                   "RequestStatus": Record(FINISHED_ERROR="failed")}
    logs = []
    now = 90
    with (patch.object(handoff, "ENABLED", True), patch.object(handoff, "clock_domain", return_value="a" * 64),
          patch.object(handoff.os, "getpid", return_value=7), patch.object(handoff, "monotonic_ns", lambda: now),
          patch.object(handoff.LOGGER, "info", side_effect=lambda _, marker, body: logs.append(marker + body))):
        for request in requests.values():
            exec(scheduler_hooks["reported"], {**environment, "req": request})
        for seq in range(1, 5):
            now = seq * 100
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


def qualify(source, lean):
    with TemporaryDirectory(prefix="kimi-decode-capacity-") as directory:
        overlay = Path(directory) / "overlay"
        manifest = stage(source, overlay)
        handoffs, turns = capture(overlay / SCHEDULER)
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

    padding_relaxed = [{**turn, "tokensLeft": 1, "inputsLeft": 1, "pagesLeft": 0} if turn["seq"] == 1 else turn
                       for turn in limited]
    if propose(offers, padding_relaxed) or verify_cut(offers, padding_relaxed)["details"]["replay"]["crossingUpperBound"] != bound:
        raise ValueError("stock padding was incorrectly imposed on the optimistic crossing bound")

    uncovered = verify_cut(offers, turns[1:])["details"]["replay"]["crossingUpperBound"]
    if uncovered != {"checkedLateOffers": 0, "unscoredLateOffersGranted": 2,
                    "relaxedPlacementCrossings": 0, "maxAdditionalCrossings": 2}:
        raise ValueError("missing turn coverage was used to rule out a possible crossing")
    return {"schemaVersion": 1, "kind": "kimi-agentx-decode-capacity-fixture", "engineRevision": manifest["engineRevision"],
            "scope": "Pinned scheduler hooks with scripted stock batches and NIXL readiness",
            "singleSlotReplay": single, "twoSlotReplay": both,
            "overlappingActiveSlotAndSharedBudgetsRejected": True,
            "missingTurnPauseAndDuplicateOfferRejected": True, "partialRanksWithheld": True,
            "sharedTurnUpperBound": bound, "alternatePlacementUpperBound": augmented,
            "missingTurnUpperBound": uncovered, "invalidCutAndOverbookedMatchingRejected": True,
            "variablePaddingPreservedInUpperBound": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
