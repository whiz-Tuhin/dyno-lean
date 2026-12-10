"""Propose earlier decode admissions from stock turns and send them to Lean."""

from bisect import bisect_left
from collections import defaultdict, deque

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .audit_kimi_agentx_frontend import nearest_p90


COMMAND = "check-kimi-decode-capacity"
IDENTITY = ("decodeEngine", "clock", "schedulerPid")


def group(value):
    return tuple(value[key] for key in IDENTITY)


def stock_admission(row, before_report=False):
    handoff = (row.get("native") or {}).get("decodeHandoff")
    if not handoff or len(handoff["workers"]) != 8 or not handoff.get("stockTurn"):
        return None
    stock = {**handoff["stockTurn"], "firstObservedTurnSeq": handoff.get("firstObservedTurnSeq"),
             **{key: handoff[key] for key in ("decodeEngine", "clock", "readyNs", "admittedNs", "firstResultNs")}}
    if before_report:
        first = handoff.get("firstPendingTurnSeq")
        if first is None or stock["firstObservedTurnSeq"] is None:
            return None
        stock["pendingPull"] = {"firstTurn": first, "handoff": handoff}
    return stock


def readiness(stock):
    reported = stock["readyNs"]
    pull = stock.get("pendingPull")
    if not pull:
        return stock.get("firstObservedTurnSeq"), reported, reported, reported, None
    handoff = pull["handoff"]
    local = [rank["returnedNs"] for rank in handoff["workers"] if rank["clock"] == handoff["clock"]]
    earliest = max([handoff["pendingNs"], *local])
    latest = earliest if len(local) == len(handoff["workers"]) else reported
    return pull["firstTurn"], handoff["pendingNs"], earliest, latest, reported


def earlier_turn(turns, openings, active, consumed, stock, needed):
    original = turns.get(stock["seq"])
    if (not original or not original["hasStockForward"]
            or not original["openedNs"] <= stock["admittedNs"] <= original["sealedNs"] <= stock["firstResultNs"]):
        return None
    first, _, _, latest, report = readiness(stock)
    first_index = bisect_left(openings, (latest, 0))
    for index in range(first_index, len(openings)):
        _, seq = openings[index]
        turn = turns[seq]
        if seq < (first or 0):
            continue
        if seq >= stock["seq"] or (report is not None and turn["openedNs"] >= report
                                  or original["sealedNs"] - turn["sealedNs"] < needed):
            break
        tokens, inputs, pages = consumed[seq]
        if (not turn["hasStockForward"] or tokens + stock["tokens"] > turn["tokensLeft"]
                or inputs + stock["inputs"] > turn["inputsLeft"]
                or (turn["pagesLeft"] is not None and pages + stock["pages"] > turn["pagesLeft"])):
            continue
        path = range(seq, stock["seq"])
        if any(i not in turns or i + 1 not in turns or active[i] >= turns[i]["activeLeft"]
               or not turns[i]["unpausedNoPreemption"] or turns[i]["sealedNs"] > turns[i + 1]["openedNs"] for i in path):
            continue
        for i in path:
            active[i] += 1
        consumed[seq] = tokens + stock["tokens"], inputs + stock["inputs"], pages + stock["pages"]
        return seq
    return None


def propose(offers, turns):
    timeline = defaultdict(dict)
    for turn in turns:
        timeline[group(turn)][turn["seq"]] = turn
    openings = {node: sorted((turn["openedNs"], seq) for seq, turn in events.items())
                for node, events in timeline.items()}
    active = defaultdict(lambda: defaultdict(int))
    consumed = defaultdict(lambda: defaultdict(lambda: (0, 0, 0)))
    target = nearest_p90(offer["frontendTtftNs"] for offer in offers) * 9 // 10
    claims = []
    for offer in sorted(offers, key=lambda row: (row["frontendTtftNs"], row["offerId"])):
        stock = offer["stock"]
        needed = offer["frontendTtftNs"] - target
        if stock is None or needed <= 0:
            continue
        node = group(stock)
        if node not in openings:
            continue
        candidate = earlier_turn(timeline[node], openings[node], active[node], consumed[node], stock, needed)
        if candidate is not None:
            claims.append({"offerId": offer["offerId"], "earlierSeq": candidate})
    return claims


def crossing_turns(turns, stock, needed):
    first, coverage_start, earliest, _, report = readiness(stock)
    start, last = turns.get(first), turns.get(stock["seq"])
    if (not first or first > stock["seq"] or not start or not last or not last["hasStockForward"]
            or coverage_start > start["openedNs"]
            or not last["openedNs"] <= stock["admittedNs"] <= last["sealedNs"] <= stock["firstResultNs"]):
        return None
    candidates = []
    available = True
    next_open = last["openedNs"]
    for seq in range(stock["seq"] - 1, first - 1, -1):
        turn = turns.get(seq)
        if not turn or turn["sealedNs"] > next_open:
            return None
        available = available and turn["unpausedNoPreemption"] and turn["activeLeft"] > 0
        if (available and turn["hasStockForward"] and earliest <= turn["openedNs"]
                and (report is None or turn["openedNs"] < report) and last["sealedNs"] - turn["sealedNs"] >= needed
                and turn["tokensLeft"] > 0 and turn["inputsLeft"] > 0):
            candidates.append((*group(stock), seq))
        next_open = turn["openedNs"]
    return list(reversed(candidates))


def reach(root_offers, edges, occupants, limits):
    """Traverse residual edges. Each visited turn keeps the offer that reached it."""
    offers = set(root_offers)
    queue = deque(sorted(offers))
    predecessor = {}
    while queue:
        offer = queue.popleft()
        for turn in edges[offer]:
            if turn in predecessor:
                continue
            predecessor[turn] = offer
            if len(occupants[turn]) < limits[turn]:
                return offers, predecessor, turn
            for other in sorted(occupants[turn] - offers):
                offers.add(other)
                queue.append(other)
    return offers, predecessor, None


def maximum_crossing_cut(offers, turns):
    timeline = defaultdict(dict)
    limits = {}
    for turn in turns:
        node = group(turn)
        timeline[node][turn["seq"]] = turn
        limits[(*node, turn["seq"])] = min(turn["activeLeft"], turn["tokensLeft"], turn["inputsLeft"])
    target = nearest_p90(offer["frontendTtftNs"] for offer in offers) * 9 // 10
    edges = {}
    for offer in offers:
        stock = offer["stock"]
        needed = offer["frontendTtftNs"] - target
        if needed <= 0 or not stock:
            continue
        available = crossing_turns(timeline[group(stock)], stock, needed)
        if available is not None:
            edges[offer["offerId"]] = available

    occupants = defaultdict(set)
    matching = {}
    for offer in sorted(edges):
        _, predecessor, turn = reach([offer], edges, occupants, limits)
        while turn is not None:
            source = predecessor[turn]
            previous = matching.get(source)
            if previous is not None:
                occupants[previous].remove(source)
            occupants[turn].add(source)
            matching[source] = turn
            turn = previous

    source_offers, source_turns, free = reach(edges.keys() - matching.keys(), edges, occupants, limits)
    if free is not None:
        raise ValueError("the decode assignment still has an augmenting path")
    return {"sourceOffers": sorted(source_offers),
            "sourceTurns": [dict(zip((*IDENTITY, "seq"), t, strict=True)) for t in sorted(source_turns)],
            "matching": [{"offerId": offer, "earlierSeq": turn[-1]} for offer, turn in sorted(matching.items())]}


def check_capacity(rows, turns, lean, *, before_report=False):
    if not turns or any(row.get("frontendTtftNs") is None for row in rows):
        return {"status": "inconclusive", "recordedTurns": len(turns), "offers": len(rows),
                "reason": "missing decode turns" if not turns else "missing original frontend first-token timings"}
    offers = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"], "stock": stock_admission(row, before_report)}
              for row in rows]
    claims = propose(offers, turns)
    artifact = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": offers, "turns": turns, "claims": claims,
                "cut": maximum_crossing_cut(offers, turns)}
    verdict = check(lean, artifact, "accepted", command=COMMAND)
    replay = verdict["details"]["replay"]
    maximum = replay["crossingUpperBound"]["maxAdditionalCrossings"]
    if replay["additionalCrossings"] > maximum:
        raise ValueError("the checked placement exceeded the relaxed crossing bound")
    below_target = maximum < replay["crossingsNeeded"]
    return {"scope": ("Placement before stock report with all-rank return bounds and recorded scheduler budgets"
                      if before_report else "Greedy placement checked against the recorded stock scheduler budgets"),
            "earlyAdmissionAloneMissesTargetInModel": below_target,
            "matchedStockAdmissions": sum(offer["stock"] is not None for offer in offers),
            "leanInputSha256": sha256(json_bytes(artifact)), "leanVerdict": verdict}
