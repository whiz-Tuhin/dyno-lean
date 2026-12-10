"""Propose earlier decode admissions from stock turns and send them to Lean."""

from bisect import bisect_right
from collections import defaultdict, deque
from heapq import heapify, heappop, heappush
from itertools import groupby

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
    if bounds := pull.get("bounds"):
        return pull["firstTurn"], handoff["pendingNs"], bounds["earliestNs"], bounds["latestNs"], reported
    local = [rank["returnedNs"] for rank in handoff["workers"] if rank["clock"] == handoff["clock"]]
    earliest = max([handoff["pendingNs"], *local])
    latest = earliest if len(local) == len(handoff["workers"]) else reported
    return pull["firstTurn"], handoff["pendingNs"], earliest, latest, reported


def rank_anchors(entries, witnesses, lower):
    # A strict worker-clock order is required. Process a whole timestamp
    # group before making any member available as a reference.
    field, reference, index = ("pendingNs", "beforeOffer", 0) if lower else ("readyNs", "afterOffer", 1)
    best = None
    for _, same_time in groupby(entries, key=lambda entry: entry[0]):
        tied = list(same_time)
        for _, offer, rank, _ in tied:
            low_high_ref = witnesses[offer][rank]
            if best is not None and (best[0] > low_high_ref[index] if lower else best[0] < low_high_ref[index]):
                low_high_ref[index] = best[0]
                low_high_ref[2][reference] = best[1]
        for _, offer, _, handoff in tied:
            candidate = (handoff[field], offer)
            best = candidate if best is None else (max(best, candidate) if lower else min(best, candidate))


def add_clock_anchors(offers):
    groups = defaultdict(list)
    witnesses = defaultdict(dict)
    for offer in offers:
        stock = offer["stock"]
        if not stock or not (pull := stock.get("pendingPull")):
            continue
        handoff = pull["handoff"]
        if handoff.get("reportExpectedRanks") != 8:
            continue
        for rank in handoff["workers"]:
            if rank["clock"] != handoff["clock"]:
                identity = (*group(stock), rank["tpRank"], rank["clock"], rank["pid"])
                offer_id = offer["offerId"]
                groups[identity].append((rank["returnedNs"], offer_id, rank["tpRank"], handoff))
                witnesses[offer_id][rank["tpRank"]] = [handoff["pendingNs"], handoff["readyNs"], {"tpRank": rank["tpRank"]}]
    for entries in groups.values():
        entries.sort(key=lambda entry: (entry[0], entry[1]))
        rank_anchors(entries, witnesses, lower=True)
        rank_anchors(reversed(entries), witnesses, lower=False)
    for offer in offers:
        ranks = witnesses.get(offer["offerId"])
        if not ranks:
            continue
        refs = [ref for _, _, ref in ranks.values() if len(ref) > 1]
        if not refs:
            continue
        pull = offer["stock"]["pendingPull"]
        handoff = pull["handoff"]
        local = [rank["returnedNs"] for rank in handoff["workers"] if rank["clock"] == handoff["clock"]]
        pull["bounds"] = {"earliestNs": max([*local, *(lo for lo, _, _ in ranks.values())]),
                          "latestNs": max([*local, *(hi for _, hi, _ in ranks.values())]), "anchors": refs}


def earlier_turn(turns, openings, active, consumed, stock, needed):
    original = turns.get(stock["seq"])
    if (not original or not original["hasStockForward"]
            or not original["openedNs"] <= stock["admittedNs"] <= original["sealedNs"] <= stock["firstResultNs"]):
        return None
    first, _, _, latest, report = readiness(stock)
    first_index = bisect_right(openings, latest, key=lambda entry: entry[0])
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


def mandatory_hold_cut(edges, stocks, active_slack, start_bound):
    coverage = defaultdict(set)
    for offer, starts in edges.items():
        if starts:
            *node, latest = starts[-1]
            for seq in range(latest, stocks[offer]["seq"]):
                coverage[(*node, seq)].add(offer)
    # Each priced turn covers requests that would still hold a slot then,
    # regardless of which of their possible starting turns was chosen.
    queue = [(active_slack[turn] - len(members), turn) for turn, members in coverage.items()
             if active_slack[turn] < len(members)]
    heapify(queue)
    selected, covered, capacity = [], set(), 0
    while queue:
        previous, turn = heappop(queue)
        remaining = coverage[turn] - covered
        cost = active_slack[turn] - len(remaining)
        if cost >= 0:
            continue
        if cost != previous:
            heappush(queue, (cost, turn))
            continue
        selected.append(turn)
        covered.update(remaining)
        capacity += active_slack[turn]
    uncovered = sum(bool(starts) for starts in edges.values()) - len(covered)
    return selected if uncovered + capacity < start_bound else []


def maximum_crossing_cut(offers, turns):
    timeline = defaultdict(dict)
    limits, active_slack = {}, {}
    for turn in turns:
        node = group(turn)
        timeline[node][turn["seq"]] = turn
        key = (*node, turn["seq"])
        limits[key] = min(turn["activeLeft"], turn["tokensLeft"], turn["inputsLeft"])
        active_slack[key] = turn["activeLeft"]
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
    cut = {"sourceOffers": sorted(source_offers),
           "sourceTurns": [dict(zip((*IDENTITY, "seq"), t, strict=True)) for t in sorted(source_turns)],
           "matching": [{"offerId": offer, "earlierSeq": turn[-1]} for offer, turn in sorted(matching.items())]}
    stocks = {offer["offerId"]: offer["stock"] for offer in offers if offer["offerId"] in edges}
    if holds := mandatory_hold_cut(edges, stocks, active_slack, len(matching)):
        cut["holdTurns"] = [dict(zip((*IDENTITY, "seq"), t, strict=True)) for t in sorted(holds)]
    return cut


def check_capacity(rows, turns, lean, *, before_report=False):
    if not turns or any(row.get("frontendTtftNs") is None for row in rows):
        return {"status": "inconclusive", "recordedTurns": len(turns), "offers": len(rows),
                "reason": "missing decode turns" if not turns else "missing original frontend first-token timings"}
    offers = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"], "stock": stock_admission(row, before_report)}
              for row in rows]
    if before_report:
        add_clock_anchors(offers)
    claims = propose(offers, turns)
    artifact = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": offers, "turns": turns, "claims": claims,
                "cut": maximum_crossing_cut(offers, turns)}
    verdict = check(lean, artifact, "accepted", command=COMMAND)
    replay = verdict["details"]["replay"]
    maximum = replay["crossingUpperBound"]["maxAdditionalCrossings"]
    if replay["additionalCrossings"] > maximum:
        raise ValueError("the checked placement exceeded the crossing upper bound")
    below_target = maximum < replay["crossingsNeeded"]
    return {"scope": ("Placement before stock report with all-rank return bounds and recorded scheduler budgets"
                      if before_report else "Greedy placement checked against the recorded stock scheduler budgets"),
            "earlyAdmissionAloneMissesTargetInModel": below_target,
            "matchedStockAdmissions": sum(offer["stock"] is not None for offer in offers),
            "leanInputSha256": sha256(json_bytes(artifact)), "leanVerdict": verdict}
