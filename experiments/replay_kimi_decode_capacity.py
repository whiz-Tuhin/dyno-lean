"""Propose earlier decode admissions from stock turns and send them to Lean."""

from bisect import bisect_left
from collections import defaultdict

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .audit_kimi_agentx_frontend import nearest_p90


COMMAND = "check-kimi-decode-capacity"
IDENTITY = ("decodeEngine", "clock", "schedulerPid")


def group(value):
    return tuple(value[key] for key in IDENTITY)


def stock_admission(row):
    handoff = (row.get("native") or {}).get("decodeHandoff")
    if not handoff or len(handoff["workers"]) != 8 or not handoff.get("stockTurn"):
        return None
    return {**handoff["stockTurn"], **{key: handoff[key] for key in
                                      ("decodeEngine", "clock", "readyNs", "admittedNs", "firstResultNs")}}


def earlier_turn(turns, openings, active, consumed, stock, needed):
    original = turns.get(stock["seq"])
    if (not original or not original["hasStockForward"]
            or not original["openedNs"] <= stock["admittedNs"] <= original["sealedNs"] <= stock["firstResultNs"]):
        return None
    first_index = bisect_left(openings, (stock["readyNs"], 0))
    for index in range(first_index, len(openings)):
        _, seq = openings[index]
        turn = turns[seq]
        if seq >= stock["seq"] or original["sealedNs"] - turn["sealedNs"] < needed:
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


def check_capacity(rows, turns, lean):
    if not turns or any(row.get("frontendTtftNs") is None for row in rows):
        return {"status": "inconclusive", "recordedTurns": len(turns), "offers": len(rows),
                "reason": "missing decode turns" if not turns else "missing original frontend first-token timings"}
    offers = [{"offerId": row["offerId"], "frontendTtftNs": row["frontendTtftNs"], "stock": stock_admission(row)}
              for row in rows]
    claims = propose(offers, turns)
    artifact = {"schemaVersion": 1, "kind": "kimi-decode-capacity", "offers": offers, "turns": turns, "claims": claims}
    verdict = check(lean, artifact, "accepted", command=COMMAND)
    return {"scope": "Greedy placement checked against the recorded stock scheduler budgets",
            "matchedStockAdmissions": sum(offer["stock"] is not None for offer in offers),
            "leanInputSha256": sha256(json_bytes(artifact)), "leanVerdict": verdict}
