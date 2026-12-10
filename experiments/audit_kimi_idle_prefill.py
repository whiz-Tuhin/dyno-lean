"""Test whether cold Kimi prefill could use idle time without shifting recorded queues."""

import argparse
from bisect import bisect_right
from copy import deepcopy
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .audit_kimi_cold_prefill import RANKS, load_trace
from .check_glm_pair_witness import LEAN


COMMAND = "check-cold-prefill-spill"
REFERENCE = Path(__file__).with_name("results") / "kimi-k31-gb300-cold-prefill-replay.json"


def stock_timeline(offers, rate, floor_ms):
    ready = [0] * RANKS
    idle = [[] for _ in ready]
    stock = []
    for row in offers:
        rank, arrival = row["recordedRank"], row["arrivalMs"]
        service = (1_000 * row["uncachedTokens"] + rate - 1) // rate + floor_ms
        begins = max(arrival, ready[rank])
        if ready[rank] < begins:
            idle[rank].append((ready[rank], begins))
        ready[rank] = begins + service
        stock.append((ready[rank], service))
    horizon = max(ready)
    for rank, end in enumerate(ready):
        if end < horizon:
            idle[rank].append((end, horizon))
    return stock, idle


def fit(intervals, arrival, service, deadline):
    chunks = []
    if arrival + service > deadline:
        return chunks
    first = bisect_right(intervals, arrival, key=lambda interval: interval[1])
    for index in range(first, len(intervals)):
        start, end = intervals[index]
        if start >= deadline:
            break
        start, end = max(arrival, start), min(deadline, end)
        length = min(end - start, service)
        if length > 0:
            chunks.append((index, start, start + length))
            service -= length
        if not service:
            return chunks
    return []


def reserve(intervals, chunks):
    for index, start, end in reversed(chunks):
        lower, upper = intervals[index]
        intervals[index:index + 1] = [(a, b) for a, b in ((lower, start), (end, upper)) if a < b]


def candidate_schedule(offers, stock, idle, burst, target_ms):
    moves = []
    remaining = [intervals.copy() for intervals in idle]
    independent_crossings = 0
    for index, (offer, (finish, service)) in enumerate(zip(offers, stock, strict=True)):
        if offer["uncachedTokens"] != offer["promptTokens"]:
            continue
        arrival, own = offer["arrivalMs"], offer["recordedRank"]
        if burst["startMs"] <= arrival < burst["endMs"] and finish > arrival + target_ms:
            independent_crossings += any(fit(idle[peer], arrival, service, arrival + target_ms)
                                         for peer in range(RANKS) if peer != own)
        best = None
        for peer, intervals in enumerate(remaining):
            if peer == own:
                continue
            chunks = fit(intervals, arrival, service, finish - 51 if best is None else best[1][-1][2] - 1)
            if chunks:
                best = peer, chunks
        if best is not None:
            peer, chunks = best
            reserve(remaining[peer], chunks)
            moves.append({"offerIndex": index, "peerRank": peer,
                          "chunks": [{"startMs": start, "endMs": end} for _, start, end in chunks]})
    return moves, independent_crossings


def verify_controls(lean):
    def offer(arrival, rank, tokens):
        return {"arrivalMs": arrival, "recordedRank": rank, "promptTokens": tokens,
                "uncachedTokens": tokens, "observedPrefillMs": 0}

    payload = {"schemaVersion": 1, "kind": "cold-prefill-spill", "sourceSha256": "a" * 64, "ranks": 2,
               "rate": 1000, "floorMs": 0, "offers": [offer(0, 0, 400), offer(10, 0, 100), offer(130, 1, 10)],
               "windows": [{"label": "all", "startMs": 0, "endMs": 200}],
               "moves": [{"offerIndex": 1, "peerRank": 1, "chunks": [{"startMs": 100, "endMs": 130},
                                                                   {"startMs": 140, "endMs": 210}]}]}
    verdict = check(lean, payload, "accepted", command=COMMAND)
    if (verdict["details"]["movedColdOffers"], verdict["details"]["chunks"]) != (1, 2):
        raise ValueError("the control must verify a valid cold move across two gaps")
    bad = deepcopy(payload)
    bad["moves"][0]["chunks"] = [{"startMs": 100, "endMs": 200}]
    overlap = check(lean, bad, "rejected", command=COMMAND)
    bad = deepcopy(payload)
    bad["moves"][0]["chunks"][-1]["endMs"] = 209
    shortened = check(lean, bad, "rejected", command=COMMAND)
    bad = deepcopy(payload)
    bad["offers"][1]["promptTokens"] += 1
    warm = check(lean, bad, "rejected", command=COMMAND)
    return {"occupiedSlotRejected": overlap["reason"], "missingWorkRejected": shortened["reason"],
            "warmMoveRejected": warm["reason"]}


def audit(path, lean):
    reference = json.loads(REFERENCE.read_bytes())
    raw = path.read_bytes()
    digest = sha256(raw)
    if digest != reference["sourceSha256"]:
        raise ValueError("expected the pinned Kimi archived prefill export")
    offers, windows = load_trace(raw)
    burst = next(window for window in windows if window["label"] == "burst20s")
    burst_ids = [i for i, row in enumerate(offers) if burst["startMs"] <= row["arrivalMs"] < burst["endMs"]]
    target_ms = reference["prefillReplaySummary"]["observedPrefillP90Ns"] // 1_000_000
    controls = verify_controls(lean)
    rows = []
    for model in reference["checkedReplay"]["models"]:
        rate, floor = model["tokensPerRankSecond"], model["perRequestFloorMs"]
        stock, idle = stock_timeline(offers, rate, floor)
        moves, independent = candidate_schedule(offers, stock, idle, burst, target_ms)
        payload = {"schemaVersion": 1, "kind": "cold-prefill-spill", "sourceSha256": digest, "ranks": RANKS,
                   "rate": rate, "floorMs": floor, "offers": offers, "windows": windows, "moves": moves}
        verdict = check(lean, payload, "accepted", command=COMMAND)
        details = verdict["details"]
        if details["recordedPlacement"] != model["recordedPlacement"] or details["movedColdOffers"] != len(moves):
            raise ValueError("the idle placement changed the archived stock comparison")
        baseline = sum(stock[i][0] - offers[i]["arrivalMs"] <= target_ms for i in burst_ids)
        needed = max(0, (90 * len(burst_ids) + 99) // 100 - baseline)
        rows.append({"rate": rate, "floorMs": floor, "burstCrossingsNeeded": needed,
                     "burstCrossingsUpperIgnoringSpillCompetition": independent, "leanVerdict": verdict})
    return {"schemaVersion": 1, "kind": "kimi-cold-prefill-idle-spill-replay",
            "scope": "Archived Kimi arrivals with modeled FIFO service and all stock rank intervals reserved",
            "sourceSha256": reference["sourceSha256"], "targetBurstP90Ms": target_ms,
            "burstOffers": len(burst_ids), "controls": controls, "models": rows,
            "summary": {"offerRows": len(offers),
                        "burstCrossingsNeededRange": [min(row["burstCrossingsNeeded"] for row in rows),
                                                       max(row["burstCrossingsNeeded"] for row in rows)],
                        "upperCrossingsRange": [min(row["burstCrossingsUpperIgnoringSpillCompetition"] for row in rows),
                                                max(row["burstCrossingsUpperIgnoringSpillCompetition"] for row in rows)],
                        "bestModelCellsReachingTarget": sum(row["burstCrossingsUpperIgnoringSpillCompetition"]
                                                            >= row["burstCrossingsNeeded"] for row in rows)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.input, args.lean)))


if __name__ == "__main__":
    main()
