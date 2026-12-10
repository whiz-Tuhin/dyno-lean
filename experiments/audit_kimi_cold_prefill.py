"""Replay cold-only placement on the archived Kimi GB300 prefill export."""

import argparse
import csv
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


RANKS = 32
# SOLIS reports the burst at 09:46:25 to 09:46:45 PST on November 29.
BURST_START_MS = 1795974385000
BURST_END_MS = 1795974405000


def milliseconds(value):
    return int(Decimal(value) * 1000)


def load_trace(raw):
    source = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    base = None
    offers = []
    for row in source:
        arrival, first, finish = (milliseconds(row[key]) for key in ("a", "s", "f"))
        tokens, device, store, uncached = (int(row[key]) for key in ("np", "local", "ext", "unc"))
        if not arrival <= first <= finish or min(device, store, uncached) < 0 or device + store + uncached != tokens:
            raise ValueError("prefill trace has invalid timing or token accounting")
        if base is None:
            base = arrival
        offers.append({"arrivalMs": arrival - base, "recordedRank": int(row["dp"]), "promptTokens": tokens,
                       "uncachedTokens": uncached, "observedPrefillMs": finish - arrival})
    if base is None or not base < BURST_START_MS < BURST_END_MS < base + offers[-1]["arrivalMs"]:
        raise ValueError("prefill export does not cover the known burst")
    warmup, burst_end = BURST_START_MS - base, BURST_END_MS - base
    boundaries = [0, warmup, burst_end, 180_000, 600_000, offers[-1]["arrivalMs"] + 1]
    labels = ["preBurst", "burst20s", "drain", "middle", "late"]
    windows = [{"label": label, "startMs": start, "endMs": end}
               for label, start, end in zip(labels, boundaries, boundaries[1:])]
    return offers, windows


def burst_summary(details):
    burst = next(window for window in details["observed"] if window["window"] == "burst20s")
    observed = burst["observedPrefill"]["p90Ns"]
    recorded, reductions, preburst_moves = [], [], []
    for model in details["models"]:
        stock = model["recordedPlacement"][1]["modeledPrefill"]["p90Ns"]
        guarded = next(gate for gate in model["pressureGates"] if gate["thresholdMs"] == 12000)["coldOnlyPlacement"]
        candidate = guarded[1]["modeledPrefill"]["p90Ns"]
        recorded.append(stock)
        reductions.append((stock - candidate) / stock)
        preburst_moves.append(guarded[0]["moved"])
    return {"checkedModelCells": len(recorded), "offers": burst["offers"], "coldOffers": burst["coldOffers"],
            "coldUncachedShare": burst["coldUncachedTokens"] / burst["uncachedTokens"],
            "observedPrefillP90Ns": observed, "modeledRecordedPrefillP90RangeNs": [min(recorded), max(recorded)],
            "guardedModeledBurstP90ReductionRange": [min(reductions), max(reductions)],
            "guardedPreburstMoves": sum(preburst_moves)}


def verify_warm_wait_budgets(offers, windows, models):
    summaries = defaultdict(list)
    for model in models:
        rate = model["tokensPerRankSecond"]
        floor_ms = model["perRequestFloorMs"]
        for cell in model["warmWaitBudgetGates"]:
            budget = cell["warmWaitBudgetMs"]
            stock, active = [0] * RANKS, [0] * RANKS
            worst = 0
            window_id = 0
            latencies = defaultdict(list)
            moved = defaultdict(int)
            for row in offers:
                arrival, own = row["arrivalMs"], row["recordedRank"]
                while arrival >= windows[window_id]["endMs"]:
                    window_id += 1
                window = windows[window_id]["label"]
                uncached = row["uncachedTokens"]
                service = (uncached * 1000 + rate - 1) // rate + floor_ms
                cold = uncached == row["promptTokens"]
                next_start = max(arrival, active[own])
                rank = own
                if cold and sum(available > arrival + 12_000 for available in active) >= RANKS // 2:
                    options = [(max(arrival, available), peer) for peer, available in enumerate(active)]
                    eligible = ((start, peer) for start, peer in options
                                if start + 50 < next_start and start + service <= stock[peer] + budget)
                    next_start, rank = min(eligible, default=(next_start, own))
                active[rank] = next_start + service
                stock[own] = max(arrival, stock[own]) + service
                if not cold:
                    worst = max(worst, active[own] - stock[own])
                latencies[window].append(active[rank] - arrival)
                moved[window] += rank != own
            if worst > budget or worst != cell["maxModeledWarmExtraMs"]:
                raise ValueError("the Kimi replay exceeded its per-request warm wait allowance")
            for observed in cell["placement"]:
                window = observed["window"]
                ordered = sorted(latencies[window])
                p90_ms = ordered[(90 * len(ordered) + 99) // 100 - 1]
                if (observed["moved"], observed["movedCacheHits"], observed["modeledPrefill"]["p90Ns"]) != (
                    moved[window], 0, p90_ms * 1_000_000):
                    raise ValueError("Lean and the independent budgeted placement replay disagree")
            stock_burst = next(row for row in model["recordedPlacement"] if row["window"] == "burst20s")
            candidate_burst = next(row for row in cell["placement"] if row["window"] == "burst20s")
            p90 = stock_burst["modeledPrefill"]["p90Ns"]
            summaries[budget].append({"maxWarmExtraMs": worst, "burstMoves": candidate_burst["moved"],
                                      "burstP90Reduction": (p90 - candidate_burst["modeledPrefill"]["p90Ns"]) / p90})
    return {"pressureOnlyMaxWarmExtraRangeMs": [min(model["pressureOnlyMaxModeledWarmExtraMs"] for model in models),
                                               max(model["pressureOnlyMaxModeledWarmExtraMs"] for model in models)],
            "cases": [{"warmWaitBudgetMs": budget, "checkedCells": len(cells),
                       "maxWarmExtraMs": max(cell["maxWarmExtraMs"] for cell in cells),
                       "burstMovesRange": [min(cell["burstMoves"] for cell in cells), max(cell["burstMoves"] for cell in cells)],
                       "burstP90ReductionRange": [min(cell["burstP90Reduction"] for cell in cells),
                                                  max(cell["burstP90Reduction"] for cell in cells)]}
                      for budget, cells in summaries.items()]}


def audit(path, revision, checker):
    raw = path.read_bytes()
    offers, windows = load_trace(raw)
    digest = sha256(raw).hexdigest()
    with TemporaryDirectory(prefix="dyno-cold-prefill-") as directory:
        input_path = Path(directory) / "offers.json"
        input_path.write_text(json.dumps({"schemaVersion": 1, "kind": "cold-prefill-replay", "sourceSha256": digest,
                                          "ranks": RANKS, "windows": windows, "offers": offers}))
        result = subprocess.run([str(checker), "check-cold-prefill-replay", str(input_path)], capture_output=True,
                                text=True, timeout=60)
    if result.returncode:
        raise ValueError(result.stdout or result.stderr)
    verdict = json.loads(result.stdout)
    details = verdict.pop("details")
    return {"schemaVersion": 1, "kind": "kimi-k31-gb300-cold-prefill-replay",
            "scope": "archived_prefill_trace_and_fixed_rate_queue_model",
            "sourceRevision": revision, "sourceFile": path.name, "sourceSha256": digest,
            "windows": windows, "leanVerdict": verdict, "checkedReplay": details,
            "prefillReplaySummary": burst_summary(details),
            "warmWaitBudgetScreen": verify_warm_wait_budgets(offers, windows, details["models"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    result = audit(args.input, args.source_revision, args.checker.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
