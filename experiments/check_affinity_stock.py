"""Verify the native fixture or join stock router samples to a frozen client cohort."""

import argparse
import json
import re
import subprocess
import tempfile
from collections import Counter
from copy import deepcopy
from pathlib import Path

from dynosim.capture import json_bytes, sha256

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / "experiments/ops/deepseek-v41-routing"
STOCK_MARKER = "DYNO_LEAN_AFFINITY_STOCK "
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def marked_rows(log, marker):
    for raw in log.decode(errors="replace").splitlines():
        line = ANSI.sub("", raw).lstrip()
        if marker not in line:
            continue
        if line.startswith("{"):
            record = json.loads(line)
            line = record.get("message", record.get("fields", {}).get("message", ""))
        if isinstance(line, str) and marker in line:
            yield json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0]


def one_row(log, marker):
    rows = list(marked_rows(log, marker))
    if len(rows) != 1:
        raise ValueError(f"expected exactly one native {marker!r} record")
    return rows[0]


def lean_check(checker, command, receipt, expected):
    with tempfile.TemporaryDirectory(prefix="dyno-affinity-stock-") as directory:
        path = Path(directory) / "receipt.json"
        path.write_bytes(json_bytes(receipt))
        result = subprocess.run([str(checker), command, str(path)], text=True, capture_output=True, timeout=30, check=False)
    verdict = json.loads(result.stdout)
    if verdict.get("status") != expected or (result.returncode == 0) != (expected == "accepted"):
        raise ValueError(f"unexpected Lean verdict: {verdict}")
    return verdict


def check_rows(checker, observations, expected="accepted"):
    if any(row.get("schemaVersion") != 1 or row.get("kind") != "retained-stock-observation"
           for row in observations):
        raise ValueError("unexpected router observation schema")
    return lean_check(checker, "check-affinity-stock-observation", {
        "kind": "retained-stock-observations", "schemaVersion": 1, "observations": observations,
    }, expected)


def qualify(checker, log):
    direct = one_row(log, "retained stock observer receipt: ")
    ordinary = one_row(log, "ordinary stock route observer receipt: ")
    recovery = one_row(log, "retained affinity home recovery receipt: ")
    first, warm, busy = direct["cases"]
    baseline = next(row for row in recovery["stableRoutes"] if row["label"] == "baseline_busy")
    if ([row["status"] for row in (first, warm, busy)] !=
            ["no_retained_binding", "cache_pair_sampled", "peer_busy"]
            or {key: val for key, val in ordinary.items() if key != "observationNs"}
            != {key: val for key, val in warm.items() if key != "observationNs"}
            or direct["bookingsAfterShadow"] != [1, 0]
            or (baseline["sent"], baseline["bound"], baseline["tokens"], baseline["nativeBookings"])
            != (1, 1, [5, 6], [1, 0])):
        raise ValueError("native fixture changed the stock route, tokens, bookings or observation")
    rows = [first, ordinary, busy]
    verdict = check_rows(checker, rows)
    if verdict["details"] != {"checkedObservations": 3, "peerBusyAtAdmission": 1, "warmIdlePeerAtAdmission": 1}:
        raise ValueError("Lean did not distinguish the native warm, busy and first-turn cases")

    wrong_load = deepcopy(busy)
    wrong_load["peerLoad"]["activeRequests"] = 0
    excessive_cache = deepcopy(ordinary)
    excessive_cache["homeCache"]["deviceBlocks"] = ordinary["promptTokens"]
    negatives = {
        "busyPeerReportedIdle": [first, ordinary, wrong_load],
        "cacheExceedsPrompt": [first, excessive_cache, busy],
        "duplicatedRequest": [first, ordinary, busy, ordinary],
    }
    rejected = {name: check_rows(checker, control, "rejected")["reason"] for name, control in negatives.items()}
    later_busy = deepcopy(ordinary)
    later_busy["peerCache"]["load"]["activeRequests"] = 1
    if check_rows(checker, [first, later_busy, busy])["details"]["warmIdlePeerAtAdmission"] != 0:
        raise ValueError("Lean counted a peer that became busy during observation")
    return {
        "schemaVersion": 1, "kind": "deepseek-affinity-stock-observer-qualification",
        "scope": "CPU serving router with scripted workers", "leanVerdict": verdict,
        "ordinaryStockRouteStayedHome": True, "stockBookings": [1, 0],
        "peerBecameBusyCountedAsOpportunity": False, "rejectedControls": rejected,
        "sources": {"nativeLogSha256": sha256(log), "patchSha256": {
            name: sha256((OPS / name).read_bytes()) for name in (
                "affinity-stock-observer.patch", "affinity-stock-observer-fixture.patch",
            )}},
    }


def screen(checker, cohort_raw, ledger_raw, log):
    cohort = json.loads(cohort_raw)
    stock = lean_check(checker, "check-affinity-tail", {**cohort, "observations": []}, "accepted")["details"]
    ledger = json.loads(ledger_raw)
    if ledger.get("schemaVersion") != 1 or ledger.get("kind") != "affinity-stock-client-ledger":
        raise ValueError("unexpected client ledger schema")
    ids = {row["offerId"]: row["serverRequestId"] for row in ledger["offers"]}
    logged_ids = [value for value in ids.values() if value is not None]
    finished = {row["offerId"] for row in cohort["stock"] if row["firstTokenNs"] is not None}
    if (len(ids) != len(ledger["offers"]) or set(ids) != {row["offerId"] for row in cohort["offers"]}
            or any(not isinstance(value, str) or not value for value in logged_ids)
            or len(logged_ids) != len(set(logged_ids)) or any(ids[offer] is None for offer in finished)):
        raise ValueError("client ledger must cover the cohort once and identify every observed first token")
    tail_ids = {ids[offer] for offer in stock["frozenTailOfferIds"] if ids[offer] is not None}
    rows = [row for row in marked_rows(log, STOCK_MARKER) if row["requestId"] in tail_ids]
    verdict = check_rows(checker, rows) if rows else None
    return {
        "schemaVersion": 1, "kind": "deepseek-affinity-stock-observer-screen",
        "offered": stock["offered"], "missingStockFirstTokens": stock["missingStockFirstTokens"],
        "frozenTailOffers": len(stock["frozenTailOfferIds"]),
        "missingRouteObservations": len(stock["frozenTailOfferIds"]) - len(rows),
        "statusCounts": dict(Counter(row["status"] for row in rows)), "leanVerdict": verdict,
        "sources": {"cohortSha256": sha256(cohort_raw), "ledgerSha256": sha256(ledger_raw),
                    "routerLogSha256": sha256(log)},
    }


def screen_native(checker, cohort_raw, ledger_raw, log, replay_raw):
    receipt = screen(checker, cohort_raw, ledger_raw, log)
    cohort = json.loads(cohort_raw)
    replay = json.loads(replay_raw)
    if (replay.get("schemaVersion"), replay.get("kind")) != (1, "affinity-native-route-replays"):
        raise ValueError("unexpected native route replay schema")
    client_ids = {row["offerId"]: row["serverRequestId"] for row in json.loads(ledger_raw)["offers"]}
    relevant_ids = {request_id for request_id in client_ids.values() if request_id is not None}
    stock_rows = [row for row in marked_rows(log, STOCK_MARKER) if row["requestId"] in relevant_ids]
    if stock_rows:
        check_rows(checker, stock_rows)
    by_request = {row["requestId"]: row for row in stock_rows}
    for row in replay["observations"]:
        queue = row.get("nativeQueue")
        if queue is None:
            continue
        request_id = client_ids.get(row["offerId"])
        opening = by_request.get(request_id)
        if (not request_id or queue["booking"]["serverRequestId"] != request_id or not opening
                or opening["status"] != "cache_pair_sampled" or opening["equalWarmPrefix"] is not True
                or row["promptTokens"] != opening["promptTokens"]):
            raise ValueError("native queue does not join a client offer and stock cache observation")
        for role, target in (("home", "preferred"), ("peer", "alternative")):
            placement = row["decision"][target]
            observed = opening[role]
            cache = opening[f"{role}Cache"]
            load = cache["load"]
            if ((placement["worker"], placement["rank"]) != (observed["worker_id"], observed["dp_rank"])
                    or row[f"{role}CachedTokens"] != cache["deviceBlocks"] * opening["blockSize"]
                    or row[f"{role}CacheVersion"] != cache["rankCacheVersion"]
                    or row[f"{role}Load"] != {"activeRequests": load["activeRequests"],
                                              "prefillTokens": load["activePrefillTokens"],
                                              "decodeBlocks": load["activeDecodeBlocks"]}):
                raise ValueError("native replay changed the sampled rank, cache version or load")
    verdict = lean_check(checker, "check-affinity-native-tail", {
        **cohort, "kind": "affinity-native-tail-screen", "observations": replay["observations"],
    }, "accepted")
    return {**receipt, "kind": "deepseek-affinity-native-stock-tail-screen", "tailVerdict": verdict,
            "sources": {**receipt["sources"], "nativeReplaySha256": sha256(replay_raw)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    qualification = actions.add_parser("qualify")
    qualification.add_argument("--native-log", type=Path, required=True)
    stock = actions.add_parser("screen")
    stock.add_argument("--stock-cohort", type=Path, required=True)
    stock.add_argument("--client-ledger", type=Path, required=True)
    stock.add_argument("--router-log", type=Path, required=True)
    stock.add_argument("--native-queue-replay", type=Path, help="also check joined native queue and reuse events")
    for action in (qualification, stock):
        action.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "qualify":
        receipt = qualify(args.lean, args.native_log.read_bytes())
    else:
        inputs = (args.lean, args.stock_cohort.read_bytes(), args.client_ledger.read_bytes(), args.router_log.read_bytes())
        if args.native_queue_replay:
            receipt = screen_native(*inputs, args.native_queue_replay.read_bytes())
        else:
            receipt = screen(*inputs)
    args.output.write_bytes(json_bytes(receipt))


if __name__ == "__main__":
    main()
