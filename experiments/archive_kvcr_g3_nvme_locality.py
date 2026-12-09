#!/usr/bin/env python3
"""Validate, archive, and summarize matched G3 NVMe locality receipts."""

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
import subprocess
import tempfile
from pathlib import Path


BASE_REVISION = "4efd043359cfa6971125f105cb4a8604c7a28479"
STOCK_SHA256 = "dcc57859e23f19a84c461e8639348b56ba12fb551ea43423561bc17dfc3d624a"
CANDIDATE_SHA256 = "9e99f6cd538a0e4512198a65b70b75d66329809080fd574518bca26767774e25"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def physical_slot_map(receipt):
    keys, layers = receipt["keys"], receipt["layers"]
    total = keys * layers
    multiplier = 53 if math.gcd(53, total) == 1 else total - 1
    order, seed = receipt["slotOrder"], receipt["slotSeed"]
    require(order in ("linear", "permuted"), "unknown_slot_order")
    require(type(seed) is int, "slot_seed_must_be_integer")
    result, baseline = [], []
    changed_keys = 0
    for key_index in range(keys):
        original = [((key_index * layers + layer) * multiplier) % total for layer in range(layers)]
        slots = list(original)
        if order == "permuted":
            random.Random(seed + key_index).shuffle(slots)
            changed_keys += slots != original
        require(len(set(original)) == layers, "baseline_mapping_reuses_slot")
        require(sorted(slots) == sorted(original), "permutation_changed_key_slot_set")
        result.append(slots)
        baseline.append(original)
    flattened = [slot for row in result for slot in row]
    require(sorted(flattened) == list(range(total)), "slot_map_not_global_bijection")
    if order == "linear":
        require(result == baseline, "baseline_slot_map_changed")
    else:
        require(changed_keys == keys, "permuted_mapping_did_not_reorder_every_key")
    map_hash = sha256(canonical_json(result).encode())
    return result, map_hash, changed_keys


def validate_python(receipt):
    require(receipt["schemaVersion"] == 1, "unexpected_schema")
    require(receipt["kind"] == "kvcr-nvme-queue-depth", "unexpected_receipt_kind")
    require(receipt["backend"] == "POSIX" and receipt["oDirectConfirmed"], "not_direct_posix_io")
    require(receipt["backendOptions"].get("use_aio") == "true", "aio_not_confirmed")
    require(receipt["stockRevision"] == BASE_REVISION, "unexpected_stock_revision")
    require(receipt["sourceSha256"] == {"stock": STOCK_SHA256, "candidate": CANDIDATE_SHA256}, "source_hash_mismatch")
    require(receipt["layers"] == 64 and receipt["keys"] == 31, "unexpected_workload_geometry")
    require(receipt["bytesPerDelivery"] == 31 * receipt["pageBytes"], "delivery_bytes_mismatch")
    require(receipt["queueDepth"] in (4, 16), "unexpected_queue_depth")
    require(receipt["pairCount"] == 2 and receipt["callsPerArm"] == 64, "unexpected_trial_shape")
    require(receipt["runnerSha256"], "missing_runner_hash")

    slots, map_hash, changed_keys = physical_slot_map(receipt)
    expected_order = receipt["sampleColumns"] == [
        "layer", "publicDeliverReturnNs", "publicCompletionNs", "slot", "issuedNs", "verifiedNs"
    ]
    require(expected_order, "unexpected_sample_columns")
    require(len(receipt["pairs"]) == receipt["pairCount"] * 2, "wrong_comparison_count")
    seen_sequences = {}
    bytes_per_arm = receipt["callsPerArm"] * receipt["bytesPerDelivery"]
    for pair_index in range(receipt["pairCount"]):
        rows = receipt["pairs"][2 * pair_index : 2 * pair_index + 2]
        expected_arm_order = ["stock", "other"] if pair_index % 2 == 0 else ["other", "stock"]
        expected_comparisons = ["AA", "AB"] if pair_index % 4 in (0, 3) else ["AB", "AA"]
        for row, comparison in zip(rows, expected_comparisons, strict=True):
            require(row["pair"] == pair_index, "pair_index_mismatch")
            require(row["order"] == expected_arm_order, "arm_order_mismatch")
            require(row["comparison"] == comparison, "comparison_order_mismatch")
            for arm_name, arm in row["arms"].items():
                samples = arm["samples"]
                require(len(samples) == receipt["callsPerArm"], "wrong_sample_count")
                require(arm["peakOutstanding"] == receipt["queueDepth"], "configured_depth_not_observed")
                require(arm["processReadBytes"] == bytes_per_arm, "process_read_bytes_mismatch")
                require(arm["nvmeSectorsRead"] * 512 >= bytes_per_arm, "nvme_sector_bytes_too_low")
                free_at = [0] * receipt["queueDepth"]
                previous_issue = 0
                sequence = []
                for index, sample in enumerate(samples):
                    require(len(sample) == 6, "invalid_sample_shape")
                    layer, returned, observed, slot, issued, verified = sample
                    expected_layer = (pair_index * 7 + (index % receipt["layers"]) * 17) % receipt["layers"]
                    require(layer == expected_layer, "unmatched_layer_sequence")
                    require(0 <= slot < receipt["queueDepth"], "invalid_destination_slot")
                    require(free_at[slot] <= issued, "destination_reused_before_verification")
                    require(returned > 0 and returned <= observed, "invalid_return_completion_order")
                    require(previous_issue <= issued and issued + observed <= verified <= arm["verifiedElapsedNs"], "invalid_sample_timing")
                    free_at[slot] = verified
                    previous_issue = issued
                    sequence.append(layer)
                seen_sequences.setdefault(pair_index, []).append(tuple(sequence))
    for sequences in seen_sequences.values():
        require(len(set(sequences)) == 1, "matched_arms_used_different_layer_orders")
    return {"slotMapSha256": map_hash, "permutedKeys": changed_keys}


def nearest_rank_p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def paired_values(row, metric, index, bytes_per_delivery):
    stock, other = row["arms"]["stock"], row["arms"]["other"]
    if metric == "verifiedBytesPerSecond":
        stock_value = len(stock["samples"]) * bytes_per_delivery * 1e9 / stock["verifiedElapsedNs"]
        other_value = len(other["samples"]) * bytes_per_delivery * 1e9 / other["verifiedElapsedNs"]
    else:
        aggregate = statistics.median if metric.endswith("p50") else nearest_rank_p95
        stock_value = aggregate([sample[index] for sample in stock["samples"]])
        other_value = aggregate([sample[index] for sample in other["samples"]])
    return stock_value, other_value


def summarize_rows(rows, bytes_per_delivery):
    result = {}
    for metric, index in (
        ("deliverToSubmit_p50", 1),
        ("deliverToSubmit_p95", 1),
        ("deliverToCompletion_p50", 2),
        ("deliverToCompletion_p95", 2),
        ("verifiedBytesPerSecond", None),
    ):
        paired = [paired_values(row, metric, index, bytes_per_delivery) for row in rows]
        stock_values = [stock for stock, _ in paired]
        other_values = [other for _, other in paired]
        changes = [100 * (other / stock - 1) for stock, other in paired]
        result[metric] = {
            "unit": "bytes_per_second" if metric == "verifiedBytesPerSecond" else "ns",
            "stockMedian": statistics.median(stock_values),
            "otherMedian": statistics.median(other_values),
            "medianPairedPct": statistics.median(changes),
            "pairedRangePct": [min(changes), max(changes)],
            "pairsFaster": sum(change < 0 for change in changes),
            "pairCount": len(changes),
        }
    return result


def lean_verdict(checker, receipt, temp_dir):
    path = Path(temp_dir) / "receipt.json"
    path.write_text(json.dumps(receipt, separators=(",", ":")) + "\n")
    run = subprocess.run([str(checker), "check-kvcr-nvme-depth", str(path)], capture_output=True, text=True, check=True)
    verdict = json.loads(run.stdout)
    require(verdict.get("status") == "accepted", "lean_checker_rejected_receipt")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("receipts", nargs="+", type=Path)
    args = parser.parse_args()
    runner, checker = args.runner.resolve(), args.checker.resolve()
    runner_hash = sha256(runner.read_bytes())
    receipts = [(path.stem, json.loads(path.read_text())) for path in args.receipts]
    require(len(receipts) == 8, "expected_eight_receipts")
    all_python = {name: validate_python(receipt) for name, receipt in receipts}
    require(all(receipt["runnerSha256"] == runner_hash for _, receipt in receipts), "runner_hash_mismatch")

    by_cell = {}
    map_hashes = {}
    for name, receipt in receipts:
        cell = (receipt["queueDepth"], receipt["slotOrder"])
        by_cell.setdefault(cell, {"AA": [], "AB": []})
        for row in receipt["pairs"]:
            by_cell[cell][row["comparison"]].append(row)
        map_hashes[(receipt["slotSeed"], receipt["slotOrder"], receipt["queueDepth"])] = all_python[name]["slotMapSha256"]
    for seed in (117, 919):
        for order in ("linear", "permuted"):
            q4 = map_hashes[(seed, order, 4)]
            q16 = map_hashes[(seed, order, 16)]
            require(q4 == q16, "matched_depths_used_different_physical_mapping")

    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with args.archive.open("wb") as raw_file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, mtime=0) as zipped:
            for _, receipt in receipts:
                zipped.write(canonical_json(receipt).encode() + b"\n")

    verdicts = []
    with tempfile.TemporaryDirectory(prefix="kvcr-g3-locality-replay-") as replay_dir:
        with gzip.open(args.archive, "rt", encoding="utf-8") as archived:
            replayed = [json.loads(line) for line in archived if line.strip()]
        require(replayed == [receipt for _, receipt in receipts], "raw_archive_round_trip_mismatch")
        for (name, receipt), archived_receipt in zip(receipts, replayed, strict=True):
            geometry = validate_python(archived_receipt)
            verdict = lean_verdict(checker, archived_receipt, replay_dir)
            verdicts.append({"block": name, "status": verdict["status"], "reason": verdict["reason"], "details": verdict["details"], **geometry})

    results = {}
    for (depth, order), comparisons in sorted(by_cell.items()):
        results[f"q{depth}_{order}"] = {
            "AB": summarize_rows(comparisons["AB"], 31 * receipts[0][1]["pageBytes"]),
            "AA": summarize_rows(comparisons["AA"], 31 * receipts[0][1]["pageBytes"]),
            "abPairCount": len(comparisons["AB"]),
            "aaPairCount": len(comparisons["AA"]),
        }

    total_deliveries = 0
    process_bytes = 0
    nvme_sectors = 0
    elapsed_ns = 0
    for _, receipt in receipts:
        total_deliveries += receipt["callsPerArm"] * receipt["pairCount"] * 4
        elapsed_ns += receipt["wallEndNs"] - receipt["wallStartNs"]
        for row in receipt["pairs"]:
            for arm in row["arms"].values():
                process_bytes += arm["processReadBytes"]
                nvme_sectors += arm["nvmeSectorsRead"]

    first = receipts[0][1]
    summary = {
        "schemaVersion": 1,
        "kind": "kvcr-g3-nvme-locality-screen",
        "scope": "31-key sparse G3 public delivery; SGLang-sized queue depth 4 crossed with queue depth 16 and deterministic versus per-key permuted layer-to-slot mappings",
        "design": {
            "queueDepths": [4, 16],
            "slotOrders": {
                "linear": "Existing coprime-stride 53 mapping from logical layer to NVMe slot; not a sequential layer-to-offset traversal.",
                "permuted": "Same per-key physical slot set, shuffled with random.Random(slotSeed + keyIndex).shuffle.",
            },
            "matchedSeedPairs": [117, 919],
            "callsPerArm": first["callsPerArm"],
            "pairsPerBlock": first["pairCount"],
            "abPairsPerCell": 4,
            "aaPairsPerCell": 4,
            "layerSequence": "(pair * 7 + (callIndex mod 64) * 17) mod 64; identical within each matched pair and accepted by Lean checker.",
            "p95": "ceil-nearest-rank within each 64-call arm (rank 61), then paired candidate/stock percentages across four AB pairs per cell.",
            "blockOrder": [name for name, _ in receipts],
        },
        "reproducibility": {
            "commandTemplate": "taskset -c 20-22 /tmp/dyno-kvcr-upstream-4efd043/.venv/bin/python dyno-lean/experiments/kvcr_g3_nvme.py /tmp/dyno-kvcr-upstream-4efd043 /tmp/kvcr-g3-sparse.x8swbacH/candidate --storage-root /home/tkhare/Inference --cpus 20 21 22 --pairs 2 --keys 31 --queue-depth {depth} --slot-order {order} --slot-seed {seed} --rounds 1 --output {receipt}",
            "receiptDirectory": str(args.receipts[0].resolve().parent),
            "blocks": [
                {
                    "receipt": name + ".json",
                    "queueDepth": receipt["queueDepth"],
                    "slotOrder": receipt["slotOrder"],
                    "slotSeed": receipt["slotSeed"],
                }
                for name, receipt in receipts
            ],
        },
        "provenance": {
            "stockRevision": first["stockRevision"],
            "stockSourceSha256": first["sourceSha256"]["stock"],
            "candidateSourceSha256": first["sourceSha256"]["candidate"],
            "runnerPath": str(runner),
            "runnerSha256": runner_hash,
            "python": first["python"],
            "nixlVersion": first["nixlVersion"],
            "kernel": first["kernel"],
            "storage": first["storage"],
            "cpus": {"caller": 20, "workers": [21, 22]},
            "publicPath": first["publicAPI"],
            "directIO": first["oDirectConfirmed"],
        },
        "results": results,
        "totals": {
            "receipts": len(receipts),
            "deliveries": total_deliveries,
            "logicalReadBytes": total_deliveries * first["bytesPerDelivery"],
            "processReadBytes": process_bytes,
            "nvmeSectorsRead": nvme_sectors,
            "nvmeSectorBytes": nvme_sectors * 512,
            "summedReceiptWallSeconds": elapsed_ns / 1e9,
        },
        "validation": {
            "pythonGeometry": {"status": "passed", "algorithm": "reconstructed the per-key physical slot map from slotOrder and slotSeed; verified per-key permutation, global bijection, changed mapping, matched q4/q16 maps, exact sample order, destination lifetimes, process bytes, and device sectors", "blocks": {name: check for name, check in all_python.items()}},
            "leanChecker": {"path": str(checker), "verdicts": verdicts},
            "exactContent": "Runner asserted success for all 31 keys and exact expected destination bytes before releasing each slot; every destination was sentinel-poisoned outside the timed interval before each call.",
        },
        "artifacts": {
            "rawArchive": str(args.archive),
            "rawArchiveFormat": "deterministic gzip; one canonical full receipt object per JSONL line",
            "rawArchiveSha256": sha256(args.archive.read_bytes()),
            "receiptInputs": [path.name for path in args.receipts],
        },
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"summary": str(args.summary), "archive": str(args.archive), "archiveSha256": summary["artifacts"]["rawArchiveSha256"], "leanVerdicts": len(verdicts)}, indent=2))


if __name__ == "__main__":
    main()
