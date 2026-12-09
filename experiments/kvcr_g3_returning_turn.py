"""Calibrate a real Dynamo/vLLM returning request against KVCR's disk tier."""

import argparse
from contextlib import closing
import hashlib
import http.client
import json
from pathlib import Path

from .kvcr_engine_calibration import wait_model
from .kvcr_returning_turn import (BLOCK_BYTES, BLOCK_TOKENS, OBSERVED_COUNTERS, PREFIX_LENGTHS,
                                  episode, request_prompt, snapshot)
from .kvcr_serving_pressure import HISTORY, read_history
from .kvcr_smoke import counter_delta, counters

G2_SLOTS = 32
G3_SLOTS = 256
ARMS = ("restore", "skip", "skip", "restore")
DISK_CAPTURE = {
    **OBSERVED_COUNTERS,
    "diskDeliveredBlocks": ("vllm:kvcr_transfer_blocks_total", "operation", "g3_deliver"),
    "diskDeliveredBytes": ("vllm:kvcr_transfer_bytes_total", "operation", "g3_deliver"),
    "diskStoredBlocks": ("vllm:kvcr_transfer_blocks_total", "operation", "g3_store"),
}


def history(path):
    raw = path.read_text() if path.is_file() else ""
    raw = raw[:raw.rfind("\n") + 1]
    owners = {match[2] for line in raw.splitlines() if (match := HISTORY.search(line))}
    if not owners:
        return []
    if len(owners) != 1:
        raise ValueError("G3 serving calibration requires one KVCR owner")
    rows = read_history(raw, owners.pop())[1]
    if [row["sequence"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("The KVCR inventory stream lost or reordered events")
    return rows


def key_evidence(rows, start, seeded, before, prefix):
    seed = sorted({key for row in rows if start < row["sequence"] <= seeded and row["tier"] == "DRAM"
                   and row["event"] == "inventory_accepted" and row["reason"] == "stored" for key in row["keys"]})
    if len(seed) != prefix // BLOCK_TOKENS:
        raise ValueError(f"Expected {prefix // BLOCK_TOKENS} seed keys, captured {len(seed)}")
    residency = {"DRAM": set(), "G3": set()}
    for row in rows:
        if row["sequence"] > before:
            break
        if row["event"] != "inventory_accepted" or row["tier"] not in residency:
            continue
        if row["reason"] == "stored":
            residency[row["tier"]].update(row["keys"])
        elif row["reason"] == "removed":
            residency[row["tier"]].difference_update(row["keys"])
    if not set(seed) <= residency["G3"] or set(seed) & residency["DRAM"]:
        raise ValueError("Expected the complete seed prefix on disk and absent in G2 before serving")
    return seed


def through(path):
    rows = history(path)
    return rows[-1]["sequence"] if rows else 0


def case_metrics(before, after):
    return counter_delta(counters(before, DISK_CAPTURE), counters(after, DISK_CAPTURE), DISK_CAPTURE)


def capture(base, port, metrics_dir, output, pids, arm):
    from prometheus_client import CollectorRegistry, multiprocess

    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry, path=str(metrics_dir))
    model = wait_model(base, pids)
    history_path = output / "history.log"
    total = 0
    rows = []

    def checkpoint(directory, name):
        file = directory / f"{name}.prom"
        snapshot(registry, file, pids, total, slots=G2_SLOTS)
        return file.read_text(), through(history_path)

    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=45)) as connection:
        for index, prefix in enumerate(PREFIX_LENGTHS):
            directory = output / f"case-{index}"
            directory.mkdir()
            start = through(history_path)
            seed, churn, probe = episode(index, "restore")
            seeded_request = request_prompt(connection, model, seed)
            total += len(seed)
            _, seeded = checkpoint(directory, "seeded")
            setup = [seeded_request["payloadSha256"]]
            for tokens in churn:
                setup.append(request_prompt(connection, model, tokens)["payloadSha256"])
                total += len(tokens)
            before_metrics, before = checkpoint(directory, "before")
            evidence = {"case": index, "prefixTokens": prefix, "setupSha256": hashlib.sha256("".join(setup).encode()).hexdigest(),
                        "start": start, "seeded": seeded, "before": before}
            (directory / "checkpoints.json").write_text(json.dumps(evidence) + "\n")
            evidence["diskKeys"] = key_evidence(history(history_path), start, seeded, before, prefix)
            observed = request_prompt(connection, model, probe)
            total += len(probe)
            after_metrics, _ = checkpoint(directory, "after")
            rows.append({**evidence, **observed, "metrics": case_metrics(before_metrics, after_metrics)})
    (output / "capture.json").write_text(json.dumps({"arm": arm, "rows": rows, "blockBytes": BLOCK_BYTES}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("restore", "skip"))
    parser.add_argument("base")
    parser.add_argument("port", type=int)
    parser.add_argument("metrics_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("pids", type=int, nargs="+")
    args = parser.parse_args()
    capture(args.base, args.port, args.metrics_dir, args.output, args.pids, args.arm)
