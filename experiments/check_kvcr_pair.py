"""Recheck both GB300 KVCR smoke arms against their HTTP, ZMQ, and Prometheus evidence."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from .kvcr_smoke import counter_delta, counters
from .live_engine_codesign import SHA256


BLOCK_SIZE = 64
METRIC_WINDOWS = ("metrics-before-seed.prom", "metrics-before-target.prom", "metrics-after-target.prom")


def read_arm(directory):
    names = ("import.txt", "http-receipt.json", "source-response.json", "target-response.json",
             "source-kv-events.json", *METRIC_WINDOWS)
    evidence = {name: (directory / name).read_bytes() for name in names}
    receipt = json.loads(evidence["http-receipt.json"])
    before, seeded, after = (counters(evidence[name].decode()) for name in METRIC_WINDOWS)
    replies = {}
    for stage, rank, initial, final in (("source", 0, before, seeded), ("target", 1, seeded, after)):
        response = json.loads(evidence[f"{stage}-response.json"])
        replies[stage] = response["choices"][0]["text"]
        route = response["nvext"]["worker_id"]
        usage = response["usage"]
        measured = receipt[stage]
        actual = (route["decode_worker_id"], route["decode_dp_rank"], usage["prompt_tokens"],
                  usage["prompt_tokens_details"]["cached_tokens"], usage["completion_tokens"])
        reported = (receipt["workerId"], rank, measured["promptTokens"],
                    measured["cachedTokens"], measured["generatedTokens"])
        if (measured["rank"] != rank or actual != reported or actual[-1] != 8
                or response["choices"][0]["finish_reason"] != "length"):
            raise ValueError(f"{directory.name} {stage} HTTP response disagrees with its rank or completion receipt")
        if counter_delta(initial, final) != measured["metricDelta"]:
            raise ValueError(f"{directory.name} {stage} metric delta disagrees with its receipt")
        for name, series in final.items():
            if any(value > initial[name].get(labels, 0) and dict(labels).get("engine") != str(rank)
                   for labels, value in series.items()):
                raise ValueError(f"{directory.name} {stage} observed {name} on the wrong rank")

    persisted = receipt["source"]["metricDelta"]
    retrieved = receipt["target"]["metricDelta"]
    blocks = persisted["locallyFilledBlocks"]
    stored = persisted["tierWriteBytes"]
    tokens = receipt["target"]["cachedTokens"]
    if (receipt["source"]["cachedTokens"] != 0 or blocks <= 0 or stored <= 0
            or any(persisted[name] for name in ("peerDeliveredBlocks", "tierReadBytes", "externalPromptTokens"))
            or retrieved["peerDeliveredBlocks"] != blocks or retrieved["tierReadBytes"] != stored
            or tokens != retrieved["externalPromptTokens"] or tokens != blocks * BLOCK_SIZE):
        raise ValueError(f"{directory.name} does not show cold persistence followed by peer reuse of the seed")

    batches = json.loads(evidence["source-kv-events.json"])
    published = sum(event["blocks"] for batch in batches if batch["rank"] == 0 for event in batch["events"]
                    if (event["kind"], event["medium"], event["ownership"], event["blockSize"])
                    == ("BlockStored", "CPU", "kvcr", BLOCK_SIZE))
    if published != blocks:
        raise ValueError(f"{directory.name} source KVCR events disagree with the persisted block count")

    _, digest, engine = evidence["import.txt"].decode().splitlines()
    if not SHA256.fullmatch(digest):
        raise ValueError(f"{directory.name} is missing a valid loaded-library digest")
    return {
        "nativeCoreSha256": digest, "sourcePublishedBlocks": published, "sourceFilledBlocks": blocks,
        "sourceWriteBytes": stored, "peerDeliveredBlocks": retrieved["peerDeliveredBlocks"],
        "peerReadBytes": retrieved["tierReadBytes"], "externalPromptTokens": tokens,
        "sourceCompletionTokens": receipt["source"]["generatedTokens"],
        "targetCompletionTokens": receipt["target"]["generatedTokens"],
        "evidenceSha256": {name: sha256(raw).hexdigest() for name, raw in evidence.items()},
    }, engine, replies


def check_pair(directory, job_id, expected_digests=None):
    baseline, engine, baseline_replies = read_arm(directory / "baseline")
    candidate, candidate_engine, candidate_replies = read_arm(directory / "candidate")
    if engine != candidate_engine or baseline_replies != candidate_replies:
        raise ValueError("the two arms differ in engine version or returned completion text")
    arms = {"baseline": baseline, "candidate": candidate}
    digests = {arm: value["nativeCoreSha256"] for arm, value in arms.items()}
    distinct = digests["baseline"] != digests["candidate"]
    if expected_digests is not None and (digests != expected_digests or not distinct):
        raise ValueError("loaded libraries do not match the sealed distinct-build receipt")
    with (directory / "gpus.csv").open(newline="") as file:
        inventory = list(csv.DictReader(file))
    if len(inventory) != 4 or any("GB300" not in row["name"] for row in inventory):
        raise ValueError("expected four GB300s in the Slurm node inventory")
    return {"schemaVersion": 1, "kind": "gb300-kvcr-peer-reuse-smoke", "slurmJobId": job_id,
            "verified": True, "vllm": engine, "blockSizeTokens": BLOCK_SIZE, "usedGpuCount": 2,
            "allocatedGpuCount": len(inventory), "distinctNativeBuilds": distinct, "visibleCompletionsMatch": True,
            "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--native-receipt", type=Path, help="require the sealed pair of distinct native digests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.job_id.isdecimal():
        parser.error("job ID must be numeric")
    expected = json.loads(args.native_receipt.read_bytes()) if args.native_receipt else None
    result = check_pair(args.directory, args.job_id, expected)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    main()
