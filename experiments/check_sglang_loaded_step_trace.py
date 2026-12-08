"""Recheck the original SGLang quality gate and join loaded fifth-token batch traces."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes, sha256
from .check_sglang_step_trace import manifest_bytes, measured_steps
from .prepare_sglang_loaded_step_trace import ROOT, STEP_MANIFEST, TRACE_INPUTS
from .sglang_decode_graph import AFTER, BEFORE, observed_delta
from .sglang_graph_smoke import CALIBRATION, ORDERS, candidate, combine, readback
from .sglang_step_trace import TRACE_NAME
from .sglang_token_drift import ANSI, INGRESS, SUBMITTED, checked_bytes


RECEIVED = re.compile(
    r'dynamo_metrics::request: request received request_id=([0-9a-f-]+).*?x_request_id="(request-[^"]+)"'
)


def routes_by_rank(frontend: bytes, workers: list[bytes], ids: set[str], worker_ids: set[int]) -> tuple[dict, dict]:
    received = RECEIVED.findall(ANSI.sub("", frontend.decode()))
    if (any(offer not in ids for _, offer in received)
            or len({offer for _, offer in received}) != len(received)
            or len({context for context, _ in received}) != len(received)):
        raise ValueError("frontend contexts do not uniquely identify measured SGLang offers")
    context_to_offer = dict(received)
    routes = {}
    leaf_workers = {}
    for rank, raw in enumerate(workers):
        text = ANSI.sub("", raw.decode())
        ingress = dict(INGRESS.findall(text))
        for sglang_id, context in SUBMITTED.findall(text):
            if context not in context_to_offer:
                continue
            offer = context_to_offer[context]
            if offer in routes or context not in ingress:
                raise ValueError(f"ambiguous or missing SGLang worker ingress for {offer}")
            worker_id = int(ingress[context])
            if worker_id not in worker_ids or leaf_workers.setdefault(rank, worker_id) != worker_id:
                raise ValueError(f"inconsistent registered SGLang worker for rank {rank}")
            routes[offer] = rank, sglang_id
    if (set(leaf_workers.values()) != worker_ids or len(set(routes.values())) != len(routes)):
        raise ValueError("SGLang route receipts do not cover two unique worker ranks")
    return routes, leaf_workers


def step_witness(position: int, positions: dict, offers: dict) -> dict | None:
    if position not in positions:
        return None
    batch, _ = positions[position]
    return {key: batch[key] for key in ("modelForwardId", "scheduleForwardIter", "logicalBatchSize", "replayMode",
                                        "actualGraphBucket")} | {
        "members": [{"offerId": offers[member["sglangRequestId"]], **member} for member in batch["members"]],
    }


def check_arm(folder: Path, arm: str, receipt: dict, quality: dict, frozen: dict, inventory: set[str]) -> dict:
    directory = folder / arm
    seals = receipt["arms"][arm]["files"]

    def load(name: str) -> bytes:
        return checked_bytes(directory / name, seals[name])

    runtime = json.loads(load("runtime.json"))
    capture = json.loads(load("capture.json"))
    client = {row["id"]: row for row in capture["outcomes"]}
    routes, leaf_workers = routes_by_rank(
        load("frontend.log"), [load(f"worker-{rank}.log") for rank in range(2)], set(client),
        {row["instance_id"] for row in runtime["modelDeploymentCards"]},
    )
    reverse = [{sgl: offer for offer, (rank, sgl) in routes.items() if rank == slot} for slot in range(2)]
    by_rank = []
    worker_provenance = []
    for rank in range(2):
        prefix = f"graph-rank-{rank}"
        trace = json.loads(load(f"{prefix}/{TRACE_NAME}"))
        before, after = (json.loads(load(f"{prefix}/{name}")) for name in (BEFORE, AFTER))
        counts = observed_delta(directory / prefix, candidate(arm))
        if (trace["gpuUuid"].lower() not in inventory or trace["pid"] != before["workerPid"]
                or trace["pid"] != after["workerPid"] or counts != quality["graphBatchesByWorker"][rank]):
            raise ValueError(f"{arm} rank {rank} trace disagrees with the allocation or original graph counters")
        positions = measured_steps(trace, counts)
        if positions.keys() - reverse[rank].keys():
            raise ValueError(f"{arm} rank {rank} has measured steps without sealed request routes")
        by_rank.append(positions)
        worker_provenance.append({"rank": rank, "gpuUuid": trace["gpuUuid"], "workerInstanceId": leaf_workers[rank],
                                  "measuredDecodeForwardsByMode": counts})
    targets = []
    for offer_id, observed in client.items():
        complete = observed["status"] == "completed"
        emitted = observed["emittedTokens"]
        route = routes.get(offer_id)
        if route is None and complete:
            raise ValueError(f"{arm} is missing the completed offer's worker route for {offer_id}")
        if route is not None:
            rank, sgl = route
            positions = by_rank[rank].get(sgl, {})
            if complete and not set(range(2, emitted + 1)).issubset(positions):
                raise ValueError(f"{arm} trace lacks one or more actual decode steps for {offer_id}")
            if any(member["inputTokens"] != observed["inputTokens"] for _, member in positions.values()):
                raise ValueError(f"{arm} trace input length differs from the frozen offer {offer_id}")
        if offer_id not in frozen["offerIds"]:
            continue
        first_diff = next((i for i, (actual, expected) in enumerate(
            zip(observed["tokenIds"], frozen["referenceTokenIds"]), 1) if actual != expected), None)
        if (complete and (first_diff is None) != (observed["tokenSha256"] == frozen["referenceTokenSha256"])
                or observed["inputTokens"] != frozen["inputTokens"]):
            raise ValueError(f"{arm} token comparison contradicts the sealed frozen prompt or reference")
        fifth = step_witness(5, positions, reverse[rank]) if route is not None and emitted >= 5 else None
        targets.append({
            "offerId": offer_id, "arrivalUs": observed["arrivalUs"], "status": observed["status"],
            "firstDifferentGeneratedToken": first_diff, "tokenSha256": observed["tokenSha256"],
            "knownAlternate": complete and observed["tokenSha256"] == frozen["knownAlternateTokenSha256"],
            "workerRank": route[0] if route is not None else None,
            "gpuUuid": worker_provenance[route[0]]["gpuUuid"] if route is not None else None,
            "fifthTokenStep": fifth,
        })
    if len(targets) != len(frozen["offerIds"]):
        raise ValueError(f"{arm} did not account for the entire frozen target panel")
    return {"mode": "FULL" if candidate(arm) else "NONE", "workers": worker_provenance,
            "originalQualityCounts": {key: quality[key] for key in ("completed", "qualityCompared", "qualityMismatches")},
            "targetOffers": targets}


def check(captures: Path, stage: Path, digest: str, job_id: str, checker: Path, output: Path) -> dict:
    packet_manifest = checked_bytes(stage / "inputs.sha256", digest)
    packet = manifest_bytes(stage, packet_manifest)
    provenance = json.loads(packet["source-provenance.json"])
    plan_digest = sha256(packet["plan.json"])
    sequence = provenance["sequence"]
    if provenance["exactPlanSha256"] != plan_digest:
        raise ValueError("continuous trace does not carry the original byte-identical serving plan")
    frozen = json.loads(packet["frozen-target.json"])
    if sha256(json_bytes(frozen["referenceTokenIds"])) != frozen["referenceTokenSha256"]:
        raise ValueError("frozen reference vector changed")
    # Write the unchanged all-offer Lean result even if the optional step attribution fails.
    quality = readback(captures, stage, output / "original-quality", checker, job_id, sequence)
    (output / "original-quality/results.json").write_bytes(json_bytes(quality))
    supplement = manifest_bytes(captures, (captures / STEP_MANIFEST).read_bytes(), {"trial.sha256", TRACE_INPUTS})
    tp_sha = sha256(packet["sglang-tp-worker.py"])
    observed_hook = supplement[TRACE_INPUTS].splitlines()
    if (len(observed_hook) != 1 or observed_hook[0].split()[0].decode() != tp_sha
            or tp_sha != provenance["tpWorkerOverlaySha256"]):
        raise ValueError("captured SGLang membership hook differs from the tested stage")
    inventory = {uuid.lower() for uuid in quality["gpuUuids"]}
    public = {}
    for phase, folder, order in (("calibration", captures / "arms/calibration", CALIBRATION),
                                 ("comparison", captures / "arms", ORDERS[sequence])):
        allocation = json.loads((folder / "allocation.json").read_bytes())
        if allocation["sglangTraceTpWorkerSha256"] != tp_sha:
            raise ValueError("mounted SGLang membership hook was not attested for the phase")
        expected = quality[phase]["arms"]
        receipt = json.loads((folder / "launch-receipt.json").read_bytes())
        public[phase] = {arm: check_arm(folder, arm, receipt, expected[arm], frozen, inventory)
                         for arm in order}
    physical = {tuple(worker["gpuUuid"].lower() for worker in arm["workers"])
                for phase in public.values() for arm in phase.values()}
    if len(physical) != 1 or len(set(next(iter(physical)))) != 2:
        raise ValueError("GPU UUIDs did not stay paired to the two ranks across the crossover")
    result = {"kind": "gb300-sglang-loaded-step-diagnostic-order", "schemaVersion": 1,
              "manifestSha256": digest, "originalServingQuality": quality, "priorPair": provenance["originalPair"],
              "sequence": sequence, "slurmJobId": job_id, "frozenTarget": frozen, "stepDiagnostics": public}
    (output / "step-results.json").write_bytes(json_bytes(result))
    return result


def pair(abba: Path, baab: Path) -> dict:
    orders = [json.loads(path.read_bytes()) for path in (abba, baab)]
    quality = combine([order["originalServingQuality"] for order in orders])
    if orders[0]["frozenTarget"] != orders[1]["frozenTarget"] or orders[0]["priorPair"] != orders[1]["priorPair"]:
        raise ValueError("continuous traces must use the same immutable frozen target and prior serving verdict")
    if not quality["distinctGpuSets"]:
        raise ValueError("reciprocal order needs different GB300 allocations")
    conditions = Counter()
    alternate = []
    for order in orders:
        for phase_name, phase in order["stepDiagnostics"].items():
            for arm_name, arm in phase.items():
                for row in arm["targetOffers"]:
                    step = row["fifthTokenStep"]
                    if step is not None:
                        conditions[(step["replayMode"], step["logicalBatchSize"], step["actualGraphBucket"],
                                    row["knownAlternate"])] += 1
                    if row["knownAlternate"]:
                        alternate.append({"jobId": order["slurmJobId"], "phase": phase_name, "arm": arm_name, **row})
    return {"kind": "gb300-sglang-loaded-step-diagnostic-pair", "schemaVersion": 1,
            "slurmJobIds": [order["slurmJobId"] for order in orders],
            "originalServingQuality": quality, "priorServingGate": orders[0]["priorPair"],
            "knownAlternateObservations": alternate,
            "targetFifthTokenConditions": [
                {"mode": mode, "logicalBatchSize": size, "actualGraphBucket": bucket,
                 "knownAlternate": matched, "offers": count}
                for (mode, size, bucket, matched), count in sorted(conditions.items())]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    read = commands.add_parser("order")
    read.add_argument("--captures", type=Path, required=True)
    read.add_argument("--stage", type=Path, required=True)
    read.add_argument("--manifest-sha256", required=True)
    read.add_argument("--job-id", required=True)
    read.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    read.add_argument("--output", type=Path, required=True)
    combine_cli = commands.add_parser("pair")
    combine_cli.add_argument("--abba", type=Path, required=True)
    combine_cli.add_argument("--baab", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "order":
        result = check(args.captures, args.stage, args.manifest_sha256, args.job_id, args.checker, args.output)
    else:
        result = pair(args.abba, args.baab)
    print(json_bytes(result).decode(), end="")
