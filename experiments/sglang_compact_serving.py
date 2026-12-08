"""Qualify compact graph replay on the unchanged two-worker SGLang workload."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from . import sglang_decode_graph as graph, sglang_graph_smoke as original
from .check_sglang_step_trace import manifest_bytes
from .sglang_graph_padding import assert_worker_arguments, sizes_for
from .sglang_token_drift import checked_bytes


ROOT = Path(__file__).resolve().parents[1]
CAPTURE_SIZES = sizes_for("engineOnly")
FULL_NINE = "FULL_NINE"
LOGICAL_NINE = "LOGICAL_NINE"
SHAPE_HISTOGRAM = "decodeShapes"


def engine_factor(arm: str) -> str:
    base = original.engine_factor(arm)
    return base + "/capture-bs:" + ",".join(map(str, CAPTURE_SIZES)) if original.candidate(arm) else base


def validate_plan(plan: dict) -> None:
    if (plan.get("sglangCompactDecodeGraph") is not True or plan.get("sglangDecodeCaptureSizes") != list(CAPTURE_SIZES)
            or plan["engineCandidate"] != engine_factor("engineOnly")
            or any(row["arrivalUs"] != i * 1_000_000 // 72 for i, row in enumerate(plan["requests"]))):
        raise ValueError("expected the frozen 72/s compact-decode-graph crossover")
    original.validate_plan({**plan, "engineCandidate": original.engine_factor("engineOnly")})


def check_worker(worker: list[str], candidate: bool, *, kv_pool_tokens: int) -> None:
    if candidate:
        assert_worker_arguments(worker, "engineOnly", kv_pool_tokens)
    else:
        graph.check_arguments(worker, False, kv_pool_tokens=kv_pool_tokens)


def shape_counts(receipt: dict, expected_sizes: list[int]) -> dict[tuple[int, int], int]:
    if receipt["nativeCaptureSizes"] != expected_sizes:
        raise ValueError("SGLang captured a different native size list from the sealed worker")
    entries = {}
    for entry in receipt[SHAPE_HISTOGRAM]:
        logical = entry["logicalSize"]
        physical = entry["actualGraphBucket"]
        count = entry["steps"]
        if (type(logical) is not int or not 1 <= logical <= 16 or type(count) is not int or count <= 0
                or (physical is not None and (
                    type(physical) is not int or physical not in expected_sizes or physical < logical))):
            raise ValueError("SGLang reported an invalid measured decode shape")
        shape = (logical, physical or 0)
        if shape in entries:
            raise ValueError("SGLang repeated a logical/actual decode bin")
        entries[shape] = count
    eager = sum(count for (_, physical), count in entries.items() if physical == 0)
    if receipt["counts"] != {"NONE": eager, "FULL": sum(entries.values()) - eager}:
        raise ValueError("SGLang replay histogram and aggregate counters differ")
    return entries


def observed_delta(directory: Path, candidate: bool) -> dict:
    measured = graph.observed_delta(directory, candidate)
    before, after = (json.loads((directory / name).read_bytes()) for name in (graph.BEFORE, graph.AFTER))
    expected_sizes = list(CAPTURE_SIZES) if candidate else []
    old, new = (shape_counts(receipt, expected_sizes) for receipt in (before, after))
    delta = {shape: new.get(shape, 0) - old.get(shape, 0) for shape in old.keys() | new.keys()}
    if min(delta.values(), default=0) < 0 or sum(delta.values()) != sum(measured.values()):
        raise ValueError("SGLang decoder shape counters decreased or differ from the window")
    return {**measured, LOGICAL_NINE: sum(count for (logical, _), count in delta.items() if logical == 9),
            FULL_NINE: delta.get((9, 9), 0), SHAPE_HISTOGRAM: [
                {"logicalSize": logical, "actualGraphBucket": physical or None, "steps": count}
                for (logical, physical), count in sorted(delta.items()) if count]}


def check(captures: Path, staging: Path, digest: str, job_id: str, output: Path, checker: Path, sequence: str) -> dict:
    sealed = manifest_bytes(staging, checked_bytes(staging / "inputs.sha256", digest))
    provenance = json.loads(sealed["source-provenance.json"])
    plan = json.loads(sealed["plan.json"])
    if (sha256(json_bytes(plan["requests"])) != provenance["frozenRequestsSha256"]
            or provenance["referenceJob"] != plan["referenceSlurmJobId"]):
        raise ValueError("compact serving plan differs from the isolated eager reference")
    result = original.readback(captures, staging, output, checker, job_id, sequence,
                               validate=validate_plan, check_worker=check_worker, read_counters=observed_delta)
    result.update(kind="gb300-sglang-compact-serving-order", inputsManifestSha256=digest,
                  priorPaddingProbe=provenance["priorPaddingProbe"], originalServingGate=provenance["originalServingGate"])
    return result


def combine(records: list[dict]) -> dict:
    if (any(row["kind"] != "gb300-sglang-compact-serving-order" for row in records)
            or any(records[0][name] != records[1][name] for name in ("priorPaddingProbe", "originalServingGate"))):
        raise ValueError("compact serving requires two orders with the same pinned prior and quality reference")
    evidence = {
        record["slurmJobId"]: {arm: [worker[FULL_NINE] for worker in record["comparison"]["arms"][arm]["graphBatchesByWorker"]]
                               for _, arm in original.PAIRS}
        for record in records
    }
    nine_used = all(sum(workers) > 0 for job in evidence.values() for workers in job.values())
    result = original.combine(records, extra_runtime_clear=nine_used)
    coverage = {record["slurmJobId"]: {
        arm: [worker[SHAPE_HISTOGRAM] for worker in record["comparison"]["arms"][arm]["graphBatchesByWorker"]]
        for _, arm in original.PAIRS} for record in records}
    result.update(kind="gb300-sglang-compact-serving-pair", nativeNineUsed=nine_used, fullNineByWorker=evidence,
                  shapeCoverageByWorker=coverage,
                  priorPaddingProbe=records[0]["priorPaddingProbe"], originalServingGate=records[0]["originalServingGate"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    order = commands.add_parser("order")
    order.add_argument("--captures", type=Path, required=True)
    order.add_argument("--stage", type=Path, required=True)
    order.add_argument("--manifest-sha256", required=True)
    order.add_argument("--job-id", required=True)
    order.add_argument("--output", type=Path, required=True)
    order.add_argument("--sequence", choices=original.ORDERS, required=True)
    order.add_argument("--checker", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    pair = commands.add_parser("pair")
    pair.add_argument("--abba", type=Path, required=True)
    pair.add_argument("--baab", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "order":
        report = check(args.captures, args.stage, args.manifest_sha256, args.job_id, args.output, args.checker, args.sequence)
        (args.output / "results.json").write_bytes(json_bytes(report))
    else:
        report = combine([json.loads(path.read_bytes()) for path in (args.abba, args.baab)])
    print(json_bytes(report).decode(), end="")
