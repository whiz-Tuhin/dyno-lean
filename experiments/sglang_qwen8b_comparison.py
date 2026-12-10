"""Verify the matched GB300 eager/compact Qwen3-8B serving orders."""

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from . import sglang_compact_serving as compact, sglang_graph_smoke as original
from .check_sglang_step_trace import manifest_bytes
from .sglang_qwen8b_holdout_contract import KIND, PANEL_SHA, validate


ROOT = Path(__file__).resolve().parents[1]


def check(captures, stage, digest, job_id, output, lean, sequence):
    manifest = (stage / "inputs.sha256").read_bytes()
    if sha256(manifest) != digest:
        raise ValueError("the 8B serving packet differs from its registered manifest")
    files = manifest_bytes(stage, manifest)
    plan = json.loads(files["plan.json"])
    reference_raw = files["reference-receipt.json"]
    reference = json.loads(reference_raw)
    if (sha256(reference_raw) != plan["referenceReceiptSha256"] or reference.get("status") != "qualified"
            or reference.get("slurmJobId") != plan["referenceSlurmJobId"]
            or reference.get("sourcePlanSha256") != PANEL_SHA
            or reference.get("holdoutOffersSha256") != plan["frozenOffersSha256"]
            or reference.get("mismatchedOfferIds") != []):
        raise ValueError("the holdout must preserve its qualified SGLang output reference")
    result = original.readback(captures, stage, output, lean, job_id, sequence, validate=validate,
                               check_worker=compact.check_worker, read_counters=compact.observed_delta,
                               require_holdout_inputs=True)
    result.update(kind=KIND + "-order", referenceReceiptSha256=plan["referenceReceiptSha256"],
                  referenceSlurmJobId=plan["referenceSlurmJobId"], frozenOffersSha256=plan["frozenOffersSha256"])
    return result


def combine(records):
    if (any(row["kind"] != KIND + "-order" for row in records) or
            any(len({row[key] for row in records}) != 1 for key in ("referenceReceiptSha256", "frozenOffersSha256"))):
        raise ValueError("8B orders must use the same frozen offers and eager reference")
    nines = {row["slurmJobId"]: {arm: [worker[compact.FULL_NINE] for worker in
                                      row["comparison"]["arms"][arm]["graphBatchesByWorker"]]
                                for _, arm in original.PAIRS} for row in records}
    engaged = all(sum(workers) > 0 for arms in nines.values() for workers in arms.values())
    result = original.combine(records, extra_runtime_clear=engaged)
    result.update(kind=KIND + "-pair", nativeNineUsed=engaged, fullNineByWorker=nines,
                  referenceSlurmJobId=records[0]["referenceSlurmJobId"],
                  referenceReceiptSha256=records[0]["referenceReceiptSha256"],
                  frozenOffersSha256=records[0]["frozenOffersSha256"],
                  strata={r["sequence"]: {arm: facts["strata"] for arm, facts in r["comparison"]["arms"].items()}
                          for r in records})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    order = commands.add_parser("order")
    for name in ("captures", "stage", "output"):
        order.add_argument("--" + name, type=Path, required=True)
    order.add_argument("--manifest-sha256", required=True)
    order.add_argument("--job-id", required=True)
    order.add_argument("--sequence", choices=original.ORDERS, required=True)
    order.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    pair = commands.add_parser("pair")
    for sequence in original.ORDERS:
        pair.add_argument("--" + sequence, type=Path, required=True)
    args = parser.parse_args()
    if args.command == "order":
        report = check(args.captures, args.stage, args.manifest_sha256, args.job_id, args.output, args.lean, args.sequence)
        (args.output / "results.json").write_bytes(json_bytes(report))
    else:
        report = combine([json.loads(getattr(args, seq).read_bytes()) for seq in original.ORDERS])
    print(json_bytes(report).decode(), end="")
