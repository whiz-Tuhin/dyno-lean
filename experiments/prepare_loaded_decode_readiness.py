"""Seal opposite-order GB300 readiness trials from two checked loaded captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .gb300_handoff_metrics import split_budget_factors
from .live_engine_codesign import SHA256, load_plan, offer_fields


RESULTS = Path(__file__).resolve().parent / "results"
FORWARD_ORDER = ["baseline", "engineOnly", "joint", "routerOnly"]
REFERENCE_ARM = "routerOnly"


def checked_reference(source: Path, receipt_path: Path) -> tuple[dict, str, str, str, list[dict]]:
    plan, plan_digest = load_plan(source / "plan.json")
    receipt = json.loads(receipt_path.read_bytes())
    candidate = source / "candidate"
    launch_bytes = (candidate / "launch-receipt.json").read_bytes()
    launch = json.loads(launch_bytes)
    allocation_bytes = (candidate / "allocation.json").read_bytes()
    allocation = json.loads(allocation_bytes)
    capture_bytes = (candidate / REFERENCE_ARM / "capture.json").read_bytes()
    capture = json.loads(capture_bytes)
    capture_digest = sha256(capture_bytes)
    checked = receipt["lean"]["candidate"]
    core = receipt["nativeCoreSha256"]["candidate"]
    if (receipt["planSha256"] != plan_digest or checked["verdict"] != "accepted"
            or checked["launchSha256"] != sha256(launch_bytes)
            or launch["planSha256"] != plan_digest or launch["allocationSha256"] != sha256(allocation_bytes)
            or allocation["planSha256"] != plan_digest or str(allocation["slurmJobId"]) != str(receipt["slurmJobId"])
            or allocation["coreSha256"] != core or allocation["vllm"] != "0.34.0"
            or capture_digest != checked["captureSha256"][REFERENCE_ARM]
            or capture_digest != launch["arms"][REFERENCE_ARM]["files"]["capture.json"]
            or capture["planSha256"] != plan_digest or capture["arm"] != REFERENCE_ARM
            or capture["router"] != "topology:disaggregated" or capture["engine"] != "vllm-token-budget:512"
            or capture["captureElapsedUs"] < plan["windowUs"] or receipt["offersPerArm"] != len(plan["requests"])):
        raise ValueError(f"{source} does not match the checked split reference")

    outcomes = capture["outcomes"]
    for offer, row in zip(plan["requests"], outcomes, strict=True):
        tokens = row["tokenIds"]
        if (row["status"] != "completed" or row["emittedTokens"] != len(tokens) or len(tokens) != offer["outputTokens"]
                or any(type(token) is not int or not 0 <= token < 2**32 for token in tokens)
                or row["tokenSha256"] != sha256(json_bytes(tokens))
                or any(row[key] != value for key, value in offer_fields(offer).items())):
            raise ValueError(f"{source} has an invalid output reference for {offer['id']}")
    return plan, plan_digest, capture_digest, core, outcomes


def prepare(source: Path, historical: Path, probe_receipt: Path, output: Path) -> None:
    plan, source_digest, capture_digest, core, outcomes = checked_reference(
        source, RESULTS / "gb300-loaded-itl-pair-4082335.json",
    )
    old_plan, old_digest, _, _, old_outcomes = checked_reference(
        historical, RESULTS / "gb300-loaded-ttft-pair-4082183.json",
    )
    if (plan["sourcePlanSha256"] != old_digest or len(outcomes) != 720 or len(old_outcomes) != 720
            or plan["requests"] != old_plan["requests"]
            or [row["tokenIds"] for row in outcomes] != [row["tokenIds"] for row in old_outcomes]):
        raise ValueError("the current and historical 720-offer split references differ")

    probe_bytes = probe_receipt.read_bytes()
    probe = json.loads(probe_bytes)
    if (probe.get("schemaVersion") != 1 or probe.get("kind") != "vllm-kv-ready-probe-source"
            or set(probe["instrumentedSha256"]) != {"async_llm.py", "scheduler.py"}
            or any(not SHA256.fullmatch(digest) for digest in (*probe["instrumentedSha256"].values(), probe["probeSha256"]))):
        raise ValueError("expected the sealed vLLM readiness source receipt")

    fixed_keys = (
        "schemaVersion", "kind", "model", "gpuCount", "allocatedGpuCount", "concurrency",
        "windowUs", "ttftUs", "meanItlUs", "responseUs",
    )
    comparison = {key: plan[key] for key in fixed_keys}
    router_base, engine_base = split_budget_factors({"prefill": 512, "decode": 512})
    router_candidate, engine_candidate = split_budget_factors({"prefill": 1024, "decode": 1024})
    comparison.update(
        routerBaseline=router_base, routerCandidate=router_candidate,
        engineBaseline=engine_base, engineCandidate=engine_candidate,
        bufferDecodeReadiness=True, captureDecodeReadiness=True, captureTokenIds=True, splitRoleBudgets=True,
        nativeCoreSha256=core, probeReceiptSha256=sha256(probe_bytes), sourceSlurmJobId="4082335",
        sourcePlanSha256=source_digest, referenceCaptureSha256=capture_digest,
        requests=[{**offer, "expectedTokenSha256": row["tokenSha256"]}
                  for offer, row in zip(plan["requests"], outcomes, strict=True)],
    )
    output.mkdir(parents=True, exist_ok=True)
    for phase, order in (("forward", FORWARD_ORDER), ("reverse", FORWARD_ORDER[::-1])):
        (output / f"{phase}.json").write_bytes(json_bytes({**comparison, "armOrder": order}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="checked GB300 ITL capture directory for job 4082335")
    parser.add_argument("--historical-source", type=Path, required=True,
                        help="checked GB300 TTFT capture directory for job 4082183")
    parser.add_argument("--probe-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.historical_source, args.probe_receipt, args.output)


if __name__ == "__main__":
    main()
