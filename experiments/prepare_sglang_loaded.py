"""Seal the GB300 720-offer SGLang chunk and Dynamo queue comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .gb300_engine_codesign import engine_factor, router_factor
from .live_engine_codesign import SHA256, load_plan, offer_fields


RESULTS = Path(__file__).resolve().parent / "results"
REFERENCE_ARMS = ("baseline", "routerOnly")
ARM_ORDER = ["baseline", "engineOnly", "joint", "routerOnly"]


def prompt_key(offer: dict) -> tuple[tuple[int, ...], int]:
    return tuple(offer["prompt"]), offer["outputTokens"]


def sglang_reference(plan_path: Path, captures: Path) -> tuple[dict, dict, dict]:
    source_plan, plan_digest = load_plan(plan_path)
    checked = json.loads((RESULTS / "gb300-engine-codesign-4081486.json").read_bytes())
    launch_bytes = (captures / "launch-receipt.json").read_bytes()
    launch = json.loads(launch_bytes)
    allocation_bytes = (captures / "allocation.json").read_bytes()
    allocation = json.loads(allocation_bytes)
    proof = checked["gb300"]
    if (plan_digest != checked["planSha256"] or sha256(launch_bytes) != proof["launchSha256"]
            or launch["planSha256"] != plan_digest or sha256(allocation_bytes) != launch["allocationSha256"]
            or allocation["planSha256"] != plan_digest or allocation["slurmJobId"] != "4081486"
            or allocation["sglang"] != "0.5.19" or checked["leanVerdict"]["status"] != "accepted"
            or proof["backend"] != "sglang" or proof["engineVersion"] != allocation["sglang"]):
        raise ValueError("expected the Lean-checked SGLang 0.5.19 reference")

    reference = {}
    capture_digests = {}
    for arm in REFERENCE_ARMS:
        raw = (captures / arm / "capture.json").read_bytes()
        digest = sha256(raw)
        data = json.loads(raw)
        if (data["arm"] != arm or data["planSha256"] != plan_digest
                or data["engine"] != engine_factor(128, sglang_prefill_tokens=512)
                or digest != checked["captureSha256"][arm] or digest != launch["arms"][arm]["files"]["capture.json"]
                or checked["arms"][arm]["qualityMismatches"] != 0):
            raise ValueError(f"the SGLang {arm} capture failed its provenance or reference check")
        capture_digests[arm] = digest
        digests = {}
        for offer, row in zip(source_plan["requests"], data["outcomes"], strict=True):
            if any(row[key] != value for key, value in offer_fields(offer).items()):
                raise ValueError(f"the SGLang capture changed offer {offer['id']}")
            if row["status"] != "completed":
                continue
            token_digest = row["tokenSha256"]
            key = prompt_key(offer)
            if (not isinstance(token_digest, str) or not SHA256.fullmatch(token_digest)
                    or token_digest != offer["expectedTokenSha256"] or row["emittedTokens"] != offer["outputTokens"]
                    or digests.setdefault(key, token_digest) != token_digest):
                raise ValueError(f"inconsistent SGLang completion for offer {offer['id']}")
        if reference and reference != digests:
            raise ValueError("the two SGLang baseline arms disagree on output digests or coverage")
        reference = digests
    return reference, allocation, {"referencePlanSha256": plan_digest, "referenceCaptureSha256": capture_digests,
                                   "referenceLaunchSha256": proof["launchSha256"]}


def prepare(source: Path, reference_plan: Path, reference_captures: Path, output: Path, reverse: bool) -> None:
    workload, workload_digest = load_plan(source)
    checked = json.loads((RESULTS / "gb300-loaded-itl-pair-4082335.json").read_bytes())
    if workload_digest != checked["planSha256"] or len(workload["requests"]) != 720:
        raise ValueError("expected the checked 720-offer workload from GB300 job 4082335")
    reference, allocation, reference_seal = sglang_reference(reference_plan, reference_captures)
    keys = {prompt_key(offer) for offer in workload["requests"]}
    if len(keys) != 48 or reference.keys() != keys:
        raise ValueError("the SGLang reference must cover the exact 48 prompts and requested output lengths")

    fixed = ("schemaVersion", "kind", "model", "gpuCount", "allocatedGpuCount", "concurrency",
             "windowUs", "ttftUs", "meanItlUs", "responseUs")
    plan = {key: workload[key] for key in fixed}
    plan.update(
        routerBaseline=router_factor(None), routerCandidate=router_factor(768 / 512, 768),
        engineBaseline=engine_factor(128, sglang_prefill_tokens=512),
        engineCandidate=engine_factor(512, sglang_prefill_tokens=512),
        armOrder=ARM_ORDER[::-1] if reverse else ARM_ORDER, captureTokenIds=True,
        nativeCoreSha256=allocation["coreSha256"], modelConfigSha256=allocation["modelConfigSha256"],
        referenceEngineVersion=allocation["sglang"], sourceSlurmJobId="4082335", sourcePlanSha256=workload_digest,
        referenceSlurmJobId=allocation["slurmJobId"],
        requests=[{**offer, "expectedTokenSha256": reference[prompt_key(offer)]} for offer in workload["requests"]],
        **reference_seal,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(json_bytes(plan))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="checked 4082335 plan.json")
    parser.add_argument("--reference-plan", type=Path, required=True, help="SGLang plan for job 4081486")
    parser.add_argument("--reference-captures", type=Path, required=True, help="raw capture directory for job 4081486")
    parser.add_argument("--output", type=Path, required=True, help="output path for the sealed plan")
    parser.add_argument("--reverse", action="store_true", help="seal the opposite arm order")
    args = parser.parse_args()
    prepare(args.source, args.reference_plan, args.reference_captures, args.output, args.reverse)


if __name__ == "__main__":
    main()
