"""Seal a same-node GB300 prefill-budget and readiness-probe crossover."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import SHA256, load_plan
from .prepare_loaded_decode_readiness import RESULTS, checked_reference


FORWARD_ORDER = ["joint", "engineOnly", "routerOnly", "baseline"]
MODULES = {"async_llm.py", "scheduler.py"}
RUNTIME_INPUTS = ("image", "frontendWheel", "runtimeWheel")


def prepare(source: Path, readiness: Path, probe_receipt: Path, output: Path) -> None:
    source_plan, source_digest, reference_digest, core, outcomes = checked_reference(
        source, RESULTS / "gb300-loaded-itl-pair-4082335.json",
    )
    checked = json.loads((RESULTS / "gb300-loaded-decode-readiness-4082705.json").read_bytes())
    phase_bytes = (readiness / "phase-receipt.json").read_bytes()
    phases = json.loads(phase_bytes)
    input_bytes = (readiness / "input-sha256.txt").read_bytes()
    prior_probe_bytes = (readiness / "probe-receipt.json").read_bytes()
    prior_probe = json.loads(prior_probe_bytes)
    probe_bytes = probe_receipt.read_bytes()
    probe = json.loads(probe_bytes)
    probe_digest = sha256(probe_bytes)
    runtime_hashes = [line.split()[0] for line in input_bytes.decode().splitlines()]
    if (not checked["readinessQualified"] or checked["referenceCaptureSha256"] != reference_digest
            or checked["nativeCoreSha256"] != core or checked["offersPerArm"] != len(outcomes) or len(outcomes) != 720
            or sha256(phase_bytes) != checked["phaseReceiptSha256"] or phases["slurmJobId"] != "4082705"
            or sha256(input_bytes) != phases["inputSha256"] or sha256(prior_probe_bytes) != phases["probeReceiptSha256"]
            or len(runtime_hashes) != 5 or any(not SHA256.fullmatch(value) for value in runtime_hashes)):
        raise ValueError("expected the checked loaded-readiness allocation, workload, and runtime input seal")
    if (probe.get("schemaVersion") != 1 or probe.get("kind") != "vllm-kv-ready-probe-source"
            or set(probe["sourceSha256"]) != MODULES or set(probe["instrumentedSha256"]) != MODULES
            or any(not SHA256.fullmatch(digest) for digest in (
                *probe["sourceSha256"].values(), *probe["instrumentedSha256"].values(), probe["probeSha256"],
            )) or any(probe["sourceSha256"][name] == probe["instrumentedSha256"][name] for name in MODULES)
            or probe["sourceSha256"] != prior_probe["sourceSha256"]
            or runtime_hashes[3:] != [prior_probe["instrumentedSha256"][name] for name in ("async_llm.py", "scheduler.py")]):
        raise ValueError("the readiness probe receipt does not identify the stock and instrumented sources")

    historical, historical_digest = load_plan(readiness / "forward" / "plan.json")
    original_forward = phases["phases"]["forward"]
    allocation_bytes = (readiness / "forward" / "arms" / "allocation.json").read_bytes()
    allocation = json.loads(allocation_bytes)
    expected_offers = [{**offer, "expectedTokenSha256": row["tokenSha256"]}
                       for offer, row in zip(source_plan["requests"], outcomes, strict=True)]
    fixed = (
        "schemaVersion", "kind", "model", "gpuCount", "allocatedGpuCount", "concurrency",
        "windowUs", "ttftUs", "meanItlUs", "responseUs",
    )
    if (historical_digest != original_forward["planSha256"]
            or historical_digest != checked["phases"]["forward"]["planSha256"]
            or sha256(allocation_bytes) != original_forward["allocationSha256"]
            or allocation["planSha256"] != historical_digest or allocation["coreSha256"] != core
            or historical["sourcePlanSha256"] != source_digest or historical["referenceCaptureSha256"] != reference_digest
            or historical["requests"] != expected_offers or any(historical[key] != source_plan[key] for key in fixed)):
        raise ValueError("the prior readiness replay differs from the checked ITL workload and output vectors")

    plan = {key: historical[key] for key in fixed}
    plan.update(
        routerBaseline="vllm-prefill-token-budget:512", routerCandidate="vllm-prefill-token-budget:1024",
        engineBaseline="vllm-decode-token-budget:512/readiness:off",
        engineCandidate="vllm-decode-token-budget:512/readiness:buffered",
        prefillReadinessCrossover=True, captureTokenIds=True, splitRoleBudgets=True,
        nativeCoreSha256=core, probeReceiptSha256=probe_digest,
        runtimeInputSha256=dict(zip(RUNTIME_INPUTS, runtime_hashes[:3], strict=True)),
        modelConfigSha256=allocation["modelConfigSha256"], readinessSlurmJobId="4082705",
        readinessPhaseReceiptSha256=sha256(phase_bytes), sourceSlurmJobId="4082335",
        sourcePlanSha256=source_digest, referenceCaptureSha256=reference_digest, requests=historical["requests"],
    )
    output.mkdir(parents=True, exist_ok=True)
    for phase, order in (("forward", FORWARD_ORDER), ("reverse", FORWARD_ORDER[::-1])):
        (output / f"{phase}.json").write_bytes(json_bytes({**plan, "armOrder": order}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="raw checked capture directory for job 4082335")
    parser.add_argument("--readiness-source", type=Path, required=True,
                        help="raw checked capture directory for job 4082705")
    parser.add_argument("--probe-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.readiness_source, args.probe_receipt, args.output)


if __name__ == "__main__":
    main()
