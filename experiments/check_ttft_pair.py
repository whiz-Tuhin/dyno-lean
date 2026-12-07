"""Verify the matched GB300 frontend TTFT correction against the HTTP clock."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from dynosim.capture import sha256
from .check_handoff_isolation import analyze, frontend_trace
from .live_engine_codesign import ARMS, load_plan


def check_pair(root: Path, results: Path, builds_path: Path) -> dict:
    plan_path = root / "plan.json"
    plan, plan_digest = load_plan(plan_path)
    builds = json.loads(builds_path.read_bytes())
    if set(builds) != {"baseline", "candidate"} or builds["baseline"] == builds["candidate"]:
        raise ValueError("the pair requires two distinct native builds")
    offers = {row["id"]: row for row in plan["requests"]}
    cases = {}
    allocations, comparisons = {}, {}
    for build, digest in builds.items():
        directory = root / build
        comparison_path = results / build / "results.json"
        comparisons[build] = analyzed = analyze(plan_path, directory, comparison_path)
        allocations[build] = allocation = json.loads((directory / "allocation.json").read_bytes())
        launch = json.loads((directory / "launch-receipt.json").read_bytes())
        if (allocation["coreSha256"] != digest or allocation["planSha256"] != plan_digest
                or allocation["slurmJobId"] != analyzed["slurmJobId"]):
            raise ValueError(f"{build} runtime does not match the sealed run")
        for arm in ARMS:
            path = directory / arm
            trace_path = path / "frontend-request"
            traces, metadata = frontend_trace(trace_path, offers)
            if (set(traces) != set(offers)
                    or metadata["sha256"] != launch["arms"][arm]["files"].get(trace_path.name)):
                raise ValueError(f"missing or changed {build}/{arm} frontend traces")
            rows = json.loads((path / "capture.json").read_bytes())["outcomes"]
            timing, itl_gaps, tokens = [], [], {}
            for row in rows:
                request_id = row["id"]
                reported = traces[request_id].get("ttft_ms")
                if type(reported) not in (int, float) or not isfinite(reported) or reported < 0:
                    raise ValueError(f"invalid {build}/{arm}/{request_id} reported TTFT")
                observed = (row["firstTokenUs"] - row["arrivalUs"] - row["dispatchDelayUs"]) / 1000
                timing.append((observed, reported))
                reported_itl = traces[request_id].get("avg_itl_ms")
                if type(reported_itl) in (int, float) and isfinite(reported_itl) and reported_itl >= 0:
                    observed_itl = (row["lastTokenUs"] - row["firstTokenUs"]) / (1000 * (row["emittedTokens"] - 1))
                    itl_gaps.append(observed_itl - reported_itl)
                tokens[request_id] = row["tokenIds"]
            abs_error = sorted(abs(observed - reported) for observed, reported in timing)
            cases[build, arm] = {"tokens": tokens, "summary": {
                "joinedRequests": len(timing),
                "clientMedianMs": median(observed for observed, _ in timing),
                "traceMedianMs": median(reported for _, reported in timing),
                "medianClientMinusTraceMs": median(observed - reported for observed, reported in timing),
                "p95AbsoluteErrorMs": abs_error[ceil(0.95 * len(abs_error)) - 1],
                "itlJoinedRequests": len(itl_gaps),
                "medianClientMinusTraceItlMs": median(itl_gaps) if itl_gaps else None,
            }}

    fixed = ("slurmJobId", "order", "gpuNames", "modelConfigSha256", "vllm", "cudaVisibleDevices",
             "slurmJobGpus", "usedGpuCount", "allocatedGpuCount")
    baseline, candidate = allocations["baseline"], allocations["candidate"]
    if any(baseline[key] != candidate[key] for key in fixed):
        raise ValueError("runtime, hardware or workload changed between builds")
    arms = {}
    for arm in ARMS:
        before, after = (cases[build, arm] for build in ("baseline", "candidate"))
        if before["tokens"] != after["tokens"]:
            raise ValueError(f"{arm} output token IDs changed between builds")
        arms[arm] = {"baseline": before["summary"], "candidate": after["summary"]}
    split = ("routerOnly", "joint")
    max_error_ms = 3
    passed = (all(arms[arm]["baseline"]["medianClientMinusTraceMs"] > 10 for arm in split)
              and all(row["candidate"]["p95AbsoluteErrorMs"] <= max_error_ms for row in arms.values())
              and all(arms[arm]["baseline"]["p95AbsoluteErrorMs"] <= max_error_ms for arm in ("baseline", "engineOnly")))
    return {"schemaVersion": 1, "kind": "gb300-ttft-pair", "slurmJobId": baseline["slurmJobId"],
            "planSha256": plan_digest, "nativeCoreSha256": builds, "nativeReceiptSha256": sha256(builds_path.read_bytes()),
            "candidateP95ErrorLimitMs": max_error_ms, "timingGatePassed": passed, "identicalOutputs": True,
            "offersPerArm": len(offers), "arms": arms,
            "lean": {name: {"checkerSha256": result["checkerSha256"], "captureSha256": result["captureSha256"],
                            "verdict": result["leanVerdict"]["status"]} for name, result in comparisons.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "results", "builds", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    receipt = check_pair(args.directory, args.results, args.builds)
    with args.output.open("x") as output:
        json.dump(receipt, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
