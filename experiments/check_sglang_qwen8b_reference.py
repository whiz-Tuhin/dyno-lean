"""Verify two native eager SGLang starts before attaching outputs to the holdout."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

from dynosim.capture import json_bytes, sha256
from .check_sglang_step_trace import manifest_bytes
from .live_engine_codesign import FACTORS, gb300_receipt, offer_fields, request_body
from .prepare_sglang_qwen8b_holdout import ENGINE, KIND, KV_TOKENS, MODEL, PANEL_SHA, REFERENCE_ARMS, ROOT
from .sglang_decode_graph import check_arguments
from .sglang_graph_smoke import SCHEDULER


TRIAL_FILES = {"plan.json", "inputs.sha256", "model-inputs.sha256", "input-sha256.txt", "gpus.csv",
               "arms/allocation.json", "arms/launch-receipt.json"}


def inspect_arm(directory, arm, plan, plan_sha, launch):
    capture_raw = (directory / "capture.json").read_bytes()
    capture = json.loads(capture_raw)
    runtime = json.loads((directory / "runtime.json").read_bytes())
    if ((capture["arm"], capture["planSha256"], capture["kind"], capture["schemaVersion"])
            != (arm, plan_sha, "codesign-http-capture", 1) or capture["captureElapsedUs"] < plan["windowUs"]
            or (capture["router"], capture["engine"]) != ("prefill-queue:off", ENGINE)
            or (runtime["referenceCudaDevice"], runtime["prefillQueueFraction"], runtime["reportedKvBlocks"],
                runtime["advertisedBatchTokens"], runtime["ranksPerWorker"], runtime["warmupRequests"])
            != (REFERENCE_ARMS[arm], None, [KV_TOKENS // 16], 512, 1, 8)):
        raise ValueError(f"{arm} did not serve the sealed single-worker eager reference")
    check_arguments(runtime["workerArgv"], False, kv_pool_tokens=KV_TOKENS)
    argv = runtime["workerArgv"]
    for flag, expected in (("--tp", "1"), ("--chunked-prefill-size", "512"), ("--max-prefill-tokens", "512"),
                           ("--context-length", "4096"), ("--page-size", "16"), ("--max-running-requests", "16"),
                           ("--mem-fraction-static", "0.35")):
        if argv.count(flag) != 1 or argv[argv.index(flag) + 1] != expected:
            raise ValueError(f"{arm} changed sealed worker setting {flag}")
    if "--disable-radix-cache" not in argv:
        raise ValueError(f"{arm} enabled radix prefix reuse")
    log = (directory / "worker-0.log").read_bytes()
    observed = {tuple(map(int, match.groups())) for line in log.decode(errors="replace").splitlines()
                if "scheduler.init_model_worker" in line and (match := SCHEDULER.search(line))}
    if sha256(log) != launch["arms"][arm]["files"]["worker-0.log"] or observed != {(KV_TOKENS, 512, 512)}:
        raise ValueError(f"{arm} worker log did not attest the fixed KV pool")
    deadlines = [row["arrivalUs"] for row in plan["requests"][1:]] + [plan["windowUs"]]
    outputs = []
    for offer, row, deadline in zip(plan["requests"], capture["outcomes"], deadlines, strict=True):
        if (any(row[key] != value for key, value in offer_fields(offer).items())
                or row["requestBodySha256"] != offer["requestBodySha256"]
                or sha256(request_body(MODEL, offer)) != offer["requestBodySha256"]
                or sha256(json_bytes(offer["prompt"])) != offer["inputTokenSha256"]):
            raise ValueError(f"{arm} changed a frozen request body or prompt")
        if (row["status"] != "completed" or row["terminalUs"] >= deadline
                or len(row["tokenIds"]) != row["emittedTokens"] or row["emittedTokens"] != offer["outputTokens"]
                or any(type(token) is not int or not 0 <= token < 2**32 for token in row["tokenIds"])
                or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]):
            raise ValueError(f"{arm} lacks an isolated completion for {offer['id']}")
        outputs.append(row["tokenIds"])
    return capture, sha256(capture_raw), outputs


def verify(captures, stage, digest, output, lean, job):
    manifest = (stage / "inputs.sha256").read_bytes()
    if sha256(manifest) != digest or (captures / "inputs.sha256").read_bytes() != manifest:
        raise ValueError("eager reference capture used a different input manifest")
    files = manifest_bytes(stage, manifest)
    plan_raw = files["plan.json"]
    plan, plan_sha = json.loads(plan_raw), sha256(plan_raw)
    trial = (captures / "trial.sha256").read_bytes()
    manifest_bytes(captures, trial, TRIAL_FILES)
    if ((captures / "plan.json").read_bytes() != plan_raw
            or (captures / "model-inputs.sha256").read_bytes() != files["model-inputs.sha256"]
            or (captures / "input-sha256.txt").read_bytes() != files["runtime-inputs.sha256"]):
        raise ValueError("reference artifacts differ from the model or runtime sealed before launch")
    with (captures / "gpus.csv").open() as stream:
        gpus = list(csv.DictReader(stream, skipinitialspace=True))
    if len(gpus) != 4 or len({gpu["uuid"] for gpu in gpus if "GB300" in gpu["name"]}) != 4:
        raise ValueError("the reference did not receive a full four-GPU GB300 allocation")
    launch_path = captures / "arms/launch-receipt.json"
    launch = json.loads(launch_path.read_bytes())
    allocation = json.loads((launch_path.parent / "allocation.json").read_bytes())
    if ((allocation["slurmJobId"], allocation["sglang"], allocation["usedGpuCount"], allocation["allocatedGpuCount"],
         allocation["modelConfigSha256"], allocation["coreSha256"]) != (job, "0.5.19", 1, 4,
         plan["modelConfigSha256"], plan["nativeCoreSha256"])):
        raise ValueError("the SGLang reference runtime identity differs from the sealed plan")
    observed = {arm: inspect_arm(launch_path.parent / arm, arm, plan, plan_sha, launch) for arm in REFERENCE_ARMS}
    digests = {arm: row[1] for arm, row in observed.items()}
    gb300_receipt(launch_path, plan_sha, digests, list(REFERENCE_ARMS))
    baseline = observed["baseline"][2]
    mismatches = [offer["id"] for offer, left, right in
                  zip(plan["requests"], baseline, observed["routerOnly"][2], strict=True) if left != right]
    references = {row["id"]: sha256(json_bytes(tokens))
                  for row, tokens in zip(plan["requests"], baseline, strict=True)}
    workload = {key: plan[key] for key in ("windowUs", "ttftUs", "meanItlUs", "responseUs", *FACTORS)}
    workload.update(schemaVersion=1, kind="engine-calibration-workload", gpuCount=4,
                    requests=[{**offer_fields(row), "expectedTokenSha256": references[row["id"]]}
                              for row in plan["requests"]])
    output.mkdir(parents=True, exist_ok=False)
    (output / "workload.json").write_bytes(json_bytes(workload))
    (output / "observations.json").write_bytes(json_bytes({"schemaVersion": 1, "kind": "codesign-observations",
        **{arm: {key: r[0][key] for key in ("router", "engine", "outcomes")} for arm, r in observed.items()}}))
    result = subprocess.run([str(lean), "check-codesign", str(output / "workload.json"), str(output / "observations.json")],
                            capture_output=True, timeout=30)
    (output / "lean-verdict.json").write_bytes(result.stdout)
    verdict = json.loads(result.stdout)
    if (result.returncode or verdict["status"] != "accepted"
            or verdict["details"]["arms"]["routerOnly"]["qualityMismatches"] != len(mismatches)):
        raise ValueError("Lean and the direct reference-token comparison disagree")
    report = {"kind": KIND + "-eager-reference", "schemaVersion": 1, "slurmJobId": job,
              "status": "inconclusive" if mismatches else "qualified", "mismatchedOfferIds": mismatches,
              "captureSha256": digests, "sourcePlanSha256": PANEL_SHA, "referencePlanSha256": plan_sha,
              "holdoutOffersSha256": sha256(files["holdout-offers.json"]), "leanVerdict": verdict}
    if not mismatches:
        offers = json.loads(files["holdout-offers.json"])
        for row in offers["offers"]:
            row["expectedTokenSha256"] = references[row["referenceId"]]
        (output / "checked-holdout-offers.json").write_bytes(json_bytes(offers))
    (output / "results.json").write_bytes(json_bytes(report))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("captures", "stage", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    print(json_bytes(verify(args.captures, args.stage, args.manifest_sha256, args.output, args.lean, args.job_id)).decode(), end="")
