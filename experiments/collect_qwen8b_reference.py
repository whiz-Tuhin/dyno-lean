"""Qualify Qwen3-8B reference tokens from two fresh, isolated stock starts."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL
from .collect_early_receive import TRIAL, digest
from .live_engine_codesign import SHA256, compare, load_plan
from .prepare_early_receive import QWEN8B_METADATA, QWEN8B_MODEL, QWEN8B_REFERENCE_KIND, QWEN8B_WEIGHTS, REFERENCE_INTERVAL_US
from .prepare_nixl_receive_diagnostic import SOURCE_PLAN
from .vllm_decode_graph import SERVICE_CONTEXT_TOKENS


KIND = QWEN8B_REFERENCE_KIND
MIXED_TRACKER = "gb300-qwen8b-mixed-output-reference"
ARMS = ["baseline", "routerOnly"]
TRIAL_FILES = TRIAL | {"model-inputs.sha256"}


def verify(capture: Path, stage: Path, output: Path, checker: Path, job_id: str, *, mixed: bool = False) -> dict:
    plan, plan_sha = load_plan(capture / "plan.json")
    trial = [line.split(maxsplit=1) for line in (capture / "trial.sha256").read_text().splitlines()]
    weights = [line.split(maxsplit=1) for line in (capture / "model-inputs.sha256").read_text().splitlines()]
    model = {name: checksum for checksum, name in weights}
    if (plan_sha != digest(stage / "plan.json") or plan["model"] != QWEN8B_MODEL or plan["earlyReceiveReference"] is not True
            or plan.get("decodeGraphMixedWorkload", False) is not mixed
            or plan["earlyReceiveSourcePlanSha256"] != SOURCE_PLAN or plan["modelConfigSha256"] != QWEN8B_METADATA["config.json"]
            or digest(capture / "inputs.sha256") != digest(stage / "inputs.sha256")
            or len(trial) != len(TRIAL_FILES) or {name for _, name in trial} != TRIAL_FILES
            or any(digest(capture / name) != checksum for checksum, name in trial)
            or len(weights) != len(model) or model.keys() != QWEN8B_METADATA.keys() | QWEN8B_WEIGHTS
            or any(model[name] != checksum for name, checksum in QWEN8B_METADATA.items())
            or any(not SHA256.fullmatch(checksum) for checksum in model.values())
            or any(row["arrivalUs"] != i * REFERENCE_INTERVAL_US for i, row in enumerate(plan["requests"]))):
        raise ValueError("the Qwen3-8B checkpoint or isolated offer plan differs from the sealed reference stage")
    arms = capture / "arms"
    alloc = json.loads((arms / "allocation.json").read_bytes())
    hashes = [line.split()[0] for line in (capture / "input-sha256.txt").read_text().splitlines()]
    with (capture / "gpus.csv").open() as stream:
        cards = list(csv.DictReader(stream, skipinitialspace=True))
    if (alloc["slurmJobId"] != job_id or alloc["cudaVisibleDevices"] != "0,1" or alloc["vllm"] != "0.34.0"
            or alloc["modelConfigSha256"] != model["config.json"] or alloc["order"] != ARMS
            or (alloc["usedGpuCount"], alloc["allocatedGpuCount"]) != (2, 4)
            or len(cards) != 4 or len({card["uuid"] for card in cards if "GB300" in card["name"]}) != 4
            or hashes != [*(plan["runtimeInputSha256"][name] for name in ("image", "frontendWheel", "runtimeWheel")),
                          plan["earlyReceiveCoreSha256"]] or any("Probe" in key for key in alloc)):
        raise ValueError("the reference run did not use the sealed stock P512/D512 GB300 launch")

    inputs = [arms / arm / "capture.json" for arm in ARMS]
    observed = [json.loads(path.read_bytes())["outcomes"] for path in inputs]
    offers = plan["requests"]
    deadlines = [row["arrivalUs"] for row in offers[1:]] + [plan["windowUs"]]
    completed = [sum(row["status"] == "completed" for row in outcomes) for outcomes in observed]
    isolation = [sum(row["terminalUs"] <= deadline for row, deadline in zip(outcomes, deadlines, strict=True))
                 for outcomes in observed]
    for outcomes in observed:
        for row in outcomes:
            if row["status"] == "completed" and (len(row["tokenIds"]) != row["emittedTokens"]
                    or sha256(json_bytes(row["tokenIds"])) != row["tokenSha256"]):
                raise ValueError("observed Qwen3-8B tokens do not match their captured digest")
    references = [{"offerId": offer["id"], "promptSha256": sha256(json_bytes(offer["prompt"])),
                   "expectedTokenSha256": row.get("tokenSha256"), "tokenIds": row.get("tokenIds")}
                  for offer, row in zip(offers, observed[0], strict=True)]
    reference_plan = {**plan, "requests": [{**offer, "expectedTokenSha256": ref["expectedTokenSha256"]}
                                           for offer, ref in zip(offers, references, strict=True)]}
    args = SimpleNamespace(captures=inputs, checker=checker, output=output)
    check = compare(args, reference_plan, plan_sha, arms / "launch-receipt.json", calibration_only=True)
    if mixed:
        for arm in ARMS:
            runtime = json.loads((arms / arm / "runtime.json").read_bytes())
            workers = runtime["workerArgvByRole"]
            if (runtime.get("earlyReceiveEnabled") is not False or workers.keys() != {"prefill", "decode"}
                    or any(argv.count("--enforce-eager") != 1 or argv.count("--max-model-len") != 1
                           or [value for flag, value in zip(argv, argv[1:]) if flag == "--max-model-len"]
                           != [str(SERVICE_CONTEXT_TOKENS)]
                           or "--compilation-config" in argv for argv in workers.values())):
                raise ValueError("the mixed reference requires eager prefill and decode at the stock context limit")
    mismatches = [first["id"] for first, second in zip(*observed, strict=True)
                  if first["status"] == second["status"] == "completed" and first["tokenIds"] != second["tokenIds"]]
    if check["arms"]["routerOnly"]["qualityMismatches"] != len(mismatches):
        raise ValueError("Lean and raw token comparison disagree on the stock reference")
    qualified = completed == isolation == [len(offers)] * 2 and not mismatches
    return {"schemaVersion": 1, "kind": KIND, "slurmJobId": job_id, "planSha256": plan_sha, "model": plan["model"],
            "status": "qualified" if qualified else "inconclusive", "referenceOffers": len(offers),
            "completedByArm": completed, "isolatedByArm": isolation, "mismatchedOfferIds": mismatches,
            "captureSha256": check["captureSha256"], "modelInputsSha256": digest(capture / "model-inputs.sha256"),
            "modelFileDigests": model, "lean": check["leanVerdict"], "references": references if qualified else [],
            **({"decodeGraphMixedWorkload": True, "eagerContextTokens": SERVICE_CONTEXT_TOKENS} if mixed else {})}


def collect_cohort(state: Path, *, mixed: bool) -> None:
    namespace = MIXED_TRACKER if mixed else KIND
    tracker = state / (namespace + ".json")
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not identifier.isascii() or not identifier.isdecimal():
        raise ValueError("invalid tracked Qwen3-8B reference job")
    target = state / namespace / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] != "pending":
            return
        stage = Path(job["staging"])
        if digest(stage / "inputs.sha256") != job["inputsManifestSha256"] or digest(stage / "plan.json") != job["planSha256"]:
            raise ValueError("the tracked Qwen3-8B stage changed")
        raw = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                             capture_output=True, check=True, text=True, timeout=90).stdout
        rows = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
        if len(rows) != 1:
            return
        _, status, code, node = rows[0]
        status = status.split()[0].rstrip("+")
        job.update(state=status, node=node, exitCode=code, updatedAt=now())
        if status in TERMINAL and (status, code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (status, code) != ("COMPLETED", "0:0"):
            return
        captures = target / "captures"
        with TemporaryDirectory(dir=target) as folder:
            temp = Path(folder)
            if not captures.exists():
                archive = temp / "raw.tar.gz"
                with archive.open("wb") as stream:
                    subprocess.run([*SSH, f"cd {RUNTIME}/codesign-{identifier} && sha256sum --strict -c trial.sha256 >/dev/null "
                                    "&& tar -czf - trial.sha256 plan.json inputs.sha256 input-sha256.txt gpus.csv model-inputs.sha256 arms"],
                                   stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
                with tarfile.open(archive) as bundle:
                    bundle.extractall(temp / "captures", filter="data")
                (temp / "captures").rename(captures)
            checked = temp / "checked"
            try:
                result = verify(captures, stage, checked, ROOT / ".lake/build/bin/dyno-lean", identifier, mixed=mixed)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=now())
            else:
                write_json(checked / "results.json", result)
                checked.rename(target / "checked")
                saved = target / "checked/results.json"
                job.update(collection="checked", updatedAt=now(), result=str(saved), resultSha256=digest(saved))
            write_json(tracker, job)


def collect(state: Path) -> None:
    collect_cohort(state, mixed=False)
    collect_cohort(state, mixed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--mixed", action="store_true", help="collect only the mixed-context reference")
    args = parser.parse_args()
    if args.mixed:
        collect_cohort(args.state, mixed=True)
    else:
        collect(args.state)
