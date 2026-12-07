"""Schedule the configured fixed-offer live Mocker queue under the campaign lock."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys


JOB_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
ROOT = Path(__file__).resolve().parents[1]
PROFILE = ("workers", "pairs", "concurrency", "requests", "warmup", "prompt_tokens", "shared_tokens",
           "router_temperature", "ttft_slo_ms", "e2e_slo_ms", "frontend_cpus", "worker_cpus", "client_cpus",
           "block_size", "output_tokens", "token_min", "token_max", "dynamo_log")


def read(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def control_status(state: Path, config: dict, job: dict) -> str:
    if not job.get("candidate"):
        return "Ready"
    control = job["control"]
    if not JOB_ID.fullmatch(control):
        raise ValueError("invalid serving control ID")
    receipt = read(state / "serving" / control / "results.json")
    if not receipt:
        return "Awaiting calibration"
    profile = {**config["profile"], **job.get("profile", {})}
    arms = [pair[arm] for pair in receipt["pairs"] for arm in ("baseline", "candidate")]
    if not (
        receipt.get("kind") == "dynamo-cpu-mocker-http-aa"
        and receipt["config"]["offered_rps"] == job["rate"]
        and receipt["config"]["dynamo_revision"] == config["revision"]
        and len(receipt["pairs"]) == profile["pairs"]
        and all(receipt["config"][field] == profile[field] for field in PROFILE)
        and all(arm["nativeSha256"] == config["baselineSha256"]
                and arm.get("leanVerdict", {}).get("status") == "accepted" for arm in arms)
    ):
        return "Held for a matched calibration"
    if any(arm["offeredLoad"]["dispatchDelayP99Ms"] > profile["ttft_slo_ms"] / 10 for arm in arms):
        return "Held for client dispatch delay"
    return "Ready"


def next_job(state: Path) -> tuple[dict, dict, Path] | None:
    config = read(state / "serving.json")
    for job in config.get("jobs", []):
        name = job["id"]
        if not JOB_ID.fullmatch(name):
            raise ValueError("invalid serving experiment ID")
        if job.get("manual"):
            continue
        directory = state / "serving" / name
        if any((directory / file).exists() for file in ("results.json", "running", "error.json")):
            continue
        if control_status(state, config, job) == "Ready":
            return config, job, directory
    return None


def run(config: dict, job: dict, directory: Path) -> None:
    profile = {**config["profile"], **job.get("profile", {})}
    options = [arg for field in PROFILE if profile[field] is not None
               for arg in ("--" + field.replace("_", "-"), str(profile[field]))]
    arguments = [sys.executable, "-B", "-m", "experiments.live_http_ab", *config["commonArgs"], *options,
                 "--baseline-sha256", config["baselineSha256"],
                 "--dynamo-revision", config["revision"], "--output", directory / "benchmark",
                 "--offered-rps", str(job["rate"]), "--lean", ROOT / ".lake/build/bin/dyno-lean"]
    if job.get("candidate"):
        arguments.extend(["--candidate", job["candidate"]])
    else:
        arguments.append("--aa")
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "running"
    marker.touch(exist_ok=False)
    try:
        with (directory / "runner.log").open("w") as log:
            subprocess.run(arguments, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1200)
        (directory / "benchmark" / "results.json").replace(directory / "results.json")
    except (OSError, subprocess.SubprocessError) as error:
        (directory / "error.json").write_text(json.dumps({"kind": type(error).__name__}) + "\n")
        raise
    finally:
        marker.unlink()
