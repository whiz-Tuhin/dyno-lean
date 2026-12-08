"""Collect the content-free, image- and protocol-bound Hecate serving receipt."""

from __future__ import annotations

import argparse
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import shlex
import subprocess

from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json


EXPERIMENT = "vera-rubin-agentx-serving"
TRACKER = EXPERIMENT + ".json"
STAGE = ROOT / "experiments/ops/vera-rubin/agentx-qualification"
SEALED_TRACKER = STAGE / "hecate-serving-tracker.json"
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "-o", "ProxyCommand=/usr/bin/false", "hecate")
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY",
            "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
PHASES = {"input-verification", "engine-start", "client-install", "quality", "native-replay", "qualification-verification", "checked"}
COLLECTED = {"checked", "gate_failed", "check_failed", "job_failed"}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def query(command: str) -> str:
    return subprocess.run([*SSH, command], check=True, text=True, capture_output=True, timeout=45).stdout


def verify(result: dict, hashes: list[str], sealed: dict, passed: bool) -> None:
    manifest = STAGE / "inputs.sha256"
    if digest(manifest) != sealed["inputsSha256"] or digest(STAGE / "protocol.json") != sealed["protocolSha256"]:
        raise ValueError("local qualification input manifest changed")
    for row in manifest.read_text().splitlines():
        expected, path = row.split(maxsplit=1)
        path = Path(path)
        if path.parts[0] != "runner" and digest(STAGE / path) != expected:
            raise ValueError(f"local sealed serving input differs: {path}")
    spec = json.loads((STAGE / "protocol.json").read_bytes())
    replay, quality = result["replay"], result["qualitySmoke"]
    metrics = [replay[key] for key in ("inputTokensMinimum", "completionTokensAverage", "ttftP90Ms")]
    if any(not math.isfinite(value) for value in metrics):
        raise ValueError("non-finite native metric")
    replay_passed = (spec["agentx"]["minimumCompleted"] <= replay["requests"] <= spec["agentx"]["requestCap"]
                     and replay["errors"] == replay["contextOverflows"] == 0 and all(value > 0 for value in metrics))
    quality_bounds = (quality["gsm8kTotal"] == len(spec["quality"]["positions"])
                      and quality["naturalTotal"] == len(spec["quality"]["natural"])
                      and 0 <= quality["gsm8kCorrect"] <= quality["gsm8kTotal"]
                      and 0 <= quality["naturalCorrect"] <= quality["naturalTotal"])
    quality_threshold = (quality["gsm8kCorrect"] >= spec["quality"]["minimumCorrect"]
                         and quality["naturalCorrect"] == quality["naturalTotal"])
    if (result["kind"] != "vera-rubin-agentx-serving-qualification" or result["model"] != spec["model"]
            or result["slurmJobId"] != sealed["jobId"] or result["imageSha256"] != sealed["imageSha256"]
            or result["protocolSha256"] != sealed["protocolSha256"] or result["gpuCount"] != 4
            or result["submissionValid"] is not False or result["verified"] is not passed
            or result["nativeProfileSha256"] != hashes[0] or result["qualityEvidenceSha256"] != hashes[1]
            or quality["parquetSha256"] != spec["quality"]["parquetSha256"] or not quality_bounds
            or not replay["usedServerTokenCounts"] or replay["passed"] is not replay_passed
            or (quality["passed"] and not quality_threshold)
            or passed != (replay["passed"] and quality["passed"])):
        raise ValueError("the collected receipt does not match the sealed serving qualification")


def collect(state: Path) -> None:
    state = state.resolve()
    tracker = state / TRACKER
    if not tracker.is_file():
        return
    sealed = json.loads(SEALED_TRACKER.read_bytes())
    job, stage = sealed["jobId"], shlex.quote(sealed["stage"])
    folder = f"job-{job}"
    directory = state / EXPERIMENT / job
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        current = json.loads(tracker.read_bytes())
        if any(current.get(key) != value for key, value in sealed.items()):
            raise ValueError("the tracker differs from the exact serving launch")
        if current.get("collection") in COLLECTED:
            return
        fields = "JobIDRaw,State,ExitCode,NodeList,ElapsedRaw,Account,Partition,ReqTRES"
        status = query(
            f"cd {stage} && test $(cat slurm-job.txt) = {job} && "
            f"printf '%s  inputs.sha256\\n' {sealed['inputsSha256']} | sha256sum -c >/dev/null && "
            "sha256sum -c --quiet inputs.sha256 && "
            f"sacct -X -j {job} -n -P -o {fields} && "
            f"if test -f {folder}/phase.txt; then head -c 64 {folder}/phase.txt; fi"
        ).splitlines()
        rows = [line.split("|") for line in status if line.startswith(job + "|")]
        if len(rows) != 1:
            return
        _, slurm, code, node, elapsed, account, partition, resources = rows[0]
        if (account != sealed["account"] or partition != sealed["partition"]
                or not {"cpu=24", "node=1"}.issubset(resources.split(","))):
            raise ValueError("reported Slurm allocation differs from the one-tray qualification")
        slurm = slurm.split()[0].rstrip("+")
        phase = next((line for line in status if line in PHASES), None)
        current.update(state=slurm, exitCode=code, node=node, phase=phase, elapsedSeconds=int(elapsed),
                       requestTRES=resources, updatedAt=now())
        write_json(tracker, current)
        if slurm not in TERMINAL:
            return
        passed = (slurm, code) == ("COMPLETED", "0:0")
        if not passed and (slurm, code) != ("FAILED", "65:0"):
            current.update(collection="job_failed", updatedAt=now())
            write_json(tracker, current)
            return
        try:
            raw = query(
                f"cd {stage}/{folder} && sha256sum native/profile_export_aiperf.json quality-private.json && "
                "head -c 8192 checked.json"
            ).splitlines()
            hashes = [entry.split()[0] for entry in raw[:2]]
            if len(hashes) != 2 or not all(re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
                raise ValueError("missing remote content hashes")
            result = json.loads("\n".join(raw[2:]))
            verify(result, hashes, sealed, passed)
        except (OSError, KeyError, TypeError, ValueError) as error:
            write_json(directory / "error.json", {"message": str(error)})
            current.update(collection="check_failed", updatedAt=now())
            write_json(tracker, current)
            return
        checked = directory / "checked"
        checked.mkdir(exist_ok=True)
        receipt = checked / "results.json"
        write_json(receipt, {**sealed, **result})
        current.update(collection="checked" if passed else "gate_failed", replay=result["replay"],
                       qualitySmoke=result["qualitySmoke"], resultSha256=digest(receipt), updatedAt=now())
        write_json(tracker, current)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state)
