"""Collect the guarded short-load build and independently check its sealed ARM64 artifact identities."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess

from dynosim.capture import sha256
from .campaign_loop import now, write_json
from .collect_conditional_length_holdout import RUNTIME, SSH, TERMINAL

TRACKER = "gb300-conditional-short-load-build"
MANIFEST = "709db5d1fd56f05c7946206c62c496020db16c5059232aa7ce37bfcf9450c737"


def verify(raw, job, file_hashes):
    result = json.loads(raw)
    stage = Path(job["staging"])
    hashes = {name: sha256((stage / name).read_bytes()) for name in
              ("lean.json", "short-load-replay.json", "source.tar.gz", "inputs.sha256")}
    oracle = json.loads((stage / "short-load-replay.json").read_bytes())
    prior = json.loads((stage / "prior-build.json").read_bytes())
    expected = {"kind": "conditional-short-load-arm64-build-and-recipe", "slurmJobId": job["jobId"],
                "policyReadbacks": {"static": {"policy": "experimental_short_prompt", "decode_busy_threshold": 0.25},
                                    "load": {"policy": "experimental_short_prefill_load", "prefill_busy_threshold": 0.05,
                                             "decode_busy_threshold": 0.25}},
                "defaultPolicy": "isl_bounding", "defaultConditionalEnabled": False,
                "newServingJobSubmitted": False, "workerRoleBudgets": {"prefill": 512, "decode": 512},
                "basePatchSha256": prior["sourcePatchSha256"], "sourcePatchSha256": oracle["sha256"]["conditional-short-prefill-load.patch"],
                "buildPacketSha256": hashes["inputs.sha256"], "cpuReplaySha256": hashes["short-load-replay.json"],
                "leanOracleOutputSha256": hashes["lean.json"], "sourceTreeSha256": hashes["source.tar.gz"]}
    expected.update({k: prior[k] for k in ("requestsSha256", "leanWorkloadSha256", "servingImageSha256", "modelConfigSha256")})
    if (expected["buildPacketSha256"] != MANIFEST or any(result.get(k) != v for k, v in expected.items())
            or sha256(raw) != file_hashes["same-wheel-recipe.json"]):
        raise ValueError("ARM64 receipt differs from checked policy, build packet or actual file")
    for key, filename in (("frontendWheelSha256", "ai_dynamo-1.8.0-py3-none-any.whl"),
                          ("runtimeWheelSha256", "ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl")):
        if result[key] != file_hashes[filename] or result[key] == prior[key]:
            raise ValueError("compiled wheel digest differs or matches older static-only artifact")
    if result["nativeCoreSha256"] == prior["nativeCoreSha256"]:
        raise ValueError("imported native code is the older static-only artifact")
    return result


def collect(state: Path):
    tracker = state / (TRACKER + ".json")
    if not tracker.is_file():
        return
    directory = state / TRACKER
    directory.mkdir(exist_ok=True)
    with (directory / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        identifier = job["jobId"]
        if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdecimal() or job["inputsManifestSha256"] != MANIFEST:
            raise ValueError("invalid tracked build allocation")
        if job["collection"] in ("checked", "job_failed"):
            return
        status = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,Elapsed"],
                                capture_output=True, text=True, check=True, timeout=100)
        rows = [line.split("|") for line in status.stdout.splitlines() if line.startswith(identifier + "|")]
        if len(rows) != 1:
            return
        _, slurm, code, node, elapsed = rows[0]
        slurm = slurm.split()[0].rstrip("+")
        job.update(state=slurm, node=node, elapsed=elapsed, exitCode=code, updatedAt=now())
        if slurm in TERMINAL and (slurm, code) != ("COMPLETED", "0:0"):
            job["collection"] = "job_failed"
        write_json(tracker, job)
        if (slurm, code) != ("COMPLETED", "0:0"):
            return
        checked = directory / identifier
        checked.mkdir(exist_ok=True)
        remote = f"{RUNTIME}/work/build-{identifier}/artifacts"
        cmd = f"set -e; cd {remote}; sha256sum same-wheel-recipe.json *.whl; cat same-wheel-recipe.json"
        output = subprocess.run([*SSH, cmd], capture_output=True, check=True, timeout=140).stdout
        first, remainder = output.split(b"{", 1)
        hashes = {name: digest for digest, name in (line.split() for line in first.decode().splitlines())}
        raw = b"{" + remainder
        result = verify(raw, job, hashes)
        (checked / "same-wheel-recipe.json").write_bytes(raw)
        write_json(checked / "remote-artifact-digests.json", hashes)
        job.update(collection="checked", result=str((checked / "same-wheel-recipe.json").resolve()),
                   resultSha256=sha256(raw), updatedAt=now())
        job.update({k: result[k] for k in ("nativeCoreSha256", "frontendWheelSha256", "runtimeWheelSha256")})
        write_json(tracker, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    collect(parser.parse_args().state)
