"""Collect the actual ARM64 Dynamo frontend smoke and check its captured SSE locally."""

import argparse
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from tarfile import TarError, open as open_tar

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, ssh_command
from .qualify_glm_c640_frontend_wire import CASES


TRACKER = "glm-c640-frontend-arm64"
ACCOUNT = "coreai_mlperf_inference"
IMAGE = ("nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@"
         "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4")
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILES = ("inputs.sha256", "image.txt", "wire/capture.json", *(f"wire/{name}.sse" for name in CASES))


def verified_files(raw, job):
    try:
        with open_tar(fileobj=BytesIO(raw), mode="r:") as archive:
            members = archive.getmembers()
            if (len(members) != len(OUTPUT_FILES) or {m.name for m in members} != set(OUTPUT_FILES) or
                    any(not member.isfile() or not 0 < member.size <= 1_048_576 for member in members)):
                raise ValueError("ARM64 capture archive differs from the expected files")
            files = {name: archive.extractfile(name).read() for name in OUTPUT_FILES}
    except TarError as error:
        raise ValueError("could not read the ARM64 capture archive") from error
    capture = json.loads(files["wire/capture.json"])
    if (sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"] or
            files["image.txt"].decode().strip() != IMAGE or
            (capture["slurmJobId"], capture["architecture"]) != (job["jobId"], "aarch64")):
        raise ValueError("ARM64 capture identity does not match the submitted job")
    return files


def collect(state=DEFAULT_STATE):
    tracker = state / f"{TRACKER}.json"
    with (state / f"{TRACKER}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return json.loads(tracker.read_bytes())
        return collect_locked(state, tracker)


def collect_locked(state, tracker):
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputManifestSha256"]
    remote = f"/lustre/fsw/{ACCOUNT}/tkhare/research/dyno-lean-glm-frontend-wire-{digest[:12]}"
    identity = (job["cluster"], job["account"], job["partition"], job["remoteStage"], job["image"])
    if (identity != ("rhea", ACCOUNT, "backfill", remote, IMAGE) or
            not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
        raise ValueError("unexpected ARM64 frontend job identity")
    listing = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes,Elapsed"],
        text=True, timeout=5)
    rows = [line.split("|") for line in listing.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, node, account, partition, allocation, elapsed = rows[0]
    if (account, partition, allocation) != (ACCOUNT, "backfill", "1"):
        raise ValueError("the ARM64 smoke used an unexpected allocation")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, node=node, elapsed=elapsed, updatedAt=now())
    out = f"{remote}/job-{identifier}"
    local = state / TRACKER / identifier
    if slurm == "COMPLETED" and exit_code == "0:0":
        raw = subprocess.check_output([*ssh_command(), f"cd {out} && tar -cf - -- {' '.join(OUTPUT_FILES)}"], timeout=5)
        files = verified_files(raw, job)
        for name, content in files.items():
            path = local / name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.write_bytes(content)
        python = job["verifierPython"]
        if not Path(python).is_absolute():
            raise ValueError("the AgentX verifier requires its pinned absolute interpreter path")
        subprocess.run([python, "-B", "-m", "experiments.qualify_glm_c640_frontend_wire", "--verify-capture", str(local / "wire")],
                       cwd=ROOT, env={**os.environ, "PYTHONPATH": job["verifierPythonPath"]}, check=True, timeout=4)
        verdict = json.loads((local / "wire/result.json").read_bytes())
        verdict.update(image=IMAGE, inputManifestSha256=digest, slurmState=slurm, slurmExitCode=exit_code,
                       account=account, partition=partition, node=node, elapsed=elapsed)
        write_json(local / "result.json", verdict)
        job.update(collection="checked", resultSha256=sha256((local / "result.json").read_bytes()).hexdigest())
    elif slurm in TERMINAL_FAILURES or slurm == "COMPLETED":
        log = subprocess.check_output([*ssh_command(), f"tail -n 70 {remote}/slurm-{identifier}.log {out}/capture.log 2>/dev/null || true"],
                                      timeout=5)
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        (local / "failure.log").write_bytes(log)
        job.update(collection="job_failed", logSha256=sha256(log).hexdigest())
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    print(json.dumps(collect(parser.parse_args().state), sort_keys=True))
