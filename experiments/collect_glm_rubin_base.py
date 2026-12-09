"""Collect the readback of the pinned Rubin GLM build container."""

import json
import re
import subprocess

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, sha256, ssh_command


TRACKER = "glm-rubin-private-image"
ALTERNATE_TRACKER = "glm-rubin-release-build-probe"


def collect(state=DEFAULT_STATE, *, name=TRACKER):
    tracker = state / f"{name}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", identifier) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("unexpected Rubin base image job identity")

    listing = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"],
        text=True, timeout=6)
    rows = [line.split("|") for line in listing.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, nodes, account, partition, allocation = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("Rubin base image job used an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, nodes=nodes, updatedAt=now())
    if slurm == "COMPLETED" or slurm in TERMINAL_FAILURES:
        remote = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-glm-rubin-base-{digest[:12]}"
        log = subprocess.check_output([*ssh_command(),
            f"file={remote}/slurm-{identifier}.log; if test -f \"$file\"; then tail -n 90 \"$file\"; fi"], timeout=6)
        evidence = state / name / identifier
        evidence.mkdir(parents=True, exist_ok=True, mode=0o700)
        (evidence / "base-image.log").write_bytes(log)
        complete = (allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0"
                    and all(part in log for part in (b"inputs.sha256: OK", b"base.sbatch: OK", b"git-lfs/"))
                    and (b"Cuda compilation tools" in log or b"Cuda compiler driver" in log))
        collection = "checked" if complete else "check_failed"
        if slurm != "COMPLETED" or exit_code != "0:0":
            collection = "job_failed"
        job.update(collection=collection, logSha256=sha256(log))
        if b"403 Forbidden" in log:
            job["failureReason"] = "base_image_registry_forbidden"
    write_json(tracker, job)
    return job
