"""Verify the matched native Rhea ARM64 OpenEngine sidecar build."""

import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, ssh_command


TRACKER = "glm-openengine-arm64"
ACCOUNT = "coreai_mlperf_inference"
IMAGE = "docker.io/library/rust:1.96.1-bookworm@sha256:809725748b728a8e1f8621a3c76e49fba8780c16d99ceda20abdb44d32665c30"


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
    remote = f"/lustre/fsw/{ACCOUNT}/tkhare/research/dyno-lean-{TRACKER}-{digest[:12]}"
    if (not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or (job["cluster"], job["account"], job["partition"], job["remoteStage"], job["image"])
            != ("rhea", ACCOUNT, "backfill", remote, IMAGE)):
        raise ValueError("unexpected OpenEngine ARM64 build identity")
    command = ssh_command()
    accounting = subprocess.check_output([*command,
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes,Elapsed"],
        text=True, timeout=5)
    rows = [row.split("|") for row in accounting.splitlines() if row.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, status, exit_code, node, account, partition, allocation, elapsed = rows[0]
    if (account, partition, allocation) != (ACCOUNT, "backfill", "1"):
        raise ValueError("OpenEngine ARM64 build used an unexpected allocation")
    status = status.split()[0].rstrip("+")
    job.update(state=status, exitCode=exit_code, node=node, elapsed=elapsed, updatedAt=now())
    output = f"{remote}/job-{identifier}"
    local = state / TRACKER / identifier
    if status == "COMPLETED" and exit_code == "0:0":
        manifest = subprocess.check_output([*command,
            f"set -eu; cd {output}/artifacts; sha256sum --strict --quiet -c binaries.sha256; "
            f"sha256sum {remote}/inputs.sha256; cat ../image.txt toolchain.txt binaries.sha256"],
            text=True, timeout=8).splitlines()
        if len(manifest) != 7 or manifest[0].split(maxsplit=1)[:1] != [digest] or manifest[1] != IMAGE:
            raise ValueError("OpenEngine build input or image differs from the sealed manifest")
        binaries = dict((name, checksum) for checksum, name in (row.split() for row in manifest[-2:]))
        if (set(binaries) != {"stock", "candidate"} or len(set(binaries.values())) != 2
                or any(not re.fullmatch(r"[0-9a-f]{64}", checksum) for checksum in binaries.values())
                or not manifest[2].startswith("rustc 1.96.1 ")):
            raise ValueError("OpenEngine ARM64 artifacts did not verify as a matched binary pair")
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        result = {"schemaVersion": 1, "kind": TRACKER, "status": "arm64_build_checked", "slurmJobId": identifier,
                  "inputManifestSha256": digest, "image": IMAGE, "node": node, "elapsed": elapsed,
                  "toolchain": manifest[2:5], "binariesSha256": binaries,
                  "scope": "Native ARM64 stock and candidate sidecar binaries from one build allocation"}
        write_json(local / "result.json", result)
        job.update(collection="checked", resultSha256=sha256((local / "result.json").read_bytes()).hexdigest())
    elif status in TERMINAL_FAILURES or status == "COMPLETED":
        raw = subprocess.check_output([*command,
            f"tail -n 70 {remote}/slurm-{identifier}.log {output}/build.log 2>/dev/null || true"], timeout=5)
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        (local / "failure.log").write_bytes(raw)
        job.update(collection="job_failed", logSha256=sha256(raw).hexdigest())
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args()
    print(json.dumps(collect(args.state), sort_keys=True))
