"""Read the sealed native AgentX primer comparison from Hecate and check it."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_rubin_fixed_seed import TERMINAL


TRACKER = "vera-rubin-agentx-primer-budget"
LEAN = DEFAULT_STATE.parent / "build/bin/dyno-lean"
ACCOUNT_OPTIONS = {"coreai_comparch_aarwlt", "coreai_comparch_inferencex", "coreai_mlperf_inference"}


def collect(state=DEFAULT_STATE):
    tracker = state / f"{TRACKER}.json"
    if not tracker.is_file():
        return None
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return job
    job_id, digest = job["jobId"], job["inputsManifestSha256"]
    if (not re.fullmatch(r"[0-9]+", job_id) or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or job["cluster"] != "hecate" or job["account"] not in ACCOUNT_OPTIONS):
        raise ValueError("Unexpected AgentX primer job identity")
    stage = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-rubin-agentx-primer-budget-{digest[:12]}"
    ssh = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ProxyCommand=/usr/bin/false", "hecate")
    query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"
    listing = subprocess.check_output([*ssh, query], timeout=15, text=True)
    matches = [line.split("|") for line in listing.splitlines() if line.startswith(job_id + "|")]
    if len(matches) != 1:
        return job
    _, slurm, code, node, account, partition, nodes = matches[0]
    if (account, partition) != (job["account"], "backfill-xdr"):
        raise ValueError("AgentX crossover ran with an unexpected Slurm account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=code, node=node, updatedAt=now())
    if slurm == "RUNNING":
        phase_path = f"{stage}/job-{job_id}/phase.txt"
        phase = subprocess.check_output([*ssh, f"cat {phase_path} 2>/dev/null || true"], timeout=15, text=True).strip()
        if phase in {"control-before", "candidate", "control-after", "captured"}:
            job["phase"] = phase
    if slurm in TERMINAL:
        directory = state / TRACKER / job_id
        directory.mkdir(parents=True, exist_ok=True)
        if slurm != "COMPLETED" or code != "0:0":
            job["collection"] = "job_failed"
        else:
            if nodes != "1":
                raise ValueError("Completed AgentX crossover did not run on one node")
            remote = f"{stage}/job-{job_id}"
            seals = subprocess.check_output(
                [*ssh, f"cd {stage} && sha256sum inputs.sha256 && cat {remote}/results.sha256"],
                timeout=20, text=True,
            ).splitlines()
            if (len(seals) != 2 or seals[0] != f"{digest}  inputs.sha256"
                    or not re.fullmatch(r"[a-f0-9]{64}  comparison\.json", seals[1])):
                raise ValueError("AgentX crossover input or result manifest differs")
            raw = subprocess.check_output([*ssh, f"cat {remote}/comparison.json"], timeout=20)
            if len(raw) > 256 * 1024 or sha256(raw).hexdigest() != seals[1].split()[0]:
                raise ValueError("AgentX crossover result changed during collection")
            comparison = json.loads(raw)
            if comparison.get("slurmJobId") != job_id:
                raise ValueError("AgentX crossover result belongs to a different job")
            captured = directory / "comparison.json"
            captured.write_bytes(raw)
            run = subprocess.run([LEAN, "check-agentx-primer-budget", captured], capture_output=True,
                                 text=True, timeout=20)
            verdict = json.loads(run.stdout)
            if {"accepted": 0, "rejected": 1, "invalid_input": 2, "inconclusive": 3}.get(verdict.get("status")) != run.returncode:
                raise ValueError("Lean result did not agree with its exit status")
            output = directory / "result.json"
            write_json(output, {**comparison, "inputsManifestSha256": digest,
                                "comparisonSha256": sha256(raw).hexdigest(), "leanVerdict": verdict})
            job.update(collection={"accepted": "checked", "inconclusive": "inconclusive"}.get(verdict["status"], "check_failed"),
                       resultSha256=sha256(output.read_bytes()).hexdigest())
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2))
