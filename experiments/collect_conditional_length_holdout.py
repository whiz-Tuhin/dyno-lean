"""Collect durable single-allocation holdout ledgers and the paired A/A drift gate when available."""

import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from dynosim.capture import sha256
from .campaign_loop import ROOT, now, write_json
from .check_conditional_length_holdout import check_job, combined, routes_diverged
from .gb300_handoff_metrics import SHORT_LOAD_EXPERIMENT

PREFIX = "gb300-conditional-length-"
RUNTIME = "/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-transfer-e78fed08-6019ef"
TERMINAL = {"COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "PREEMPTED", "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
SSH = ["ssh", "-o", "BatchMode=yes", "lyris-campaign"]


def collect_order(state: Path, sequence: str, prefix: str = PREFIX) -> dict | None:
    tracker = state / f"{prefix}{sequence}.json"
    if not tracker.is_file():
        return None
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdecimal() or job["sequence"] != sequence:
        raise ValueError("invalid tracked holdout allocation or sequence")
    target = state / (prefix + sequence) / identifier
    target.mkdir(parents=True, exist_ok=True)
    with (target / "monitor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        job = json.loads(tracker.read_bytes())
        if job["jobId"] != identifier or job["collection"] in ("job_failed", "check_failed"):
            return None
        stage = Path(job["staging"])
        if sha256((stage / "inputs.sha256").read_bytes()) != job["inputsManifestSha256"] or sha256((stage / "plan.json").read_bytes()) != job["planSha256"]:
            raise ValueError("local serving packet differs from the submission receipt")
        saved = target / "checked/results.json"
        if not saved.exists():
            status = subprocess.run([*SSH, f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList"],
                                    capture_output=True, text=True, check=True, timeout=100)
            rows = [line.split("|") for line in status.stdout.splitlines() if line.startswith(identifier + "|")]
            if len(rows) != 1:
                return None
            _, slurm, code, node = rows[0]
            slurm = slurm.split()[0].rstrip("+")
            job.update(state=slurm, exitCode=code, node=node, updatedAt=now())
            if slurm in TERMINAL and (slurm, code) != ("COMPLETED", "0:0"):
                job["collection"] = "job_failed"
            write_json(tracker, job)
            if (slurm, code) != ("COMPLETED", "0:0"):
                return None
            captures = target / "captures"
            with TemporaryDirectory(dir=target) as tempdir:
                temp = Path(tempdir)
                if not captures.is_dir():
                    archive = temp / "raw.tar.gz"
                    with archive.open("wb") as stream:
                        subprocess.run([*SSH, f"set -e; cd {RUNTIME}/codesign-{identifier}; "
                                        "sha256sum --strict -c trial.sha256 >/dev/null; "
                                        "tar -czf - trial.sha256 plan.json inputs.sha256 input-sha256.txt gpus.csv same-wheel-recipe.json arms"],
                                       stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
                    private = temp / "captures"
                    private.mkdir()
                    with tarfile.open(archive, "r:gz") as f:
                        f.extractall(private, filter="data")
                    private.rename(captures)
                try:
                    result = check_job(captures, stage, temp / "checked", ROOT / ".lake/build/bin/dyno-lean")
                    if result["slurmJobId"] != identifier:
                        raise ValueError("sealed capture belongs to a different job")
                    write_json(temp / "checked/results.json", result)
                except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
                    write_json(target / "error.json", {"message": str(exc)})
                    job.update(collection="check_failed", updatedAt=now())
                    write_json(tracker, job)
                    return None
                (temp / "checked").rename(saved.parent)
        raw = saved.read_bytes()
        row = json.loads(raw)
        if (row["slurmJobId"] != identifier or row["planSha256"] != job["planSha256"]
                or (row.get("experiment") == SHORT_LOAD_EXPERIMENT) != (prefix == SHORT_LOAD_EXPERIMENT + "-")):
            raise ValueError("retained holdout result belongs to another submission")
        if job["collection"] != "checked":
            divergent = routes_diverged(row)
            qualified = row["qualityClear"] and not row["routeQualificationErrors"]
            job.update(state="COMPLETED", collection="checked", completedArms=6, result=str(saved), resultSha256=sha256(raw),
                       signedAa=row["signedAa"], signedContrasts=row["signedContrasts"], qualityClear=row["qualityClear"],
                       routeQualificationErrors=row["routeQualificationErrors"], divergedBothComparisons=divergent,
                       aboveLocalAa=qualified and divergent and all(d > abs(row["signedAa"]) for d in row["signedContrasts"]), updatedAt=now())
            write_json(tracker, job)
        return row


def collect(state: Path) -> None:
    for prefix in (PREFIX, SHORT_LOAD_EXPERIMENT + "-"):
        abba, baab = (collect_order(state, seq, prefix) for seq in ("abba", "baab"))
        if abba and baab:
            result = combined(abba, baab)
            path = state / (prefix + "paired.json")
            if not path.exists() or json.loads(path.read_bytes()) != result:
                write_json(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=ROOT / ".lake/agent-campaign")
    collect(parser.parse_args().state)
