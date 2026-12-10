"""Monitor and archive the two sealed GB300 cohort-readiness observation runs."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from time import sleep

from dynosim.capture import sha256
from .campaign_loop import DEFAULT_STATE, now, write_json
from .check_cohort_readiness import check_allocation, check_pair, p95, read
from .collect_conditional_length_holdout import RUNTIME, TERMINAL
from .vllm_cohort_readiness_lite import FORMAT as LITE_FORMAT, PATH_FORMAT


NAME = "gb300-cohort-readiness-observe"
PATH_NAME = "gb300-cohort-first-token-path"
TRACKER = DEFAULT_STATE / f"{NAME}.json"
ORDERS = ("abba", "baab")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ProxyCommand=/usr/bin/false", "lyris-campaign")
TRIAL_FILES = ("plan.json", "inputs.sha256", "input-sha256.txt", "gpus.csv", "model-inputs.sha256",
               "arms/allocation.json", "arms/launch-receipt.json")
MAX_ARCHIVE_BYTES = 256 * 1024 * 1024


def digest(path):
    return sha256(path.read_bytes())


def slurm_status(job, run):
    fields = "JobIDRaw,State%40,ExitCode,NodeList,Account,Partition"
    response = subprocess.run([*SSH, f"sacct -X -j {job} -n -P -o {fields}"], capture_output=True,
                              text=True, check=True, timeout=60).stdout
    rows = [row.split("|") for row in response.splitlines() if row.startswith(f"{job}|")]
    if not rows:
        return {"slurmState": "UNKNOWN"}
    row, = rows
    _, status, code, node, account, partition = row
    if run.get("account", account) != account or run.get("partition", partition) != partition:
        raise ValueError("Slurm account or partition differs from the tracked submission")
    return {"slurmState": status.split()[0].rstrip("+"), "exitCode": code,
            "node": node, "account": account, "partition": partition}


def extract_archive(archive, captures):
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = [item.name for item in members]
        allowed = {*TRIAL_FILES, "trial.sha256"}
        if (len(set(names)) != len(names) or not allowed <= set(names)
                or sum(item.size for item in members) > MAX_ARCHIVE_BYTES
                or any((not item.isfile() and not item.isdir()) or Path(item.name).is_absolute()
                       or ".." in Path(item.name).parts
                       or (item.name not in allowed and Path(item.name).parts[:1] != ("arms",)) for item in members)):
            raise ValueError("remote trial archive contains unexpected, duplicate, or oversized entries")
        bundle.extractall(captures, members=members, filter="data")


def fetch(remote, root):
    captures = root / "captures"
    if captures.is_dir():
        return captures
    files = " ".join(shlex.quote(name) for name in ("trial.sha256", *TRIAL_FILES[:5], "arms"))
    with TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary)
        archive = folder / "capture.tar.gz"
        command = (f"cd {shlex.quote(remote)} || exit 42\n"
                   "sha256sum --strict --quiet -c trial.sha256 || exit 42\n"
                   f"tar -czf - {files}")
        with archive.open("xb") as stream:
            copied = subprocess.run([*SSH, command], stdout=stream, stderr=subprocess.PIPE, timeout=240)
        if copied.returncode == 42:
            raise ValueError("the remote completed job lacks a valid sealed trial manifest")
        copied.check_returncode()
        collected = folder / "captures"
        extract_archive(archive, collected)
        collected.rename(captures)
    return captures


def check_remote_seals(captures, stage):
    manifest = [line.split(maxsplit=1) for line in (captures / "trial.sha256").read_text().splitlines()]
    if (len(manifest) != len(TRIAL_FILES) or {name for _, name in manifest} != set(TRIAL_FILES)
            or any(digest(captures / name) != expected for expected, name in manifest)):
        raise ValueError("the copied trial archive does not match the remote manifest")
    if digest(captures / "model-inputs.sha256") != digest(stage / "model-inputs-expected.sha256"):
        raise ValueError("the loaded Qwen3-8B checkpoint differs from the sealed stock reference")
    runtime = [line.split()[0] for line in (stage / "runtime-inputs.sha256").read_text().splitlines()]
    observed = [line.split()[0] for line in (captures / "input-sha256.txt").read_text().splitlines()]
    if len(runtime) != 3 or observed[:3] != runtime:
        raise ValueError("the loaded engine image and wheel digests differ from the staged runtime")


def collect_one(directory, stage, sequence, run):
    job = str(run["jobId"])
    remote = run["remoteRoot"]
    stage_digest = digest(stage / "inputs.sha256")
    plan_digest = digest(stage / "plan.json")
    if (not re.fullmatch(r"[0-9]+", job) or remote != f"{RUNTIME}/codesign-{job}"
            or run.get("inputsManifestSha256", stage_digest) != stage_digest
            or run.get("planSha256", plan_digest) != plan_digest):
        raise ValueError("tracked job coordinates differ from the sealed observation stage")
    root = directory / sequence / job
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    status_path, evidence = root / "status.json", root / "checked.json"
    if status_path.exists():
        old = read(status_path)
        if old["inputsManifestSha256"] != stage_digest or old["planSha256"] != plan_digest:
            raise ValueError("the retained run status names a different stage or plan")
        if old["collection"] == "checked":
            if not evidence.is_file() or digest(evidence) != old["evidenceSha256"]:
                raise ValueError("the retained checked readiness evidence changed")
            return old, read(evidence)
        if old["collection"] in {"job_failed", "check_failed"}:
            return old, None
    status = {"jobId": job, "updatedAt": now(), "collection": "pending", "slurmState": "UNKNOWN",
              "inputsManifestSha256": stage_digest, "planSha256": plan_digest}
    try:
        status.update(slurm_status(job, run))
        slurm = status["slurmState"]
        if slurm == "COMPLETED" and status["exitCode"] == "0:0":
            captures = fetch(remote, root)
            try:
                check_remote_seals(captures, stage)
                result = check_allocation(captures, stage)
            except FileNotFoundError as error:
                raise ValueError("the completed trial archive lacks a required capture file") from error
            if result["allocation"]["slurmJobId"] != job:
                raise ValueError("allocation in the checked evidence belongs to a different Slurm job")
            write_json(evidence, result)
            status.update(collection="checked", evidence=str(evidence), evidenceSha256=digest(evidence))
        elif slurm in TERMINAL:
            status.update(collection="job_failed", reason=f"Slurm ended {slurm} with exit code {status['exitCode']}")
    except (ValueError, KeyError, TypeError, tarfile.TarError) as error:
        status.update(collection="check_failed", reason=str(error))
    except subprocess.CalledProcessError as error:
        # SSH exit 255 is recoverable after the user's ControlMaster returns.
        if error.returncode == 255:
            status["lastError"] = "SSH connection unavailable"
        else:
            status.update(collection="check_failed", reason=f"collection/check command exited {error.returncode}")
    except (OSError, subprocess.TimeoutExpired) as error:
        status["lastError"] = type(error).__name__
    write_json(status_path, status)
    return status, read(evidence) if status["collection"] == "checked" else None


def compact_pair(pair):
    arms = [result["issueTrace"] for allocation in pair["allocations"]
            for result in allocation["comparison"].values() if result["probeOn"]]
    evidence = [row for arm in arms for row in arm["observations"].values()]
    trace_format = pair.get("traceFormat")
    lite = trace_format in (LITE_FORMAT, PATH_FORMAT)
    fields = (("eligibilityToFirstIssueUs",) if lite else
              ("receiptToPromotionUs", "promotionToEligibilityUs", "eligibilityToFirstIssueUs", "receiptToFirstIssueUs"))
    populations = {"all": evidence, "short": [row for row in evidence if row["promptTokens"] + 8 <= 272],
                   "long": [row for row in evidence if row["promptTokens"] + 8 > 272]}
    timing = {name: {"offers": len(rows), "p95Us": {key: p95([row[key] for row in rows]) for key in fields}}
              for name, rows in populations.items()}
    return {key: pair[key] for key in ("status", "gainScored", "sameSettingDeltas", "probeOnMinusOff")} | {
        "instrumentedArms": len(arms), "coveredOfferAttempts": len(evidence), "timing": timing,
        **({"traceFormat": trace_format, "clientCohorts": pair["clientCohorts"]} if lite else {}),
        **({"firstTokenPath": [arm["firstTokenPath"]["intervals"] for arm in arms]} if trace_format == PATH_FORMAT else {})}


def collect(path):
    directory = path.parent / path.stem
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (directory / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tracker = read(path)
        if tracker["kind"] != "gb300-cohort-readiness-observation" or tracker.get("cluster", "lyris-campaign") != "lyris-campaign":
            raise ValueError("not a tracked GB300 cohort-readiness observation")
        stage = Path(tracker["stage"])
        jobs, results = {}, {}
        for sequence in ORDERS:
            run = tracker["runs"].get(sequence)
            if run is None:
                jobs[sequence] = {"collection": "awaiting_submission"}
                continue
            jobs[sequence], results[sequence] = collect_one(directory, stage / sequence, sequence, run)
        status = {"kind": "gb300-cohort-readiness-status", "schemaVersion": 1,
                  "updatedAt": now(), "jobs": jobs, "collection": "pending"}
        phases = {job["collection"] for job in jobs.values()}
        if phases == {"checked"}:
            pair_id = "-".join(jobs[sequence]["jobId"] for sequence in ORDERS)
            target = directory / "paired" / pair_id
            target.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                pair = check_pair(*(results[sequence] for sequence in ORDERS))
            except (ValueError, KeyError, TypeError) as error:
                status.update(collection="check_failed", reason=str(error))
                write_json(target / "error.json", {"message": str(error)})
            else:
                evidence = target / "results.json"
                write_json(evidence, pair)
                status.update(collection="checked", pair=compact_pair(pair) | {
                    "evidence": str(evidence), "evidenceSha256": digest(evidence)})
        elif "check_failed" in phases or "job_failed" in phases:
            status["collection"] = "check_failed" if "check_failed" in phases else "job_failed"
        write_json(path.with_name(f"{path.stem}-status.json"), status)
        return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", type=Path, default=TRACKER)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    while True:
        status = collect(args.tracker)
        print(json.dumps({key: status[key] for key in ("collection", "jobs")}, sort_keys=True), flush=True)
        if status["collection"] != "pending" or not args.watch:
            return int(status["collection"] in {"job_failed", "check_failed"})
        sleep(25)


if __name__ == "__main__":
    raise SystemExit(main())
