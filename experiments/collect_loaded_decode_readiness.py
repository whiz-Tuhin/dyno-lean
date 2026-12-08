"""Collect and check the already-submitted GB300 readiness experiment."""

import argparse
import fcntl
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from . import campaign_loop
from .check_loaded_decode_readiness import check_loaded
from .check_prefill_probe_crossover import check_crossover


TRACKER = "gb300-loaded-decode-readiness.json"
RESULTS = "gb300-loaded-decode-readiness"
CROSSOVER_RESULTS = "gb300-prefill-probe-crossover"
CROSSOVER_TRACKER = f"{CROSSOVER_RESULTS}.json"
TERMINAL = {"CANCELLED", "COMPLETED", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"}


def collect(state: Path, *, crossover: bool = False) -> None:
    tracker = state / (CROSSOVER_TRACKER if crossover else TRACKER)
    kind = CROSSOVER_RESULTS if crossover else RESULTS
    remote_prefix = "prefill-probe-crossover" if crossover else "readiness-loaded"
    verify = check_crossover if crossover else check_loaded
    job = campaign_loop.campaign_serving.read(tracker)
    if not job or job.get("collection") in ("checked", "readiness_incomplete", "check_failed", "job_failed"):
        return
    job_id = job.get("jobId")
    if not isinstance(job_id, str) or not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("the tracked Slurm ID must be numeric")
    remote = PurePosixPath(job["runtimeRoot"])
    if not remote.is_relative_to("/lustre/fsw") or ".." in remote.parts:
        raise ValueError("the capture root must use an absolute Lustre path")
    output = state / kind / job_id
    output.mkdir(parents=True, exist_ok=True)
    with (output / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = campaign_loop.campaign_serving.read(tracker)
        if job.get("jobId") != job_id or job.get("collection") in (
                "checked", "readiness_incomplete", "check_failed", "job_failed"):
            return
        ssh = ["ssh", "-o", "BatchMode=yes", "lyris-campaign"]
        status = subprocess.run(
            [*ssh, f"sacct -X -j {job_id} -n -P -o JobIDRaw,State,ExitCode"],
            capture_output=True, check=True, text=True, timeout=20,
        )
        for line in status.stdout.splitlines():
            recorded_id, slurm_state, exit_code = line.split("|", 2)
            if recorded_id == job_id:
                break
        else:
            raise ValueError(f"Slurm accounting has no allocation row for job {job_id}")
        slurm_state = slurm_state.split()[0].rstrip("+")
        job.update(state=slurm_state, updatedAt=campaign_loop.now())
        campaign_loop.write_json(tracker, job)
        if slurm_state not in TERMINAL:
            return
        if slurm_state != "COMPLETED" or exit_code != "0:0":
            job.update(collection="job_failed", exitCode=exit_code)
            campaign_loop.write_json(tracker, job)
            return
        checked = output / "checked"
        retained = campaign_loop.campaign_serving.read(checked / "results.json")
        if retained:
            if retained.get("slurmJobId") != job_id or retained.get("kind") != kind:
                raise ValueError("the retained receipt differs from the tracked GB300 job")
            job.update(collection="checked" if retained["readinessQualified"] else "readiness_incomplete",
                       completedArms=sum(len(phase["arms"]) for phase in retained["phases"].values()))
            campaign_loop.write_json(tracker, job)
            campaign_loop.write_showcase(state)
            return
        captures = output / "captures"
        with TemporaryDirectory(dir=output, prefix="collect-") as scratch:
            temp = Path(scratch)
            if not captures.is_dir():
                archive = temp / "captures.tar.gz"
                unpacked = temp / "unpacked"
                unpacked.mkdir()
                path = shlex.quote(str(remote / f"{remote_prefix}-{job_id}"))
                with archive.open("wb") as stream:
                    subprocess.run([*ssh, f"tar -czf - -C {path} ."], stdout=stream, stderr=subprocess.PIPE,
                                   check=True, timeout=90)
                try:
                    with tarfile.open(archive, "r:gz") as compressed:
                        compressed.extractall(unpacked, filter="data")
                except tarfile.TarError as error:
                    raise ValueError("the completed job archive could not be extracted") from error
                unpacked.rename(captures)
            try:
                result = verify(
                    captures, Path(job["staging"]), Path(job["source"]), temp / "checked",
                    campaign_loop.ROOT / ".lake/build/bin/dyno-lean",
                )
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                part = temp / "checked"
                if part.is_dir() and not (output / "partial-check").exists():
                    part.rename(output / "partial-check")
                campaign_loop.write_json(output / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=campaign_loop.now())
                campaign_loop.write_json(tracker, job)
                return
            (temp / "checked").rename(checked)
        job.update(collection="checked" if result["readinessQualified"] else "readiness_incomplete",
                   completedArms=sum(len(phase["arms"]) for phase in result["phases"].values()),
                   updatedAt=campaign_loop.now())
        campaign_loop.write_json(tracker, job)
        campaign_loop.write_showcase(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=campaign_loop.DEFAULT_STATE)
    parser.add_argument("--prefill-crossover", action="store_true", help="collect the stock versus buffered probe comparison")
    args = parser.parse_args()
    collect(args.state.resolve(), crossover=args.prefill_crossover)


if __name__ == "__main__":
    main()
