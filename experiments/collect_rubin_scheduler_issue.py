"""Collect the bounded Rhea scheduler diagnostic and independently replay completed phase checks."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_rubin_budget import SSH, TERMINAL

KIND = "vera-rubin-scheduler-issue"
MANIFEST = "bf4f6f1a3a24b803fb683fb4854ac5382087f1086b9bee735751a23c713ed53f"
REMOTE = "/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-rubin-dsv41/runs/rubin-scheduler-issue-bf4f6f1a3a24"
COMMON = ("inputs.sha256","diagnostic.json","workload.json","gpus.csv","image-check.txt","model-check.txt")
ARM = ("imports.json","offer.json","checked.json","schedule.json","gpu-uuids.txt","before.prom","after.prom",
       "serve.log","worker.log","frontend.log","probe_results.json")


def capture(output, identifier):
    if output.is_dir():
        return
    folder = f"job-{identifier}"
    names = [f"slurm-{identifier}.log", *(f"{folder}/{n}" for n in COMMON),
             *(f"{folder}/{a}/{n}" for a in ("off", "on") for n in ARM)]
    command = (f"set -e; cd {REMOTE}; set -- {shlex.join(names)}; "
               'for f do if test -f "$f"; then printf "%s\\0" "$f"; fi; done | tar -cz --null -T -')
    with TemporaryDirectory(dir=output.parent) as tmp:
        incoming = Path(tmp) / "incoming"
        incoming.mkdir()
        bundle = Path(tmp) / "archive.tgz"
        with bundle.open("wb") as stream:
            subprocess.run([*SSH, command], stdout=stream, stderr=subprocess.PIPE, check=True, timeout=240)
        with tarfile.open(bundle) as archive:
            members = archive.getmembers()
            if (len({m.name for m in members}) != len(members)
                    or any(not m.isfile() or m.name not in names for m in members)):
                raise ValueError("unexpected diagnostic archive member")
            archive.extractall(incoming, members=members, filter="data")
        incoming.rename(output)


def verify(root, stage, clean_exit):
    for name, path in (("inputs.sha256", "inputs.sha256"), ("diagnostic.json","runner/diagnostic.json"),
                       ("workload.json","runner/workload.json")):
        if (root / name).read_bytes() != (stage / path).read_bytes():
            raise ValueError(f"the retained {name} differs from the submission packet")
    for line in (stage / "inputs.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if sha256((stage / name).read_bytes()).hexdigest() != expected:
            raise ValueError("local packet member changed")
    results = {}
    attempted = []
    with TemporaryDirectory() as tmp:
        proof = Path(tmp)
        for name in COMMON:
            (proof / name).symlink_to((root / name).resolve())
        for arm in ("off", "on"):
            submitted = root / arm / "checked.json"
            if not submitted.exists():
                break
            location = proof / arm
            location.mkdir()
            for name in ARM:
                if name != "checked.json":
                    (location / name).symlink_to((root / arm / name).resolve())
            outcome = subprocess.run([sys.executable, "-B", str(stage / "verify.py"), str(proof), arm],
                                     capture_output=True, timeout=60)
            if not (location / "checked.json").exists() or (location / "checked.json").read_bytes() != submitted.read_bytes():
                raise ValueError(f"raw {arm} evidence failed independent verification")
            results[arm] = json.loads(submitted.read_bytes())
            attempted.append(outcome.returncode == 0)
            if outcome.returncode:
                if arm == "off" and (root / "on").exists():
                    raise ValueError("tapped arm launched despite the declined stock output control")
                break
    passed = attempted == [True, True]
    if clean_exit and not passed:
        raise ValueError("Slurm succeeded without two qualified starts")
    return {"kind": "vera-rubin-isolated-scheduler-diagnostic", "slurmJobId": root.name.removeprefix("job-"),
            "completedPhaseReceipts": list(results), "bothQualified": passed and clean_exit, "arms": results,
            "captureSha256": {name: sha256((root / name).read_bytes()).hexdigest()
                              for name in COMMON if (root / name).exists()}}


def collect(state: Path):
    tracker = state / (KIND + ".json")
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    identifier = job["jobId"]
    if not isinstance(identifier, str) or not identifier.isascii() or not identifier.isdecimal():
        raise ValueError("invalid diagnostic allocation")
    target = state / KIND / identifier
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (target / "collect.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        job = json.loads(tracker.read_bytes())
        if job["collection"] in ("checked","checked_declined","job_failed","check_failed"):
            return
        stage = Path(job["staging"])
        if (job["jobId"] != identifier or job["remoteStage"] != REMOTE or job["inputsManifestSha256"] != MANIFEST
                or sha256((stage / "inputs.sha256").read_bytes()).hexdigest() != MANIFEST):
            raise ValueError("unexpected scheduler diagnostic stage")
        cmd = (f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,ElapsedRaw; "
               f"for a in off on; do if test -s {REMOTE}/job-{identifier}/$a/checked.json; then echo phase:$a; fi; done")
        status = subprocess.run([*SSH,cmd], capture_output=True, text=True, check=True, timeout=90).stdout.splitlines()
        rows = [l.split("|") for l in status if l.startswith(identifier + "|")]
        if len(rows) != 1:
            return
        _, slurm, code, node, elapsed = rows[0]
        slurm = slurm.split()[0].rstrip("+")
        job.update(state=slurm, exitCode=code, node=node, elapsedSeconds=int(elapsed),
                   completedArms=sum(l.startswith("phase:") for l in status), updatedAt=now())
        write_json(tracker, job)
        if slurm not in TERMINAL:
            return
        destination = target / "captures"
        capture(destination, identifier)
        root = destination / ("job-" + identifier)
        clean = (slurm, code) == ("COMPLETED","0:0")
        if not (root / "off/checked.json").exists() and not clean:
            job.update(collection="job_failed", updatedAt=now())
        else:
            try:
                result = verify(root, stage, clean)
                write_json(target / "results.json", result)
                job.update(collection="checked" if result["bothQualified"] else "checked_declined",
                           result=str((target / "results.json").resolve()),
                           resultSha256=sha256((target / "results.json").read_bytes()).hexdigest(), updatedAt=now())
            except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
                write_json(target / "error.json", {"message":str(error)})
                job.update(collection="check_failed", updatedAt=now())
        write_json(tracker, job)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    collect(parser.parse_args().state)
