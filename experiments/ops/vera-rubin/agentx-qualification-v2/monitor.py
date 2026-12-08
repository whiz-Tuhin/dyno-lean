"""Track the sealed Hecate allocation and recover only the bounded checked result."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import NamedTemporaryFile
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DEFAULT_STATE = ROOT / ".lake/agent-campaign"
TRACK = "vera-rubin-agentx-qualification-v2"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "-o", "ProxyCommand=/usr/bin/false", "hecate"]
PHASES = {"input-verification", "engine-start", "client-install", "quality",
          "native-replay", "qualification-verification", "checked"}
TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "PREEMPTED",
            "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"}
COLLECTED = {"checked", "gate_failed", "job_failed", "check_failed"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    temporary = Path(stream.name)
    temporary.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def query(command: str):
    return subprocess.run([*SSH, command], capture_output=True, check=True, text=True, timeout=45).stdout


def collect(state: Path, sealed):
    job = sealed["jobId"]
    if not job.isascii() or not job.isdigit():
        raise ValueError("invalid sealed Slurm job ID")
    stage = shlex.quote(sealed["stage"])
    manifest = shlex.quote(sealed["inputsSha256"])
    sealed_prefix = (
        f"cd {stage} && test \"$(cat slurm-job.txt)\" = {job} && "
        f"printf '%s  inputs.sha256\\n' {manifest} | sha256sum --strict -c >/dev/null && "
        "sha256sum --strict --quiet -c inputs.sha256"
    )
    tracker = state / f"{TRACK}.json"
    lock_path = state / TRACK / job / "monitor.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = json.loads(tracker.read_bytes()) if tracker.is_file() else dict(sealed)
        if any(current.get(key) != value for key, value in sealed.items()):
            raise ValueError("local tracker differs from the sealed launch")
        if current.get("collection") in COLLECTED:
            return current

        output = query(
            f"{sealed_prefix} && sacct -X -j {job} -n -P "
            "-o JobIDRaw,State,ExitCode,NodeList,ElapsedRaw,Account,Partition,ReqTRES && "
            f"{{ squeue -h -j {job} -o 'queue|%T|%R|%S' 2>/dev/null || true; }} && "
            f"{{ if test -f job-{job}/phase.txt; then head -c 64 job-{job}/phase.txt; fi; }}"
        ).splitlines()
        matches = [line.split("|") for line in output if line.startswith(job + "|")]
        if len(matches) != 1:
            raise ValueError("Slurm did not report the exact allocation")
        _, status, code, node, elapsed, account, partition, resources = matches[0]
        if (account != sealed["account"] or partition != sealed["partition"]
                or not {f"cpu={sealed['requestedCpus']}", f"node={sealed['nodeCount']}"}
                .issubset(resources.split(","))):
            raise ValueError("Slurm allocation differs from the sealed resource request")
        status = status.split()[0].rstrip("+")
        queue = next((line.split("|", 3) for line in output if line.startswith("queue|")), None)
        phase = next((line for line in output if line in PHASES), None)
        current.update(state=status, collection="pending", exitCode=code, node=node, phase=phase,
                       elapsedSeconds=int(elapsed), requestTRES=resources, updatedAt=now(),
                       reason=queue[2].strip("()") if queue and status == "PENDING" else None,
                       estimatedStart=queue[3] if queue and status == "PENDING" else None)
        if status in TERMINAL:
            if (status, code) in {("COMPLETED", "0:0"), ("FAILED", "65:0")}:
                try:
                    checked = verify_terminal(sealed_prefix, sealed, job, status)
                    result_path = state / TRACK / job / "checked/results.json"
                    digest = write_json(result_path, checked)
                    current.update(collection="checked" if checked["verified"] else "gate_failed",
                                   resultSha256=digest, replay=checked["replay"], qualitySmoke=checked["qualitySmoke"])
                except subprocess.CalledProcessError as error:
                    if error.returncode == 255:
                        raise
                    current.update(collection="check_failed", message="remote terminal verification could not reproduce the receipt")
                except (ValueError, KeyError, TypeError) as error:
                    current.update(collection="check_failed", message=str(error))
            else:
                current.update(collection="job_failed")
        write_json(tracker, current)
        return current


def verify_terminal(prefix, sealed, job, status):
    script = (
        "import json, runpy; from pathlib import Path; "
        f"job = Path('job-{job}'); "
        f"result = runpy.run_path('verify.py')['verify'](Path('.'), job, '{job}'); "
        "assert result == json.loads((job / 'checked.json').read_bytes()); "
        "print(json.dumps(result))"
    )
    result = json.loads(query(f"{prefix} && python3 -c {shlex.quote(script)}"))
    if (result["kind"] != "vera-rubin-agentx-serving-qualification" or result["schemaVersion"] != 2
            or result["slurmJobId"] != job or result["protocolSha256"] != sealed["protocolSha256"]
            or result["imageSha256"] != sealed["imageSha256"] or result["gpuCount"] != sealed["gpuCount"]
            or result["submissionValid"] is not False or result["verified"] is not (status == "COMPLETED")):
        raise ValueError("checked result differs from the sealed launch or Slurm verdict")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    sealed = json.loads((HERE / "hecate-submission.json").read_bytes())
    previous = None
    while True:
        try:
            result = collect(args.state, sealed)
            summary = {key: result.get(key) for key in
                       ("jobId", "state", "phase", "collection", "reason", "estimatedStart")}
            if summary != previous:
                print(json.dumps(summary), flush=True)
                previous = summary
            if not args.watch or result["collection"] in COLLECTED:
                break
        except (subprocess.SubprocessError, OSError) as error:
            if not args.watch:
                raise
            print(type(error).__name__, flush=True)
        time.sleep(45)
