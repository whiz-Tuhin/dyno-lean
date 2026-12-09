"""Collect the short native NIXL lease-ordering job and check both arms with Lean."""

import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
import subprocess
import tarfile
from time import sleep

from dynosim.capture import sha256
from .campaign_loop import DEFAULT_STATE, now, write_json
from .check_glm_prefill_trace import ROOT, verify
from .collect_rubin_fixed_seed import TERMINAL
from .qualify_glm_nixl_descriptor_drain import pinned_sources


TRACKER = "glm-nixl-native-drain"
FILES = ("native-drain.json", "gpus.csv", "inputs.sha256")


def check_native(raw, gpus, stage, lean):
    record = json.loads(raw)
    stock, pool, candidate = pinned_sources(stage / "nixl.py", stage / "kv_pool_adapter.py")
    inventory = list(csv.DictReader(StringIO(gpus), skipinitialspace=True))
    names = {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"}
    if (record["kind"] != TRACKER or record["schemaVersion"] != 1
            or record["tensorrtLlmVersion"] != "1.4.0rc5.dev202612011737"
            or not re.fullmatch(r"[0-9a-f]{64}", record["bindingSha256"])
            or [record[key] for key in ("stockMoverSha256", "adapterSha256", "candidateMoverSha256")]
            != [sha256(value) for value in (stock, pool, candidate)]
            or len(record["devices"]) != 2 or not set(record["devices"]) <= names
            or sum(row["name"] in names and row["compute_cap"] == "10.7" for row in inventory) < 2
            or len({row["uuid"] for row in inventory}) != len(inventory)):
        raise ValueError("native fixture hardware, pinned source, or runtime identity differs")
    arms = record["results"]
    if arms["stock"]["success"]["events"] != arms["candidate"]["success"]["events"]:
        raise ValueError("the successful native transfer states differ")
    verdicts = {}
    for arm in ("stock", "candidate"):
        verdicts[arm] = {}
        for case in ("success", "descriptor-fails"):
            capture = arms[arm][case]
            expect_cleanup = arm == "stock" and case == "descriptor-fails"
            cleanup = capture["cleanup"]
            if (capture["bytePatternMatches"] is not True
                    or len(cleanup) != int(expect_cleanup)
                    or any(row["transfer"] != 1 or row["success"] is not True for row in cleanup)
                    or sum(row["event"] == "submitted" for row in capture["events"])
                    != (1 if case == "descriptor-fails" else 2)
                    or capture["events"][-1] != {"event": "published", "failed": case == "descriptor-fails"}):
                raise ValueError("the native test missed its intended failure or byte pattern")
            verdicts[arm][case] = verify(lean, capture["events"], "rejected" if expect_cleanup else "accepted",
                                         kind="kv-read-drain")
    return {**record, "leanVerdicts": verdicts}


def collect(state=DEFAULT_STATE):
    tracker = state / f"{TRACKER}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, remote, cluster = job["jobId"], job["remoteStage"], job["cluster"]
    digest = job["inputsManifestSha256"]
    if (cluster not in {"hecate", "rhea"} or not re.fullmatch(r"[0-9]+", identifier)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or remote != f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-glm-native-drain-{digest[:12]}"):
        raise ValueError("unexpected native NIXL job identity")
    ssh = ("ssh", "-F", str(Path.home() / ".ssh/config"), "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
           "-o", "ProxyCommand=/usr/bin/false", cluster)
    raw = subprocess.check_output([*ssh,
        f"sacct -X -j {identifier} -n -P -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"], timeout=25, text=True)
    matching = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
    if len(matching) != 1:
        return job
    _, slurm, status, node, account, partition = matching[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("job ran on an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=status, node=node, updatedAt=now())
    if slurm in TERMINAL:
        directory = state / TRACKER / identifier
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        scratch = f"{remote}/job-{identifier}"
        if slurm != "COMPLETED" or status != "0:0":
            log = subprocess.check_output([*ssh, f"tail -n 80 {scratch}/native-drain.log {remote}/slurm-{identifier}.log || true"],
                                          timeout=25, stderr=subprocess.DEVNULL)
            (directory / "error.log").write_bytes(log)
            job.update(collection="job_failed")
        else:
            data = subprocess.check_output([*ssh, f"cd {scratch} && tar -cf - {' '.join(FILES)}"], timeout=25)
            with tarfile.open(fileobj=BytesIO(data)) as archive:
                captured = {name: archive.extractfile(name).read() for name in FILES}
            for name, contents in captured.items():
                (directory / name).write_bytes(contents)
            try:
                if sha256(captured["inputs.sha256"]) != digest:
                    raise ValueError("captured input manifest differs from the submitted digest")
                result = check_native(captured["native-drain.json"], captured["gpus.csv"].decode(),
                                      Path(job["stage"]), ROOT / ".lake/build/bin/dyno-lean")
            except (KeyError, ValueError, TypeError, OSError) as error:
                write_json(directory / "failure.json", {"message": str(error)})
                job.update(collection="check_failed")
            else:
                path = directory / "result.json"
                write_json(path, {**result, "slurmJobId": identifier, "manifestSha256": digest})
                job.update(collection="checked", resultSha256=sha256(path.read_bytes()))
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    watch = parser.parse_args().watch
    while True:
        try:
            job = collect()
            if not watch or job["collection"] != "pending":
                print(json.dumps({key: job[key] for key in ("jobId", "state", "collection")}))
                break
        except (OSError, subprocess.SubprocessError):
            if not watch:
                raise
        sleep(45)
