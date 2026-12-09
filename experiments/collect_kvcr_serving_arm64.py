"""Poll the pinned KVCR serving runtime preflight and verify its native receipts."""

import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

from .campaign_loop import now, write_json
from .collect_rubin_fixed_seed import TERMINAL

TRACKER = "kvcr-serving-arm64-preflight"
PACKET = "kvcr-serving-arm64-packet.json"
ROOT = Path(__file__).resolve().parents[1]
ARMS = ("stock", "parent", "candidate")
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-o", "ProxyCommand=/usr/bin/false", "rhea")


def check(files, expected):
    packet = json.loads(files["packet.json"])
    if packet != {key: value for key, value in expected.items() if key != "inputsSha256"}:
        raise ValueError("Cluster and local input packets differ")
    observations = {}
    for arm in ARMS:
        row = json.loads(files[f"{arm}.json"])
        source = packet["kvcrWheels"][arm]
        if (row["arm"] != arm or row["architecture"] != "aarch64" or row["gpu"]["sum"] != 120
                or row["versions"] != {"vllm": packet["vllmVersion"], "nixl": packet["nixlVersion"], "kvcr": "0.3.0",
                                       "ai-dynamo": packet["dynamoVersion"], "ai-dynamo-runtime": packet["dynamoVersion"]}
                or row["sources"] != {"allocatorSha256": source["allocatorSha256"], "coreSha256": source["coreSha256"],
                                      "dynamoCoreSha256": packet["dynamoCoreSha256"]}):
            raise ValueError(f"{arm} failed the pinned ARM64 runtime checks")
        observations[arm] = row
    if any(row["gpu"] != observations["stock"]["gpu"] for row in observations.values()):
        raise ValueError("The CUDA capability checks disagree by arm")
    digest = files["image.sha256"].decode().split()[0]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("The assembled image checksum is absent")
    return {"schemaVersion": 1, "kind": TRACKER, "scope": "ARM64 worker imports and CUDA runtime check",
            "imageSha256": digest, "inputsSha256": expected["inputsSha256"], "observations": observations}


def collect(state):
    tracker = state / f"{TRACKER}.json"
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", job_id) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Unexpected Slurm job identity")
    query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
    rows = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
    matches = [row.split("|") for row in rows if row.startswith(job_id + "|")]
    if len(matches) != 1:
        return
    _, slurm, code, node, account, partition = matches[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("Slurm attributes differ from the submitted request")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=code, node=node, updatedAt=now())
    if slurm in TERMINAL:
        if slurm == "COMPLETED" and code == "0:0":
            root = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-serving-{digest[:12]}"
            names = ["packet.json", "image.sha256", *(f"{arm}.json" for arm in ARMS)]
            raw = subprocess.check_output([*SSH, f"cd {root}/preflight-{job_id} && tar cf - {' '.join(names)}"], timeout=20)
            with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
                files = {}
                for name in names:
                    member = archive.getmember(name)
                    if not member.isfile() or member.size > 65536:
                        raise ValueError("Unexpected cluster receipt type or size")
                    files[name] = archive.extractfile(member).read()
            expected = json.loads((ROOT / "experiments/results" / PACKET).read_bytes())
            if expected["inputsSha256"] != digest:
                raise ValueError("Submitted manifest differs from the sealed packet")
            result = {**check(files, expected), "slurmJobId": job_id}
            target = state / TRACKER / job_id / "result.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_json(target, result)
            job.update(collection="checked", resultSha256=hashlib.sha256(target.read_bytes()).hexdigest())
        else:
            job["collection"] = "job_failed"
    write_json(tracker, job)
