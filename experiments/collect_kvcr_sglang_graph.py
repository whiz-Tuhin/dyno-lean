"""Collect the native Rubin graph-readiness reproducer and check it with Lean."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from .campaign_loop import ROOT
from .collect_kvcr_rubin_gds import collect_probe

KIND = "kvcr-sglang-graph-g3"
TRACKER = f"{KIND}.json"
RESULT = "graph-result.json"
FILES = (RESULT, "storage.json", "gpus.csv", "inputs.sha256", "image.sha256")
SOURCE_FILES = frozenset(("stock-pool.py", "stock-runner.py", "stock-counter.py", "candidate-runner.py", "candidate-counter.py"))


def check_receipt(payload):
    with tempfile.TemporaryDirectory(prefix="kvcr-graph-check-") as directory:
        path = Path(directory) / RESULT
        path.write_text(json.dumps(payload))
        run = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", "check-kvcr-sglang-graph", path],
                             capture_output=True, check=False, timeout=30)
    verdict = json.loads(run.stdout)
    if run.returncode or verdict["status"] != "accepted":
        raise ValueError(verdict["reason"])
    return verdict


def inspect(files, job, runtime):
    payload = json.loads(files[RESULT])
    if (payload["kind"] != KIND or payload["jobId"] != job["jobId"] or payload["mode"] != "native-posix-cuda-graph"
            or hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image.sha256"].decode().strip() != runtime["imageSha256"]):
        raise ValueError("Unexpected graph result job, input manifest or image")
    if payload["status"] != "qualified":
        return payload
    native = runtime["observations"]["stock"]
    if (job["state"] != "COMPLETED" or job["exitCode"] != "0:0" or payload["architecture"] != native["architecture"]
            or payload["capability"] != native["gpu"]["capability"]
            or payload["coreSha256"] != native["sources"]["coreSha256"] or payload["nixlVersion"] != native["versions"]["nixl"]
            or payload["kvcrVersion"] != native["versions"]["kvcr"] or payload["phase"] != "complete"
            or payload["ucxTls"] != "self,tcp,cuda_copy"):
        raise ValueError("The graph result did not use the qualified KVCR runtime")
    digest_rows = [line.split() for line in files["inputs.sha256"].decode().splitlines()]
    if len({name for _, name in digest_rows}) != len(digest_rows):
        raise ValueError("Duplicate graph input manifest entry")
    sources = {name: sha for sha, name in digest_rows if name in SOURCE_FILES}
    if sources.keys() != SOURCE_FILES or sources != payload["sources"]:
        raise ValueError("Observed SGLang source differs from the sealed packet")
    payload["leanVerdict"] = check_receipt(payload)
    payload["filesystem"] = json.loads(files["storage.json"])["filesystems"][0]["fstype"]
    return payload


def collect(state):
    return collect_probe(state, kind=KIND, tag="graph", files_to_collect=FILES, result_name=RESULT,
                         check=inspect, success_status="qualified")


def verify_archive(path, receipt, runtime):
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["rawSha256"]:
        raise ValueError("The archived native graph capture changed")
    with tarfile.open(path, mode="r:gz") as archive:
        files = {}
        for member in archive:
            if member.name not in FILES or member.name in files or not member.isfile() or member.size > 262_144:
                raise ValueError("Unexpected native graph archive member")
            files[member.name] = archive.extractfile(member).read()
    job = {"jobId": receipt["jobId"], "inputManifestSha256": receipt["inputManifestSha256"], **receipt["clusterJob"]}
    checked = inspect(files, job, runtime)
    if any(receipt.get(name) != value for name, value in checked.items()):
        raise ValueError("The stored graph result differs from the native observations")
    return checked["leanVerdict"]["details"]
