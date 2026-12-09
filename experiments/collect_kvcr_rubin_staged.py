"""Check the matched Rubin host-staged KVCR-to-CUDA timings and native evidence."""

from functools import partial
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
from statistics import median
import subprocess
import tarfile
import tempfile

from .campaign_loop import ROOT
from .collect_kvcr_rubin_gds import collect_probe

KIND = "kvcr-rubin-g3-staged"
TRACKER = f"{KIND}.json"
BATCHED = "kvcr-rubin-g3-batched"
BATCHED_TRACKER = f"{BATCHED}.json"
BATCHED_REPEAT = f"{BATCHED}-repeat"
BATCHED_REPEAT_TRACKER = f"{BATCHED_REPEAT}.json"
RESULT = "staged-result.json"
FILES = (RESULT, "storage.json", "gpus.csv", "inputs.sha256", "image.sha256")


def expected_hash(keys, layers, page, requested):
    dig = hashlib.sha256()
    for layer in range(layers):
        for key in range(keys):
            value = 1 + (layer * keys + key) % 251 if layer < requested else 255
            dig.update(bytes([value]) * page)
    return dig.hexdigest()


def summarize(pairs):
    arms = [(row["arms"]["stock"], row["arms"]["other"]) for row in pairs]

    def metric(reduce):
        matched = [[reduce(left), reduce(right)] for left, right in arms]
        changes = [(other / stock - 1) * 100 for stock, other in matched]
        return {"stockMedianNs": median(left for left, _ in matched), "otherMedianNs": median(right for _, right in matched),
                "medianPairedPercent": median(changes), "pairsFaster": sum(x < 0 for x in changes),
                "pairCount": len(matched), "pairsNs": matched}

    file_bytes = [[sum(r["fileBytes"] for r in arm["reads"]) for arm in pair] for pair in arms]
    if any(row != file_bytes[0] for row in file_bytes):
        raise ValueError("The paired G3 descriptor bytes varied within one workload")
    return {"firstLayer": metric(lambda arm: arm["layers"][0]["gpuReadyNs"]),
            "allRequestedLayers": metric(lambda arm: max(layer["gpuReadyNs"] for layer in arm["layers"])),
            "fileBytesPerArm": file_bytes[0]}


def inspect(files, job, runtime, *, kind=KIND):
    payload = json.loads(files[RESULT])
    if (payload["kind"] != kind or payload["jobId"] != job["jobId"]
            or hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image.sha256"].decode().strip() != runtime["imageSha256"]):
        raise ValueError("Unexpected staged transfer job or input identity")
    filesystems = json.loads(files["storage.json"])["filesystems"]
    payload["filesystem"] = filesystems[0]["fstype"]
    if payload["status"] != "timed":
        return payload
    native = runtime["observations"]["stock"]
    if (job["state"] != "COMPLETED" or job["exitCode"] != "0:0" or payload["architecture"] != native["architecture"]
            or payload["capability"] != native["gpu"]["capability"]
            or payload["coreSha256"] != native["sources"]["coreSha256"] or payload["nixlVersion"] != native["versions"]["nixl"]
            or payload["kvcrVersion"] != native["versions"]["kvcr"] or payload["phase"] != "complete"
            or payload["ucxTls"] != "self,tcp,cuda_copy"):
        raise ValueError("Unexpected staged transfer runtime")
    with tempfile.TemporaryDirectory(prefix="kvcr-rubin-staged-check-") as directory:
        path = Path(directory) / RESULT
        path.write_bytes(files[RESULT])
        run = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", "check-kvcr-staged-gpu", path],
                             capture_output=True, check=False, timeout=30)
        verdict = json.loads(run.stdout)
    if run.returncode or verdict["status"] != "accepted":
        raise ValueError(f"Native staged transfer receipt failed Lean ({verdict['reason']})")
    hashes = {requested: expected_hash(payload["keys"], payload["layers"], payload["pageBytes"], requested)
              for requested in (1, payload["layers"])}
    for row in payload["pairs"]:
        if any(arm["payloadSha256"] != hashes[row["requestedLayers"]] for arm in row["arms"].values()):
            raise ValueError("The native GPU payload does not match the independent byte fixture")
    payload["leanVerdict"] = verdict
    cases = (("allLayers", payload["layers"]),)
    comparisons = ("AA", "AB", "AC") if kind == BATCHED else ("AA", "AB")
    if kind == KIND:
        cases = (("firstOnly", 1), *cases)
    payload["comparisons"] = {
        name: {comparison: summarize([row for row in payload["pairs"] if row["comparison"] == comparison
                                      and row["requestedLayers"] == requested]) for comparison in comparisons}
        for name, requested in cases
    }
    return payload


def collect(state):
    return collect_probe(state, kind=KIND, tag="staged", files_to_collect=FILES, result_name=RESULT,
                         check=inspect, success_status="timed", max_size=2_097_152)


def collect_batched(state, *, kind=BATCHED):
    return collect_probe(state, kind=kind, tag="batched", files_to_collect=FILES, result_name=RESULT,
                         check=partial(inspect, kind=BATCHED), success_status="timed", max_size=2_097_152)


def verify_archive(receipt, compressed, runtime):
    """Recompute the published metrics from the sealed native artifact."""
    if (hashlib.sha256(compressed).hexdigest() != receipt["rawArchiveSha256"]
            or receipt["imageSha256"] != runtime["imageSha256"]):
        raise ValueError("Retained staging archive or image changed")
    with tarfile.open(fileobj=BytesIO(gzip.decompress(compressed)), mode="r:") as archive:
        files = {}
        for member in archive:
            if member.name not in FILES or member.name in files or not member.isfile() or member.size > 2_097_152:
                raise ValueError("Unexpected retained staging evidence member")
            files[member.name] = archive.extractfile(member).read()
    job = {key: receipt[key] for key in ("jobId", "inputManifestSha256")}
    job.update(receipt["clusterJob"])
    checked = inspect(files, job, runtime, kind=receipt["kind"])
    del checked["pairs"]
    if any(receipt.get(key) != value for key, value in checked.items()):
        raise ValueError("Published characterization differs from the raw staging ledger")
    return checked["leanVerdict"]["details"]
