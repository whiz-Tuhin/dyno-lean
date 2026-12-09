"""Collect the sealed Rubin KVCR GDS sparse delivery probe."""

import hashlib
from io import BytesIO
import json
import re
import subprocess
import tarfile

from .campaign_loop import ROOT, now, write_json
from .collect_kvcr_serving_arm64 import SSH, TERMINAL

KIND = "kvcr-rubin-gds-sparse-probe"
TRACKER = f"{KIND}.json"
FILES = ("gds-result.json", "storage.json", "gpus.csv", "inputs.sha256", "image.sha256", "cufile.json",
         "gdscheck.log", "nvfs-before.txt", "nvfs-after.txt")


def inspect(files, job, runtime):
    payload = json.loads(files["gds-result.json"])
    if (payload["kind"] != KIND or payload["jobId"] != job["jobId"]
            or hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image.sha256"].decode().strip() != runtime["imageSha256"]):
        raise ValueError("Unexpected probe/job identity or staged image")
    payload["storage"] = json.loads(files["storage.json"])
    payload["nativeGdsStatsCaptured"] = "nvfs-before.txt" in files and "nvfs-after.txt" in files
    if payload["status"] == "exact-gds-backend-read":
        arm = runtime["observations"]["stock"]
        page = payload["pageBytes"]
        expected = [{"label": f"p:l{layer}", "destinationSlot": slot, "bytes": page,
                     "sha256": hashlib.sha256(bytes([value]) * page).hexdigest()}
                    for layer, slot, value in ((1, 0, 61), (0, 1, 19))]
        if (job["state"] != "COMPLETED" or job["exitCode"] != "0:0"
                or payload["architecture"] != arm["architecture"] or payload["cudaCapability"] != arm["gpu"]["capability"]
                or payload["coreSha256"] != arm["sources"]["coreSha256"] or payload["nixlVersion"] != arm["versions"]["nixl"]
                or payload["destination"] != "VRAM" or payload["backend"] != "GDS_MT" or not payload["oDirect"]
                or payload["cuFileCompatMode"] is not False
                or json.loads(files["cufile.json"])["properties"]["allow_compat_mode"] is not False
                or payload["layers"] != expected):
            raise ValueError("The native GDS read does not match its qualified runtime or byte witness")
    return payload


def collect_probe(state, *, kind, tag, files_to_collect, result_name, check, success_status, max_size=262_144, output_tag=None):
    tracker = state / f"{kind}.json"
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"[0-9]+", job_id) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("Unexpected storage probe Slurm job identity")
    query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
    matches = [row.split("|") for row in subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
               if row.startswith(job_id + "|")]
    if len(matches) != 1:
        return
    _, status, exit_code, node, account, partition = matches[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("Storage probe attributes differ from the tracked allocation")
    job.update(state=status.split()[0].rstrip("+"), exitCode=exit_code, node=node, updatedAt=now())
    write_json(tracker, job)
    if job["state"] not in TERMINAL:
        return
    remote = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-{tag}-{digest[:12]}/{output_tag or tag}-{job_id}"
    command = f"if cd {remote}; then items=(); for f in {' '.join(files_to_collect)}; do [[ ! -f $f ]] || items+=(\"$f\"); done; tar cf - \"${{items[@]}}\"; else exit 42; fi"
    capture = subprocess.run([*SSH, command], timeout=20, capture_output=True)
    if capture.returncode == 42:
        job.update(collection="job_failed", reason="The batch stopped before producing a native storage capture")
    else:
        capture.check_returncode()
        files = {}
        with tarfile.open(fileobj=BytesIO(capture.stdout), mode="r:") as archive:
            for member in archive:
                if member.name not in files_to_collect or not member.isfile() or member.size > max_size:
                    raise ValueError("Unexpected storage probe artifact member or size")
                files[member.name] = archive.extractfile(member).read()
        destination = state / kind / job_id
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "native.tar").write_bytes(capture.stdout)
        if result_name in files:
            runtime = json.loads((ROOT / "experiments/results/kvcr-serving-arm64-preflight-268790.json").read_bytes())
            try:
                receipt = check(files, job, runtime)
            except (KeyError, TypeError, ValueError) as error:
                job.update(collection="unqualified", reason=str(error))
            else:
                path = destination / "result.json"
                write_json(path, receipt)
                job.update(collection="checked" if receipt["status"] == success_status else "unqualified",
                           probePhase=receipt["phase"], resultSha256=hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            job.update(collection="job_failed", reason="The batch stopped before the storage probe returned")
    write_json(tracker, job)


def collect(state):
    return collect_probe(state, kind=KIND, tag="gds", files_to_collect=FILES, result_name="gds-result.json",
                         check=inspect, success_status="exact-gds-backend-read")
