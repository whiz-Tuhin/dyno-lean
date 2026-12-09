"""Collect the real vLLM G2 calibration and check the native event windows."""

import gzip
import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO

from .campaign_loop import now, write_json
from .collect_kvcr_serving_arm64 import ARMS, SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME_TRACKER
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_calibration import MEASURED, SLOTS, WARMUP, g2_gauges, prompt_text
from .kvcr_serving_pressure import HEX, checked, witness

TRACKER = "kvcr-engine-calibration"
FILES = ("history.log", "before.json", "before.prom", "after.json", "after.prom", "pressure-witness.json",
         "connector.json", "backend.txt", "warmup-offers.json", "measured-offers.json")
NATIVE_FILES = ("inputs.sha256", "image-sha256.txt", "probe.json", "ptxas.sha256", "ptxas-version.txt",
                "ptxas-probe.cubin", "triton-probe.json", *(f"{profile}/{file}" for profile in SLOTS for file in FILES))


def offload_configuration(record):
    tier = record["kv_connector_extra_config"]["secondary_tiers"]
    [kvcr] = tier
    if (record["kv_connector"] != "OffloadingConnector" or kvcr["type"] != "kvcr"
            or not kvcr["enable_telemetry"]):
        raise ValueError("Serving calibration did not use a single instrumented KVCR tier")
    return kvcr.pop("secondary_g2_slots")


def offer_signature(rows, start, count):
    if [row["offer"] for row in rows] != list(range(start, start + count)):
        raise ValueError("The serving ledger dropped or reordered an offer")
    signatures = []
    for row in rows:
        usage = row["usage"]
        prompt_sha = hashlib.sha256(prompt_text(row["offer"]).encode()).hexdigest()
        if (row["promptSha256"] != prompt_sha or not HEX.fullmatch(row["outputSha256"])
                or usage["prompt_tokens"] < 128 or usage["completion_tokens"] != 2):
            raise ValueError("The calibration ledger contains invalid output")
        signatures.append((row["promptSha256"], row["outputSha256"], usage["prompt_tokens"], usage["completion_tokens"]))
    return signatures


def check_triton(triton, assembler):
    if (not triton["tritonVersion"] or triton["assemblerSha256"] != assembler or triton["gpuCapability"] != [10, 7]
            or triton["verifiedIntegers"] != 32 or triton["sum"] != 1024):
        raise ValueError("Native SM107 Triton check did not verify its GPU output")
    return triton


def check_capture(files, runtime, input_digest, job_id):
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != input_digest
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]
            or json.loads(files["probe.json"]) != runtime["observations"][ARMS[0]]):
        raise ValueError("The calibration used a different stage or nonqualified runtime")
    [assembler] = [line.split()[0] for line in files["inputs.sha256"].decode().splitlines()
                   if line.split()[1] == "./runner/toolchain/ptxas"]
    if files["ptxas.sha256"].decode().split()[0] != assembler or not files["ptxas-probe.cubin"].startswith(b"\x7fELF"):
        raise ValueError("Native SM107a assembler proof does not match the sealed toolkit")
    triton = check_triton(json.loads(files["triton-probe.json"]), assembler)
    results = {}
    controls = []
    for profile, capacity in SLOTS.items():
        def read(name, *, current=profile):
            return files[f"{current}/{name}"]

        config = json.loads(read("connector.json"))
        if offload_configuration(config) != capacity:
            raise ValueError("Wrong effective configured G2 size")
        if not re.search(rb"Using.*TRITON_ATTN.*backend|attention\s*\|.*\|\s*TRITON_ATTN\s*\|", read("backend.txt")):
            raise ValueError("The calibration did not select the intended Triton attention backend")
        start, end = (json.loads(read(f"{name}.json")) for name in ("before", "after"))
        for name, checkpoint in (("before", start), ("after", end)):
            gauges = g2_gauges(read(f"{name}.prom").decode())
            if (gauges != checkpoint["gauges"] or gauges["local_g2_total_slots"] != capacity
                    or gauges["in_flight_ops"] or gauges["local_g2_allocated_slots"] != checkpoint["allocated"]):
                raise ValueError("The calibration boundary does not agree with the raw native metric scrape")
        if start["owner"] != end["owner"]:
            raise ValueError("G2 snapshots crossed a worker restart")
        native = witness(read("history.log").decode(), start["owner"]["agent"], capacity, start, end,
                         profile == "steadyEviction")
        if native != json.loads(read("pressure-witness.json")) or native["worker"] != start["owner"]:
            raise ValueError("Pressure witness differs from its native history and checkpoints")
        verdict = checked(native, expected=None)
        results[profile] = {"verdict": verdict, "allocatedAtStart": start["allocated"], "allocatedAtEnd": end["allocated"]}
        warmup = offer_signature(json.loads(read("warmup-offers.json")), 0, WARMUP)
        measured = offer_signature(json.loads(read("measured-offers.json")), WARMUP, MEASURED)
        controls.append((config, warmup, measured))
    if controls[0] != controls[1]:
        raise ValueError("Runs differ in model output, prompt ledger, or non-G2 connector settings")
    return {"schemaVersion": 1, "kind": TRACKER, "slurmJobId": job_id, "runtimeJobId": runtime["slurmJobId"],
            "imageSha256": runtime["imageSha256"], "inputManifestSha256": input_digest,
            "assemblerSha256": assembler, "assemblerVersion": files["ptxas-version.txt"].decode().strip(),
            "tritonProbe": triton, "attentionBackend": "TRITON_ATTN",
            "measuredOffersPerProfile": MEASURED, "warmupOffersPerProfile": WARMUP,
            "profiles": results, "qualified": all(row["verdict"]["status"] == "accepted" for row in results.values())}


def native_files(raw):
    files = {}
    with tarfile.open(fileobj=BytesIO(raw), mode="r:") as archive:
        for name in NATIVE_FILES:
            entry = archive.getmember(name)
            if not entry.isfile() or entry.size > 4 * 1024 * 1024:
                raise ValueError("Unexpected native calibration artifact type or size")
            files[name] = archive.extractfile(entry).read()
    return files


def check_archive(results, job_id):
    receipt = json.loads((results / f"{TRACKER}-{job_id}.json").read_bytes())
    raw = gzip.decompress((results / f"{TRACKER}-{job_id}-raw.tar.gz").read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if receipt["nativeArchiveSha256"] != digest or not re.fullmatch(r"\d+", receipt["runtimeJobId"]):
        raise ValueError("Archived Rubin calibration changed its native data or runtime identity")
    runtime = json.loads((results / f"{RUNTIME_TRACKER}-{receipt['runtimeJobId']}.json").read_bytes())
    replayed = check_capture(native_files(raw), runtime, receipt["inputManifestSha256"], job_id)
    if replayed | {"nativeArchiveSha256": digest} != receipt or not replayed["qualified"]:
        raise ValueError("Archived Rubin calibration no longer reproduces its qualified receipt")
    return receipt


def collect(state):
    tracker = state / f"{TRACKER}.json"
    if not tracker.is_file():
        return
    job = json.loads(tracker.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", job_id) or not HEX.fullmatch(digest):
        raise ValueError("Invalid calibration job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        rows = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matches = [row.split("|") for row in rows if row.startswith(job_id + "|")]
        if len(matches) != 1:
            return
        _, slurm, code, node, account, partition = matches[0]
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("Calibration job used an unexpected Slurm account or partition")
        job.update(state=slurm.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(tracker, job)
    status, code = job["state"], job["exitCode"]
    location = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-calibration-{digest[:12]}/calibration-{job_id}"
    if (status == "RUNNING" or status in TERMINAL) and not job.get("tritonProbe") and HEX.fullmatch(job.get("assemblerSha256", "")):
        path = f"{location}/triton-probe.json"
        payload = subprocess.check_output([*SSH, f"if test -s {path}; then cat {path}; fi"], timeout=12)
        if payload.endswith(b"\n"):
            job["tritonProbe"] = check_triton(json.loads(payload), job["assemblerSha256"])
    if status in TERMINAL:
        if status == "COMPLETED" and code == "0:0":
            raw = subprocess.check_output([*SSH, f"cd {location} && tar cf - {' '.join(NATIVE_FILES)}"], timeout=30)
            files = native_files(raw)
            destination = state / TRACKER / job_id
            destination.mkdir(parents=True, exist_ok=True)
            raw_path = destination / "native.tar"
            raw_path.write_bytes(raw)
            descriptor = json.loads((state / f"{RUNTIME_TRACKER}.json").read_bytes())
            runtime_path = state / RUNTIME_TRACKER / job["runtimeJobId"] / "result.json"
            runtime_raw = runtime_path.read_bytes()
            if (descriptor["jobId"] != job["runtimeJobId"]
                    or hashlib.sha256(runtime_raw).hexdigest() != descriptor["resultSha256"]):
                raise ValueError("Calibration runtime does not match its checked preflight")
            try:
                result = check_capture(files, json.loads(runtime_raw), digest, job_id)
            except ValueError as error:
                job.update(collection="unqualified", reason=str(error))
            else:
                result["nativeArchiveSha256"] = hashlib.sha256(raw).hexdigest()
                write_json(destination / "result.json", result)
                job.update(collection="checked" if result["qualified"] else "unqualified", tritonProbe=result["tritonProbe"],
                           resultSha256=hashlib.sha256((destination / "result.json").read_bytes()).hexdigest())
        else:
            job["collection"] = "job_failed"
    write_json(tracker, job)
