"""Validate and archive the one-node SCALA host-to-GPU copy diagnostic."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
import subprocess
import tarfile

from .campaign_loop import DEFAULT_STATE, ROOT, now, write_json
from .scala_rubin_copy import check_gpu_inventory

TRACKER = "scala-rubin-copy"
RUN_ORDER = ("local", "opposite", "opposite", "local", "opposite", "local", "local", "opposite")
FILES = ("input-check.txt", "results.sha256", "copy.jsonl", "gpus.csv")
IMAGE = ("/lustre/fsw/coreai_mlperf_inference/tkhare/agentx/images/"
         "trtllm-k31-agentx-opt-1.4.0a0.dev202611250531.sqsh")
TERMINAL_FAILURES = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
                     "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT"}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def verify_manifest(manifest, expected):
    lines = [line.split("  ", 1) for line in manifest.decode().splitlines()]
    if len(lines) != len(expected) or dict((name, digest) for digest, name in lines) != expected:
        raise ValueError("captured manifest does not match its expected files and digests")


def copy_artifact(raw):
    header, *cases, end = [json.loads(line) for line in raw.splitlines()]
    size, page = header["sizeBytes"], header["pageSizeBytes"]
    local, opposite = header["gpuLocalNuma"], header["gpuOppositeNuma"]
    nodes = sorted(set(local))
    if (size != 4 << 30 or type(page) is not int or page not in {4096, 16384, 65536}
            or (header["iterations"], header["repeats"], header["copyKind"]) != (8, 3, "CUDA copy engine")
            or len(local) != 4 or len(nodes) != 2 or any(type(node) is not int or node < 0 for node in nodes)
            or any(local.count(node) != 2 for node in nodes)
            or opposite != [next(node for node in nodes if node != own) for own in local]
            or end != {"complete": True}):
        raise ValueError("unexpected copy topology, buffer, repeat count or incomplete run")

    solo = [local.index(node) for node in nodes]
    expected_cases = [(f"one_gpu{device}_opposite", [device], opposite, "soloOpposite") for device in solo]
    for index, mode in enumerate(RUN_ORDER, 1):
        placement, arm = (local, "fourLocal") if mode == "local" else (opposite, "fourOpposite")
        expected_cases.append((f"four_gpu_{index}_{mode}", list(range(4)), placement, arm))
    if len(cases) != len(expected_cases):
        raise ValueError("copy experiment is missing a solo or balanced four-GPU case")

    rates = {"soloOpposite": [], "fourLocal": [], "fourOpposite": []}
    for record, (name, devices, placement, arm) in zip(cases, expected_cases):
        workers = record["workers"]
        if record["case"] != name or record["hostmem"] != "thp" or [w["gpu"] for w in workers] != devices:
            raise ValueError(f"{name} has an unexpected case order, host allocation mode or worker count")
        for worker in workers:
            node = placement[worker["gpu"]]
            pages = worker["mem"]["h2d"]["nodes"]
            count = pages.get(str(node))
            if (worker["node"] != node or worker["dir"] != "h2d" or set(pages) != {str(node)}
                    or type(count) is not int or count * page < size):
                raise ValueError(f"{name} does not report full buffer coverage on the requested node")
        repeats = [entry["h2d"] for entry in record["aggregate_reps"]]
        if (len(repeats) != 3 or any(type(rate) not in (int, float) or not isfinite(rate) or rate <= 0
                                      for rate in repeats)
                or round(median(repeats), 1) != record["median_aggregate_GBps"]["h2d"]):
            raise ValueError(f"{name} does not contain three positive rates and their matching median")
        rates[arm].append([round(rate * 1000) for rate in repeats])
    return {"schemaVersion": 1, "kind": "scala-copy-concurrency", **rates}


def ssh_command():
    socket = Path.home() / ".ssh/sockets/tkhare-mfa@login-rhea.nvidia.com-22"
    return ("ssh", "-T", "-o", "ControlMaster=no", "-S", str(socket), "-o", "BatchMode=yes", "-o",
            "ConnectTimeout=5", "-o", "ProxyCommand=/usr/bin/false", "rhea")


def collect(state=DEFAULT_STATE):
    tracker = state / f"{TRACKER}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputsManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", identifier) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("unexpected SCALA copy job identity")
    remote = f"/lustre/fsw/coreai_mlperf_inference/tkhare/research/dyno-lean-scala-copy-{digest[:12]}"
    raw = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"],
        text=True, timeout=18)
    rows = [line.split("|") for line in raw.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, node, account, partition, nodes = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("SCALA copy job used an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, node=node, updatedAt=now())
    directory = state / TRACKER / identifier
    scratch = f"{remote}/job-{identifier}"
    if slurm in TERMINAL_FAILURES or (slurm == "COMPLETED" and exit_code != "0:0"):
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        log = subprocess.check_output([*ssh_command(),
            f"tail -n 40 {remote}/slurm-{identifier}.log {scratch}/copy.log 2>/dev/null || true"], timeout=20)
        (directory / "error.log").write_bytes(log)
        job.update(collection="job_failed")
    elif slurm == "COMPLETED":
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        names = ("inputs.sha256", *(f"job-{identifier}/{filename}" for filename in FILES))
        raw_archive = subprocess.check_output([*ssh_command(),
            f"cd {remote} && tar -cf - {' '.join(names)}"], timeout=20)
        try:
            with tarfile.open(fileobj=io.BytesIO(raw_archive)) as archive:
                if archive.getnames() != list(names) or any(not item.isfile() for item in archive):
                    raise ValueError("unexpected files in the SCALA archive")
                captured = {Path(name).name: archive.extractfile(name).read() for name in names}
            manifest = captured["inputs.sha256"]
            stage = Path(job["stage"])
            if nodes != "1" or sha256(manifest) != digest:
                raise ValueError("captured allocation or input manifest does not match the submitted job")
            source_names = ("h2d_bw.py", "scala_rubin_copy.py", "scala-rubin-copy.sbatch")
            verify_manifest(manifest, {name: sha256((stage / name).read_bytes()) for name in source_names})
            checks = captured["input-check.txt"].decode().splitlines()
            if checks != [f"{name}: OK" for name in ("inputs.sha256", *source_names, IMAGE)]:
                raise ValueError("the compute node did not verify every input and the pinned image")
            verify_manifest(captured["results.sha256"], {name: sha256(captured[name])
                                                        for name in ("copy.jsonl", "gpus.csv")})
            for filename, content in captured.items():
                (directory / filename).write_bytes(content)
            check_gpu_inventory(directory / "gpus.csv")
            artifact = copy_artifact(captured["copy.jsonl"])
            artifact_path = directory / "lean-input.json"
            write_json(artifact_path, artifact)
            verdict = json.loads(subprocess.check_output([str(ROOT / ".lake/build/bin/dyno-lean"),
                "check-scala-copy-concurrency", str(artifact_path)], timeout=10))
            if verdict["status"] != "accepted" or verdict["reason"] != "scala_copy_concurrency_checked":
                raise ValueError("Lean did not accept the balanced copy trial")
        except (ValueError, KeyError, TypeError, OSError, tarfile.TarError, subprocess.SubprocessError) as error:
            write_json(directory / "failure.json", {"message": str(error)})
            job.update(collection="check_failed")
        else:
            result = directory / "result.json"
            write_json(result, {"schemaVersion": 1, "kind": "scala-rhea-copy-concurrency", "slurmJobId": identifier,
                "scope": "one Rubin tray, CUDA host-to-device copy engine", "node": node,
                "inputsManifestSha256": digest, "rawFileSha256": {name: sha256(captured[name]) for name in captured},
                "leanInput": artifact, "leanVerdict": verdict})
            job.update(collection="checked", resultSha256=sha256(result.read_bytes()))
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    print(json.dumps(collect(parser.parse_args().state), indent=2))
