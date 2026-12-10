"""Collect the readback of the pinned Rubin GLM build container."""

import json
import re
import subprocess

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, sha256, ssh_command
from .prepare_glm_rubin_release_build import (
    ADAPTER, CLIENT_REVISION, ENGINE_REVISION, MOVER, PACKAGE_NAME, RUBIN_ADAPTER_SHA256,
    RUBIN_MOVER_SHA256,
)
from .qualify_glm_rubin_dep16_padding import EXECUTOR_SHA


TRACKER = "glm-rubin-private-image"
ALTERNATE_TRACKER = "glm-rubin-release-build-probe"
DEPENDENCIES_TRACKER = "glm-rubin-release-build-dependencies"
ENGINE_TRACKER = "glm-rubin-release-engine-build"
RELEASE_READBACK_TRACKER = "glm-rubin-release-readback"
SRT_RUNTIME_TRACKER = "glm-rubin-srt-runtime"


def release_readback(remote, identifier, complete):
    output = f"{remote}/job-{identifier}"
    installed_file = f"{output}/installed.json"
    command = (f"set -eu; cd {output}; sha256sum --strict --quiet -c completed.sha256; cat installed.json"
               if complete else f"if test -s {installed_file}; then cat {installed_file}; fi")
    raw = subprocess.check_output([*ssh_command(), command], timeout=6)
    if not raw and not complete:
        return None
    installed = json.loads(raw)
    hashes = installed["sourceSha256"]
    if (installed["architecture"] != "aarch64" or installed["cudaCapability"] != [10, 7]
            or not re.fullmatch(r"[a-f0-9]{64}", hashes["scheduler"])
            or any(value is not None and not re.fullmatch(r"[a-f0-9]{64}", value) for value in hashes.values())):
        raise ValueError("expected an ARM64 release readback on Vera Rubin")
    if complete:
        checkout = subprocess.check_output([*ssh_command(), f"set -eu; cd {output}; "
            "cat source-revision.txt checkout.sha256"], text=True, timeout=6).splitlines()
        if (len(checkout) != 3 or checkout[0] != ENGINE_REVISION
                or checkout[1] != f"{EXECUTOR_SHA}  tensorrt_llm/_torch/pyexecutor/py_executor.py"
                or not re.fullmatch(r"[a-f0-9]{64}  scripts/build_wheel.py", checkout[2])):
            raise ValueError("the compute-node checkout differs from the pinned engine and scheduler")
    return {"kind": "glm-rubin-release-readback", "slurmJobId": identifier, "installed": installed,
            "installedSchedulerMatches": hashes["scheduler"] == EXECUTOR_SHA,
            "installedAgentxMatches": installed["agentxClientPresent"] and installed["agentxClientRevision"] == CLIENT_REVISION,
            "nativeCheckoutChecked": complete, "imageCompilationMeasured": False}


def engine_readback(remote, identifier):
    output = f"{remote}/job-{identifier}"
    expected_files = (PACKAGE_NAME, "engine-readback.json", "mooncake.ldd")
    raw = subprocess.check_output([*ssh_command(), f"set -eu; cd {output}; "
        "tail -n 2 completed.sha256 | sha256sum --strict --quiet -c -; "
        f"stat -c %s {PACKAGE_NAME}; cat engine-readback.json completed.sha256"], text=True, timeout=6)
    size, readback, *checks = raw.splitlines()
    evidence = json.loads(readback)
    hashes = [line.split("  ", 1) for line in checks]
    if (int(size) <= 0 or tuple(name for _, name in hashes) != expected_files
            or not all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest, _ in hashes)
            or evidence["sourceRevision"] != ENGINE_REVISION or evidence["clientRevision"] != CLIENT_REVISION
            or evidence["cudaCapability"] != [10, 7]
            or evidence["sourceSha256"] != {ADAPTER: RUBIN_ADAPTER_SHA256, MOVER: RUBIN_MOVER_SHA256}):
        raise ValueError("the rebuilt image readback differs from its source, geometry or artifact pins")
    return {**evidence, "slurmJobId": identifier, "imagePath": f"{output}/{PACKAGE_NAME}",
            "imageBytes": int(size), "outputSha256": {name: digest for digest, name in hashes}}


def collect(state=DEFAULT_STATE, *, name=TRACKER):
    tracker = state / f"{name}.json"
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputManifestSha256"]
    if job["cluster"] != "rhea" or not re.fullmatch(r"\d+", identifier) or not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("unexpected Rubin base image job identity")

    listing = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes"],
        text=True, timeout=6)
    rows = [line.split("|") for line in listing.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, nodes, account, partition, allocation = rows[0]
    if (account, partition) != (job["account"], job["partition"]):
        raise ValueError("Rubin base image job used an unexpected account or partition")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, nodes=nodes, updatedAt=now())
    if slurm == "COMPLETED" or slurm in TERMINAL_FAILURES:
        log_name = f"slurm-{identifier}.log"
        if name == RELEASE_READBACK_TRACKER:
            remote = ("/lustre/fsw/coreai_comparch_inferencex/tkhare/research/"
                      f"dyno-lean-glm-release-readback-{digest[:12]}")
            if job.get("remoteStage") != remote:
                raise ValueError("unexpected release readback directory")
        elif name == SRT_RUNTIME_TRACKER:
            remote = f"/lustre/fsw/coreai_comparch_inferencex/tkhare/research/dyno-lean-rubin-srt-{digest[:12]}"
            if job.get("remoteStage") != remote or not re.fullmatch(r"[a-f0-9]{64}", job.get("lockSha256", "")):
                raise ValueError("unexpected ARM64 SRT runtime directory or lock")
            log_name = f"arm64-runtime-{identifier}.log"
        else:
            purpose = {DEPENDENCIES_TRACKER: "dependencies", ENGINE_TRACKER: "engine"}.get(name, "base")
            remote = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-glm-rubin-{purpose}-{digest[:12]}"
        log = subprocess.check_output([*ssh_command(),
            f"file={remote}/{log_name}; if test -f \"$file\"; then tail -n 120 \"$file\"; fi"], timeout=6)
        evidence = state / name / identifier
        evidence.mkdir(parents=True, exist_ok=True, mode=0o700)
        (evidence / "base-image.log").write_bytes(log)
        complete = (allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0"
                    and all(part in log for part in (b"inputs.sha256: OK", b"base.sbatch: OK", b"git-lfs/"))
                    and (b"Cuda compilation tools" in log or b"Cuda compiler driver" in log))
        if name == DEPENDENCIES_TRACKER and allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0":
            output_files = ("dependencies.sha256", "mooncake/lib/libtransfer_engine.so", "tools/git-lfs")
            checks = subprocess.check_output([*ssh_command(), f"set -eu; cd {remote}/job-{identifier}; "
                "sed 's@  /output/@  @' dependencies.sha256 | sha256sum --strict --quiet -c -; "
                f"sha256sum {' '.join(output_files)}"], text=True, timeout=6)
            hashes = [line.split("  ", 1) for line in checks.splitlines()]
            complete = (tuple(name for _, name in hashes) == output_files
                        and all(re.fullmatch(r"[a-f0-9]{64}", digest) for digest, _ in hashes))
            if complete:
                job["outputSha256"] = {name: digest for digest, name in hashes}
        if name == ENGINE_TRACKER and allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0":
            engine = engine_readback(remote, identifier)
            write_json(evidence / "engine-image.json", engine)
            job.update(imagePath=engine["imagePath"], imageBytes=engine["imageBytes"],
                       imageSha256=engine["outputSha256"][PACKAGE_NAME])
            complete = True
        if name == RELEASE_READBACK_TRACKER:
            complete = allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0"
            if readback := release_readback(remote, identifier, complete):
                path = evidence / "result.json"
                write_json(path, readback)
                job.update(resultSha256=sha256(path.read_bytes()), installedSchedulerMatches=readback["installedSchedulerMatches"],
                           installedAgentxMatches=readback["installedAgentxMatches"], nativeCheckoutChecked=readback["nativeCheckoutChecked"])
        if name == SRT_RUNTIME_TRACKER:
            python = re.search(rb"(?m)^(3\.12\.[0-9]+) aarch64$", log)
            complete = (allocation == "1" and slurm == "COMPLETED" and exit_code == "0:0" and python is not None
                        and all(marker in log for marker in (b"uv.lock: OK", b"srtctl ", b"nats-server:",
                                                             b"etcd Version:", b"etcdctl version:")))
            if complete:
                result = {"kind": "glm-rubin-srt-arm64-runtime", "slurmJobId": identifier, "architecture": "aarch64",
                          "sourceRevision": job["sourceRevision"], "runtimeArchiveSha256": digest,
                          "dependencyLockSha256": job["lockSha256"], "pythonVersion": python[1].decode(),
                          "logSha256": sha256(log)}
                path = evidence / "result.json"
                write_json(path, result)
                job.update(resultSha256=sha256(path.read_bytes()))
        collection = "checked" if complete else "check_failed"
        if slurm != "COMPLETED" or exit_code != "0:0":
            collection = "job_failed"
        job.update(collection=collection, logSha256=sha256(log))
        if b"403 Forbidden" in log:
            job["failureReason"] = "base_image_registry_forbidden"
    write_json(tracker, job)
    return job
