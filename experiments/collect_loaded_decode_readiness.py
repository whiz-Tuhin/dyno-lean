"""Collect and check the already-submitted GB300 readiness experiment."""

import argparse
import csv
import fcntl
import json
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from dynosim.capture import json_bytes, sha256
from . import campaign_loop
from .check_loaded_decode_readiness import check_loaded
from .check_prefill_probe_crossover import check_crossover
from .check_trtllm_reference import check_trtllm_reference
from .live_engine_codesign import ARMS, compare, load_plan
from .ops.trtllm_smoke.reference import REFERENCE_KIND as TRTLLM_REFERENCE_KIND


TRACKER = "gb300-loaded-decode-readiness.json"
RESULTS = "gb300-loaded-decode-readiness"
CROSSOVER_RESULTS = "gb300-prefill-probe-crossover"
CROSSOVER_TRACKER = f"{CROSSOVER_RESULTS}.json"
SGLANG_RESULTS = "gb300-sglang-loaded"
SGLANG_TRACKER = f"{SGLANG_RESULTS}.json"
SGLANG_REVERSE_RESULTS = "gb300-sglang-loaded-reverse"
SGLANG_REVERSE_TRACKER = f"{SGLANG_REVERSE_RESULTS}.json"
TRTLLM_RESULTS = "gb300-trtllm-smoke"
TRTLLM_TRACKER = f"{TRTLLM_RESULTS}.json"
TRTLLM_IMAGE = "nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime@sha256:46e8aff664e29cb42d302f557188cba25c2adf69db46671c605424c65bcbeb30"
TRTLLM_REFERENCE = "gb300-trtllm-reference"
RUBIN_RESULTS = "vera-rubin-long-context"
RUBIN_TRACKER = f"{RUBIN_RESULTS}.json"
TERMINAL = {"CANCELLED", "COMPLETED", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "TIMEOUT"}
COLLECTED = {"checked", "readiness_incomplete", "native_ids_absent", "check_failed", "job_failed"}


def check_sglang(captures: Path, staging: Path, _source: Path, output: Path, checker: Path) -> dict:
    plan, digest = load_plan(staging / "plan.json")
    if ((captures / "input-sha256.txt").read_bytes() != (staging / "runtime-inputs.sha256").read_bytes()
            or plan["referenceSlurmJobId"] != "4081486" or len(plan["requests"]) != 720):
        raise ValueError("the SGLang run differs from the sealed wheels, image, or reference plan")
    scope = captures / "arms"
    args = SimpleNamespace(captures=[scope / arm / "capture.json" for arm in ARMS], output=output, checker=checker)
    result = compare(args, plan, digest, scope / "launch-receipt.json")
    hardware = result["gb300"]
    allocation = json.loads((scope / "allocation.json").read_bytes())
    if (hardware["backend"] != "sglang" or hardware["engineVersion"] != plan["referenceEngineVersion"]
            or allocation["modelConfigSha256"] != plan["modelConfigSha256"] or not result["qualityReferenceComplete"]):
        raise ValueError("the loaded SGLang backend, checkpoint, or token reference differs")
    (output / "results.json").write_bytes(json_bytes(result))
    return result


def check_trtllm(captures: Path, staging: Path, _source: Path, output: Path, _checker: Path) -> dict:
    manifest = captures / "inputs.sha256"
    report = captures / "serve" / "smoke.json"
    measured = json.loads(report.read_bytes())
    with (captures / "gpus.csv").open() as inventory:
        devices = list(csv.DictReader(inventory, skipinitialspace=True))
    workers = measured["workerInstanceIds"]
    route = measured["route"]
    if ((captures / "image.txt").read_text().strip() != TRTLLM_IMAGE
            or manifest.read_bytes() != (staging / "inputs.sha256").read_bytes()
            or len({row["uuid"] for row in devices if "GB300" in row["name"]}) != 4
            or measured.get("kind") != "qwen3-0.6b-trtllm-pd-smoke" or measured.get("machine") != "aarch64"
            or measured.get("model") != "Qwen3-0.6B" or measured.get("completionTokens") != 8
            or measured.get("modelConfigSha256") != "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
            or not measured.get("tensorrtLlmVersion") or measured["tensorrtLlmVersion"] == "unknown"
            or workers.keys() != {"prefill", "decode"} or not all(workers.values())
            or len(set(workers.values())) != 2
            or any(route.get(f"{role}_worker_id") != worker for role, worker in workers.items())
            or any(sha256((staging / f"{role}.yaml").read_bytes()) != measured["roleConfigsSha256"][role]
                   for role in workers)):
        raise ValueError("the TensorRT-LLM run did not prove the pinned ARM64 runtime and both worker roles")
    output.mkdir(parents=True)
    result = {"schemaVersion": 1, "kind": TRTLLM_RESULTS, "slurmJobId": captures.parent.name,
              "verified": True, "image": TRTLLM_IMAGE, "nativeSmokeSha256": sha256(report.read_bytes()),
              **{key: measured[key] for key in ("model", "machine", "tensorrtLlmVersion", "completionTokens",
                                               "modelConfigSha256", "roleConfigsSha256")}}
    (output / "results.json").write_bytes(json_bytes(result))
    return result


def check_rubin(captures: Path, staging: Path, _source: Path, output: Path, _checker: Path) -> dict:
    raw = (captures / "long-context.json").read_bytes()
    context = json.loads(raw)
    short = json.loads((captures / "probe_results.json").read_bytes())
    with (captures / "gpus.csv").open() as inventory:
        devices = list(csv.DictReader(inventory, skipinitialspace=True))
    lengths = (2048, 8192, 32768, 65536) * 4
    expected = {"rubin-near-limit": 983040, **{f"rubin-c16-{i:02}": n for i, n in enumerate(lengths)}}
    concurrent = context["concurrent"]
    requests = [context["nearLimit"], *concurrent]
    overlap = min(row["finishNs"] for row in concurrent) - max(row["startNs"] for row in concurrent)
    startup = set((captures / "serve.log").read_text().splitlines())
    if (context.get("kind") != RUBIN_RESULTS + "-qualification" or context.get("schemaVersion") != 1
            or context["model"] != "deepseek-ai/DeepSeek-V4.1-Flash"
            or (context["contextLimit"], context["batchTokens"], context["concurrency"]) != (1048576, 8192, 16)
            or len(requests) != len(expected) or {row["id"]: row["promptTokens"] for row in requests} != expected
            or any(not 0 < row["completionTokens"] <= 8 or row["finishReason"] not in ("stop", "length")
                   or row["startNs"] >= row["finishNs"] for row in requests)
            or context["nearLimit"]["finishNs"] > min(row["startNs"] for row in concurrent)
            or overlap <= 0 or context["sharedWindowMs"] != overlap / 1e6
            or not {"profile=long-context", "context_limit=1048576", "max_sequences=16"} <= startup
            or len(devices) != 4 or len({row["uuid"] for row in devices if "VR NVL72" in row["name"]}) != 4
            or (captures / "profile.txt").read_text().strip() != "long-context"
            or (captures / "model-check.txt").read_text().splitlines()
            != ["config.json: OK", "model.safetensors.index.json: OK"]
            or not (captures / "image-check.txt").read_text().strip().endswith(": OK")
            or short.get("model") != context["model"]
            or len(short["requests"]) != 2
            or any(not 0 < row["completionTokens"] <= 64 for row in short["requests"])):
        raise ValueError("the run did not establish the intended Rubin serving, context or concurrency checks")
    output.mkdir(parents=True)
    result = {"schemaVersion": 1, "kind": RUBIN_RESULTS, "slurmJobId": captures.parent.name, "verified": True,
              "model": context["model"], "contextLimit": context["contextLimit"], "gpuCount": 4,
              "nearLimitPromptTokens": context["nearLimit"]["promptTokens"],
              "completedConcurrentRequests": len(concurrent), "sharedWindowMs": context["sharedWindowMs"],
              "imageSha256": (staging / "image.sha256").read_text().strip(), "contextReceiptSha256": sha256(raw)}
    (output / "results.json").write_bytes(json_bytes(result))
    return result


EXPERIMENTS = {
    RESULTS: (TRACKER, "readiness-loaded", check_loaded, RESULTS),
    CROSSOVER_RESULTS: (CROSSOVER_TRACKER, "prefill-probe-crossover", check_crossover, CROSSOVER_RESULTS),
    SGLANG_RESULTS: (SGLANG_TRACKER, "codesign", check_sglang, "codesign-live-http"),
    SGLANG_REVERSE_RESULTS: (SGLANG_REVERSE_TRACKER, "codesign", check_sglang, "codesign-live-http"),
    TRTLLM_RESULTS: (TRTLLM_TRACKER, "trtllm-smoke", check_trtllm, TRTLLM_RESULTS),
    TRTLLM_REFERENCE: (f"{TRTLLM_REFERENCE}.json", "trtllm-reference", check_trtllm_reference, TRTLLM_REFERENCE_KIND),
    RUBIN_RESULTS: (RUBIN_TRACKER, "job", check_rubin, RUBIN_RESULTS),
}


def finish(job: dict, result: dict, expected_kind: str) -> None:
    checked_job = result.get("slurmJobId") or result.get("gb300", {}).get("slurmJobId")
    if checked_job != job["jobId"] or result.get("kind") != expected_kind:
        raise ValueError("the checked receipt differs from the tracked GB300 job")
    if expected_kind == TRTLLM_REFERENCE_KIND and result.get("collection") == "native_ids_absent":
        job.update(collection="native_ids_absent", completedArms=0, updatedAt=campaign_loop.now())
        return
    arms = (sum(len(phase["arms"]) for phase in result["phases"].values())
            if "phases" in result else len(result.get("arms", ())) or int(result.get("verified", False)))
    job.update(collection="checked" if result.get("readinessQualified", True) else "readiness_incomplete",
               completedArms=arms, updatedAt=campaign_loop.now())


def collect(state: Path, experiment: str = RESULTS) -> None:
    tracker_name, remote_prefix, verify, expected_kind = EXPERIMENTS[experiment]
    tracker = state / tracker_name
    job = campaign_loop.campaign_serving.read(tracker)
    if not job or job.get("collection") in COLLECTED:
        return
    job_id = job.get("jobId")
    if not isinstance(job_id, str) or not job_id.isascii() or not job_id.isdecimal():
        raise ValueError("the tracked Slurm ID must be numeric")
    remote = PurePosixPath(job["runtimeRoot"])
    if not remote.is_relative_to("/lustre/fsw") or ".." in remote.parts:
        raise ValueError("the capture root must use an absolute Lustre path")
    output = state / experiment / job_id
    output.mkdir(parents=True, exist_ok=True)
    with (output / "collect.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        job = campaign_loop.campaign_serving.read(tracker)
        if job.get("jobId") != job_id or job.get("collection") in COLLECTED:
            return
        ssh = ["ssh", "-o", "BatchMode=yes", "lyris-campaign"]
        if experiment == RUBIN_RESULTS:
            host = job.get("cluster")
            if host not in {"rhea", "hecate"}:
                raise ValueError("the Rubin tracker must identify Rhea or Hecate")
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ProxyCommand=/usr/bin/false", host]
        status = subprocess.run(
            [*ssh, f"sacct -X -j {job_id} -n -P -o JobIDRaw,State,ExitCode"],
            capture_output=True, check=True, text=True, timeout=20,
        )
        for line in status.stdout.splitlines():
            recorded_id, slurm_state, exit_code = line.split("|", 2)
            if recorded_id == job_id:
                break
        else:
            raise ValueError(f"Slurm accounting has no allocation row for job {job_id}")
        slurm_state = slurm_state.split()[0].rstrip("+")
        job.update(state=slurm_state, updatedAt=campaign_loop.now())
        if experiment == TRTLLM_REFERENCE and slurm_state in TERMINAL:
            job["exitCode"] = exit_code
        campaign_loop.write_json(tracker, job)
        if slurm_state not in TERMINAL:
            return
        clean_exit = slurm_state == "COMPLETED" and exit_code == "0:0"
        failed_reference = experiment == TRTLLM_REFERENCE and slurm_state == "FAILED"
        if not clean_exit and not failed_reference:
            job.update(collection="job_failed", exitCode=exit_code)
            campaign_loop.write_json(tracker, job)
            return
        checked = output / "checked"
        retained = campaign_loop.campaign_serving.read(checked / "results.json")
        if retained:
            finish(job, retained, expected_kind)
            campaign_loop.write_json(tracker, job)
            campaign_loop.write_showcase(state)
            return
        captures = output / "captures"
        with TemporaryDirectory(dir=output, prefix="collect-") as scratch:
            temp = Path(scratch)
            if not captures.is_dir():
                archive = temp / "captures.tar.gz"
                unpacked = temp / "unpacked"
                unpacked.mkdir()
                path = shlex.quote(str(remote / f"{remote_prefix}-{job_id}"))
                command = f"tar -czf - -C {path} ."
                if failed_reference:
                    command = f"test -d {path} || exit 44\nexec {command}"
                with archive.open("wb") as stream:
                    remote_copy = subprocess.run([*ssh, command], stdout=stream, stderr=subprocess.PIPE, timeout=90)
                if failed_reference and remote_copy.returncode == 44:
                    campaign_loop.write_json(output / "error.json", {"message": "the failed job did not create a capture directory"})
                    job.update(collection="check_failed", updatedAt=campaign_loop.now())
                    campaign_loop.write_json(tracker, job)
                    return
                remote_copy.check_returncode()
                try:
                    with tarfile.open(archive, "r:gz") as compressed:
                        compressed.extractall(unpacked, filter="data")
                except tarfile.TarError as error:
                    raise ValueError("the completed job archive could not be extracted") from error
                unpacked.rename(captures)
            try:
                result = verify(
                    captures, Path(job["staging"]), Path(job["source"]), temp / "checked",
                    campaign_loop.ROOT / ".lake/build/bin/dyno-lean",
                )
                if failed_reference and result.get("collection") != "native_ids_absent":
                    raise ValueError("the TensorRT-LLM reference allocation failed before a clean exit")
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                part = temp / "checked"
                if part.is_dir() and not (output / "partial-check").exists():
                    part.rename(output / "partial-check")
                campaign_loop.write_json(output / "error.json", {"message": str(error)})
                job.update(collection="check_failed", updatedAt=campaign_loop.now())
                campaign_loop.write_json(tracker, job)
                return
            (temp / "checked").rename(checked)
        finish(job, result, expected_kind)
        campaign_loop.write_json(tracker, job)
        campaign_loop.write_showcase(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=campaign_loop.DEFAULT_STATE)
    tracks = parser.add_mutually_exclusive_group()
    tracks.add_argument("--prefill-crossover", dest="experiment", action="store_const", const=CROSSOVER_RESULTS)
    tracks.add_argument("--sglang", dest="experiment", action="store_const", const=SGLANG_RESULTS)
    tracks.add_argument("--sglang-reverse", dest="experiment", action="store_const", const=SGLANG_REVERSE_RESULTS)
    tracks.add_argument("--trtllm", dest="experiment", action="store_const", const=TRTLLM_RESULTS)
    tracks.add_argument("--trtllm-reference", dest="experiment", action="store_const", const=TRTLLM_REFERENCE)
    tracks.add_argument("--rubin", dest="experiment", action="store_const", const=RUBIN_RESULTS)
    parser.set_defaults(experiment=RESULTS)
    args = parser.parse_args()
    collect(args.state.resolve(), args.experiment)


if __name__ == "__main__":
    main()
