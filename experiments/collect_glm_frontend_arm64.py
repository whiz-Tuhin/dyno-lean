"""Collect the actual ARM64 Dynamo frontend smoke and check its captured SSE locally."""

import argparse
import fcntl
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from tarfile import TarError, open as open_tar

from .campaign_loop import DEFAULT_STATE, now, write_json
from .collect_scala_rubin_copy import TERMINAL_FAILURES, ssh_command
from .glm_rubin_handoff_load import (
    EARLY_RECEIVE_ARMS, IDLE_BATCH_ARMS, ORDERS, PROMPTS, WARMUP_ORDERS, verify as verify_handoff_load,
    verify_early_receive, verify_idle_batch,
)
from .glm_rubin_model_token_smoke import ARMS as MODEL_ARMS, PAIR_KIND, SIDECAR_ARMS, TRACE_FILES
from .glm_rubin_padding_trace import verify_padding_trace
from .qualify_glm_c640_frontend_wire import CASES


TRACKER = "glm-c640-frontend-arm64"
MODEL_TRACKER = "glm-rubin-model-token-smoke"
PAIR_TRACKER = PAIR_KIND
HANDOFF_LOAD_TRACKER = "glm-rubin-handoff-load"
HANDOFF_STAGES_TRACKER = "glm-rubin-handoff-stages"
HANDOFF_PHASES_TRACKER = "glm-rubin-handoff-phases"
IDLE_BATCH_TRACKER = "glm-rubin-idle-batch"
EARLY_RECEIVE_TRACKER = "glm-rubin-early-receive"
PADDING_TRACKER = "glm-rubin-padding-trace"
HANDOFF_TRACKERS = (HANDOFF_LOAD_TRACKER, HANDOFF_STAGES_TRACKER, HANDOFF_PHASES_TRACKER, IDLE_BATCH_TRACKER,
                    EARLY_RECEIVE_TRACKER, PADDING_TRACKER)
ACCOUNT = "coreai_mlperf_inference"
PADDING_ACCOUNT = "coreai_comparch_aarwlt"
IMAGE = ("nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@"
         "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4")
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_FILES = ("inputs.sha256", "image.txt", "wire/capture.json", *(f"wire/{name}.sse" for name in CASES))
MODEL_ATTESTATIONS = ("inputs.sha256", "image.txt", "capture.json", "gpus.csv", "model-check.log")
MODEL_RESPONSES = tuple(f"{arm}{suffix}" for arm in MODEL_ARMS for suffix in ("-request.json", ".sse"))


def capture_files(job, model):
    if not model:
        return OUTPUT_FILES
    if job.get("sidecarPair"):
        return MODEL_ATTESTATIONS + tuple(f"{arm}/{name}" for arm in SIDECAR_ARMS
                                         for name in ("capture.json", *MODEL_RESPONSES, *TRACE_FILES))
    if job.get("sidecarSha256"):
        measured = tuple(f"b{block}-p{prompt}.sse" for block in range(len(ORDERS)) for prompt in range(len(PROMPTS)))
        warmups = tuple(f"warm-b{block}-p{prompt}.sse" for block in range(len(WARMUP_ORDERS))
                        for prompt in range(len(PROMPTS))) if job.get("receiveStages") else ()
        if job.get("idleBatchTrial") or job.get("earlyReceiveTrial"):
            arms = EARLY_RECEIVE_ARMS if job.get("earlyReceiveTrial") else IDLE_BATCH_ARMS
            return (*MODEL_ATTESTATIONS, *TRACE_FILES,
                    *(f"{arm}-{name}" for arm in arms for name in (*measured, *warmups)))
        return (*MODEL_ATTESTATIONS, *TRACE_FILES, *measured, *warmups)
    return MODEL_ATTESTATIONS + MODEL_RESPONSES + (TRACE_FILES if job.get("captureTraces") is True else ())


def verified_files(raw, job, *, model=False):
    expected = capture_files(job, model)
    try:
        with open_tar(fileobj=BytesIO(raw), mode="r:") as archive:
            members = archive.getmembers()
            if (len(members) != len(expected) or {m.name for m in members} != set(expected) or
                    any(not member.isfile() or member.size > (16_777_216 if job.get("sidecarSha256")
                        and member.name in TRACE_FILES else 1_048_576) or
                        (not member.size and Path(member.name).name not in TRACE_FILES) for member in members)):
                raise ValueError("ARM64 capture archive differs from the expected files")
            files = {name: archive.extractfile(name).read() for name in expected}
    except TarError as error:
        raise ValueError("could not read the ARM64 capture archive") from error
    capture = json.loads(files["capture.json" if model else "wire/capture.json"])
    if (sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"] or
            files["image.txt"].decode().strip() != IMAGE or
            capture["slurmJobId"] != job["jobId"]):
        raise ValueError("ARM64 capture identity does not match the submitted job")
    if model:
        if pair := job.get("sidecarPair"):
            if capture.get("kind") != PAIR_KIND or capture.get("sidecarPair") != pair:
                raise ValueError("stock/candidate sidecars differ from the submitted build")
            for arm in SIDECAR_ARMS:
                arm_capture = json.loads(files[f"{arm}/capture.json"])
                if (arm_capture.get("sidecarBinarySha256") != pair["binariesSha256"][arm]
                        or "traceArtifacts" not in arm_capture):
                    raise ValueError(f"the {arm} capture did not use its attested sidecar and traces")
        elif job.get("sidecarSha256"):
            if capture.get("sidecarBinarySha256") != job["sidecarSha256"] or "traceArtifacts" not in capture:
                raise ValueError("the handoff run did not use its attested OpenEngine sidecar and traces")
        else:
            if (job.get("captureTraces") is True) != ("traceArtifacts" in capture):
                raise ValueError("model smoke tracing differs from the submitted capture mode")
            if job.get("sidecarBinarySha256") != capture.get("sidecarBinarySha256"):
                raise ValueError("model smoke used a different sidecar binary from its submission")
        inventory = files["gpus.csv"].decode().splitlines()[1:]
        if (len(inventory) != 4 or any(row.split(",")[2].strip() != "10.7" for row in inventory) or
                files["model-check.log"].decode().splitlines() != ["config.json: OK", "model.safetensors.index.json: OK"]):
            raise ValueError("model smoke did not verify the GLM manifest and four Rubin GPUs")
    elif capture["architecture"] != "aarch64":
        raise ValueError("the frontend smoke did not use ARM64")
    return files


def collect(state=DEFAULT_STATE, *, name=TRACKER):
    if name not in (TRACKER, MODEL_TRACKER, PAIR_TRACKER, *HANDOFF_TRACKERS):
        raise ValueError("unknown ARM64 frontend diagnostic")
    tracker = state / f"{name}.json"
    with (state / f"{name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return json.loads(tracker.read_bytes())
        return collect_locked(state, tracker, name)


def collect_locked(state, tracker, name):
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending":
        return job
    identifier, digest = job["jobId"], job["inputManifestSha256"]
    model = name != TRACKER
    paired = name == PAIR_TRACKER
    handoff = name in HANDOFF_TRACKERS
    idle_batch = name == IDLE_BATCH_TRACKER
    early_receive = name == EARLY_RECEIVE_TRACKER
    padding_trace = name == PADDING_TRACKER
    handoff_phases = name == HANDOFF_PHASES_TRACKER
    experiment = {TRACKER: "frontend-wire", MODEL_TRACKER: "model-token", PAIR_TRACKER: "model-token-pair",
                  HANDOFF_LOAD_TRACKER: "handoff-load", HANDOFF_STAGES_TRACKER: "handoff-stages",
                  HANDOFF_PHASES_TRACKER: "handoff-phases", IDLE_BATCH_TRACKER: "idle-batch",
                  EARLY_RECEIVE_TRACKER: "early-receive", PADDING_TRACKER: "padding-trace"}[name]
    expected_account = PADDING_ACCOUNT if padding_trace else ACCOUNT
    remote = f"/lustre/fsw/{expected_account}/tkhare/research/dyno-lean-glm-{experiment}-{digest[:12]}"
    identity = (job["cluster"], job["account"], job["partition"], job["remoteStage"], job["image"])
    if (identity != ("rhea", expected_account, "backfill", remote, IMAGE) or
            not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or paired != bool(job.get("sidecarPair"))
            or (handoff and name != HANDOFF_LOAD_TRACKER) != bool(job.get("receiveStages"))
            or ((handoff_phases or padding_trace) and not job.get("requireLocalReady"))
            or idle_batch != bool(job.get("idleBatchTrial"))
            or early_receive != bool(job.get("earlyReceiveTrial"))
            or handoff != bool(re.fullmatch(r"[0-9a-f]{64}", job.get("sidecarSha256", "")))):
        raise ValueError("unexpected ARM64 frontend job identity")
    listing = subprocess.check_output([*ssh_command(),
        f"sacct -X -j {identifier} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition,NNodes,Elapsed"],
        text=True, timeout=5)
    rows = [line.split("|") for line in listing.splitlines() if line.startswith(identifier + "|")]
    if len(rows) != 1:
        return job
    _, slurm, exit_code, node, account, partition, allocation, elapsed = rows[0]
    if (account, partition, allocation) != (expected_account, "backfill", "1"):
        raise ValueError("the ARM64 smoke used an unexpected allocation")
    slurm = slurm.split()[0].rstrip("+")
    job.update(state=slurm, exitCode=exit_code, node=node, elapsed=elapsed, updatedAt=now())
    out = f"{remote}/job-{identifier}"
    local = state / name / identifier
    if paired and slurm == "RUNNING":
        try:
            job["activeArm"] = subprocess.check_output([*ssh_command(),
                f"if test -s {out}/candidate/capture.json; then printf 'artifacts-written'; "
                f"elif test -d {out}/candidate; then printf 'candidate'; "
                f"elif test -s {out}/stock/capture.json; then printf 'stock-written'; "
                f"elif test -d {out}/stock; then printf 'stock'; else printf 'starting'; fi"],
                text=True, timeout=3)
        except subprocess.SubprocessError:
            job.pop("activeArm", None)
    if slurm == "COMPLETED" and exit_code == "0:0":
        if model:
            members = " ".join(file for file in capture_files(job, model) if file != "inputs.sha256")
            archive = f"tar -cf - -C {remote} inputs.sha256 -C {out} {members}"
        else:
            archive = f"tar -cf - -C {out} {' '.join(OUTPUT_FILES)}"
        raw = subprocess.check_output([*ssh_command(), archive], timeout=15 if handoff else 5)
        files = verified_files(raw, job, model=model)
        for name, content in files.items():
            path = local / name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            path.write_bytes(content)
        if idle_batch:
            verdict = verify_idle_batch(local, job["sidecarSha256"], ROOT / ".lake/build/bin/dyno-lean")
        elif early_receive:
            verdict = verify_early_receive(local, job["sidecarSha256"], ROOT / ".lake/build/bin/dyno-lean")
        elif padding_trace:
            verdict = verify_padding_trace(local, job["sidecarSha256"], ROOT / ".lake/build/bin/dyno-lean")
        elif handoff:
            verdict = verify_handoff_load(local, job["sidecarSha256"], ROOT / ".lake/build/bin/dyno-lean",
                                          receive_stages=bool(job.get("receiveStages")),
                                          require_local_ready=bool(job.get("requireLocalReady")),
                                          handoff_phases=handoff_phases)
        else:
            python = job["verifierPython"]
            if not Path(python).is_absolute():
                raise ValueError("the AgentX verifier requires its pinned absolute interpreter path")
            capture_path = local if model else local / "wire"
            module = "experiments.glm_rubin_model_token_smoke" if model else "experiments.qualify_glm_c640_frontend_wire"
            command = [python, "-B", "-m", module, "--verify-capture", str(capture_path)]
            if model:
                command.extend(("--output", str(capture_path / "result.json")))
            subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": job["verifierPythonPath"]}, check=True, timeout=4)
            verdict = json.loads((capture_path / "result.json").read_bytes())
        verdict.update(image=IMAGE, inputManifestSha256=digest, slurmState=slurm, slurmExitCode=exit_code,
                       account=account, partition=partition, node=node, elapsed=elapsed)
        write_json(local / "result.json", verdict)
        job.update(collection="checked", resultSha256=sha256((local / "result.json").read_bytes()).hexdigest())
    elif slurm in TERMINAL_FAILURES or slurm == "COMPLETED":
        worker_logs = ("prefill-engine.log", "decode-engine.log", "prefill-sidecar.log", "decode-sidecar.log",
                       "frontend.log", "otel-collector.log")
        if paired:
            logs = ("launch.log", *(f"{arm}/{log}" for arm in SIDECAR_ARMS for log in worker_logs))
        else:
            logs = ("launch.log", *worker_logs) if model else ("capture.log",)
        paths = " ".join(f"{out}/{log}" for log in logs)
        log = subprocess.check_output([*ssh_command(), f"tail -n 70 {remote}/slurm-{identifier}.log {paths} 2>/dev/null || true"],
                                      timeout=5)
        local.mkdir(parents=True, exist_ok=True, mode=0o700)
        (local / "failure.log").write_bytes(log)
        job.update(collection="job_failed", logSha256=sha256(log).hexdigest())
    write_json(tracker, job)
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--name", choices=(TRACKER, MODEL_TRACKER, PAIR_TRACKER, *HANDOFF_TRACKERS),
                        default=TRACKER)
    args = parser.parse_args()
    print(json.dumps(collect(args.state, name=args.name), sort_keys=True))
