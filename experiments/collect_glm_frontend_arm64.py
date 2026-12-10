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
    EARLY_RECEIVE_ARMS, IDLE_BATCH_ARMS, ORDERS, PADDING_ELISION_ARMS, PROMPTS, WARMUP_ORDERS, verify as verify_handoff_load,
    verify_early_receive, verify_idle_batch,
)
from .glm_rubin_model_token_smoke import ARMS as MODEL_ARMS, PAIR_KIND, SIDECAR_ARMS, TRACE_FILES
from .glm_rubin_padding_trace import verify_padding_elision, verify_padding_trace
from .qualify_glm_c640_frontend_wire import CASES


TRACKER = "glm-c640-frontend-arm64"
MODEL_TRACKER = "glm-rubin-model-token-smoke"
PAIR_TRACKER = PAIR_KIND
HANDOFF_LOAD_TRACKER = "glm-rubin-handoff-load"
HANDOFF_STAGES_TRACKER = "glm-rubin-handoff-stages"
HANDOFF_PHASES_TRACKER = "glm-rubin-handoff-phases"
IDLE_BATCH_TRACKER = "glm-rubin-idle-batch"
EARLY_RECEIVE_TRACKER = "glm-rubin-early-receive"
RECEIVE_POLL_TRACKER = "glm-rubin-receive-poll"
PADDING_TRACKER = "glm-rubin-padding-trace"
PADDING_ELISION_TRACKER = "glm-rubin-padding-elision"
HANDOFF_TRACKERS = (HANDOFF_LOAD_TRACKER, HANDOFF_STAGES_TRACKER, HANDOFF_PHASES_TRACKER, IDLE_BATCH_TRACKER,
                    EARLY_RECEIVE_TRACKER, RECEIVE_POLL_TRACKER, PADDING_TRACKER, PADDING_ELISION_TRACKER)
ACCOUNT = "coreai_mlperf_inference"
PADDING_ACCOUNT = "coreai_comparch_aarwlt"
PADDING_ELISION_ACCOUNT = "coreai_comparch_inferencex"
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
        elif job.get("paddingElisionTrial"):
            arms = PADDING_ELISION_ARMS
        else:
            arms = ()
        if arms:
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


def collect(state=DEFAULT_STATE, *, name=TRACKER, retry_check=False):
    if name not in (TRACKER, MODEL_TRACKER, PAIR_TRACKER, *HANDOFF_TRACKERS):
        raise ValueError("unknown ARM64 frontend diagnostic")
    tracker = state / f"{name}.json"
    with (state / f"{name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return json.loads(tracker.read_bytes())
        return collect_locked(state, tracker, name, retry_check=retry_check)


def verify_completed_capture(local, name, job):
    model = name != TRACKER
    lean = ROOT / ".lake/build/bin/dyno-lean"
    if name == IDLE_BATCH_TRACKER:
        return verify_idle_batch(local, job["sidecarSha256"], lean)
    if name in (EARLY_RECEIVE_TRACKER, RECEIVE_POLL_TRACKER):
        return verify_early_receive(local, job["sidecarSha256"], lean, receive_poll_brackets=name == RECEIVE_POLL_TRACKER)
    if name == PADDING_TRACKER:
        return verify_padding_trace(local, job["sidecarSha256"], lean)
    if name == PADDING_ELISION_TRACKER:
        return verify_padding_elision(local, job["sidecarSha256"], lean)
    if name in HANDOFF_TRACKERS:
        return verify_handoff_load(local, job["sidecarSha256"], lean, receive_stages=bool(job.get("receiveStages")),
                                   require_local_ready=bool(job.get("requireLocalReady")),
                                   handoff_phases=name == HANDOFF_PHASES_TRACKER)

    python = job["verifierPython"]
    if not Path(python).is_absolute():
        raise ValueError("the AgentX verifier requires its pinned absolute interpreter path")
    capture_path = local if model else local / "wire"
    module = "experiments.glm_rubin_model_token_smoke" if model else "experiments.qualify_glm_c640_frontend_wire"
    command = [python, "-B", "-m", module, "--verify-capture", str(capture_path)]
    if model:
        command.extend(("--output", str(capture_path / "result.json")))
    subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": job["verifierPythonPath"]}, check=True, timeout=4)
    return json.loads((capture_path / "result.json").read_bytes())


def record_check_failure(local, job, phase, reason):
    local.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = local / "check-failure.json"
    write_json(path, {"kind": "glm-arm64-capture-check-failure", "slurmJobId": job["jobId"],
                      "inputManifestSha256": job["inputManifestSha256"], "stage": phase, "reason": reason[:512]})
    job.update(collection="check_failed", checkFailureStage=phase, failureSha256=sha256(path.read_bytes()).hexdigest())


def collect_locked(state, tracker, name, *, retry_check=False):
    job = json.loads(tracker.read_bytes())
    if job["collection"] != "pending" and not (retry_check and job["collection"] == "check_failed"):
        return job
    identifier, digest = job["jobId"], job["inputManifestSha256"]
    model = name != TRACKER
    paired = name == PAIR_TRACKER
    handoff = name in HANDOFF_TRACKERS
    idle_batch = name == IDLE_BATCH_TRACKER
    early_receive = name in (EARLY_RECEIVE_TRACKER, RECEIVE_POLL_TRACKER)
    padding_trace = name == PADDING_TRACKER
    padding_elision = name == PADDING_ELISION_TRACKER
    handoff_phases = name == HANDOFF_PHASES_TRACKER
    experiment = {TRACKER: "frontend-wire", MODEL_TRACKER: "model-token", PAIR_TRACKER: "model-token-pair",
                  HANDOFF_LOAD_TRACKER: "handoff-load", HANDOFF_STAGES_TRACKER: "handoff-stages",
                  HANDOFF_PHASES_TRACKER: "handoff-phases", IDLE_BATCH_TRACKER: "idle-batch",
                  EARLY_RECEIVE_TRACKER: "early-receive", RECEIVE_POLL_TRACKER: "receive-poll", PADDING_TRACKER: "padding-trace",
                  PADDING_ELISION_TRACKER: "padding-elision"}[name]
    expected_account = {PADDING_TRACKER: PADDING_ACCOUNT,
                        PADDING_ELISION_TRACKER: PADDING_ELISION_ACCOUNT,
                        RECEIVE_POLL_TRACKER: PADDING_ELISION_ACCOUNT}.get(name, ACCOUNT)
    remote = f"/lustre/fsw/{expected_account}/tkhare/research/dyno-lean-glm-{experiment}-{digest[:12]}"
    identity = (job["cluster"], job["account"], job["partition"], job["remoteStage"], job["image"])
    if (identity != ("rhea", expected_account, "backfill", remote, IMAGE) or
            not re.fullmatch(r"[0-9]+", identifier) or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or paired != bool(job.get("sidecarPair"))
            or (handoff and name != HANDOFF_LOAD_TRACKER) != bool(job.get("receiveStages"))
            or ((handoff_phases or padding_trace or padding_elision) and not job.get("requireLocalReady"))
            or idle_batch != bool(job.get("idleBatchTrial"))
            or early_receive != bool(job.get("earlyReceiveTrial"))
            or (name == RECEIVE_POLL_TRACKER) != bool(job.get("receivePollBrackets"))
            or padding_elision != bool(job.get("paddingElisionTrial"))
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
    if retry_check:
        job.update(collection="pending")
    job.pop("collectionError", None)
    job.pop("checkFailureStage", None)
    job.pop("failureSha256", None)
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
        # Preserve the Slurm observation even when the archive or verifier is temporarily unavailable.
        write_json(tracker, job)
        if model:
            members = " ".join(file for file in capture_files(job, model) if file != "inputs.sha256")
            archive = (f"test -f {remote}/inputs.sha256 || exit 44; cd {out} || exit 44; "
                       f"for member in {members}; do test -f \"$member\" || exit 44; done; "
                       f"tar -cf - -C {remote} inputs.sha256 -C {out} {members}")
        else:
            members = " ".join(OUTPUT_FILES)
            archive = (f"cd {out} || exit 44; for member in {members}; do test -f \"$member\" || exit 44; done; "
                       f"tar -cf - {members}")
        phase = "archive download"
        try:
            raw = subprocess.check_output([*ssh_command(), archive], timeout=15 if handoff else 5)
            phase = "capture identity"
            files = verified_files(raw, job, model=model)
            for filename, content in files.items():
                path = local / filename
                path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                path.write_bytes(content)
            phase = "evidence verification"
            verdict = verify_completed_capture(local, name, job)
            verdict.update(image=IMAGE, inputManifestSha256=digest, slurmState=slurm, slurmExitCode=exit_code,
                           account=account, partition=partition, node=node, elapsed=elapsed)
            write_json(local / "result.json", verdict)
            job.update(collection="checked", resultSha256=sha256((local / "result.json").read_bytes()).hexdigest())
        except subprocess.CalledProcessError as error:
            if phase == "archive download" and error.returncode != 44:
                job["collectionError"] = "archive transfer interrupted, retrying"
            else:
                reason = ("the completed allocation lacks a required capture file" if phase == "archive download"
                          else f"verifier exited with status {error.returncode}")
                record_check_failure(local, job, phase, reason)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            record_check_failure(local, job, phase, str(error))
        except (OSError, subprocess.TimeoutExpired):
            job["collectionError"] = f"{phase} interrupted, retrying"
    elif slurm in TERMINAL_FAILURES or slurm == "COMPLETED":
        write_json(tracker, job)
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
    parser.add_argument("--retry-check", action="store_true", help="recheck a completed allocation after a capture failure")
    args = parser.parse_args()
    print(json.dumps(collect(args.state, name=args.name, retry_check=args.retry_check), sort_keys=True))
