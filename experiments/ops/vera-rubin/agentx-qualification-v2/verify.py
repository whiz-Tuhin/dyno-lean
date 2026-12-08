"""Reduce sealed Rubin qualification evidence to a content-free receipt."""

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


EOS_LOG = " - aiperf.common.scenario.validator - INFO - Scenario 'agentx': injecting extra_inputs.ignore_eos=true (was absent)."
MEASURED_PHASE = "profiling"
METRICS = ("usage_prompt_tokens", "usage_completion_tokens", "time_to_first_token")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite native metric")
    return value


def measure(profile, name, statistic="avg", *, default=None):
    return number(profile.get(name, {}).get(statistic, default))


def eos_policy(endpoint, log: Path):
    if "extra" in endpoint:
        extra = endpoint["extra"]
        if not isinstance(extra, dict) or extra.get("ignore_eos") is not True:
            raise ValueError("native export advertises an unexpected EOS policy")
        return "native_profile"
    if not any(line.endswith(EOS_LOG) for line in log.read_text().splitlines()):
        raise ValueError("AgentX exported no EOS setting and startup log has no validator attestation")
    return "agentx_1_0_14_validator_log"


def record_population(path: Path):
    requests = set()
    populations = defaultdict(set)
    counts = defaultdict(int)
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            meta = record["metadata"]
            req, trace = meta["x_request_id"], meta["source_trace_id"]
            phase = meta["phase_kind"]
            start, end = meta["request_start_ns"], meta["request_end_ns"]
            if (phase not in {"warmup", MEASURED_PHASE} or meta["benchmark_phase"] != phase
                    or not isinstance(req, str) or not req or req in requests
                    or not isinstance(trace, str) or not trace
                    or type(start) is not int or type(end) is not int or not 0 < start <= end
                    or meta["was_cancelled"] is not False or meta["context_overflow_skip"] is not False):
                raise ValueError("native request records have invalid timing, identity, or export phase")
            if any(number(record["metrics"][key]["value"]) <= 0 for key in METRICS):
                raise ValueError("a native record is missing positive usage or first-token time")
            requests.add(req)
            populations[phase].add(trace)
            counts[phase] += 1
    return dict(counts), {phase: len(values) for phase, values in populations.items()}


def check_replay(job: Path, spec):
    agentx = spec["agentx"]
    profile_path = job / "native/profile_export_aiperf.json"
    record_path = job / "native/profile_export.jsonl"
    log_path = job / "native/logs/aiperf.log"
    profile = json.loads(profile_path.read_bytes())
    cfg, metadata = profile["input_config"], profile["metadata"]
    phase, = cfg["phases"]
    endpoint = cfg["endpoint"]
    expected_phase = {"concurrency": agentx["concurrency"], "requests": agentx["requestCap"],
                      "duration": agentx["durationSeconds"], "timing_mode": "agentic_replay",
                      "warmup_requests_per_lane": agentx["warmupRequestsPerLane"],
                      "agentic_warmup_grace_period": agentx["warmupGraceSeconds"],
                      "grace_period": agentx["benchmarkGraceSeconds"]}
    expected_dataset = {"source_type": "public_dataset", "loader": agentx["loader"],
                        "hf_dataset_name": "semianalysisai/cc-traces-weka-062126", "hf_split": "train",
                        "num_dataset_entries": len(agentx["tracePositions"])}
    if (agentx["version"] != "1.0.14" or metadata["scenario"] != "agentx"
            or metadata["submission_valid"] is not False or profile.get("was_cancelled")
            or "unsafe_override" not in metadata["submission_invalid_reasons"]
            or metadata["dataset"] != expected_dataset or profile["run_info"]["random_seed"] != agentx["seed"]
            or {key: phase[key] for key in expected_phase} != expected_phase
            or endpoint["streaming"] is not True or endpoint["use_server_token_count"] is not True
            or endpoint["path"] != "/v1/chat/completions" or endpoint["timeout"] != agentx["requestTimeoutSeconds"]):
        raise ValueError("native CLI receipt does not match the sealed bounded replay")
    attestation = eos_policy(endpoint, log_path)
    phase_counts, trace_counts = record_population(record_path)
    requests = measure(profile, "request_count")
    errors = measure(profile, "error_request_count", default=0)
    overflows = measure(profile, "context_overflow_count", default=0)
    if requests != phase_counts.get(MEASURED_PHASE, 0):
        raise ValueError("profile count differs from the native per-request records")
    if "warmup" not in phase_counts or any(count > len(agentx["tracePositions"]) for count in trace_counts.values()):
        raise ValueError("native replay has an unexpected warmup or trace population")
    input_min = measure(profile, "usage_prompt_tokens", "min")
    completion_average = measure(profile, "usage_completion_tokens")
    ttft = measure(profile, "time_to_first_token", "p90")
    passed = (agentx["minimumCompleted"] <= requests <= agentx["requestCap"] and errors == overflows == 0
              and input_min > 0 and completion_average > 0 and ttft > 0)
    return {"passed": passed, "requests": int(requests), "errors": int(errors), "contextOverflows": int(overflows),
            "recordCountByPhase": phase_counts, "traceCountByPhase": trace_counts,
            "usedServerTokenCounts": True, "ignoreEosAttestation": attestation,
            "inputTokensMinimum": input_min, "completionTokensAverage": completion_average, "ttftP90Ms": ttft,
            "nativeProfileSha256": digest(profile_path), "nativeRecordsSha256": digest(record_path),
            "nativeLogSha256": digest(log_path)}


def check_quality(job: Path, spec):
    quality = spec["quality"]
    path = job / "quality-private.json"
    evidence = json.loads(path.read_bytes())
    gsm = [f"gsm8k-{index}" for index in quality["positions"]]
    natural = [row["id"] for row in quality["natural"]]
    rows = evidence["rows"]
    if (evidence["protocol"] != spec["protocol"] or evidence["parquetSha256"] != quality["parquetSha256"]
            or [row["id"] for row in rows] != [*gsm, *natural]):
        raise ValueError("natural-quality response set differs from the sealed protocol")
    cap = quality["maxCompletionTokens"]
    for row in rows:
        if row["success"] is True:
            tokens, reason = row["completionTokens"], row["finishReason"]
            if (type(tokens) is not int or not 0 < tokens <= cap or reason not in {"stop", "length"}
                    or (reason == "length" and tokens != cap)
                    or (row["correct"] is True and reason != "stop")):
                raise ValueError("natural-quality result disagrees with its stop reason or output cap")
        elif row["success"] is not False or row["correct"] is not False:
            raise ValueError("an unsuccessful request must be scored incorrect")
    gsm_rows = rows[:len(gsm)]
    gsm_correct = sum(row["correct"] is True for row in gsm_rows)
    natural_correct = sum(row["correct"] is True for row in rows[len(gsm):])
    passed = (gsm_correct >= quality["minimumCorrect"] and natural_correct == len(natural)
              and all(row["success"] is True for row in rows))
    return {"passed": passed, "gsm8kCorrect": gsm_correct, "gsm8kTotal": len(gsm),
            "gsm8kRequired": quality["minimumCorrect"],
            "gsm8kLengthLimited": sum(row.get("finishReason") == "length" for row in gsm_rows),
            "naturalCorrect": natural_correct, "naturalTotal": len(natural), "maxCompletionTokens": cap,
            "parquetSha256": evidence["parquetSha256"], "qualityEvidenceSha256": digest(path)}


def verify(stage: Path, job: Path, job_id: str):
    protocol_file = stage / "protocol.json"
    spec = json.loads(protocol_file.read_bytes())
    replay = check_replay(job, spec)
    quality = check_quality(job, spec)
    with (job / "gpus.csv").open(newline="") as source:
        cards = list(csv.DictReader(source, skipinitialspace=True))
    if (len(cards) != 4 or len({card["uuid"] for card in cards}) != 4
            or not all(card["name"] in {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"} and card["compute_cap"] == "10.7"
                       for card in cards)):
        raise ValueError("the job did not attest four distinct Vera Rubin GPUs")
    versions = json.loads((job / "probe_results.json").read_bytes())["versions"]
    if versions.get("vllm") != "0.20.2rc1.dev6087+g0c1a8b357.d20261010.cu134" or versions.get("ai-dynamo") != "1.6.0.dev20260924":
        raise ValueError("worker or frontend package versions differ from the pinned image")
    return {"schemaVersion": 2, "kind": "vera-rubin-agentx-serving-qualification", "slurmJobId": job_id,
            "model": spec["model"], "verified": replay["passed"] and quality["passed"], "submissionValid": False,
            "gpuCount": len(cards), "versions": versions, "protocolSha256": digest(protocol_file),
            "nativeProfileSha256": replay["nativeProfileSha256"], "qualityEvidenceSha256": quality["qualityEvidenceSha256"],
            "imageSha256": (stage / "image.sha256").read_text().strip(), "replay": replay, "qualitySmoke": quality}


if __name__ == "__main__":
    root, output, slurm_id = sys.argv[1:]
    directory = Path(output)
    result = verify(Path(root), directory, slurm_id)
    (directory / "checked.json").write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["verified"] else 65)
