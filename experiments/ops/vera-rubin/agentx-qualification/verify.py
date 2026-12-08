"""Reduce private native and quality evidence to a bounded qualification receipt."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measure(profile, name, statistic="avg", *, default=None):
    raw = profile.get(name, {}).get(statistic, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError(f"missing native metric {name}.{statistic}")
    return raw


def verify(stage, job, job_id):
    protocol_file = stage / "protocol.json"
    spec = json.loads(protocol_file.read_bytes())
    agentx, quality = spec["agentx"], spec["quality"]
    native_path = job / "native/profile_export_aiperf.json"
    profile = json.loads(native_path.read_bytes())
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
    if (metadata["scenario"] != "agentx" or metadata["submission_valid"] is not False
            or "unsafe_override" not in metadata["submission_invalid_reasons"] or profile.get("was_cancelled")
            or metadata["dataset"] != expected_dataset or profile["run_info"]["random_seed"] != agentx["seed"]
            or {key: phase[key] for key in expected_phase} != expected_phase
            or endpoint["streaming"] is not True or endpoint["use_server_token_count"] is not True
            or endpoint["extra"]["ignore_eos"] is not True):
        raise ValueError("the native CLI receipt does not match the prescribed bounded replay")
    requests = measure(profile, "request_count")
    errors = measure(profile, "error_request_count", default=0)
    overflows = measure(profile, "context_overflow_count", default=0)
    input_min = measure(profile, "usage_prompt_tokens", "min")
    completion_average = measure(profile, "usage_completion_tokens", "avg")
    ttft = measure(profile, "time_to_first_token", "p90")
    replay_passed = (agentx["minimumCompleted"] <= requests <= agentx["requestCap"] and errors == overflows == 0
                     and input_min > 0 and completion_average > 0 and ttft > 0)

    quality_path = job / "quality-private.json"
    evidence = json.loads(quality_path.read_bytes())
    gsm = [f"gsm8k-{index}" for index in quality["positions"]]
    natural = [row["id"] for row in quality["natural"]]
    rows = evidence["rows"]
    if (evidence["protocol"] != spec["protocol"] or evidence["parquetSha256"] != quality["parquetSha256"]
            or [row["id"] for row in rows] != [*gsm, *natural]):
        raise ValueError("the natural-quality response set differs from the sealed protocol")
    gsm_correct = sum(row["correct"] is True for row in rows[:len(gsm)])
    natural_correct = sum(row["correct"] is True for row in rows[len(gsm):])
    quality_passed = (gsm_correct >= quality["minimumCorrect"] and natural_correct == len(natural)
                      and all(row["success"] is True for row in rows))
    with (job / "gpus.csv").open(newline="") as source:
        cards = list(csv.DictReader(source, skipinitialspace=True))
    if (len(cards) != 4 or len({card["uuid"] for card in cards}) != 4
            or not all(card["name"] in {"NVIDIA VR NVL72", "NVIDIA Vera Rubin NVL72"} and card["compute_cap"] == "10.7"
                       for card in cards)):
        raise ValueError("the job did not attest four distinct Vera Rubin GPUs")
    versions = json.loads((job / "probe_results.json").read_bytes())["versions"]
    if versions.get("vllm") != "0.20.2rc1.dev6087+g0c1a8b357.d20261010.cu134" or versions.get("ai-dynamo") != "1.6.0.dev20260924":
        raise ValueError("worker or frontend package versions differ from the pinned image")
    return {
        "schemaVersion": 1, "kind": "vera-rubin-agentx-serving-qualification", "slurmJobId": job_id,
        "model": spec["model"], "verified": replay_passed and quality_passed, "submissionValid": False, "gpuCount": len(cards),
        "versions": versions, "protocolSha256": digest(protocol_file), "nativeProfileSha256": digest(native_path),
        "qualityEvidenceSha256": digest(quality_path), "imageSha256": (stage / "image.sha256").read_text().strip(),
        "replay": {"passed": replay_passed, "requests": int(requests), "errors": int(errors), "contextOverflows": int(overflows),
                   "usedServerTokenCounts": True, "inputTokensMinimum": input_min,
                   "completionTokensAverage": completion_average, "ttftP90Ms": ttft},
        "qualitySmoke": {"passed": quality_passed, "gsm8kCorrect": gsm_correct, "gsm8kTotal": len(gsm), "naturalCorrect": natural_correct,
                         "naturalTotal": len(natural), "parquetSha256": evidence["parquetSha256"]},
    }


if __name__ == "__main__":
    root, output, job_id = sys.argv[1:]
    path = Path(output) / "checked.json"
    result = verify(Path(root), Path(output), job_id)
    path.write_text(json.dumps(result, indent=2) + "\n")
    if not result["verified"]:
        raise SystemExit(65)
