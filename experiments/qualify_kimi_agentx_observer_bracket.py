"""Exercise the Kimi observer bracket on native-shaped, independently keyed receipts."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .check_glm_pair_witness import LEAN
from .check_kimi_agentx_observer_bracket import DATASET_ALIAS, SLURM_ACCOUNTING, qualify
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_JOURNAL, OUTPUT_KIND
from .glm_agentx_send_capture import ATTEMPT_KIND, ATTEMPTS_DIR, JOURNAL_DIR, KIND as SEND_KIND, PHASE_KIND, HARNESS_VERSION
from .pin_glm_rubin_dataset import MARKER, WORKLOAD
from .stage_kimi_agentx_stock_capture import ARMS, GPU_INVENTORY_MARKER, MODEL, prepare


def stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def arm_fixture(directory, arm_index):
    directory.mkdir()
    (directory / JOURNAL_DIR).mkdir()
    (directory / JOURNAL_DIR / ATTEMPTS_DIR).mkdir()
    (directory / OUTPUT_JOURNAL).mkdir()
    job = str(101 + arm_index)
    epoch = 1_796_907_000 + 7_200 * arm_index
    native = {"slurm_job_id": job, "outcome": "success", "model": MODEL, "conc": 56, "nodes": "bench-[01-12]",
              "cluster": "fixture", "framework": "dynamo-vllm", "precision": "fp4",
              "topology": {"gpu_count": None, "node_count": 12},
              "slurm_started_at": stamp(epoch), "slurm_ended_at": stamp(epoch + 4000),
              "versions": {"agentx_harness": HARNESS_VERSION, "image_digest": "sha256:" + "a" * 64}}
    (directory / "job_event.json").write_bytes(json_bytes(native))
    (directory / SLURM_ACCOUNTING).write_text(f"{job}|COMPLETED|12|{native['nodes']}|cpu=768,gres/gpu:gb300=48\n")
    for index in range(12):
        node = f"bench-{index + 1:02d}"
        devices = [f"NVIDIA GB300, GPU-00000000-0000-0000-0000-{4 * index + rank:012x}" for rank in range(4)]
        (directory / f"host_setup_{node}.out").write_text(
            "\n".join([f"{GPU_INVENTORY_MARKER}|{job}|{node}", *devices]) + "\n")
    profile = {"aiperf_version": HARNESS_VERSION, "input_config": {
        "phases": [{"kind": "profiling", "timing_mode": "agentic_replay", "duration": 3600, "concurrency": 56}],
        "models": {"items": [{"name": MODEL}]}, "datasets": [{"dataset": DATASET_ALIAS, "random_seed": 42}]},
        "start_time": stamp(epoch + 10), "request_count": {"avg": 2, "unit": "requests"}, "error_summary": None}
    (directory / "profile_export_aiperf.json").write_bytes(json_bytes(profile))
    (directory / "benchmark.log").write_text(MARKER + json.dumps({"slurmJobId": job, **WORKLOAD}) + "\n")

    def metric(value, unit):
        return {"value": value, "unit": unit}

    sends, attempts, finishes, records = [], [], [], []
    before_ns = (epoch + 1) * 10**9
    measured_ns = (epoch + 10) * 10**9
    sends.extend({"kind": PHASE_KIND, "jobId": job, "phase": phase, "originUnixNs": origin}
                 for phase, origin in (("warmup", before_ns), ("profiling", measured_ns)))
    for index, (phase, origin, fingerprint) in enumerate((
            ("warmup", before_ns, "b" * 64), ("profiling", measured_ns, "c" * 64), ("profiling", measured_ns, "d" * 64))):
        request = f"{job}-{index}"
        offered = origin + (100 + 100 * index + 10 * arm_index) * 10**6
        sends.append({"kind": SEND_KIND, "jobId": job, "requestId": request,
                      "sentUnixNs": offered, "bodySha256": "e" * 64})
        attempts.append({"kind": ATTEMPT_KIND, "jobId": job, "requestId": request, "startedUnixNs": offered - 1})
        finishes.append({"kind": OUTPUT_KIND, "jobId": job, "requestId": request,
                         "result": {"completionTokenCount": 2, "completionTokenSha256": fingerprint, "finishReason": "stop"}})
        records.append({"metadata": {"x_request_id": request, "benchmark_phase": phase, "conversation_id": "repeat",
                                     "turn_index": 0, "was_cancelled": False, "context_overflow_skip": False,
                                     "request_start_ns": offered - 1000, "request_end_ns": offered + 200_000_000},
                        "metrics": {"usage_prompt_tokens": metric(4, "tokens"), "usage_completion_tokens": metric(2, "tokens"),
                                    "output_token_count": metric(2, "tokens"),
                                    "time_to_first_token": metric(95 + arm_index * 10, "ms"),
                                    "decode_duration": metric(9 + arm_index, "ms")}})
    output = directory / OUTPUT_JOURNAL / "output.jsonl"
    for path, content in ((directory / JOURNAL_DIR / "sends.jsonl", sends),
                          (directory / JOURNAL_DIR / ATTEMPTS_DIR / "attempts.jsonl", attempts),
                          (directory / "profile_export.jsonl", records), (output, finishes)):
        path.write_text("".join(json.dumps(row) + "\n" for row in content))
    return output


def qualify_fixture(source, lean):
    with TemporaryDirectory(prefix="kimi-agentx-observer-bracket-") as directory:
        root = Path(directory)
        packet = root / "packet"
        recipes = {name: f"name: {name}\n" for name in ARMS}
        prepare(source, packet, 3600, 0,
                (recipes, {"armOrder": list(ARMS), "gpuCount": 48, "nodeCount": 12, "gpusPerNode": 4}))
        outputs = [arm_fixture(root / arm, index) for index, arm in enumerate(ARMS)]

        def verdict():
            return qualify(packet, root, lean)["leanVerdict"]

        def classification():
            return verdict()["details"]["classification"]

        if classification() != "within_stock_repeat_range":
            raise ValueError("the identical workload with repeated bodies failed its stock envelope")
        accounting = root / "observed" / SLURM_ACCOUNTING
        allocation = accounting.read_text()
        accounting.write_text(allocation.replace("gres/gpu:gb300=48", "gres/gpu:gb300=44"))
        try:
            classification()
        except ValueError as error:
            if "sealed GPU allocation" not in str(error):
                raise
        else:
            raise ValueError("the observer bracket accepted the wrong GPU allocation")
        accounting.write_text(allocation.replace(",gres/gpu:gb300=48", ""))
        if classification() != "within_stock_repeat_range":
            raise ValueError("an exclusive allocation with independently inventoried GPUs needs no gpu TRES")
        gpu_log = root / "observed" / "host_setup_bench-01.out"
        inventory = gpu_log.read_text()
        gpu_log.write_text(inventory.replace("000000000003", "0000000000ff"))
        if verdict()["reason"] != "invalid_prefill_observer_controls":
            raise ValueError("an observer run using a different GPU qualified as matched")
        gpu_log.write_text(inventory)
        output = outputs[1]
        records = [json.loads(line) for line in output.read_bytes().splitlines()]
        original = json_bytes(records)
        records[1]["result"], records[2]["result"] = records[2]["result"], records[1]["result"]
        output.write_text("".join(json.dumps(row) + "\n" for row in records))
        if classification() != "outputs_changed_or_missing":
            raise ValueError("different output order for repeated bodies qualified as parity")
        records = json.loads(original)
        records[1]["result"]["finishReason"] = "length"
        output.write_text("".join(json.dumps(row) + "\n" for row in records))
        if classification() != "outputs_changed_or_missing":
            raise ValueError("a changed finish reason qualified as parity")
        records[1]["result"]["finishReason"] = "stop"
        output.write_text("".join(json.dumps(row) + "\n" for row in records))
        path = root / "observed" / JOURNAL_DIR / "sends.jsonl"
        sends = [json.loads(line) for line in path.read_bytes().splitlines()]
        for row in sends:
            if row["kind"] == SEND_KIND:
                row["sentUnixNs"] += 100_000_000
        path.write_text("".join(json.dumps(row) + "\n" for row in sends))
        if classification() != "offer_timing_outside_stock_repeat":
            raise ValueError("different offer timing qualified despite matching bodies and output tokens")
        if json.loads((packet / "capture-manifest.json").read_bytes())["outputParityJournal"] != OUTPUT_DIRECTORY:
            raise ValueError("the fixture did not use the output capture packet")
    return {"schemaVersion": 1, "kind": "kimi-agentx-observer-bracket-fixture",
            "scope": "Scripted AgentX stock brackets, native profile fields, Slurm accounting and HTTP/completion journals",
            "matchedRepeatsAccepted": True, "differentRepeatedOutputOrderWithheld": True,
            "changedFinishReasonWithheld": True, "offerTimingDriftWithheld": True,
            "wrongGpuAllocationRejected": True, "changedGpuSetWithheld": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify_fixture(args.source, args.lean)))
