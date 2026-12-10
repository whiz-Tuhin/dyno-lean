"""Compare the three Kimi AgentX stock runs with the same diagnostic client."""

import argparse
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check, sha256 as file_sha256
from .audit_kimi_agentx_frontend import nearest_p90, wall_ns
from .check_glm_c640_serving_result import nanos
from .check_glm_pair_witness import LEAN
from .check_glm_prefill_observer_envelope import COMMAND, read_completion_digests
from .check_kimi_agentx_stock_prefill import KIND, load_attempts, load_window, profile as client_profile, profiling_offers
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_JOURNAL
from .glm_agentx_send_capture import HARNESS_VERSION, JOURNAL_DIR
from .glm_fixed_offers import audit_observed_records
from .pin_glm_rubin_dataset import WORKLOAD, verify_log
from .stage_kimi_agentx_stock_capture import ARMS, GPU_INVENTORY_MARKER, MODEL


DATASET_ALIAS = "semianalysis_cc_traces_weka_062126"
SLURM_ACCOUNTING = "slurm-accounting.psv"


def profile_metrics(records):
    ttfts, itls = [], []
    for row in records:
        meta = row["metadata"]
        if meta["was_cancelled"] or meta["context_overflow_skip"] or row.get("error"):
            raise ValueError("the observer bracket needs a complete client workload in every arm")
        if meta["benchmark_phase"] != "profiling":
            continue
        metrics = row["metrics"]
        first = metrics["time_to_first_token"]
        ttfts.append(nanos(first["value"], first["unit"]))
        output = metrics["output_token_count"]
        if output["unit"] != "tokens" or type(output["value"]) is not int or output["value"] < 0:
            raise ValueError("invalid native output token count")
        if output["value"] > 1:
            decode = metrics["decode_duration"]
            itls.append(round(nanos(decode["value"], decode["unit"], allow_zero=True) / (output["value"] - 1)))
    return len(ttfts), nearest_p90(ttfts), nearest_p90(itls)


def allocation_digest(path, job, nodes, node_count, gpu_count):
    raw = path.read_bytes()
    row, = raw.decode().splitlines()
    job_id, state, count, hosts, allocated = row.split("|")
    if (job_id, state, count, hosts) != (job, "COMPLETED", str(node_count), nodes):
        raise ValueError("Slurm accounting differs from the native job or sealed node allocation")
    gpus = {}
    for field in allocated.split(","):
        key, value = field.split("=")
        if key == "gres/gpu" or key.startswith("gres/gpu:"):
            if key in gpus or not value.isascii() or not value.isdecimal():
                raise ValueError("invalid Slurm GPU allocation")
            gpus[key] = int(value)
    total = gpus.pop("gres/gpu", None)
    if (total is not None and total != gpu_count) or (gpus and sum(gpus.values()) != gpu_count):
        raise ValueError("Slurm accounting differs from the sealed GPU allocation")
    return sha256(raw)


def gpu_inventory(directory, job, node_count, gpus_per_node):
    inventory = {}
    digests = {}
    for path in sorted(directory.glob("host_setup_*.out")):
        raw = path.read_bytes()
        rows = raw.decode().splitlines()
        marker, = (line for line in rows if line.startswith(GPU_INVENTORY_MARKER + "|"))
        _, job_id, node = marker.split("|")
        if job_id != job or path.name != f"host_setup_{node}.out" or node in inventory:
            raise ValueError("GPU inventory does not belong to the allocated job and node")
        gpus = [match.group(1) for row in rows[rows.index(marker) + 1:]
                if (match := re.fullmatch(r"[^,]*\bGB300\b[^,]*,\s*(GPU-[0-9a-f-]{36})", row.strip()))]
        if len(gpus) != gpus_per_node or len(set(gpus)) != gpus_per_node:
            raise ValueError("GPU inventory differs from the sealed GB300 count per node")
        inventory[node] = sorted(gpus)
        digests[path.name] = sha256(raw)
    unique_gpus = {gpu for devices in inventory.values() for gpu in devices}
    if len(inventory) != node_count or len(unique_gpus) != node_count * gpus_per_node:
        raise ValueError("GPU inventory does not cover all allocated GB300 nodes")
    return sha256(json_bytes(inventory)), digests


def observed_arm(directory, arm, packet, plan_path, plan_sha):
    native = json.loads((directory / "job_event.json").read_bytes())
    job = str(native["slurm_job_id"])
    summary_path = directory / "profile_export_aiperf.json"
    summary = json.loads(summary_path.read_bytes())
    plan = load_window(plan_path, plan_sha, summary)
    versions = native["versions"]
    datasets = summary["input_config"]["datasets"]
    if (not job.isascii() or not job.isdecimal() or native["outcome"] != "success" or native["model"] != MODEL
            or native["conc"] != plan["concurrency"] or not native["nodes"]
            or native["topology"]["node_count"] != packet["nodeCount"]
            or native["topology"]["gpu_count"] not in (None, packet["gpuCount"])
            or versions["agentx_harness"] != HARNESS_VERSION
            or not re.fullmatch(r"sha256:[0-9a-f]{64}", versions["image_digest"])
            or len(datasets) != 1 or datasets[0].get("dataset") != DATASET_ALIAS):
        raise ValueError(f"{arm} does not identify the sealed Kimi serving point")
    allocation_sha = allocation_digest(directory / SLURM_ACCOUNTING, job, native["nodes"],
                                       packet["nodeCount"], packet["gpuCount"])
    gpu_set_sha, gpu_logs_sha = gpu_inventory(directory, job, packet["nodeCount"], packet["gpusPerNode"])
    allocated, released = (wall_ns(native[key]) for key in ("slurm_started_at", "slurm_ended_at"))
    verify_log(directory / "benchmark.log", job, WORKLOAD)
    outcomes = read_completion_digests(directory / OUTPUT_JOURNAL, job)
    if outcomes is None:
        raise ValueError(f"{arm} has no exact output journal")
    profile = directory / "profile_export.jsonl"
    with profile.open("rb") as stream:
        records = [json.loads(line) for line in stream]
    journal = directory / JOURNAL_DIR
    attempts, phase_origins, attempt_digests = load_attempts(journal, job)
    origin = phase_origins["profiling"]
    end = origin + plan["durationSeconds"] * 10**9
    native_offers = client_profile(profile, summary, attempts, origin, end)
    offers = profiling_offers(attempts, native_offers, origin, end)
    if attempts.keys() != native_offers.keys() or any(reason is not None for _, _, reason in offers.values()):
        raise ValueError(f"{arm} failed independent HTTP attempt coverage")
    sends = audit_observed_records(journal, records, job, (allocated, released),
                                   completion_digests=outcomes, capture_timing=True, ordered_output_occurrences=True)
    measured, ttft, itl = profile_metrics(records)
    begun = sends["phaseOriginsUnixNs"]["profiling"]
    finished = max(row["metadata"]["request_end_ns"] for row in records if row["metadata"]["benchmark_phase"] == "profiling")
    if (abs(begun - wall_ns(summary["start_time"])) >= 1000 or not allocated <= begun < finished <= released
            or measured != summary["request_count"]["avg"] or measured != sends["capturedByPhase"]["profiling"]
            or measured != len(offers) or sum(sends["capturedByPhase"].values()) != len(records) or summary["error_summary"]):
        raise ValueError(f"{arm} failed the native workload, allocation or phase census")
    stack = {key: native[key] for key in ("cluster", "nodes", "model", "framework", "precision", "topology", "versions")}
    stack.update(datasets=datasets, pinnedEngine=packet["engineRevision"], gpuSetSha256=gpu_set_sha)
    return {"phase": "host-trace" if arm == "observed" else arm, "jobId": job, "offers": measured,
            "begunNs": begun, "finishedNs": finished, "ttftP90Ns": ttft, "itlP90Ns": itl,
            "stackSha256": sha256(json_bytes(stack)), "workloadSourceSha256": WORKLOAD["traceSha256"],
            "turnBodyMultisetSha256": sends["turnBodyMultisetSha256"], "turnOutputsSha256": sends["turnOutputsSha256"],
            "sendReceiptSha256": sends["sendReceiptSha256"], "arrivalOffsets": sends["arrivalOffsets"],
            "profileSha256": file_sha256(profile), "summarySha256": file_sha256(summary_path),
            "jobEventSha256": file_sha256(directory / "job_event.json"),
            "slurmAccountingSha256": allocation_sha,
            "gpuInventorySha256": gpu_set_sha, "gpuInventoryLogsSha256": gpu_logs_sha,
            "attemptJournalSha256": attempt_digests}


def qualify(packet_dir, runs, lean):
    raw = (packet_dir / "capture-manifest.json").read_bytes()
    packet = json.loads(raw)
    if (packet.get("kind") != KIND + "-capture-packet" or packet.get("armOrder") != list(ARMS)
            or packet.get("outputParityJournal") != OUTPUT_DIRECTORY or packet.get("workload") != WORKLOAD):
        raise ValueError("expected a sealed Kimi stock bracket with exact completion capture")
    for arm in ARMS:
        name = f"recipes/{arm}.yaml"
        if file_sha256(packet_dir / name) != packet["filesSha256"][name]:
            raise ValueError(f"the sealed {arm} recipe changed")
    arms = [observed_arm(runs / arm, arm, packet, packet_dir / "window-plan.json", packet["windowPlanSha256"]) for arm in ARMS]
    payload = {"schemaVersion": 1, "kind": "prefill-observer-envelope", "arms": arms,
               "requireExactOutputs": True, "requireOfferTiming": True}
    verdict = check(lean, payload, ("accepted", "inconclusive", "rejected"), command=COMMAND)
    lean_digest = sha256(json_bytes(payload))
    for arm in arms:
        arm["arrivalOffsetsSha256"] = sha256(json_bytes(arm.pop("arrivalOffsets")))
    return {"schemaVersion": 1, "kind": "kimi-agentx-observer-bracket", "packetSha256": sha256(raw),
            "planSha256": packet["windowPlanSha256"], "arms": arms, "leanInputSha256": lean_digest, "leanVerdict": verdict}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "runs", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    report = qualify(args.packet, args.runs, args.lean)
    args.output.write_bytes(json_bytes(report))
    raise SystemExit(int(report["leanVerdict"]["status"] != "accepted"))
