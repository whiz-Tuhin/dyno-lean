"""Send allowlisted campaign measurements to the owner-private status site."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from . import agentx_dashboard, campaign_dashboard, campaign_loop, campaign_portfolio, campaign_serving, live_engine_codesign
from .kvcr_active_wake_native import check_archive as check_kvcr_active_wake_timing
from .collect_conditional_length_holdout import PREFIX as HOLDOUT_PREFIX
from .collect_conditional_trial import (
    EXPERIMENT as CONDITIONAL_RESULTS, REPEAT_TRACKER as CONDITIONAL_REPEAT_TRACKER, TRACKER as CONDITIONAL_TRACKER,
)
from .collect_early_receive import (CAPACITY_COHORT, COHORTS as EARLY_RECEIVE_COHORTS, CONTEXT_GRAPH_COHORT,
                                   DEVICE_COHORT, FIXED24_COHORT, GRAPH_ATTRIBUTION_COHORT, GRAPH_COHORT,
                                   GUARDED_GRAPH_COHORT, ISOLATED_GRAPH_COHORT, NATIVE_GRAPH_COHORT,
                                   NATIVE_CHECKPOINT_COHORT,
                                   LENGTH_BATCH_COHORT, READY_LENGTH_BATCH_COHORT,
                                   FORWARD_COHORT, OUTPUT_COHORT, PASSIVE_COHORT, PREFIX as EARLY_RECEIVE, PRIORITY_COHORT,
                                   QWEN8B_COHORT, SHUFFLED_LENGTH_BATCH_COHORT, STREAM_COHORT)
from .collect_gb300_nixl_receive import CORE_KIND as NIXL_CORE_RECEIVE, KIND as NIXL_RECEIVE, QUEUE_KIND as NIXL_QUEUE_RECEIVE
from .collect_glm_nixl_native_drain import (
    CONSUMER_TRACKER as GLM_NATIVE_CONSUMER, CONSUMER_REPEAT_TRACKER as GLM_NATIVE_CONSUMER_REPEAT,
    CROSS_HOST_TRACKER as GLM_CROSS_HOST_OVERLAP, PEER_TRACKER as GLM_NATIVE_PEER_OVERLAP,
    PAIR_WITNESS_TRACKER as GLM_PAIR_WITNESS, collect as collect_glm_native,
    POLL_CONTENTION_TRACKER as GLM_POOL_POLL_CONTENTION, POLL_TRACKER as GLM_POOL_POLL,
    POOL_TRACKER as GLM_NATIVE_POOL_OVERLAP, RUBIN_PORT_TRACKER as GLM_RUBIN_PORT, TRACKER as GLM_NATIVE_DRAIN,
    WIDE_POOL_TRACKER as GLM_WIDE_POOL_OVERLAP,
)
from .collect_cohort_readiness import NAME as COHORT_READINESS, PATH_NAME as COHORT_FIRST_TOKEN, collect as collect_cohort_readiness
from .collect_scala_rubin_copy import TRACKER as SCALA_RUBIN_COPY, collect as collect_scala_rubin_copy
from .collect_scala_k3_residency import TRACKER as SCALA_K3_RESIDENCY, collect as collect_scala_k3_residency
from .collect_glm_rubin_base import (
    ALTERNATE_TRACKER as GLM_RUBIN_RELEASE_BASE, DEPENDENCIES_TRACKER as GLM_RUBIN_RELEASE_DEPENDENCIES,
    ENGINE_TRACKER as GLM_RUBIN_RELEASE_ENGINE, TRACKER as GLM_RUBIN_BASE, collect as collect_glm_rubin_base,
    RELEASE_READBACK_TRACKER as GLM_RUBIN_RELEASE_READBACK,
    SRT_RUNTIME_TRACKER as GLM_RUBIN_SRT_RUNTIME,
)
from .collect_glm_frontend_arm64 import (
    EARLY_RECEIVE_TRACKER as GLM_RUBIN_EARLY_RECEIVE,
    PADDING_TRACKER as GLM_RUBIN_PADDING,
    PADDING_ELISION_TRACKER as GLM_RUBIN_PADDING_ELISION,
    RECEIVE_POLL_TRACKER as GLM_RUBIN_RECEIVE_POLL,
    HANDOFF_LOAD_TRACKER as GLM_RUBIN_HANDOFF_LOAD, HANDOFF_STAGES_TRACKER as GLM_RUBIN_HANDOFF_STAGES,
    HANDOFF_PHASES_TRACKER as GLM_RUBIN_HANDOFF_PHASES,
    IDLE_BATCH_TRACKER as GLM_RUBIN_IDLE_BATCH,
    MODEL_TRACKER as GLM_RUBIN_MODEL_TOKEN,
    PAIR_TRACKER as GLM_RUBIN_MODEL_PAIR,
    TRACKER as GLM_FRONTEND_ARM64, collect as collect_glm_frontend_arm64,
)
from .collect_glm_openengine_arm64 import TRACKER as GLM_OPENENGINE_ARM64, collect as collect_glm_openengine_arm64
from .collect_kvcr_journal_arm64 import TRACKER as KVCR_ARM64, collect as collect_kvcr_arm64
from .collect_kvcr_engine_calibration import TRACKER as KVCR_ENGINE_CALIBRATION, collect as collect_kvcr_engine
from .collect_kvcr_engine_timed import TRACKER as KVCR_ENGINE_TIMED, collect as collect_kvcr_timed
from .collect_kvcr_loaded_restore import BUDGET as KVCR_BUDGET
from .collect_kvcr_loaded_restore import CAPACITY as KVCR_CAPACITY
from .collect_kvcr_loaded_restore import TRACKER as KVCR_LOADED, collect as collect_kvcr_loaded, tracker_name as kvcr_loaded_tracker
from .collect_kvcr_output_isolation import KIND as KVCR_OUTPUT_ISOLATION
from .collect_kvcr_output_isolation import TRACKER as KVCR_OUTPUT_ISOLATION_TRACKER
from .collect_kvcr_output_isolation import collect as collect_kvcr_output_isolation
from .collect_kvcr_promotion_trace import KIND as KVCR_PROMOTION_TRACE
from .collect_kvcr_promotion_trace import TRACKER as KVCR_PROMOTION_TRACE_TRACKER
from .collect_kvcr_promotion_trace import collect as collect_kvcr_promotion_trace
from .collect_kvcr_rubin_gds import KIND as KVCR_RUBIN_GDS, TRACKER as KVCR_RUBIN_GDS_TRACKER, collect as collect_kvcr_rubin_gds
from .collect_kvcr_rubin_staged import (
    BATCHED_REPEAT as KVCR_RUBIN_BATCHED_REPEAT, BATCHED_REPEAT_TRACKER as KVCR_RUBIN_BATCHED_REPEAT_TRACKER,
    BATCHED as KVCR_RUBIN_BATCHED, BATCHED_TRACKER as KVCR_RUBIN_BATCHED_TRACKER,
    KIND as KVCR_RUBIN_STAGED, TRACKER as KVCR_RUBIN_STAGED_TRACKER,
    collect as collect_kvcr_rubin_staged, collect_batched as collect_kvcr_rubin_batched,
)
from .collect_kvcr_sglang_graph import KIND as KVCR_SGLANG_GRAPH, TRACKER as KVCR_SGLANG_GRAPH_TRACKER, collect as collect_kvcr_sglang_graph
from .collect_kvcr_g3_returning import KIND as KVCR_G3_RETURN, TRACKER as KVCR_G3_RETURN_TRACKER, collect as collect_kvcr_g3_return
from .collect_kvcr_g3_loaded import KIND as KVCR_G3_LOADED, TRACKER as KVCR_G3_LOADED_TRACKER, collect as collect_kvcr_g3_loaded
from .collect_kvcr_g3_loaded import (BATCH_INVARIANT_KIND as KVCR_G3_BATCH_INVARIANT,
                                    BATCH_INVARIANT_RUNS as KVCR_G3_BATCH_INVARIANT_RUNS,
                                    BATCH_INVARIANT_TRACKER as KVCR_G3_BATCH_INVARIANT_TRACKER,
                                    NATIVE_POLICY_KIND as KVCR_G3_NATIVE_POLICY,
                                    NATIVE_POLICY_TRACKER as KVCR_G3_NATIVE_POLICY_TRACKER,
                                    collect_batch_invariant as collect_kvcr_g3_batch_invariant,
                                    collect_native_policy as collect_kvcr_g3_native_policy)
from .collect_kvcr_returning_turn import SELECTIVE as KVCR_SELECTIVE, TRACKER as KVCR_RETURNING, collect as collect_kvcr_returning
from .collect_kvcr_serving_arm64 import PACKET as KVCR_SERVING_PACKET, TRACKER as KVCR_SERVING_ARM64, collect as collect_kvcr_serving
from .collect_rubin_agentx_primer import TRACKER as RUBIN_AGENTX_PRIMER, collect as collect_agentx_primer
from .collect_qwen8b_reference import KIND as QWEN8B_REFERENCE, MIXED_TRACKER as QWEN8B_MIXED_REFERENCE
from .collect_sglang_graph_smoke import COMPACT_SERVING_PREFIX as SGLANG_COMPACT_SERVING
from .collect_sglang_graph_smoke import PREFIX as SGLANG_GRAPH
from .collect_sglang_graph_smoke import GRAPH_PADDING_PREFIX as SGLANG_GRAPH_PADDING
from .collect_sglang_graph_smoke import LOADED_STEP_TRACE_PREFIX as SGLANG_LOADED_STEP_TRACE
from .collect_sglang_graph_smoke import PEER_REPLAY_PREFIX as SGLANG_PEER_REPLAY
from .collect_sglang_graph_smoke import QWEN8B_PREFIX as SGLANG_QWEN8B, collect as collect_sglang_graph
from .collect_sglang_graph_smoke import STEP_TRACE_PREFIX as SGLANG_STEP_TRACE
from .sglang_graph_smoke import WINDOW_US as SGLANG_GRAPH_WINDOW_US
from .sglang_qwen8b_holdout_contract import WINDOW_US as SGLANG_QWEN8B_WINDOW_US
from .collect_rubin_agentx_prep import EXPERIMENT as RUBIN_AGENTX_PREP, TRACKER as RUBIN_AGENTX_TRACKER
from .collect_rubin_agentx_serving import EXPERIMENT as RUBIN_AGENTX_SERVING, TRACKER as RUBIN_AGENTX_SERVING_TRACKER
from .collect_rubin_budget import EXPERIMENT as RUBIN_BUDGET_RESULTS, TRACKER as RUBIN_BUDGET_TRACKER
from .collect_rubin_fixed_seed import BUDGET_TRACKER as RUBIN_BUDGET_CROSSOVER, TRACKER as RUBIN_FIXED_SEED
from .collect_rubin_scheduler_issue import KIND as RUBIN_SCHEDULER_ISSUE
from .collect_trtllm_prefill_overlap import CHECKED as TRT_OVERLAP_VERDICTS, EXPERIMENT as TRT_OVERLAP
from .collect_trtllm_stock_reference import EXPERIMENT as TRT_STOCK_REFERENCE
from .collect_loaded_decode_readiness import (
    CROSSOVER_RESULTS, CROSSOVER_TRACKER, RESULTS as LOADED_READINESS_RESULTS, TRACKER as LOADED_READINESS_TRACKER,
    RUBIN_RESULTS, RUBIN_TRACKER, SGLANG_RESULTS, SGLANG_REVERSE_RESULTS, SGLANG_REVERSE_TRACKER, SGLANG_TRACKER,
    TRTLLM_RESULTS, TRTLLM_TRACKER,
)
from .gb300_handoff_metrics import SHORT_LOAD_EXPERIMENT
from .kvcr_loaded_restore import RATES as KVCR_LOAD_RATES


SITE = "https://dyno-lean-performance-campaign.nvidia.chatgpt.site"
RECEIPT_ROOT = "https://github.com/whiz-Tuhin/dyno-lean/blob/campaign/dynamo-vera-rubin/experiments/results"
EARLY_RECEIVE_ARM_FIELDS = ("completed", "qualityMismatches", "qualified", "qualityQualified", "qualityValidatedGoodputPerGpuSecond")
EARLY_RECEIVE_TAIL_FIELDS = ("ttftMs", "meanItlMs", "responseMs", "dispatchDelayMs")
HARDWARE_METRICS = {
    "total_tokens_per_second_per_gpu": "Total tokens/s/GPU",
    "output_tokens_per_second_per_gpu": "Output tokens/s/GPU",
    "ttft_ms_p90": "TTFT p90 (ms)",
    "full_response_itl_ms_p90": "ITL p90 (ms)",
}
CLUSTER_STATES = {"SUBMITTED", "PENDING", "RUNNING", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                  "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "COMPLETING"}


def cluster_job(state: Path, filename: str) -> dict | None:
    job = campaign_dashboard.read_json(state / filename)
    if str(job.get("jobId", "")).isdigit() and job.get("state") in CLUSTER_STATES:
        return {key: job.get(key) for key in ("jobId", "state", "completedArms", "updatedAt")}
    return None


def linked_result(state: Path, directory: str, job: dict, descriptor: dict) -> dict:
    path = state / directory / str(job["jobId"]) / "checked/results.json"
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() == descriptor.get("resultSha256"):
            result = json.loads(raw)
            if (isinstance(result, dict) and result.get("slurmJobId") == job["jobId"]
                    and result.get("planSha256") == descriptor.get("planSha256")):
                return result
    except (OSError, ValueError):
        pass
    return {}


def early_receive_arm_summary(row: dict) -> dict:
    summary = {key: row[key] for key in EARLY_RECEIVE_ARM_FIELDS}
    for key in EARLY_RECEIVE_TAIL_FIELDS:
        summary[key] = {p: round(value, 3) if value is not None else None for p, value in row[key].items()}
    goodput = summary["qualityValidatedGoodputPerGpuSecond"]
    if goodput is not None:
        summary["qualityValidatedGoodputPerGpuSecond"] = round(goodput, 4)
    return summary


def recorded_receipt(name: str) -> dict:
    return {"receiptUrl": f"{RECEIPT_ROOT}/{name}"} if (campaign_dashboard.RESULTS / name).is_file() else {}


def glm_rubin_handoff_rows(state: Path) -> list[dict]:
    rows = []
    experiments = (
        (GLM_RUBIN_EARLY_RECEIVE, "Rhea GLM ready-only receive before forward", "stock and ready-only KV receive before forward"),
        (GLM_RUBIN_PADDING, "Rhea GLM padding-only forward timing", "stock decode trace from both attention-DP ranks"),
        (GLM_RUBIN_PADDING_ELISION, "Rhea GLM padding-only forward skip", "stock and rank-checked padding skip"),
        (GLM_RUBIN_RECEIVE_POLL, "Rhea GLM KV receive readiness", "matched stock and early receive with native poll brackets"),
    )
    for name, title, description in experiments:
        if not (job := cluster_job(state, f"{name}.json")):
            continue
        job_id = job["jobId"]
        tracker = campaign_dashboard.read_json(state / f"{name}.json")
        collection = tracker["collection"]
        row = {**job, "title": title, "collection": collection,
               "status": f"Slurm {job_id} {job['state'].lower()} · {description}"}
        rows.append(row)
        if collection == "check_failed":
            stage = tracker.get("checkFailureStage", "evidence verification")
            row["status"] = f"Slurm {job_id} completed · capture check failed during {stage}"
        elif collection == "job_failed":
            row["status"] = f"Slurm {job_id} {job['state'].lower()} · job exited {tracker['exitCode']}"
        elif collection == "pending" and job["state"] == "COMPLETED":
            detail = tracker.get("collectionError", "awaiting capture verification")
            row["status"] = f"Slurm {job_id} completed · {detail}"
        elif collection == "checked":
            path = state / name / job_id / "result.json"
            try:
                raw = path.read_bytes()
                receipt = json.loads(raw)
            except (OSError, ValueError):
                receipt, raw = {}, b""
            if (not isinstance(receipt, dict) or not raw or hashlib.sha256(raw).hexdigest() != tracker.get("resultSha256")
                    or receipt.get("slurmJobId") != job_id
                    or receipt.get("inputManifestSha256") != tracker.get("inputManifestSha256")):
                row["collection"] = "check_failed"
                row["status"] = f"Slurm {job_id} completed · published receipt identity check failed"
                continue
            row.update(qualification=receipt["status"], resultSha256=tracker["resultSha256"],
                       status=receipt["status"].replace("_", " "))
            archived = campaign_dashboard.RESULTS / f"{name}-{job_id}.json"
            if archived.is_file() and hashlib.sha256(archived.read_bytes()).hexdigest() == tracker["resultSha256"]:
                row.update(recorded_receipt(archived.name))
            if name in (GLM_RUBIN_EARLY_RECEIVE, GLM_RUBIN_RECEIVE_POLL) and (pairs := receipt["pairs"]):
                detail = receipt["leanVerdict"]["details"]
                bursts = [pair for pair in pairs if pair["load"] == "burst"]
                gains = [(pair["stock"]["firstTokenP90Ns"] - pair["early"]["firstTokenP90Ns"]) / 1e6 for pair in bursts]
                pending = sum(pair["early"]["pendingBeforeForward"] for pair in bursts)
                fences = sum(detail["earlyFencesPerBurst"])
                row.update(comparison=pairs, checkedPairs=detail["passingPairs"], criteria=receipt["criteria"])
                row["status"] += (f" · {detail['passingPairs']}/{len(pairs)} pairs passed"
                                  f" · {fences}/{pending} pending burst receives passed their fence before forward"
                                  f" · burst first-token p90 savings {min(gains):+.1f} to {max(gains):+.1f} ms")
                if coverage := receipt.get("pollCoverage"):
                    row["status"] += (f" · {sum(coverage['checkedByArm'].values())}/"
                                      f"{2 * coverage['expectedPerArm']} receive brackets checked")
            if name == GLM_RUBIN_PADDING and (medians := receipt.get("paddingMedianOverlapNs")):
                detail = receipt["paddingLeanVerdict"]["details"]
                row.update(paddingOnlyPasses=detail["paddingOnlyPasses"], matchedForwardPasses=detail["matchedForwardPasses"],
                           paddingMedianOverlapNs=medians)
                row["status"] += (f" · {detail['paddingOnlyPasses']}/{detail['matchedForwardPasses']} recorded passes had only padding"
                                  f" · median overlap with burst intake {medians['burst'] / 1e6:.1f} ms")
            if name == GLM_RUBIN_PADDING_ELISION and (pairs := receipt["pairs"]):
                detail = receipt["leanVerdict"]["details"]
                gains = [(pair["stock"]["firstTokenP90Ns"] - pair["skip"]["firstTokenP90Ns"]) / 1e6
                         for pair in pairs if pair["load"] == "burst"]
                deltas = detail["intakeSavingsNs"]
                comparison = [{"load": pair["load"], "order": pair["order"], "intakeSavingsNs": delta,
                               **{arm: {key: pair[arm][key] for key in ("firstTokenP90Ns", "responseP90Ns")}
                                  for arm in ("stock", "skip")}}
                              for pair, delta in zip(pairs, deltas, strict=True)]
                row.update(comparison=comparison, checkedPairs=detail["passingPairs"], criteria=receipt["criteria"])
                row["status"] += (f" · {detail['passingPairs']}/{len(pairs)} pairs passed"
                                  f" · {sum(detail['skippedPassesDuringIntake'])} checked skips during intake"
                                  f" · burst first-token p90 savings {min(gains):+.1f} to {max(gains):+.1f} ms")
    return rows


def kvcr_output_isolation_snapshot(state: Path) -> dict | None:
    job = cluster_job(state, KVCR_OUTPUT_ISOLATION_TRACKER)
    if not job:
        return None
    descriptor = campaign_dashboard.read_json(state / KVCR_OUTPUT_ISOLATION_TRACKER)
    collection = descriptor.get("collection", "pending")
    row = {"title": "Rhea KVCR output isolation", **job, "collection": collection,
           "sourceBudgetJobId": descriptor["sourceBudgetJobId"]}
    status = f"Output isolation Slurm {job['jobId']} {job['state'].lower()}"
    if collection == "checked":
        path = state / KVCR_OUTPUT_ISOLATION / str(job["jobId"]) / "result.json"
        try:
            payload = path.read_bytes()
            receipt = json.loads(payload) if hashlib.sha256(payload).hexdigest() == descriptor.get("resultSha256") else {}
        except (OSError, ValueError):
            receipt = {}
        if receipt.get("slurmJobId") == job["jobId"]:
            row["diagnostic"] = receipt
            cells = receipt["leanVerdict"]["details"]["cells"]
            realized = sum(cell["cacheMatched"] and cell["batchMatched"] for cell in cells)
            status = f"Output isolation Slurm {job['jobId']} matched {realized} of {len(cells)} cache and batch controls"
    elif collection == "unqualified":
        status = f"Output isolation Slurm {job['jobId']} did not pass capture checks"
    return {**row, "status": status, **recorded_receipt(f"{KVCR_OUTPUT_ISOLATION}-{job['jobId']}.json")}


def kvcr_failover_snapshot() -> dict | None:
    result_name = "kvcr-guard-failover-single-view.json"
    control_name = "kvcr-guard-failover-stock-control.json"
    result, control = (campaign_dashboard.read_json(campaign_dashboard.RESULTS / name)
                       for name in (result_name, control_name))
    for receipt in (result, control):
        if (not isinstance(receipt, dict) or receipt.get("kind") != "kvcr-guard-failover"
                or receipt.get("leanVerdict", {}).get("status") != "accepted"):
            return None
    runs = []
    for profile, label in (("caught-up", "Guard caught up"), ("full-backlog", "All records pending")):
        measured = result["runs"][profile]["metrics"]
        stock_control = control["runs"][profile]["metrics"]
        runs.append({"label": label, "warmRead": measured["killToWarmReadMs"],
                     "fenceAndDrain": measured["fenceAndDrainMs"],
                     "stockControlWarmReadPercent": stock_control["killToWarmReadMs"]["medianPairedPercent"]})
    followups = []
    claim_name = "kvcr-eviction-claim.json"
    claim = campaign_dashboard.read_json(campaign_dashboard.RESULTS / claim_name)
    verdicts = claim.get("leanVerdicts", {})
    if (claim.get("kind") == "kvcr-eviction-claim" and verdicts.get("stock", {}).get("status") == "rejected"
            and verdicts.get("candidate", {}).get("status") == "accepted"):
        failures = len(verdicts["stock"]["details"]["claimedBytesChanged"])
        checked = verdicts["candidate"]["details"]["cases"]
        followups.append({"title": "G2 eviction claim lifetime", "stage": "Native callback cases overwriting live claims",
                          "unit": "cases", "stock": failures, "candidate": 0, "change": -100,
                          "note": f"Lean checked {checked} callback schedules. Both the eviction-decision and removal-hook "
                                  "replays used public KVCR fetch and real NIXL data. Correctness candidate.",
                          **recorded_receipt(claim_name)})
    metadata_name = "kvcr-tier-metadata.json"
    metadata = campaign_dashboard.read_json(campaign_dashboard.RESULTS / metadata_name)
    if (metadata.get("kind") == "kvcr-tier-metadata" and metadata.get("metadataStatesPerArm") == 8
            and metadata.get("claimCases") == 4):
        def steady_cpu(baseline, trial):
            return metadata["crossovers"][baseline][trial]["summary"]["comparison"]["steadyEviction"]["submitCallerCpuNs"]

        measured = steady_cpu("parent", "primary")
        repeat = steady_cpu("parent", "repeat")["pairedPercent"]
        stock = [steady_cpu("stock", trial)["pairedPercent"] for trial in ("primary", "repeat")]
        followups.append({"title": "KVCR policy metadata with eviction claim fix", "stage": "Steady eviction caller CPU vs prior fix",
                          "unit": "µs", "stock": measured["stock"] / 1000,
                          "candidate": measured["candidate"] / 1000, "change": measured["pairedPercent"],
                          "note": f"Repeat against prior fix {repeat:+.2f}%. Compared with upstream stock, "
                                  f"{stock[0]:+.2f}% and {stock[1]:+.2f}% caller CPU. All four claim cases passed.",
                          **recorded_receipt(metadata_name)})
    demand_name = "kvcr-g2-single-pool-demand.json"
    demand = campaign_dashboard.read_json(campaign_dashboard.RESULTS / demand_name)
    if (demand.get("kind") == "kvcr-g2-single-pool-demand" and demand.get("checkedEvictions") == 1280
            and demand.get("claimCases") == 4):
        primary, repeat = (demand["crossovers"]["stock"][name]["summary"]["comparison"]["steadyEviction"]
                           for name in ("primary", "repeat"))
        cpu = "submitCallerCpuNs"
        wall = "completionWallNs"
        followups.append({"title": "KVCR G2 allocator and eviction claim fix", "stage": "Full-pool vLLM adapter caller CPU vs upstream",
                          "unit": "µs", "stock": primary[cpu]["stock"] / 1000,
                          "candidate": primary[cpu]["candidate"] / 1000, "change": primary[cpu]["pairedPercent"],
                          "note": f"CPU repeat {repeat[cpu]['pairedPercent']:+.2f}%. Local completion "
                                  f"{primary[wall]['pairedPercent']:+.2f}% and {repeat[wall]['pairedPercent']:+.2f}% "
                                  "vs upstream. Mixed-pool completion varied. All four claim cases passed. "
                                  "GPU serving remains unmeasured.",
                          **recorded_receipt(demand_name)})
    mixed_name = "kvcr-g2-mixed-pressure.json"
    mixed = campaign_dashboard.read_json(campaign_dashboard.RESULTS / mixed_name)
    if (mixed.get("kind") == "kvcr-g2-mixed-pressure" and mixed.get("checkedEvictions") == 9216
            and mixed.get("verifiedKeys") == 196608):
        primary, repeat = (mixed["crossovers"][name]["summary"]["comparison"]["mixed"]
                           for name in ("primary", "repeat"))
        metric = "depositCallerCpuNsPerKey"
        followups.append({"title": "KVCR G2 sustained mixed-pool deposits", "stage": "Public deposit caller CPU vs prior claim fix",
                          "unit": "µs", "stock": primary[metric]["stock"] / 1000,
                          "candidate": primary[metric]["candidate"] / 1000,
                          "change": primary[metric]["pairedPercent"],
                          "note": f"CPU repeat {repeat[metric]['pairedPercent']:+.2f}%. Local completion stayed within "
                                  "same-build variation. Lean checked both pool slots and the evicted key.",
                          **recorded_receipt(mixed_name)})
    g2_name = "kvcr-g2-single-slot.json"
    g2 = campaign_dashboard.read_json(campaign_dashboard.RESULTS / g2_name)
    if (g2.get("kind") == "kvcr-g2-single-slot" and g2.get("leanVerdict", {}).get("status") == "accepted"
            and set(g2.get("crossovers", {})) == {"primary", "repeat"}):
        primary = g2["crossovers"]["primary"]["summary"]["comparison"]
        repeat = g2["crossovers"]["repeat"]["summary"]["comparison"]
        cpu = "depositCallerCpuNsPerKey"
        wall = "depositCompletionWallNsPerKey"
        measured = primary["bare"][cpu]
        followups.append({"title": "Single-piece G2 deposit", "stage": "Public deposit caller CPU per key",
                          "unit": "µs", "stock": measured["stock"] / 1000,
                          "candidate": measured["candidate"] / 1000, "change": measured["pairedPercent"],
                          "note": f"Bare repeat {repeat['bare'][cpu]['pairedPercent']:+.1f}% caller CPU. "
                                  f"Local NIXL completion {primary['bare'][wall]['pairedPercent']:+.1f}% and "
                                  f"{repeat['bare'][wall]['pairedPercent']:+.1f}%. "
                                  "128 keys per batch, free G2 slots. Serving remains unmeasured.",
                          **recorded_receipt(g2_name)})
    pressure_name = "kvcr-vllm-deposit-pressure.json"
    pressure = campaign_dashboard.read_json(campaign_dashboard.RESULTS / pressure_name)
    if (pressure.get("kind") == "kvcr-vllm-deposit-pressure" and pressure.get("checkedAllocations") == 1536
            and set(pressure.get("crossovers", {})) == {"primary", "repeat"}):
        primary, repeat = (pressure["crossovers"][name]["summary"]["comparison"] for name in ("primary", "repeat"))
        cpu = "submitCallerCpuNs"
        wall = "completionWallNs"
        measured = primary["headroom"][cpu]
        followups.append({"title": "vLLM KVCR store under cache pressure", "stage": "Store caller CPU with free slots",
                          "unit": "µs", "stock": measured["stock"] / 1000,
                          "candidate": measured["candidate"] / 1000, "change": measured["pairedPercent"],
                          "note": f"With free slots, repeat {repeat['headroom'][cpu]['pairedPercent']:+.1f}% caller CPU and "
                                  f"{repeat['headroom'][wall]['pairedPercent']:+.1f}% completion. "
                                  f"At steady eviction, caller CPU {primary['steadyEviction'][cpu]['pairedPercent']:+.1f}% and "
                                  f"{repeat['steadyEviction'][cpu]['pairedPercent']:+.1f}%. Local native store fixture.",
                          **recorded_receipt(pressure_name)})
    adoption_name = "kvcr-guard-failover-layout-cache.json"
    adoption = campaign_dashboard.read_json(campaign_dashboard.RESULTS / adoption_name)
    if adoption.get("leanVerdict", {}).get("status") == "accepted":
        measured = adoption["runs"]["full-backlog"]["metrics"]["adoptionMs"]
        followups.append({"title": "Guard layout cache", "stage": "Full-backlog index adoption",
                          "unit": "ms", "stock": measured["stockMedianMs"],
                          "candidate": measured["candidateMedianMs"], "change": measured["medianPairedPercent"],
                          "note": "First peer read was within the observed stock-control range.",
                          **recorded_receipt(adoption_name)})
    unique_name = "kvcr-guard-layout-unique-hashes.json"
    unique = campaign_dashboard.read_json(campaign_dashboard.RESULTS / unique_name)
    unique_control = campaign_dashboard.read_json(
        campaign_dashboard.RESULTS / "kvcr-guard-unique-hashes-stock-control.json")
    if all(receipt.get("routerHashMode") == "unique" and receipt.get("leanVerdict", {}).get("status") == "accepted"
           for receipt in (unique, unique_control)):
        measured = unique["runs"]["caught-up"]["metrics"]["killToWarmReadMs"]
        drift = unique_control["runs"]["caught-up"]["metrics"]["killToWarmReadMs"]["medianPairedPercent"]
        followups.append({"title": "Guard layout cache with unique hashes", "stage": "Kill to first warm read",
                          "unit": "ms", "stock": measured["stockMedianMs"],
                          "candidate": measured["candidateMedianMs"], "change": measured["medianPairedPercent"],
                          "note": f"8,192 distinct router hashes. Stock-control change {drift:+.2f}%.",
                          **recorded_receipt(unique_name)})
    submit_name = "kvcr-peer-single-piece-submit.json"
    peer = campaign_dashboard.read_json(campaign_dashboard.RESULTS / submit_name)
    correctness = campaign_dashboard.read_json(campaign_dashboard.RESULTS / "kvcr-peer-single-piece-claims.json")
    if peer.get("pairs") == 10 and correctness.get("differential", {}).get("cases") == 1705:
        measured = peer["31-page-layer"]["A_B"]["summary"]["p95"]
        followups.append({"title": "Single-layer peer lookup", "stage": "31-page handler tail estimate",
                          "unit": "µs", "stock": measured["stockNs"] / 1000,
                          "candidate": measured["otherNs"] / 1000, "change": measured["pairedMedianPercent"],
                          "note": "Timed through a transport fixture. The historical estimate used rank 30 of 32 requests.",
                          **recorded_receipt(submit_name)})
    ucx_name = "kvcr-peer-single-piece-native-ucx.json"
    ucx = campaign_dashboard.read_json(campaign_dashboard.RESULTS / ucx_name)
    if ucx.get("verified") and ucx.get("kind") == "kvcr-native-peer-deliver-ucx-loopback":
        measured = ucx["cases"]["64-piece-one-label"]["A_B"]["summary"]
        followups.append({"title": "Single-layer peer lookup over UCX", "stage": "31-page public completion p95",
                          "unit": "ms", "stock": measured["stockP95Ns"] / 1e6,
                          "candidate": measured["otherP95Ns"] / 1e6, "change": measured["pairedMedianP95Pct"],
                          "note": "Local TCP loopback. The one-layer repeat fell within control variation. Candidate held.",
                          **recorded_receipt(ucx_name)})
    g3_name = "kvcr-g3-sparse-read.json"
    g3 = campaign_dashboard.read_json(campaign_dashboard.RESULTS / g3_name)
    if g3.get("kind") == "kvcr-g3-sparse-read" and g3.get("checks", {}).get("planningGate") == "passed":
        measured = g3["primary"]["summary"]["layer35-of64-31keys"]
        followups.append({"title": "G3 sparse read planning", "stage": "One named layer across 31 keys",
                          "unit": "µs", "stock": measured["stockMedianNs"] / 1000,
                          "candidate": measured["candidateMedianNs"] / 1000, "change": measured["pairedMedianPct"],
                          "note": "CPU time through construction of the disk operation.",
                          **recorded_receipt(g3_name)})
    batch_plan_name = "kvcr-g3-batched-slots.json"
    batch_plan = campaign_dashboard.read_json(campaign_dashboard.RESULTS / batch_plan_name)
    if batch_plan.get("status") == "checked-component" and len(batch_plan.get("identicalDescriptorPlans", [])) == 6:
        measured = next(row["summary"]["batched-tail15-8keys"] for row in batch_plan["crossovers"]
                        if row["comparison"] == "AB")
        followups.append({"title": "Uniform G3 slot planning", "stage": "CPU operation construction for eight keys and 15 layers",
                          "unit": "µs", "stock": measured["stockMedianNs"] / 1e3,
                          "candidate": measured["candidateMedianNs"] / 1e3, "change": measured["pairedMedianPct"],
                          "note": "Two cores reproduced the gain. The single-layer path was flat after retaining its fast path.",
                          **recorded_receipt(batch_plan_name)})
    batched_cuda_name = "kvcr-rubin-g3-batched-271291.json"
    batched_cuda = campaign_dashboard.read_json(campaign_dashboard.RESULTS / batched_cuda_name)
    if batched_cuda.get("leanVerdict", {}).get("status") == "accepted":
        comparison = batched_cuda["comparisons"]["allLayers"]["AC"]
        first, all_layers = comparison["firstLayer"], comparison["allRequestedLayers"]
        note = f"First layer ready {abs(first['medianPairedPercent']):.1f}% earlier. Each arm submitted 8 MiB of file reads."
        repeat = campaign_dashboard.read_json(campaign_dashboard.RESULTS / "kvcr-rubin-g3-batched-271359.json")
        if repeat.get("leanVerdict", {}).get("status") == "accepted" and repeat.get("repeatsJobId") == batched_cuda["jobId"]:
            repeat_all = repeat["comparisons"]["allLayers"]["AC"]["allRequestedLayers"]["medianPairedPercent"]
            note += f" The second node reproduced the improvement, with all-layer time {repeat_all:+.1f}%."
        followups.append({"title": "Rubin KVCR first layer and batched tail", "stage": "Disk through GPU completion, all 16 layers",
                          "unit": "ms", "stock": all_layers["stockMedianNs"] / 1e6,
                          "candidate": all_layers["otherMedianNs"] / 1e6, "change": all_layers["medianPairedPercent"],
                          "note": note,
                          **recorded_receipt(batched_cuda_name)})
    disk_return_name = f"{KVCR_G3_RETURN}-271604.json"
    disk_return = campaign_dashboard.read_json(campaign_dashboard.RESULTS / disk_return_name)
    if disk_return.get("leanVerdict", {}).get("status") == "accepted":
        measured = disk_return["comparisons"]["768"]
        followups.append({"title": "Recompute short prefixes on the KVCR disk tier", "stage": "Dynamo/vLLM 768-token returning turn",
                          "unit": "ms", "stock": measured["restoreMedianMs"], "candidate": measured["skipMedianMs"],
                          "change": median((skip / restore - 1) * 100 for restore, skip in measured["pairsMs"]),
                          "note": f"Median paired TTFT change {measured['pairedChangeMs']:+.2f} ms. Identical outputs in all eight pairs.",
                          **recorded_receipt(disk_return_name)})
    nvme_name = "kvcr-g3-native-nvme.json"
    query_name = "kvcr-g3-query-admission.json"
    query = campaign_dashboard.read_json(campaign_dashboard.RESULTS / query_name).get("leanVerdict", {})
    if query.get("status") == "accepted":
        details = query["details"]
        followups.append({"title": "KVCR disk bypass preserves eligible peers",
                          "stage": "Peer choices lost when excluding disk",
                          "unit": "cases", "stock": details["peerChoicesRecovered"], "candidate": 0, "change": -100,
                          "note": f"Lean checked {details['cases']} source-selection cases. The comparison is against the adapter's disk veto.",
                          **recorded_receipt(query_name)})
    coalesce_name = "kvcr-g3-posix-coalesce-mixed.json"
    coalesce = campaign_dashboard.read_json(campaign_dashboard.RESULTS / coalesce_name)
    if coalesce.get("leanVerdict", {}).get("status") == "accepted":
        [measured] = [row for row in coalesce["comparisons"] if row["comparison"] == "ab"]
        stock, candidate = measured["medianP50NS"]
        followups.append({"title": "KVCR adjacent POSIX disk reads", "stage": "Native NVMe and DRAM delivery p50",
                          "unit": "ms", "stock": stock / 1e6, "candidate": candidate / 1e6,
                          "change": measured["medianPairedPercentP50NS"],
                          "note": "Four dense disk keys and one DRAM key. The candidate sent 8 disk descriptors instead of 260. "
                                  "Serving qualification needs a model with unequal KV pool sizes.",
                          **recorded_receipt(coalesce_name)})
    hicache_name = "kvcr-hicache-g3-checkpoints.json"
    hicache = campaign_dashboard.read_json(campaign_dashboard.RESULTS / hicache_name)
    if hicache.get("leanVerdict", {}).get("status") == "accepted":
        stock, coalesced = (hicache["arms"][arm]["nativeSubmissions"][0]["filePieces"]
                            for arm in ("stock", "coalesced"))
        followups.append({"title": "SGLang HiCache disk checkpoints", "stage": "Native disk descriptors in one joined read",
                          "unit": "descriptors", "stock": stock, "candidate": coalesced,
                          "change": (coalesced / stock - 1) * 100,
                          "note": "Both arms returned the exact host bytes. Lean checked local checkpoints and peer hints.",
                          **recorded_receipt(hicache_name)})
    batched_nvme_name = "kvcr-g3-batched-nvme.json"
    batched_nvme = campaign_dashboard.read_json(campaign_dashboard.RESULTS / batched_nvme_name)
    if batched_nvme.get("kind") == "kvcr-g3-batched-nvme" and batched_nvme.get("verified"):
        runs = [run["summary"]["AB"] for run in batched_nvme["crossovers"] if run["queueDepth"] == 8]
        if runs:
            sample = runs[0]["deliverToCompletion_p50"]
            changes = [run["deliverToCompletion_p50"]["medianPairedPct"] for run in runs]
            followups.append({"title": "Uniform G3 slots on physical NVMe", "stage": "Completion p50 with eight deliveries in flight",
                              "unit": "ms", "stock": sample["stockMedianNs"] / 1e6,
                              "candidate": sample["otherMedianNs"] / 1e6, "change": sample["medianPairedPct"],
                              "note": f"Matched p50 moved {min(changes):+.1f}% to {max(changes):+.1f}% across three crossovers.",
                              **recorded_receipt(batched_nvme_name)})
    nvme = campaign_dashboard.read_json(campaign_dashboard.RESULTS / nvme_name)
    if nvme.get("kind") == "kvcr-g3-native-nvme" and nvme.get("verified") and len(nvme.get("crossovers", [])) >= 2:
        measured = nvme["crossovers"][0]["summary"]["AB"]["deliverToCompletion_p50"]
        note = "Real POSIX direct I/O at queue depth one. All three 31-key crossovers reproduced the median gain."
        if holdout := nvme.get("largerWorkingSet"):
            change = holdout["summary"]["AB"]["deliverToCompletion_p50"]["medianPairedPct"]
            note += f" The {holdout['keys']}-key holdout changed by {change:+.2f}%."
        followups.append({"title": "G3 sparse reads on NVMe", "stage": "Public delivery through completion",
                          "unit": "ms", "stock": measured["stockMedianNs"] / 1e6,
                          "candidate": measured["otherMedianNs"] / 1e6, "change": measured["medianPairedPct"],
                          "note": note,
                          **recorded_receipt(nvme_name)})
    depth_name = "kvcr-g3-nvme-depth.json"
    depth = campaign_dashboard.read_json(campaign_dashboard.RESULTS / depth_name)
    if depth.get("verified") and depth.get("kind") == "kvcr-g3-nvme-concurrency":
        depth_runs = {run["name"]: run["comparison"]["AB"] for run in depth["crossovers"]
                      if run.get("leanVerdict", {}).get("status") == "accepted"}
        if (primary := depth_runs.get("primary-depth-16")) and (repeat := depth_runs.get("repeat-depth-16")):
            p50 = primary["p50"]
            throughput = primary["verifiedBytesPerSecond"]["medianPairedPct"]
            repeated = repeat["verifiedBytesPerSecond"]["medianPairedPct"]
            followups.append({"title": "G3 concurrent sparse reads on NVMe", "stage": "31-key p50 with 16 in flight",
                              "unit": "ms", "stock": p50["stockMedianNs"] / 1e6,
                              "candidate": p50["otherMedianNs"] / 1e6, "change": p50["medianPairedPct"],
                              "note": f"Verified throughput improved {throughput:.1f}% and {repeated:.1f}% in two runs.",
                              **recorded_receipt(depth_name)})
    locality_name = "kvcr-g3-nvme-locality.json"
    locality = campaign_dashboard.read_json(campaign_dashboard.RESULTS / locality_name)
    validation = locality.get("validation", {})
    verdicts = validation.get("leanChecker", {}).get("verdicts", [])
    if (locality.get("kind") == "kvcr-g3-nvme-locality-screen"
            and validation.get("pythonGeometry", {}).get("status") == "passed"
            and len(verdicts) == 8 and all(row.get("status") == "accepted" for row in verdicts)):
        layout = locality["results"]
        p50 = layout["q16_permuted"]["AB"]["deliverToCompletion_p50"]
        shallow = [layout[cell]["AB"]["deliverToCompletion_p50"]["medianPairedPct"]
                   for cell in ("q4_linear", "q4_permuted")]
        followups.append({"title": "Sparse G3 reads with shuffled NVMe slots", "stage": "31-key p50 with 16 in flight",
                          "unit": "ms", "stock": p50["stockMedian"] / 1e6, "candidate": p50["otherMedian"] / 1e6,
                          "change": p50["medianPairedPct"],
                          "note": f"At the original linker's depth of four, median changes were {shallow[0]:+.1f}% and "
                                  f"{shallow[1]:+.1f}% across the two layouts.",
                          **recorded_receipt(locality_name)})
    linker_name = "kvcr-sglang-g3-reachability.json"
    linker = campaign_dashboard.read_json(campaign_dashboard.RESULTS / linker_name)
    if (linker.get("kind") == "kvcr-sglang-g3-reachability"
            and linker.get("leanVerdict", {}).get("status") == "accepted"
            and not linker["leanVerdict"]["details"]["directEngineG3Qualified"]
            and len(linker.get("depthCrossovers", [])) == 2
            and all(run["leanVerdict"]["status"] == "accepted" for run in linker["depthCrossovers"])):
        primary, repeat = [run["metrics"]["AB"]["deliverToCompletion_p50"] for run in linker["depthCrossovers"]]
        followups.append({"title": "Sparse G3 at the SGLang PR's 64-delivery window", "stage": "Native host NVMe completion p50",
                          "unit": "ms", "stock": primary["stockMedian"] / 1e6, "candidate": primary["otherMedian"] / 1e6,
                          "change": primary["medianPairedPct"], "note": f"Repeat {repeat['medianPairedPct']:+.1f}%. "
                                  "Both SGLang versions skipped SSD-resident pages at lookup in the native replay.",
                          **recorded_receipt(linker_name)})
    wake_name = "kvcr-guard-wake-screen.json"
    wake = campaign_dashboard.read_json(campaign_dashboard.RESULTS / wake_name)
    if wake.get("kind") == "kvcr-guard-wake-screen" and wake.get("leanVerdict", {}).get("status") == "accepted":
        primary, repeat = wake["eventfdRuns"]
        p95 = primary["single"]["AB"]
        repeated = repeat["single"]["AB"]["medianPairedPct"]
        followups.append({"title": "Guard wakeup with eventfd", "stage": "Isolated publication to mirror p95",
                          "unit": "ms", "stock": p95["stockMedian"] / 1e6,
                          "candidate": p95["otherMedian"] / 1e6, "change": p95["medianPairedPct"],
                          "note": f"Repeat {repeated:+.1f}%. Lean reproduced the lost wake in the cursor-only hint. "
                                  "Two-process fixture with normal timeout fallback and no control traffic.",
                          **recorded_receipt(wake_name)})
    active_wake_name = "kvcr-active-wake-native.json.gz"
    active_wake_path = campaign_dashboard.RESULTS / active_wake_name
    if active_wake_path.is_file():
        timing = check_kvcr_active_wake_timing(active_wake_path)
        primary, repeat = (timing["runs"][name] for name in ("primary", "repeat"))
        status = "Passed the timing gate." if timing["advances"] else "Inconclusive across both runs."
        followups.append({"title": "KVCR active transfer wakeup", "stage": "Later peer hint to completion p95",
                          "unit": "ms", "stock": primary["stockP95Ns"] / 1e6,
                          "candidate": primary["candidateP95Ns"] / 1e6, "change": primary["p95PairedPercent"],
                          "note": f"Repeat {repeat['p95PairedPercent']:+.1f}%. Stock controls "
                                  f"{primary['controlPairedPercent']:+.1f}% and {repeat['controlPairedPercent']:+.1f}%. "
                                  f"{status} Local NIXL UCX.", **recorded_receipt(active_wake_name)})
    return {"blocks": result["blocks"], "pairsPerProfile": result["pairCount"], "runs": runs,
            "controlUrl": f"{RECEIPT_ROOT}/{control_name}", "followups": followups,
            **recorded_receipt(result_name)}


def kvcr_journal_snapshot(state: Path) -> dict | None:
    name = "kvcr-journal-single-view.json"
    receipt = campaign_dashboard.read_json(campaign_dashboard.RESULTS / name)
    if (not isinstance(receipt, dict) or receipt.get("schemaVersion") != 1
            or receipt.get("kind") != "kvcr-journal-single-view"):
        return None
    runs = receipt.get("runs")
    if not isinstance(runs, dict):
        return None
    metrics = ("stockMedianNsPerFrame", "candidateMedianNsPerFrame", "medianPairedPercent")
    rows = []
    for key, label in (("aligned", "Aligned mapping"), ("alignedRepeat", "Aligned mapping repeat"),
                       ("plain", "Plain mmap"), ("alignedStockControl", "Aligned stock vs stock")):
        run = runs.get(key)
        if not isinstance(run, dict):
            return None
        arms = [run.get(workload) for workload in ("burstsOf64", "oneFrameAtATime")]
        pair_count = run.get("pairCount")
        if type(pair_count) is not int or pair_count < 2:
            return None
        if not all(isinstance(arm, dict) for arm in arms):
            return None
        if not all(type(arm.get(metric)) in (float, int) and isfinite(arm[metric])
                   for arm in arms for metric in metrics):
            return None
        rows.append({"label": label, "pairs": pair_count,
                     "bursts": {metric: arms[0][metric] for metric in metrics},
                     "single": {metric: arms[1][metric] for metric in metrics}})
    native = None
    if job := cluster_job(state, f"{KVCR_ARM64}.json"):
        native = {"jobId": job["jobId"], "state": job["state"]}
        receipt_name = f"{KVCR_ARM64}-{job['jobId']}.json"
        details = campaign_dashboard.read_json(state / f"{KVCR_ARM64}.json")
        arm64 = {}
        if details.get("collection") == "checked":
            result = state / KVCR_ARM64 / job["jobId"] / "result.json"
            if result.is_file():
                payload = result.read_bytes()
                if hashlib.sha256(payload).hexdigest() == details.get("resultSha256"):
                    arm64 = json.loads(payload)
        if (arm64.get("kind"), arm64.get("architecture"), arm64.get("edgeParity")) == (KVCR_ARM64, "aarch64", True):
            native.update(rows=[{"label": label, "bursts": arm64["runs"][key]["burstsOf64"],
                                 "single": arm64["runs"][key]["oneFrameAtATime"]}
                                for key, label in (("aligned", "Aligned mapping"), ("aligned-repeat", "Aligned mapping repeat"),
                                                   ("plain", "Plain mmap"), ("aligned-stock-control", "Aligned stock vs stock"))],
                          **recorded_receipt(receipt_name))
    return {"rows": rows, "arm64": native, "failover": kvcr_failover_snapshot(), **recorded_receipt(name)}


def conditional_holdout(state: Path, order: str, prefix: str = HOLDOUT_PREFIX) -> dict | None:
    directory = prefix + order
    tracker = directory + ".json"
    job = cluster_job(state, tracker)
    if job is None:
        return None
    descriptor = campaign_dashboard.read_json(state / tracker)
    job["collection"] = descriptor.get("collection")
    if job["collection"] != "checked":
        return job
    result = linked_result(state, directory, job, descriptor)
    if not result or (result.get("experiment") == SHORT_LOAD_EXPERIMENT) != (prefix == SHORT_LOAD_EXPERIMENT + "-"):
        return job
    calibration = result["serving"]["calibration"]
    comparison = result["serving"]["comparison"]
    if any(block["leanVerdict"]["status"] != "accepted" for block in (calibration, comparison)):
        return job
    arms = comparison["arms"]
    job["result"] = {
        "staticCalibration": [calibration["arms"][arm]["qualified"] for arm in ("baseline", "engineOnly")],
        "pairs": [{"baseline": arms[a]["qualified"], "candidate": arms[b]["qualified"],
                   "baselineQualityQualified": arms[a]["qualityQualified"], "candidateQualityQualified": arms[b]["qualityQualified"],
                   "baselineMismatches": arms[a]["qualityMismatches"], "candidateMismatches": arms[b]["qualityMismatches"],
                   "routeChanges": sum(row["offers"] for row in cells if row["static"] != row["load"]) if cells else None}
                  for (a, b), cells in zip((("baseline", "routerOnly"), ("engineOnly", "joint")),
                                           result["routeCells"], strict=True)],
        "qualityClear": result["qualityClear"],
        "routesChecked": not result["routeQualificationErrors"],
        "aboveLocalAa": descriptor["aboveLocalAa"],
    }
    if prefix == SHORT_LOAD_EXPERIMENT + "-":
        job["result"]["shortLocalToObservedIdlePrefill"] = result.get("shortLocalToObservedIdlePrefill")
        evidence = campaign_dashboard.read_json(campaign_loop.ROOT / "experiments/results" /
                                                 f"{SHORT_LOAD_EXPERIMENT}-cohorts-{job['jobId']}.json")
        if (evidence.get("kind") == "gb300-guarded-short-load-cohorts" and evidence.get("slurmJobId") == job["jobId"]
                and evidence.get("sourceResultSha256") == descriptor.get("resultSha256")):
            job["result"]["phaseDiagnostics"] = evidence["phaseDiagnostics"]
    return job


def trtllm_overlap(state: Path) -> dict | None:
    tracker = TRT_OVERLAP + ".json"
    job = cluster_job(state, tracker)
    if job is None:
        return None
    descriptor = campaign_dashboard.read_json(state / tracker)
    job["collection"] = descriptor.get("collection")
    if job["collection"] not in {"checked", "unengaged"}:
        return job
    result = linked_result(state, TRT_OVERLAP, job, descriptor)
    if result.get("kind") != TRT_OVERLAP or result.get("status") not in TRT_OVERLAP_VERDICTS:
        return job
    keys = ("completed", "completionTokenMismatches", "exactSloQualified", "matchedTtftP95Us", "matchedMeanItlP95Us")
    job["result"] = {
        "status": result["status"],
        "baselineExactSloSpread": result["baselineExactSloSpread"],
        "pairs": result["pairs"],
        "phases": {arm: {key: metrics[key] for key in keys} | {
            "engaged": metrics["engagement"]["engaged"],
            "prefillIterations": metrics["engagement"]["prefillIterations"],
        } for arm, metrics in result["phases"].items()},
    }
    return job


def conditional_run(state: Path, tracker: str) -> dict | None:
    job = cluster_job(state, tracker)
    descriptor = campaign_dashboard.read_json(state / tracker)
    if job is None or descriptor.get("collection") != "checked":
        return job
    receipt = linked_result(state, CONDITIONAL_RESULTS, job, descriptor)
    ledger = receipt.get("serving", {}).get("leanVerdict", {})
    if (receipt.get("sequence") == descriptor.get("sequence")
            and ledger.get("reason") == "replicated_router_ledgers_conform"
            and ledger.get("status") == "accepted"):
        details = ledger["details"]
        job["result"] = {
            "sequence": receipt["sequence"],
            "offersPerArm": details["offeredPerArm"],
            "bothBranchesInEachCandidate": receipt["bothBranchesInEachCandidate"],
            "pairs": [{"baseline": details["arms"][pair["control"]]["qualityQualified"],
                       "candidate": details["arms"][pair["candidate"]]["qualityQualified"]}
                      for pair in receipt["pairedDifferences"]],
        }
    return job


def checked_scheduling(state: Path, job: dict, path: Path | None = None) -> dict | None:
    if job["state"] != "COMPLETED":
        return None
    result = campaign_dashboard.read_json(path or state / "gb300-codesign" / str(job["jobId"]) / "results.json")
    if (result.get("kind") != "codesign-live-http"
            or str(result.get("gb300", {}).get("slurmJobId")) != str(job["jobId"])
            or result.get("leanVerdict", {}).get("status") != "accepted"
            or result.get("arms", {}).keys() != live_engine_codesign.ARMS.keys()):
        return None
    metrics = ("completed", "qualified", "failed", "ttftMs", "meanItlMs", "dispatchDelayMs",
               "qualityCompared", "qualityMismatches",
               "latencyQualifiedPerGpuSecond", "qualityValidatedGoodputPerGpuSecond")
    return {
        **{key: result[key] for key in ("qualityReferenceComplete", "usedGpuCount", "allocatedGpuCount",
                                        "planSha256", "checkerSha256", "captureSha256")},
        "arms": {arm: {key: measured[key] for key in metrics} for arm, measured in result["arms"].items()},
        "runtime": result["gb300"]["arms"],
        "order": result["gb300"].get("order"),
        "backend": result["gb300"].get("backend", "vllm"),
        "engineVersion": result["gb300"].get("engineVersion"),
        "measurement": result.get("measurement"),
    }


def parallel_engine_replays() -> dict | None:
    summaries = {}
    workload_sha = None
    for backend in ("sglang", "trtllm"):
        receipt = campaign_dashboard.read_json(campaign_dashboard.RESULTS / f"engine-replay-{backend}-192.json")
        if (receipt.get("kind") != "dynamo-native-cpu-engine-queue-replay"
                or receipt.get("workload", {}).get("request_count") != 48
                or workload_sha is not None and workload_sha != receipt["workloadSha256"]):
            return None
        workload_sha = receipt["workloadSha256"]
        selection = (("smallQueueOff", 32, None), ("largeQueueOff", 96, None),
                     ("largeTightFraction", 96, .35), ("largeCutoff192", 96, 192))
        values = {}
        for key, budget, threshold in selection:
            samples = next((case["samples"] for case in receipt["cases"]
                            if case["backendModel"] == backend and case["tokenBudget"] == budget
                            and (case["nominalQueueThresholdTokens"] == threshold if threshold == 192
                                 else case["routerConfig"]["router_queue_threshold"] == threshold)), [])
            if len(samples) != 5 or any(sample["leanVerdict"]["status"] != "accepted" for sample in samples):
                return None
            qualified = [sample["nativeSloQualified"] for sample in samples]
            values[key] = [min(qualified), max(qualified)]
        summaries[backend] = values
    return {"offersPerReplay": 48, "workloadSha256": workload_sha, "engines": summaries}


def checked_kvcr(job: dict) -> dict | None:
    if job["state"] != "COMPLETED":
        return None
    receipt = campaign_dashboard.read_json(campaign_dashboard.RESULTS / f"gb300-kvcr-smoke-{job['jobId']}.json")
    if (receipt.get("verified") is not True or str(receipt.get("slurmJobId")) != str(job["jobId"])
            or receipt.get("kind") != "gb300-kvcr-peer-reuse-smoke"
            or receipt.get("arms", {}).keys() != {"baseline", "candidate"}):
        return None
    keys = ("sourcePublishedBlocks", "peerDeliveredBlocks", "peerReadBytes", "externalPromptTokens")
    return {
        "distinctNativeBuilds": receipt["distinctNativeBuilds"],
        "arms": {arm: {key: measured[key] for key in keys} for arm, measured in receipt["arms"].items()},
    }


def snapshot(state: Path) -> dict:
    read = campaign_dashboard.read_json
    active = campaign_dashboard.round_is_active(state)
    slot_routing_tests = read(campaign_dashboard.RESULTS / "generated-slot-routing.json")
    kv_tests = read(campaign_dashboard.RESULTS / "generated-kv-read-drain.json")
    kv_test_counts = {source: {variant: receipt["counts"] for variant, receipt in variants.items()}
                      for source, variants in kv_tests.get("sourceRuns", {}).items()}
    phase = "Campaign waiting for the next round"
    review_status = read(state / "reviews" / "status.json")
    review = None
    if review_status.get("state") in {"reviewing", "completed", "failed"}:
        review = {key: review_status.get(key) for key in ("state", "round", "updatedAt")}
        round_id = review["round"]
        if isinstance(round_id, str) and round_id.isascii() and round_id.replace("T", "").replace("Z", "").isdigit():
            directory = state / "reviews" / round_id
            review["areas"] = {}
            for role in ("modelling", "kernels", "serving"):
                status = read(directory / "areas" / role / "status.json").get("state")
                if status in {"reviewing", "completed", "failed"}:
                    review["areas"][role] = status
        if not active and review["state"] == "reviewing":
            phase = ("SOLIS specialists are reviewing campaign evidence"
                     if "reviewing" in review.get("areas", {}).values()
                     else "GPT-6.2 Astra is reviewing campaign evidence")
    serving = []
    config = read(state / "serving.json")
    for job in config.get("jobs", []):
        if not campaign_serving.JOB_ID.fullmatch(job["id"]):
            continue
        directory = state / "serving" / job["id"]
        result = read(directory / "results.json")
        row = {"id": job["id"], "rate": job["rate"], "status": "Queued"}
        if job.get("scope") == "KV transfer fixture":
            row["scope"] = "KV transfer fixture"
        if result:
            arms = [pair[arm] for pair in result["pairs"] for arm in ("baseline", "candidate")]
            pairs = [{arm: {**pair[arm]["offeredLoad"], "ttftP95Ms": pair[arm]["ttftMs"]["p95"]}
                      for arm in ("baseline", "candidate")} for pair in result["pairs"]]
            requests = sum(arm["requests"] for arm in arms)
            qualified = sum(arm["offeredLoad"]["qualifiedRequests"] for arm in arms)
            row.update(status="A/B complete" if job.get("candidate") else "A/A complete",
                       requests=requests, qualified=qualified / requests, pairs=pairs,
                       delta=100 * result["medianPairedRatios"]["offeredLoad.qualificationRateDelta"])
            if result.get("kind", "").startswith("dynamo-cpu-transfer-fixture-http-"):
                row["transfer"] = {
                    arm: {
                        "cpuUsPerRequest": 1000 * median(pair[arm]["frontendCpuMsPerRequest"]
                                                        for pair in result["pairs"]),
                        "ttftP95Ms": median(pair[arm]["ttftMs"]["p95"] for pair in result["pairs"]),
                        "responseP95Ms": median(pair[arm]["e2eMs"]["p95"] for pair in result["pairs"]),
                        "goodputPerSecond": median(pair[arm]["offeredLoad"]["goodputPerSecond"]
                                                   for pair in result["pairs"]),
                        "dispatchP99Ms": max(pair[arm]["offeredLoad"]["dispatchDelayP99Ms"]
                                             for pair in result["pairs"]),
                        "minHintCoverage": min(pair[arm]["transferFixture"]["measuredHintCoverageLowerBound"]
                                               for pair in result["pairs"]),
                    } for arm in ("baseline", "candidate")
                }
                ratios = result["medianPairedRatios"]
                goodput_ratios = [pair["candidate"]["goodputPerSecond"] / pair["baseline"]["goodputPerSecond"]
                                  for pair in pairs if pair["baseline"]["goodputPerSecond"] > 0]
                row["transfer"].update(
                    pairedChange={
                        "cpuUsPerRequest": 100 * (ratios["frontendCpuMsPerRequest"] - 1),
                        "ttftP95Ms": 100 * (ratios["ttftMs.p95"] - 1),
                        "responseP95Ms": 100 * (ratios["e2eMs.p95"] - 1),
                        "goodputPerSecond": 100 * (median(goodput_ratios) - 1)
                        if len(goodput_ratios) == len(pairs) else None,
                    },
                    nativeDigests={arm: result["pairs"][0][arm]["nativeSha256"] for arm in ("baseline", "candidate")},
                    revision=result["config"]["dynamo_revision"],
                    candidatePatchSha256=result.get("candidatePatchSha256"),
                    leanLedgersAccepted=sum(arm.get("leanVerdict", {}).get("status") == "accepted" for arm in arms),
                )
        elif (directory / "running").is_file():
            row["status"] = "Running" if active else "Interrupted"
            if active:
                phase = f"Running {job['id']} on the CPU transfer fixture" if row.get("scope") else f"Running {job['id']} on CPU Mocker"
        elif (directory / "error.json").is_file():
            row["status"] = "Failed"
        elif not job.get("manual"):
            gate = campaign_serving.control_status(state, config, job)
            if gate != "Ready":
                row["status"] = gate
        serving.append(row)

    rounds = sorted((state / "runs").glob("*"), reverse=True)
    portfolio = []
    for item in campaign_portfolio.cards(state, active):
        row = {key: item[key] for key in ("id", "title", "status")}
        if item.get("scope") in {"Model + archived GPU trace", "CPU simulator fixture", "Native CPU fixture",
                                 "CPU fixture", "CPU replay tests", "Source audit", "Archived runtime receipts",
                                 "Archived hardware analysis", "Unverified"}:
            row["scope"] = item["scope"]
        portfolio.append(row)
        if item["status"] == "running":
            phase = f"Running the {item['title']} portfolio check"
    components = []
    for directory in rounds[:12]:
        result = read(directory / "result.json")
        receipt = result.get("optimization")
        if receipt and receipt.get("track") in ("hashing", "transfer"):
            low, high = receipt["targetInterval"]
            components.append({"track": receipt["track"], "shape": receipt["shape"], "size": receipt["size"],
                               "status": result["outcome"], "delta": 100 * (receipt["targetMedianRatio"] - 1),
                               "low": 100 * (low - 1), "high": 100 * (high - 1)})
    if active and phase.startswith("Campaign") and rounds:
        recorded_phase = read(rounds[0] / "phase.json").get("phase")
        if recorded_phase in campaign_loop.COMPONENT_PHASES and not (rounds[0] / "result.json").is_file():
            phase = campaign_loop.COMPONENT_PHASES[recorded_phase]
        else:
            for role in reversed(campaign_dashboard.ROLES):
                if (rounds[0] / f"{role}.prompt.txt").is_file():
                    phase = f"{role.capitalize()} working on a component experiment"
                    break
    gb300 = cluster_job(state, "gb300-codesign.json")
    if gb300:
        if gb300["state"] in ("PENDING", "RUNNING"):
            checked = gb300["completedArms"]
            progress = f" · {checked}/4 arms captured" if type(checked) is int and 0 <= checked <= 4 else ""
            phase = f"GB300 scheduling experiment · job {gb300['jobId']} {gb300['state'].lower()}{progress}"
        if result := checked_scheduling(state, gb300):
            gb300["result"] = result
            if not active:
                phase = f"GB300 scheduling experiment · job {gb300['jobId']} checked"
    repeat = cluster_job(state, "gb300-codesign-repeat.json")
    sustained = cluster_job(state, "gb300-codesign-sustained.json")
    holdout = cluster_job(state, "gb300-codesign-holdout.json")
    client_control = cluster_job(state, "gb300-codesign-client-control.json")
    midpoint = cluster_job(state, "gb300-codesign-midpoint.json")
    sglang_scheduling = cluster_job(state, "gb300-codesign-sglang.json")
    sglang_reference = cluster_job(state, "gb300-codesign-sglang-reference.json")
    sglang_loaded = cluster_job(state, SGLANG_TRACKER)
    sglang_reverse = cluster_job(state, SGLANG_REVERSE_TRACKER)
    trtllm_smoke = cluster_job(state, TRTLLM_TRACKER)
    kvcr = cluster_job(state, "gb300-kvcr-smoke.json")
    kvcr_build = cluster_job(state, "gb300-kvcr-build.json")
    kvcr_distinct = cluster_job(state, "gb300-kvcr-distinct-smoke.json")
    sglang_smoke = cluster_job(state, "gb300-sglang-smoke.json")
    nixl_smoke = cluster_job(state, "gb300-nixl-smoke.json")
    topology = cluster_job(state, "gb300-topology.json")
    isolation = cluster_job(state, "gb300-handoff-isolation.json")
    ttft_build = cluster_job(state, "gb300-ttft-build.json")
    ttft_pair = cluster_job(state, "gb300-ttft-pair.json")
    loaded_ttft = cluster_job(state, "gb300-ttft-loaded.json")
    itl_build = cluster_job(state, "gb300-itl-build.json")
    loaded_itl = cluster_job(state, "gb300-itl-loaded.json")
    split_jobs = {direction: cluster_job(state, f"gb300-split-budget-{direction}.json")
                  for direction in ("forward", "reverse")}
    rubin = read(state / "vera-rubin.json")
    hardware_checks = []
    admission_expiry_receipt = "dynamo-admission-expiry-cpu.json"
    expiry = read(campaign_dashboard.RESULTS / admission_expiry_receipt)
    expiry_runs = expiry.get("runs", [])
    if expiry_runs and all(all(run.get(f"{arm}LeanVerdict", {}).get("status") == "accepted"
                              for arm in ("baseline", "candidate")) for run in expiry_runs):
        cells = [next(case for case in run["cases"] if case["shape"] == "root" and case["backlog"] == 8192)
                 for run in expiry_runs]
        stock = sorted(case["medianBaselineNsPerOperation"] / 1000 for case in cells)
        candidate = sorted(case["medianCandidateNsPerOperation"] / 1000 for case in cells)
        hardware_checks.append({"title": "Dynamo shared admission queue deadline shortcut",
                                "status": (f"{stock[0]:.1f}–{stock[-1]:.1f} µs stock to "
                                           f"{candidate[-1]:.3f} µs candidate with 8,192 other queued requests · "
                                           "36 deadline and dispatch cases per build"),
                                "state": "CHECKED", "collection": "Paired native CPU queue benchmark",
                                **recorded_receipt(admission_expiry_receipt)})
    actor_expiry_receipt = "dynamo-admission-expiry-actor-cpu.json"
    actor_expiry = read(campaign_dashboard.RESULTS / actor_expiry_receipt)
    if all(actor_expiry.get("leanVerdicts", {}).get(arm, {}).get("status") == "accepted"
           for arm in ("baseline", "candidate")):
        turn = next(case for case in actor_expiry["cases"] if case["wake"] == "capacity"
                    and case["lane"] == "shared" and case["backlog"] == 8192)
        hardware_checks.append({"title": "Dynamo scheduler expiry and next dispatch",
                                "status": (f"{turn['medianBaselineNs'] / 1000:.2f} µs stock to "
                                           f"{turn['medianCandidateNs'] / 1000:.2f} µs candidate · "
                                           "24 timer and capacity cases checked per build"),
                                "state": "CHECKED", "collection": "Paired native CPU actor with paused deadlines",
                                **recorded_receipt(actor_expiry_receipt)})
    class_budget_receipt = "dynamo-admission-budget-actor-cpu.json"
    class_budget = read(campaign_dashboard.RESULTS / class_budget_receipt)
    if all(class_budget.get("leanVerdicts", {}).get(arm, {}).get("status") == "accepted"
           for arm in ("baseline", "candidate")):
        cell = next(case for case in class_budget["cases"] if case["wake"] == "capacity"
                    and case["lane"] == "shared" and case["wave"] == 1024)
        hardware_checks.append({"title": "Dynamo shared class-budget expiry batch",
                                "status": (f"{cell['medianBaselineNs'] / 1000:.2f} µs stock to "
                                           f"{cell['medianCandidateNs'] / 1000:.2f} µs candidate · "
                                           "1,024 due requests and next booking · 12 Lean cases per build"),
                                "state": "CHECKED", "collection": "Paired native CPU actor, configured EDF class",
                                **recorded_receipt(class_budget_receipt)})
    budget_http_receipt = "dynamo-admission-budget-http.json"
    budget_http = read(campaign_dashboard.RESULTS / budget_http_receipt)
    http_budget_verdict = budget_http.get("leanVerdict", {})
    if http_budget_verdict.get("reason") == "admission_budget_http_checked":
        passed = http_budget_verdict["details"]
        hardware_checks.append({"title": "Dynamo configured class deadlines through HTTP",
                                "status": (f"{passed['enabledDeadlineRejections']} deadline responses with controlled delay on · "
                                           f"{passed['disabledDeadlineRejections']} with it off"),
                                "state": "CHECKED", "collection": "Stock HTTP frontend and CPU Mocker",
                                **recorded_receipt(budget_http_receipt)})
    budget_ab_receipt = "dynamo-admission-budget-http-ab.json"
    budget_ab = read(campaign_dashboard.RESULTS / budget_ab_receipt)
    budget_ab_verdict = budget_ab.get("leanVerdict", {})
    if (budget_ab.get("comparisonPairs", 0) and budget_ab_verdict.get("status") == "accepted"
            and budget_ab_verdict.get("reason") == "admission_budget_http_ab_checked"):
        deadline = budget_ab["comparisons"]["deadlineP95Ns"]
        score = (deadline["pairedMedian"] - 1) * 100
        drift = deadline["maxControlDrift"] * 100
        interpretation = {
            "faster_deadline_delivery": "repeatable faster deadline delivery",
            "slower_deadline_delivery": "repeatable slower deadline delivery",
            "mixed_or_within_stock_drift": "mixed or within stock variation",
        }[budget_ab["outcome"]]
        hardware_checks.append({"title": "Dynamo class deadline stock versus candidate",
                                "status": (f"Deadline response p95 {score:+.2f}% paired median · "
                                           f"stock repeat up to {drift:.2f}% · {interpretation}"),
                                "state": "CHECKED", "collection": "Matched HTTP with stock CPU Mocker and exact outputs",
                                **recorded_receipt(budget_ab_receipt)})
    continuation_name = "live-kv-transfer-http-650.json"
    continuation = read(campaign_dashboard.RESULTS / continuation_name)
    if (continuation.get("kind") == "dynamo-kv-transfer-fixed-offer-http-comparison"
            and continuation.get("allLedgersAccepted") is True):
        cpu = continuation["metrics"]["frontendCpuMsPerRequest"]
        interpretation = ("CPU reduction cleared the repeat gate" if continuation["qualifiedCpuReduction"]
                          else "no qualified CPU gain")
        hardware_checks.append({"title": "Dynamo KV continuation at 650 HTTP offers/s",
                                "status": (f"Frontend CPU/request {cpu['pairedMedianPct']:+.3f}% · "
                                           f"stock movement up to {cpu['controlMaxAbsPct']:.2f}% · "
                                           f"{interpretation}"),
                                "state": "CHECKED", "collection": "Native HTTP and router · synthetic CPU workers and exact outputs",
                                **recorded_receipt(continuation_name)})
    sandbox_receipt = "sandbox-receipt-lean.json"
    sandbox = read(campaign_dashboard.RESULTS / sandbox_receipt)
    sandbox_verdict = sandbox.get("proof", {}).get("verdict", {})
    if sandbox.get("scope") == "CPU fixture" and sandbox_verdict.get("status") == "accepted":
        details = sandbox_verdict["details"]
        hardware_checks.append({
            "title": "Dynamo Sandbox verdict recovery",
            "state": "COMPLETED", "collection": "Local CPU fixture checked in Lean",
            "status": (f"{details['operations']} modeled operations matched SQLite · "
                       f"{details['lostReplies']} lost replies recovered without restarting the verifier"),
            **recorded_receipt(sandbox_receipt),
        })
    scala_numa = "scala-rhea-numa-272606.json"
    scala = read(campaign_dashboard.RESULTS / scala_numa)
    if scala.get("leanVerdict", {}).get("reason") == "scala_numa_pair_accounting_checked":
        rates = scala["leanVerdict"]["details"]
        local = rates["local"]["clientTokensPerSecMilli"] / 1000
        opposite = rates["opposite"]["clientTokensPerSecMilli"] / 1000
        hardware_checks.append({"title": "SCALA Kimi K3 NUMA diagnostic on Rubin",
                                "state": "COMPLETED", "jobId": scala["slurmJobId"], "cluster": "Rhea",
                                "collection": "Lean checked decode accounting",
                                "status": (f"{local:,.0f} local vs {opposite:,.0f} forced-opposite decode tokens/s · "
                                           "matched bytes on sampled rank · one run order"),
                                **recorded_receipt(scala_numa)})
    if copy_job := cluster_job(state, f"{SCALA_RUBIN_COPY}.json"):
        descriptor = read(state / f"{SCALA_RUBIN_COPY}.json")
        collection = descriptor.get("collection", "pending")
        status = f"Rhea {copy_job['state']} · one-tray copy-engine test in both run orders"
        if collection in {"job_failed", "check_failed"}:
            status += " · benchmark stopped before a checked result"
        result_path = state / SCALA_RUBIN_COPY / copy_job["jobId"] / "result.json"
        if collection == "checked" and result_path.is_file():
            raw = result_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == descriptor.get("resultSha256"):
                result = json.loads(raw)
                verdict = result.get("leanVerdict", {})
                if (result.get("slurmJobId") == copy_job["jobId"]
                        and verdict.get("reason") == "scala_copy_concurrency_checked"):
                    rates = verdict["details"]
                    local = rates["fourLocalMilliGBps"]
                    opposite = rates["fourOppositeMilliGBps"]
                    fractions = rates["oppositeFractionOfProjectionPermille"]
                    sharing = (f"{min(fractions) / 10:.1f}%" if min(fractions) == max(fractions)
                               else f"{min(fractions) / 10:.1f}–{max(fractions) / 10:.1f}%")
                    status = (f"{min(local) / 1000:,.1f}–{max(local) / 1000:,.1f} local vs "
                              f"{min(opposite) / 1000:,.1f}–{max(opposite) / 1000:,.1f} opposite-socket GB/s · "
                              f"four concurrent GPUs · {sharing} of the independent-copy projection")
                    copy_job.update(recorded_receipt(f"{SCALA_RUBIN_COPY}-{copy_job['jobId']}.json"))
        hardware_checks.append({"title": "SCALA concurrent host-to-GPU copies on Rubin", "status": status,
                                "collection": collection, **copy_job})
    if residency := cluster_job(state, f"{SCALA_K3_RESIDENCY}.json"):
        tracking = read(state / f"{SCALA_K3_RESIDENCY}.json")
        collection = tracking.get("collection", "pending")
        status = f"Rhea {residency['state']} · stock vs four resident MLA layers · standalone Kimi K3 SGLang"
        if seconds := tracking.get("streamIdleTimeoutSeconds"):
            previous = tracking["previousJobId"]
            status += f" · {seconds} s idle-read limit after warmup timeout in job {previous}"
            residency.update(recorded_receipt(f"scala-k3-residency-timeout-{previous}.json"))
        if collection in {"job_failed", "check_failed"}:
            status += " · comparison did not produce checked measurements"
        result_path = state / SCALA_K3_RESIDENCY / residency["jobId"] / "result.json"
        if collection == "checked" and result_path.is_file():
            raw = result_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                record = json.loads(raw)
                if record["slurmJobId"] == residency["jobId"] and record["leanVerdict"]["reason"] == "scala_residency_pair_checked":
                    rates = record["leanVerdict"]["details"]
                    stock, candidate = rates["stockDecodeMilliTokensPerSec"], rates["residentDecodeMilliTokensPerSec"]
                    parity = "exact tokens matched" if rates["exactOutputParity"] else "output IDs differed"
                    status = (f"{min(stock) / 1000:,.1f}–{max(stock) / 1000:,.1f} stock vs "
                              f"{min(candidate) / 1000:,.1f}–{max(candidate) / 1000:,.1f} resident output tokens/s · "
                              f"{parity} · standalone SGLang · one arm order")
                    residency.update(recorded_receipt(f"{SCALA_K3_RESIDENCY}-{residency['jobId']}.json"))
        hardware_checks.append({"title": "SCALA Kimi K3 MLA residency on Rubin", "status": status,
                                "collection": collection, **residency})
    glm_receipt = "glm53-c640-serving-trace-tail.json"
    glm = read(campaign_dashboard.RESULTS / glm_receipt)
    glm_verdict = glm.get("leanVerdict", {})
    if glm_verdict.get("reason") == "serving_trace_tail_checked":
        details = glm_verdict["details"]
        baseline_p90_ns = details["clientP90Ns"]
        glm_probe_receipt = "glm-prefill-pool-timing-qualification.json"
        glm_probe_record = read(campaign_dashboard.RESULTS / glm_probe_receipt)
        glm_probe = glm_probe_record.get("leanVerdict", {})
        if backfill := glm_probe_record.get("workspaceBackfillQualification"):
            workspace_details = backfill["workspaceLeanVerdict"]["details"]
            hardware_checks.append({"title": "GLM prefill workspace and compute budgets",
                                    "status": (f"Pinned scheduler CPU fixture · {workspace_details['rankSamples']} decisions · "
                                               f"{workspace_details['matchedRankForwardsWithOneFittingBackfill']} batch had room "
                                               "under both budgets · live frequency pending"),
                                    "state": "CHECKED", "collection": "CPU fixture", **recorded_receipt(glm_probe_receipt)})
        workspace_receipt = "glm-c640-workspace-engagement.json"
        engagement = read(campaign_dashboard.RESULTS / workspace_receipt)
        if engagement.get("leanVerdict", {}).get("reason") == "prefill_workspace_policy_checked":
            hardware_checks.append({"title": "GLM c640 workspace engagement",
                                    "status": "Pinned FP8 DSA source replay predicts zero dense staging and an unset admission cap · native readback pending",
                                    "state": "CHECKED", "collection": "Archived configuration and source replay",
                                    **recorded_receipt(workspace_receipt)})
        glm_nsys_receipt = "glm-prefill-nsys-qualification.json"
        glm_nsys = read(campaign_dashboard.RESULTS / glm_nsys_receipt)
        probe_status = ""
        if glm_probe.get("reason") == "prefill_pool_timing_checked":
            probe_status = " · prefill KV trace checked in a CPU fixture, GLM GPU capture pending"
        archive = glm_nsys.get("archive", {})
        if (glm_nsys.get("fixture", {}).get("leanVerdict", {}).get("reason") == "prefill_gpu_timing_checked"
                and archive.get("nativeMarkerLeanVerdict", {}).get("reason") == "prefill_gpu_timing_checked"):
            probe_status = " · CUDA join checked on a Rubin archive, GLM GPU capture pending"
            hardware_checks.append({"title": "GLM prefill Nsight correlation qualification",
                                    "status": (f"{archive['joinedNativeScanMarkers']} archived Rubin NVTX ranges checked · "
                                               "GLM eager and graph launch controls · live GB300 capture pending"),
                                    "state": "COMPLETED", "collection": "checked", **recorded_receipt(glm_nsys_receipt)})
        packet_receipt = "glm-c640-capture-packet-qualification.json"
        packet = read(campaign_dashboard.RESULTS / packet_receipt)
        if packet.get("matchedServingAndWorkload") and len(packet.get("renderedRecipes", {})) == 4:
            probe_status = " · all four c640 diagnostic and stock recipes rendered, live capture pending"
            if packet.get("workspaceFixtureVerdict") == "prefill_workspace_policy_checked":
                probe_status += " · compute-budget and workspace-gate probe checked in the CPU fixture"
            if packet.get("peerGroupFixtureLoads", 0) > 0:
                probe_status += " · per-peer KV timing and overlap bound checked in the CPU fixture"
            status = "12-node recipes rendered with the archived SRT revision · allocation pending"
            if exact := packet.get("exactPhaseCapture"):
                status = (f"12-node recipes rendered · {exact['profileDurationSecs']} s capture planned at "
                          f"{exact['phaseOffsetNs'] / 1e9:.3f} s · HTTP send capture in all four arms · allocation pending")
            hardware_checks.append({"title": "GLM c640 matched capture packet",
                                    "status": status,
                                    "state": "COMPLETED", "collection": "checked", **recorded_receipt(packet_receipt)})
        cohorts = glm.get("prefillPlacementCohorts", {})
        if len(cohorts) == 4 and glm.get("prefillPlacementCoverage", {}).get("joined") == details["joinedRequests"]:
            mislabeled = sum(row["lifecycleInstanceLabelDiffers"] for row in cohorts.values())
            longest_reads = sorted(cohorts, key=lambda name: glm["poolRankWindows"][name]["maxReadMs"], reverse=True)
            with_long_reads = [cohorts[name] for name in longest_reads[:2]]
            tail = sum(row["requestsAtOrAboveWholeRunP90"] for row in cohorts.values())
            tail_on_pair = sum(row["requestsAtOrAboveWholeRunP90"] for row in with_long_reads)
            on_pair = sum(row["leanVerdict"]["details"]["joinedRequests"] for row in with_long_reads)
            probe_status = (f" · {mislabeled:,} lifecycle host labels differed from the receiving endpoint · "
                            f"the two workers with longest logged KV reads served "
                            f"{on_pair / details['joinedRequests']:.1%} of joined traffic and "
                            f"{tail_on_pair / tail:.1%} of its first-token tail{probe_status}")
        if headroom := details.get("longPromptPrefillHeadroom"):
            half = headroom["halfOrMoreCacheRead"]
            low = headroom["lessThanHalfCacheRead"]
            probe_status = (f" · frozen-trace p90 {half['p90WithHalfPrefillNs'] / 1e9:.2f} s "
                            "if prefill time halves for long cache-heavy prompts · "
                            f"{low['p90WithoutPrefillNs'] / 1e9:.2f} s "
                            f"even removing all prefill for long low-cache prompts{probe_status}")
        drain_receipt = "glm-nixl-descriptor-drain-qualification.json"
        drain = read(campaign_dashboard.RESULTS / drain_receipt).get("cases", {}).get("descriptor-fails", {})
        if (drain.get("stock", {}).get("leanVerdict", {}).get("status") == "rejected"
                and drain.get("candidate", {}).get("leanVerdict", {}).get("reason") == "kv_read_drained_before_release"):
            probe_status += " · KV lease ordering fix checked under injected failure in the CPU fixture"
            hardware_checks.append({"title": "GLM KV lease ordering under descriptor failure",
                                    "status": "Candidate drained the outstanding transfer before releasing the lease",
                                    "state": "COMPLETED", "collection": "checked", **recorded_receipt(drain_receipt)})
        if job := cluster_job(state, GLM_NATIVE_DRAIN + ".json"):
            tracking = read(state / (GLM_NATIVE_DRAIN + ".json"))
            collection = tracking.get("collection")
            status = f"Slurm {job['state'].lower()} · two Rubin GPUs exercise the real NIXL binding"
            if collection == "checked":
                path = state / GLM_NATIVE_DRAIN / job["jobId"] / "result.json"
                raw = path.read_bytes() if path.is_file() else b""
                if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                    native = json.loads(raw)
                    if native.get("slurmJobId") == job["jobId"]:
                        job["leanVerdicts"] = native["leanVerdicts"]
                        stock_cleanup = native["results"]["stock"]["descriptor-fails"]["cleanup"]
                        if any(transfer["activeAtCleanup"] for transfer in stock_cleanup):
                            status = "Checked on two Rubin GPUs · stock released an active read, candidate drained it"
                        else:
                            status = "Checked native byte patterns and lease ordering on two Rubin GPUs"
                        job.update(recorded_receipt(f"glm-nixl-native-drain-{job['jobId']}.json"))
            probe_status += f" · native lease check job {job['jobId']} · {status}"
            hardware_checks.append({"title": "GLM KV lease ordering on native Rubin NIXL", "status": status,
                                    "collection": collection, **job})
        overlap_qualification = "glm-peer-overlap-candidate-qualification.json"
        if qualification := read(campaign_dashboard.RESULTS / overlap_qualification):
            probe_status += f" · adapter byte and lease ordering checked with CPU stand-ins in {len(qualification['cases'])} cases"
        overlap_packet = "glm-c640-overlap-serving-qualification.json"
        if serving_packet := read(campaign_dashboard.RESULTS / overlap_packet):
            probe_status += " · four matched serving recipes rendered locally, cluster preflight pending"
            hardware_checks.append({
                "title": "GLM c640 matched KV-overlap serving packet",
                "status": f"{len(serving_packet['orderedArms'])} rendered arms on the archived 48-GPU topology · "
                          "same overlay and model snapshot across arms · measured-window checks rehearsed",
                "state": "PREPARED", "collection": "local qualification", **recorded_receipt(overlap_packet),
            })
        serving_verifier = "glm-c640-serving-verifier-qualification.json"
        if verifier := read(campaign_dashboard.RESULTS / serving_verifier):
            archived_baseline = verifier["archivedBaseline"]
            method = ("both chronological orders required" if verifier.get("balancedOrderQualification")
                      else "four-arm checker exercised with synthetic controls")
            if fixed := verifier.get("fixedOfferQualification"):
                method += " · fixed HTTP sends required · changed workload rejected in fixture"
                if loopback := fixed.get("loopbackTransportQualification"):
                    method += f" · {loopback['accepted']['matchedOffers']} real loopback sends matched client and server"
                if native := fixed.get("nativeScheduleQualification"):
                    method += (f" · native scheduler {native['acceptedRuns']}/{len(native['runs'])} loopback repeats "
                               "within the fixed arrival tolerance")
                if preconnect := fixed.get("preconnectQualification"):
                    method += (f" · reused readiness connections for {preconnect['firstSendsReusingHealthConnection']} "
                               "first sends in loopback pairs")
            hardware_checks.append({
                "title": "GLM c640 Lean serving comparator",
                "status": f"{archived_baseline['profiledRequests']:,} archived baseline requests reconciled · {method}",
                "state": "PREPARED", "collection": "verifier qualification", **recorded_receipt(serving_verifier),
            })
        witness_packet = "glm-c640-pair-witness-qualification.json"
        attribution = "glm-c640-prefill-attribution-qualification.json"
        nsys_canary = "glm-c640-rubin-nsys-canary-275359.json"
        if canary := read(campaign_dashboard.RESULTS / nsys_canary):
            if canary.get("leanVerdict", {}).get("reason") == "prefill_gpu_timing_checked":
                hardware_checks.append({
                    "title": "GLM image Nsight graph launch canary", "state": "COMPLETED",
                    "jobId": canary["slurmJobId"], "cluster": canary["cluster"],
                    "collection": "native Rubin CUDA diagnostic",
                    "status": (f"Lean checked {canary['graphLaunchesJoined']} graph-reader nodes · "
                               f"{canary['readerLaunchesWithProvenExternalWait']} linked to the launch-stream wait · "
                               "node export omits the host graph launch stream"),
                    **recorded_receipt(nsys_canary),
                })
        graph_track = "glm-c640-rubin-graph-stream-canary"
        if graph_job := cluster_job(state, f"{graph_track}.json"):
            receipt = f"{graph_track}-{graph_job['jobId']}.json"
            status = f"Rhea {graph_job['state']} · launch-stream and independent-stream wait controls"
            collection = "pending"
            if checked := read(campaign_dashboard.RESULTS / receipt):
                if checked.get("leanVerdict", {}).get("reason") == "prefill_gpu_timing_checked":
                    collection = "native Rubin CUDA diagnostic"
                    status = (f"{checked['sameStreamWaitsLinked']} launch-stream waits linked · "
                              f"{checked['otherStreamWaitsCredited']} unrelated waits credited · "
                              f"{checked['decoyReadyAfterKernel']} unrelated events completed after the graph began")
            hardware_checks.append({"title": "GLM graph launch-stream identity on Rubin", "status": status,
                                    "cluster": "Rhea", "collection": collection, **graph_job,
                                    **recorded_receipt(receipt)})
        ordering_track = "glm-rubin-executor-ordering-canary"
        if ordering_job := cluster_job(state, f"{ordering_track}.json"):
            receipt = f"{ordering_track}-{ordering_job['jobId']}.json"
            status = f"Rhea {ordering_job['state']} · checking executor wait ownership"
            collection = "pending"
            if checked := read(campaign_dashboard.RESULTS / receipt):
                if checked.get("leanVerdict", {}).get("reason") == "prefill_gpu_timing_checked":
                    collection = "native Rubin CUDA diagnostic"
                    counts = checked["creditedByControl"]
                    status = (f"{counts.get('matching', 0)} waits before their own forward linked · "
                              f"{counts.get('other-stream', 0) + counts.get('different-forward', 0)} decoy waits credited")
            hardware_checks.append({"title": "GLM waits issued before the sampled forward", "status": status,
                                    "cluster": "Rhea", "collection": collection, **ordering_job,
                                    **recorded_receipt(receipt)})
        if rehearsal := read(campaign_dashboard.RESULTS / attribution):
            fixture = "collector checked on simulated rank events"
            if rehearsal.get("deviceTimingQualification"):
                fixture = "clock bracket and later-rank controls checked"
            if rehearsal.get("streamOrderingQualification"):
                fixture = "clock, rank, and same-stream controls checked"
            if rehearsal.get("nativeTransferTimingQualification"):
                fixture += " · submit and poll timestamps checked with CPU stand-ins"
            readiness = rehearsal.get("nativeTransferTimingQualification", {}).get("pairEligibilityCases")
            packet = rehearsal.get("peerPairEligibilityPacketPreparation", {})
            if readiness and packet.get("nativeServingCaptures") == 0:
                hardware_checks.append({"title": "GLM c640 read leases and pair eligibility",
                                        "status": (f"{len(readiness)} stock observer cases agreed with the staged mover · "
                                                   f"{len(packet['renderedArms'])} capture configurations rendered locally "
                                                   f"with {packet['armTimeLimit']} per arm"),
                                        "state": "CHECKED", "collection": "Pinned stock and candidate code with CPU stand-ins",
                                        **recorded_receipt(attribution)})
            transfer = rehearsal.get("nativeTransferDependencyReplayQualification", {})
            cases = transfer.get("controls", {})
            if cases:
                kv = cases["kvLimited"]["advanceWithFixedScheduleAndStreamNs"] / 1_000_000
                held = cases["fixedScheduleHolds"]["advanceWithFixedScheduleAndStreamNs"] / 1_000_000
                fixture = f"simulated rank events credit {kv:g} ms with KV limiting and {held:g} ms with fixed scheduling limiting"
            if clock_cases := transfer.get("clockControls", {}).get("cases"):
                mixed = clock_cases["shiftWithDifferentClock"]
                apparent = clock_cases["shiftMislabeledAsSameClock"]
                hardware_checks.append({"title": "GLM c640 multi-rank clock qualification",
                                        "status": (f"Mixed or missing rank clocks withheld "
                                                   f"{(mixed['coveredP90Ns'] - apparent['coveredP90Ns']) / 1e6:.3f} ms "
                                                   "of apparent archive-replay p90 savings"),
                                        "state": "CHECKED", "collection": "Archived offers and one synthetic rank clock shift",
                                        **recorded_receipt(attribution)})
            if rehearsal.get("profileWindowQualification"):
                fixture += " · profiler delay checked against measured archive traffic"
            if reader := rehearsal.get("kvReaderTargetQualification"):
                fixture = (f"simulated graph setup advanced {reader['earliestGraphChildAdvanceNs']} ns · "
                           f"identified KV reader advanced {reader['attestedKvReaderAdvanceNs']} ns · "
                           "exact native reader symbols still needed")
                if reader.get("forwardSymbolInventory"):
                    fixture += " · collector inventories exact names in independently joined forwards"
            if scale := rehearsal.get("collectorScaleQualification"):
                memory = scale["medianPeakRssKiB"]
                fixture += (f" · sparse collector uses {memory['selected'] / 1024:,.0f} MiB vs "
                            f"{memory['baseline'] / 1024:,.0f} MiB peak RSS on simulated CUDA rows")
            if phase_profile := rehearsal.get("phaseRelativeControlQualification"):
                fixture += (f" · phase-relative capture acknowledged by {phase_profile['participants']} simulated "
                            "workers using the pinned SRT controller")
            if graph_packet := rehearsal.get("graphLaunchStreamPreparation"):
                fixture += (f" · {graph_packet['profileDurationSecs']} s packet with graph launch markers "
                            "sealed and rendered locally")
            if tail := rehearsal.get("profileTailCoverageAudit"):
                short = next(row for row in tail["rows"] if row["profileSecondsPerWorker"] == 45)
                if "longCacheRichJoinedFullPrefill" in short:
                    fixture += (f" · archive 45 s windows fully cover at most {short['longCacheRichJoinedFullPrefill']:,} "
                                "potential crossings")
                    if shared_row := next((row for row in tail["rows"]
                                           if row.get("longCacheRichJoinedSharedStartFullPrefill", {}).get("offers", 0)
                                           >= tail["additionalOffersRequired"]), None):
                        shared = shared_row["longCacheRichJoinedSharedStartFullPrefill"]
                        fixture += (f" · synchronized {shared_row['profileSecondsPerWorker']} s archive window "
                                    f"covers {shared['offers']:,} targets before losses")
                else:
                    fixture += (f" · archive 45 s windows touch at most {short['upperCandidatesIncludingAllUnjoined']:,} "
                                f"against {tail['additionalOffersRequired']:,} offers needed for p90")
            if tail_decision := cases.get("kvLimited", {}).get("peerOverlapP90Decision"):
                fixture += (f" · archive needs {tail_decision['additionalCrossingsRequired']:,} more offers at "
                            f"{tail_decision['targetNs'] / 1e9:.3f} s · one simulated offer leaves the target unresolved")
            if (split := cases.get("splitDescriptorRejectsPair")) and tail_decision:
                hardware_checks.append({"title": "GLM c640 peer pairing ceiling",
                                        "status": (f"Split-descriptor control removed "
                                                   f"{split['advanceWithFixedScheduleAndStreamNs'] / 1e6:g} ms of "
                                                   f"simulated savings · archive needs "
                                                   f"{tail_decision['additionalCrossingsRequired']:,} crossings"),
                                        "state": "CHECKED", "collection": "Archived offers and simulated transfer events",
                                        **recorded_receipt(attribution)})
            if host_ceiling := cases.get("kvLimited", {}).get("hostPeerOverlapCeiling"):
                hardware_checks.append({"title": "GLM c640 peer overlap screen before GPU profiling",
                                        "status": (f"{host_ceiling['offers']:,} archived offers · "
                                                   f"{host_ceiling['offersWithCompleteHostPairEvidence']} simulated host join · "
                                                   f"{host_ceiling['additionalCrossingsRequired']:,} crossings needed · "
                                                   "awaiting the matched host trace"),
                                        "state": "PREPARED", "collection": "Lean archive rehearsal",
                                        **recorded_receipt(attribution)})
            if advance := rehearsal.get("directAdvanceScreen"):
                cap = advance["nativeComponentContrastNs"]
                checked = advance["leanVerdict"]["details"]["screen"]
                whole = next(row for row in checked["allOffers"]["caps"] if row["capNs"] == cap)
                best = next(row for row in advance["reselectedCommonWindows"] if row["capNs"] == cap)
                hardware_checks.append({"title": "GLM c640 direct TTFT sensitivity",
                                        "status": (f"Archived replay at {cap / 1e6:.2f} ms per offer · "
                                                   f"{whole['additionalCrossings']:,}/{checked['additionalCrossingsRequired']:,} "
                                                   f"required crossings · best 180 s window reaches {best['offers']:,}"),
                                        "state": "CHECKED", "collection": "Lean archive replay",
                                        **recorded_receipt(attribution)})
            hardware_checks.append({"title": "GLM stock prefill attribution",
                                    "state": "PREPARED", "collection": "archive and simulated rank events",
                                    "status": (f"{rehearsal['archiveAttemptBindings']:,} archived attempt bindings · "
                                               f"{fixture} · awaiting native GB300 capture"),
                                    **recorded_receipt(attribution)})
        if read(campaign_dashboard.RESULTS / witness_packet).get("readbackFixture", {}).get("submittedButAlreadyCompleteRejected"):
            hardware_checks.append({"title": "GLM c640 serving packet checks native peer overlap",
                                    "state": "PREPARED", "collection": "local qualification",
                                    "status": "Four rendered 48-GPU arms · checker rejects submission counts without a pending read",
                                    **recorded_receipt(witness_packet)})
        if pair_job := cluster_job(state, f"{GLM_PAIR_WITNESS}.json"):
            tracking = read(state / f"{GLM_PAIR_WITNESS}.json")
            native = state / GLM_PAIR_WITNESS / pair_job["jobId"] / "result.json"
            status = f"Rhea {pair_job['state']} · one-tray native NIXL qualification for GLM c640"
            if tracking.get("collection") == "checked" and native.is_file():
                raw = native.read_bytes()
                if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                    witness = json.loads(raw)["pairWitness"]["overlap"]
                    status = (f"First read still pending after second submission in {witness['observedPendingPairs']}"
                              f"/{witness['pairedSubmissions']} native pairs · three Rubin GPUs")
            elif tracking.get("collection") in {"job_failed", "check_failed"}:
                status += " · qualification stopped"
            hardware_checks.append({"title": "GLM native read overlap witness", "status": status,
                                    "collection": tracking.get("collection"), **pair_job,
                                    **recorded_receipt(f"{GLM_PAIR_WITNESS}-{pair_job['jobId']}.json")})
        for consumer_name, title in ((GLM_NATIVE_CONSUMER, "GLM native KV read to GPU consumer"),
                                     (GLM_NATIVE_CONSUMER_REPEAT, "GLM native GPU consumer on a second Rubin tray")):
            consumer = cluster_job(state, f"{consumer_name}.json")
            if not consumer:
                continue
            tracking = read(state / f"{consumer_name}.json")
            path = state / consumer_name / consumer["jobId"] / "result.json"
            collection = tracking.get("collection")
            status = f"Rhea {consumer['state']} · matched transfer and GPU completion on one Rubin tray"
            if collection == "checked" and path.is_file():
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                    cells = json.loads(raw)["cells"]
                    quiet = sum(row["openStreamCarryThrough"] for row in cells)
                    gated = sum(row["gainMaskedByPredecessor"] for row in cells)
                    proven = sum(row["gateProvenTrials"] for row in cells)
                    total = sum(row["trials"] for row in cells)
                    status = (f"Lean checked {proven}/{total} stream conditions · earlier GPU completion in "
                              f"{quiet}/2 quiet cells")
                    if quiet:
                        gains = [pair["consumerGainNs"] / 1e6 for row in cells if row["openStreamCarryThrough"]
                                 for pair in row["contrasts"]]
                        status += f" · quiet completion {min(gains):.1f}–{max(gains):.1f} ms earlier"
                    if not any(row["gated"] and row["readGainBeyondDrift"] for row in cells):
                        status += " · queued read gains stayed within serial repeat drift"
                    else:
                        status += f" · transfer gain masked in {gated}/2 queued cells"
            elif collection in {"job_failed", "check_failed"}:
                status += " · collection stopped"
            hardware_checks.append({"title": title, "status": status,
                                    "collection": collection, **consumer,
                                    **recorded_receipt(f"{consumer_name}-{consumer['jobId']}.json")})
        rdma_failure = "glm-nixl-cross-host-rdma-262997-preflight.json"
        if failure := read(campaign_dashboard.RESULTS / rdma_failure):
            hardware_checks.append({"title": "Native NIXL peer overlap across three Rubin hosts with RC",
                                    "jobId": failure["jobId"], "cluster": failure["cluster"], "state": failure["state"],
                                    "status": f"{failure['error']} before the first read",
                                    "collection": "job_failed", **recorded_receipt(rdma_failure)})
        for overlap_name, overlap_place in ((GLM_NATIVE_PEER_OVERLAP, "one Rubin tray"),
                                            (GLM_CROSS_HOST_OVERLAP, "three Rubin hosts"),
                                            (GLM_NATIVE_POOL_OVERLAP, "one Rubin tray through the GLM pool adapter"),
                                            (GLM_WIDE_POOL_OVERLAP, "one Rubin tray through the GLM pool adapter with 64 regions per peer"),
                                            (GLM_RUBIN_PORT, "one Rubin tray with the Rubin AgentX engine source")):
            job = cluster_job(state, overlap_name + ".json")
            if not job:
                continue
            tracking = read(state / (overlap_name + ".json"))
            collection = tracking.get("collection")
            cluster = tracking.get("cluster", "")
            if cluster in {"hecate", "rhea"}:
                job["cluster"] = cluster
            status = f"Slurm {job['state'].lower()} · serial versus overlapping reads from two native NIXL peers"
            if collection == "checked":
                path = state / overlap_name / job["jobId"] / "result.json"
                raw = path.read_bytes() if path.is_file() else b""
                if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                    native = json.loads(raw)
                    if native.get("slurmJobId") == job["jobId"]:
                        job["cells"] = native["cells"]
                        cleared = sum(c["gainBeyondControlDriftInBothOrders"] for c in native["cells"])
                        status = f"{cleared}/{len(native['cells'])} matched transfer cells beat serial repeat drift"
                        stock_poll = sorted((c for c in native["cells"] if c["pollUs"] == 200),
                                            key=lambda c: c["bytesPerPeer"])
                        small, large = stock_poll[0], stock_poll[-1]
                        elapsed_changes = [
                            [-100 * row["savedNs"] / row["serialMedianNs"] for row in cell["contrasts"]]
                            for cell in (small, large)
                        ]
                        small_change, large_change = elapsed_changes
                        status += (f" · elapsed time at 200 µs polling changed "
                                   f"{min(small_change):+.1f}% to {max(small_change):+.1f}% at {small['bytesPerPeer'] >> 20} MiB per peer and "
                                   f"{min(large_change):+.1f}% to {max(large_change):+.1f}% at {large['bytesPerPeer'] >> 20} MiB")
                        job.update(recorded_receipt(f"{overlap_name}-{job['jobId']}.json"))
            elif collection in ("job_failed", "check_failed"):
                status += " · waiting for a qualified receipt"
            if "cluster" in job:
                status += f" · {cluster.capitalize()}"
            if transport := tracking.get("transport"):
                status += f" · {transport.upper()}"
            probe_status += f" · native peer overlap on {overlap_place}, job {job['jobId']} · {status}"
            hardware_checks.append({"title": f"Native NIXL peer overlap on {overlap_place}", "status": status,
                                    "collection": collection, **job})
        rubin_packet_name = "glm-rubin-c504-overlap-qualification.json"
        rubin_packet = read(campaign_dashboard.RESULTS / rubin_packet_name)
        if (rubin_packet.get("kind") == "glm-rubin-c504-overlap-qualification"
                and rubin_packet.get("nativeClusterPreflight", {}).get("stagedPacketVerified") is True):
            hardware_checks.append({"title": "Native NIXL peer overlap in Rubin GLM-5.3 c504 serving",
                                    "status": "Four 28-GPU arms rendered and staged · exact image access pending",
                                    "state": "PREPARED", "cluster": "Hecate", "collection": "checked",
                                    **recorded_receipt(rubin_packet_name)})
        if replay := rubin_packet.get("rheaReleaseClientQualification"):
            origin = replay["explicitOrigin"]
            hardware_checks.append({"title": "Rubin GLM AgentX arrival checks",
                                    "status": f"CPU loopback · {origin['acceptedRepeats']}/{origin['repeats']} repeats "
                                              f"within 10 ms · {origin['bodyDigestsMatched']} HTTP body hashes matched",
                                    "state": "CHECKED", "collection": "checked", **recorded_receipt(rubin_packet_name)})
        if replay := rubin_packet.get("multiTurnQualification"):
            delayed = replay["delayedResponse"]
            hardware_checks.append({"title": "GLM fixed-arrival continuation test",
                                    "status": f"CPU loopback · {delayed['lateContinuations']}/{delayed['continuations']} follow-up "
                                              "turns outside 10 ms after a 240 ms first-response delay",
                                    "state": "CHECKED", "collection": "checked", **recorded_receipt(rubin_packet_name)})
        if base := cluster_job(state, f"{GLM_RUBIN_BASE}.json"):
            tracking = read(state / f"{GLM_RUBIN_BASE}.json")
            collection = tracking.get("collection", "pending")
            description = ("Pinned ARM64 base image passed the compiler and Rubin GPU check"
                           if collection == "checked" else "Checking the pinned ARM64 base image before rebuilding")
            if collection in ("job_failed", "check_failed"):
                description = "Base image check failed · no engine build submitted"
            if tracking.get("failureReason") == "base_image_registry_forbidden":
                description = "Pinned base image registry returned HTTP 403 before the build"
            if tracking.get("sourceStageVerified") is True:
                description += " · three exact commits and 9,982 build assets staged"
            hardware_checks.append({"title": "Private GLM-5.3 Rubin image rebuild", "status": description,
                                    "collection": collection, "cluster": "Rhea", **base,
                                    **recorded_receipt("glm-rubin-private-image-preflight.json")})
        if release := cluster_job(state, f"{GLM_RUBIN_RELEASE_BASE}.json"):
            collection = read(state / f"{GLM_RUBIN_RELEASE_BASE}.json").get("collection", "pending")
            description = {
                "checked": "Compiler and Rubin GPU checks passed for this distinct release image",
                "job_failed": "Release image did not pass the build preflight",
                "check_failed": "Release image preflight evidence was incomplete",
            }.get(collection, "Checking compiler, transport headers and GPU support in the accessible release image")
            hardware_checks.append({"title": "GLM Rubin release image build probe", "status": description,
                                    "collection": collection, "cluster": "Rhea", **release})
        if probe := cluster_job(state, f"{GLM_RUBIN_RELEASE_READBACK}.json"):
            tracking = read(state / f"{GLM_RUBIN_RELEASE_READBACK}.json")
            collection = tracking["collection"]
            description = "Checking the installed scheduler and AgentX client, plus the exact build checkout"
            if "installedSchedulerMatches" in tracking:
                scheduler = "matches" if tracking["installedSchedulerMatches"] else "differs"
                client = "matches" if tracking["installedAgentxMatches"] else "differs or is absent"
                checkout = "pinned build checkout passed" if tracking["nativeCheckoutChecked"] else "pinned build checkout unverified"
                description = f"Installed scheduler {scheduler} · AgentX client {client} · {checkout}"
            elif collection == "job_failed":
                description = "Probe stopped before recording the release scheduler"
            hardware_checks.append({"title": "GLM Rubin release scheduler readback", "status": description,
                                    "collection": collection, "cluster": "Rhea", **probe,
                                    **recorded_receipt(f"{GLM_RUBIN_RELEASE_READBACK}-{probe['jobId']}.json")})
        if runtime := cluster_job(state, f"{GLM_RUBIN_SRT_RUNTIME}.json"):
            collection = read(state / f"{GLM_RUBIN_SRT_RUNTIME}.json")["collection"]
            description = {"checked": "Pinned SRT launcher, locked Python and native sidecar binaries checked on ARM64",
                           "job_failed": "ARM64 launcher startup failed",
                           "check_failed": "ARM64 launcher output did not verify"}.get(
                               collection, "Pinned SRT staged and login renderer checked · validating ARM64 launcher")
            hardware_checks.append({"title": "Rubin AgentX SRT runtime", "status": description,
                                    "collection": collection, "cluster": "Rhea", **runtime,
                                    **(recorded_receipt(f"glm-rubin-srt-runtime-{runtime['jobId']}.json")
                                       or recorded_receipt("glm-rubin-srt-runtime-staging.json"))})
        if dependencies := cluster_job(state, f"{GLM_RUBIN_RELEASE_DEPENDENCIES}.json"):
            collection = read(state / f"{GLM_RUBIN_RELEASE_DEPENDENCIES}.json").get("collection", "pending")
            description = {
                "checked": "ARM64 Git LFS and the Mooncake transfer library passed artifact checksum verification",
                "job_failed": "Rubin dependency build failed · engine build still pending",
                "check_failed": "Rubin dependency build evidence was incomplete",
            }.get(collection, "Building Mooncake and checking ARM64 Git LFS in the release image")
            hardware_checks.append({"title": "GLM Rubin release image build dependencies", "status": description,
                                    "collection": collection, "cluster": "Rhea", **dependencies})
        if engine := cluster_job(state, f"{GLM_RUBIN_RELEASE_ENGINE}.json"):
            collection = read(state / f"{GLM_RUBIN_RELEASE_ENGINE}.json").get("collection", "pending")
            description = {
                "checked": "Engine built with the pinned mover and adapter · awaiting saved-image serving preflight",
                "job_failed": "Engine build failed before producing a checked serving image",
                "check_failed": "Built image verification incomplete",
            }.get(collection, "Compiling the pinned engine on the accessible Rubin release image")
            hardware_checks.append({"title": "GLM Rubin alternate engine image", "status": description,
                                    "collection": collection, "cluster": "Rhea", **engine})
        for poll_track, title in (
            (GLM_POOL_POLL, "Native NIXL peer overlap with different poll delays on Rubin"),
            (GLM_POOL_POLL_CONTENTION, "Native NIXL peer overlap polling with shared peers on Rubin"),
        ):
            poll_job = cluster_job(state, poll_track + ".json")
            if not poll_job:
                continue
            tracking = read(state / (poll_track + ".json"))
            collection = tracking.get("collection")
            status = f"Slurm {poll_job['state'].lower()} · 200 µs vs 0 µs wait after an incomplete NIXL poll"
            if collection == "checked":
                path = state / poll_track / poll_job["jobId"] / "result.json"
                raw = path.read_bytes() if path.is_file() else b""
                if hashlib.sha256(raw).hexdigest() == tracking.get("resultSha256"):
                    native = json.loads(raw)
                    if native.get("slurmJobId") == poll_job["jobId"]:
                        poll_job["cells"] = native["cells"]
                        passed = sum(cell["clearsDriftAndCpuGateInBothOrders"] for cell in native["cells"])
                        shifts = []
                        for cell in native["cells"]:
                            changes_us = [-pair["savedNs"] / 1000 for pair in cell["contrasts"]]
                            label = f"{cell['bytesPerPeer'] >> 20} MiB"
                            if poll_track == GLM_POOL_POLL_CONTENTION:
                                if cell.get("backgroundBytesPerPeer"):
                                    label = (f"with competing reads active in {cell['backgroundActiveTrials']}/"
                                             f"{cell['trials']} trials")
                                else:
                                    label = "without competing reads"
                            shifts.append(f"{min(changes_us):+.0f} to {max(changes_us):+.0f} µs {label}")
                        unit = "load conditions" if poll_track == GLM_POOL_POLL_CONTENTION else "payload sizes"
                        status = (f"{passed}/{len(native['cells'])} {unit} cleared repeat drift and the 5% CPU guard · "
                                  f"{sum(cell['trials'] for cell in native['cells'])} byte-checked transfer trials · "
                                  "elapsed change " + " · ".join(shifts))
                        poll_job.update(recorded_receipt(f"{poll_track}-{poll_job['jobId']}.json"))
            elif collection in ("job_failed", "check_failed"):
                status += " · runtime or evidence check failed"
            hardware_checks.append({**poll_job, "title": title,
                                    "cluster": tracking["cluster"], "status": status, "collection": collection})
        hardware_checks.append({"title": "GLM-5.3 c640 first-token trace audit",
                                "status": (f"GB300 AgentX job {glm['slurmJobId']} · {details['joinedRequests']:,}/"
                                           f"{details['profiledRequests']:,} requests joined · {baseline_p90_ns / 1e9:.3f} s p90 · "
                                           f"removing decode admission changes p90 by "
                                           f"{(baseline_p90_ns - details['p90WithoutDecodeAdmissionNs']) / 1e6:.1f} ms · "
                                           f"prefill engine interval p90 {details['prefillGenerateNs']['p90Ns'] / 1e9:.3f} s"
                                           f"{probe_status}"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(glm_receipt)})
        origin_receipt = "glm-c640-first-token-provenance.json"
        origin = read(campaign_dashboard.RESULTS / origin_receipt)
        origin_verdict = origin.get("archive", {}).get("leanVerdict", {})
        if (origin_verdict.get("reason") == "no_joined_first_token_path" and
                origin.get("engineSourceReplay", {}).get("attentionDpQueuesForFlush") is True):
            checked = origin_verdict["details"]
            hardware_checks.append({"title": "GLM-5.3 first-token handoff and release",
                                    "status": (f"Pinned source replay carries prefill's token into decode and queues it for flush · "
                                               f"{checked['joinedTokenPaths']:,}/{checked['offers']:,} archived token paths · "
                                               "release gain unresolved"),
                                    "state": "CHECKED", "collection": "Archive and pinned source fixture",
                                    **recorded_receipt(origin_receipt)})
            if budget := checked.get("decodeAdvanceBudget"):
                decode = budget["joinedDecode"]
                minimum = decode["minimumCapForTargetNs"]
                result = (f"minimum shared advance cap {minimum / 1e6:.1f} ms"
                          if minimum is not None else "even full joined intervals miss the target")
                hardware_checks.append({"title": "GLM-5.3 decode release sensitivity",
                                        "status": (f"{budget['additionalCrossingsRequired']:,} more requests must cross the "
                                                   f"{checked['targetNs'] / 1e9:.3f} s target · {result}"),
                                        "state": "CHECKED", "collection": "Optimistic replay of archived client requests",
                                        **recorded_receipt(origin_receipt)})
        joint = origin.get("archive", {}).get("jointStageAdvance", {}).get("leanVerdict", {})
        decode_window_receipt = "glm-c640-decode-window-audit.json"
        window_audit = read(campaign_dashboard.RESULTS / decode_window_receipt)
        checked_windows = window_audit.get("checkedWindows", {})
        if (set(checked_windows) == {"fourMinutes", "observeEnoughCandidatesToReach", "observeEnoughCandidatesToExclude"}
                and all(row.get("leanVerdict", {}).get("status") == "accepted" for row in checked_windows.values())):
            four_min = checked_windows["fourMinutes"]
            minimum = checked_windows["observeEnoughCandidatesToReach"]
            hardware_checks.append({"title": "GLM-5.3 decode trace coverage needed for the first-output target",
                                    "state": "CHECKED", "collection": "Archived GB300 AgentX offers · complete decode spans",
                                    "status": (f"Best 4 minutes covers {four_min['offers']:,} candidates · "
                                               f"{minimum['seconds']} s needed to observe {minimum['offers']:,} · "
                                               f"{window_audit['joinedCandidatesToDisprove']:,} checked misses would rule out release alone"),
                                    **recorded_receipt(decode_window_receipt)})
        if joint.get("reason") == "serving_stage_advance_checked":
            screen = joint["details"]["screen"]
            decode_cases = sorted(screen["decodeCases"], key=lambda case: case["decodeCapNs"])
            advances = []
            for case in decode_cases[:2]:
                cap = case["decodeCapNs"] / 1e6
                minimum = case["prefillAfterDecode"]["minimumCapForTargetNs"]
                advance = (f"{minimum / 1e6:.1f} ms prefill cap required" if minimum is not None
                           else "joined prefill intervals cannot reach the target")
                advances.append(f"{advance} with a {cap:.1f} ms decode cap")
            hardware_checks.append({"title": "GLM-5.3 combined prefill and decode sensitivity",
                                    "status": (f"{screen['targetNs'] / 1e9:.3f} s p90 target · " + " · ".join(advances)),
                                    "state": "CHECKED", "collection": "Optimistic replay of archived client requests",
                                    **recorded_receipt(origin_receipt)})
            placement = origin["archive"]["jointStageAdvance"].get("physicalPrefillWorkers", {})
            if feasible := next((case for case in placement.get("caps", ()) if case["fewestWorkersForTarget"]), None):
                needed = feasible["fewestWorkersForTarget"]
                workers = len(feasible["crossingsByWorker"])
                hardware_checks.append({"title": "GLM-5.3 prefill worker coverage",
                                        "status": (f"At a {feasible['prefillCapNs'] / 1e9:g} s prefill cap and "
                                                   f"{placement['decodeCapNs'] / 1e6:.1f} ms decode cap · "
                                                   f"{needed}/{workers} physical workers needed · "
                                                   f"best {needed - 1} cover {feasible['bestCrossingsByWorkerCount'][needed - 1]:,} "
                                                   f"of {placement['prefillCrossingsRequired']:,} remaining crossings"),
                                        "state": "CHECKED", "collection": "Optimistic replay with physical worker binding",
                                        **recorded_receipt(origin_receipt)})
            joint_receipt = origin["archive"]["jointStageAdvance"]
            windows = [case for case in joint_receipt.get("sharedPrefillWindows", ()) if case["requiresFullPrefillSpan"]]
            if windows:
                first = windows[0]
                short = next((case for case in first["testedWindows"] if case["durationSeconds"] == 60), None)
                minimum = first["minimumWindowSeconds"]
                if short is not None and minimum is not None:
                    hardware_checks.append({"title": "GLM-5.3 shared GPU profile coverage",
                                            "status": (f"Best 60 s profile covers {short['offers']:,} of "
                                                       f"{placement['prefillCrossingsRequired']:,} remaining crossings · "
                                                       f"{minimum:,} s minimum at a {first['prefillCapNs'] / 1e9:g} s prefill cap"),
                                            "state": "CHECKED", "collection": "Optimistic replay with a common window on all four workers",
                                            **recorded_receipt(origin_receipt)})
        first_token_tap = "glm-c640-first-token-tap-qualification.json"
        tap = read(campaign_dashboard.RESULTS / first_token_tap).get("firstTokenTapFixture", {})
        if tap.get("stockChunksPreserved") is True and tap.get("differentClockRejected") is True:
            hardware_checks.append({"title": "GLM-5.3 first-token capture packet",
                                    "status": "Pinned OpenEngine formatter fixture · a stop sequence held the first chunk until the next update · live GB300 capture pending",
                                    "state": "CHECKED", "collection": "Pinned source fixture and sealed packet",
                                    **recorded_receipt(first_token_tap)})
        bound_attempts = origin.get("archive", {}).get("independentlyBoundBackendAttempts")
        if (tap.get("chainLeanVerdict", {}).get("reason") == "serving_first_token_chain_checked" and
                type(bound_attempts) is int):
            hardware_checks.append({"title": "GLM-5.3 first-token attempt join",
                                    "status": (f"{bound_attempts:,} archived backend attempts bound · seven token boundaries checked in a fixture · "
                                               "loaded GB300 token evidence pending"),
                                    "state": "CHECKED", "collection": "Lean archive replay and pinned source fixture",
                                    **recorded_receipt(first_token_tap)})
        client_content_receipt = "glm-agentx-first-content-qualification.json"
        client_content = read(campaign_dashboard.RESULTS / client_content_receipt)
        client_details = origin_verdict.get("details", {})
        if (client_content.get("nativeParsedResponsesPreserved") is True and
                client_details.get("offersWithFirstOutput") == client_details.get("offers") and
                client_details.get("offersWithLaterFirstOutput") == 0):
            hardware_checks.append({"title": "GLM-5.3 AgentX first content",
                                    "status": (f"Identical first-content and first-output timestamps on all "
                                               f"{client_details['offers']:,} archived offers · pinned client observer qualified"),
                                    "state": "CHECKED", "collection": "Lean archive replay and pinned client fixture",
                                    **recorded_receipt(client_content_receipt)})
        frontend_wire_receipt = "glm-c640-frontend-wire-qualification.json"
        frontend_wire = read(campaign_dashboard.RESULTS / frontend_wire_receipt)
        if (frontend_wire.get("leanVerdict", {}).get("reason") == "frontend_wire_projection_and_tokens_checked" and
                frontend_wire.get("client", {}).get("matchedFirstContentInBothCases") is True):
            hardware_checks.append({"title": "GLM-5.3 frontend token ID diagnostic",
                                    "status": "Archived-version x86 frontend exposed IDs on diagnostic SSE chunks · Lean checked stock content parity",
                                    "state": "CHECKED", "collection": "Native frontend and AgentX CPU fixture",
                                    **recorded_receipt(frontend_wire_receipt)})
        if glm_probe.get("reason") == "prefill_pool_timing_checked":
            hardware_checks.append({"title": "GLM-5.3 prefill KV trace qualification",
                                    "status": "CPU fixture with pinned pool methods · live GLM trace pending",
                                    "state": "COMPLETED", "collection": "checked", **recorded_receipt(glm_probe_receipt)})
    arm64_wire = cluster_job(state, f"{GLM_FRONTEND_ARM64}.json")
    if arm64_wire:
        descriptor = read(state / f"{GLM_FRONTEND_ARM64}.json")
        collection = descriptor["collection"]
        job_id = arm64_wire["jobId"]
        record = {**arm64_wire, "title": "Rhea ARM64 Dynamo token ID smoke", "cluster": "rhea", "collection": collection,
                  "status": f"Slurm {job_id} {arm64_wire['state'].lower()} · archived GLM image and published ARM64 wheel"}
        result_path = state / GLM_FRONTEND_ARM64 / job_id / "result.json"
        if collection == "checked" and result_path.is_file() and hashlib.sha256(result_path.read_bytes()).hexdigest() == descriptor.get("resultSha256"):
            wire = read(result_path)
            verdict = wire.get("leanVerdict", {})
            if wire.get("slurmJobId") == job_id and verdict.get("reason") == "frontend_wire_projection_and_tokens_checked":
                record["status"] = (f"Slurm {job_id} completed · {verdict['details']['frames']} SSE frames matched · "
                                    "pinned AgentX parser matched first-content ID")
                record.update(recorded_receipt(f"{GLM_FRONTEND_ARM64}-{job_id}.json"))
        if collection == "job_failed":
            record["status"] += f" · exit {descriptor['exitCode']}"
        hardware_checks.append(record)
    model_smoke = cluster_job(state, f"{GLM_RUBIN_MODEL_TOKEN}.json")
    if model_smoke:
        descriptor = read(state / f"{GLM_RUBIN_MODEL_TOKEN}.json")
        collection = descriptor["collection"]
        job_id = model_smoke["jobId"]
        label = f"Slurm {job_id} {model_smoke['state'].lower()} · two prefill GPUs and two decode GPUs"
        result_path = state / GLM_RUBIN_MODEL_TOKEN / job_id / "result.json"
        if (collection == "checked" and result_path.is_file()
                and hashlib.sha256(result_path.read_bytes()).hexdigest() == descriptor.get("resultSha256")):
            result = read(result_path)
            if result.get("status") == "model_smoke_checked":
                label = f"Slurm {job_id} completed · stock and diagnostic response chunks matched · client first token observed"
            else:
                label = f"Slurm {job_id} completed · response parity or first-token identity inconclusive"
            provenance = result.get("nativeFirstTokenProvenance", {})
            if provenance.get("status") == "accepted":
                label += " · Lean checked the prefill-to-client token chain"
            elif provenance:
                label += f" · token-chain verdict {provenance['status']}"
        elif collection == "job_failed":
            label += f" · exit {descriptor['exitCode']}"
        hardware_checks.append({**model_smoke, "title": "GLM-5.3 NVFP4 one-node token diagnostic", "cluster": "rhea",
                                "collection": collection, "status": label,
                                **recorded_receipt(f"{GLM_RUBIN_MODEL_TOKEN}-{job_id}.json")})
    transport_receipt = "glm-openengine-trace-context.json"
    transport = read(campaign_dashboard.RESULTS / transport_receipt)
    if (transport.get("status") == "cpu_transport_checked"
            and transport["stock"]["tracedCallsWithHeaders"] == 0
            and transport["candidate"]["distinctWorkerSpansPreserved"]):
        hardware_checks.append({"title": "Dynamo to OpenEngine trace propagation", "state": "CHECKED",
                                "collection": "Native CPU loopback",
                                "status": "Stock dropped both attempt headers · candidate delivered both and preserved request bodies",
                                **recorded_receipt(transport_receipt)})
    if build := cluster_job(state, f"{GLM_OPENENGINE_ARM64}.json"):
        job_id = build["jobId"]
        tracker = read(state / f"{GLM_OPENENGINE_ARM64}.json")
        result = state / GLM_OPENENGINE_ARM64 / job_id / "result.json"
        label = f"Slurm {job_id} {build['state'].lower()} · matched stock and candidate binaries"
        if (tracker["collection"] == "checked" and result.is_file()
                and hashlib.sha256(result.read_bytes()).hexdigest() == tracker.get("resultSha256")):
            label = f"Slurm {job_id} completed · both ARM64 binary digests verified"
        hardware_checks.append({**build, "title": "Rhea OpenEngine ARM64 sidecar build", "cluster": "rhea",
                                "collection": tracker["collection"], "status": label,
                                **recorded_receipt(f"{GLM_OPENENGINE_ARM64}-{job_id}.json")})
    old_build = f"{GLM_OPENENGINE_ARM64}-277235.json"
    if (not build or build["jobId"] != "277235") and read(campaign_dashboard.RESULTS / old_build).get("slurmState") == "FAILED":
        hardware_checks.append({"title": "Rhea OpenEngine ARM64 build startup", "cluster": "rhea", "jobId": "277235",
                                "state": "FAILED", "collection": "job_failed",
                                "status": "Slurm 277235 stopped before compilation because rustc was missing from PATH",
                                **recorded_receipt(old_build)})
    if pair := cluster_job(state, f"{GLM_RUBIN_MODEL_PAIR}.json"):
        job_id = pair["jobId"]
        tracker = read(state / f"{GLM_RUBIN_MODEL_PAIR}.json")
        result_path = state / GLM_RUBIN_MODEL_PAIR / job_id / "result.json"
        label = f"Slurm {job_id} {pair['state'].lower()} · stock and candidate on the same Rubin node"
        if pair["state"] == "RUNNING" and (arm := tracker.get("activeArm")):
            progress = {"starting": "preparing model inputs", "stock": "stock arm running",
                        "stock-written": "stock artifacts written", "candidate": "candidate arm running",
                        "artifacts-written": "both arms wrote their capture files"}
            if arm in progress:
                label = f"Slurm {job_id} running · {progress[arm]}"
        if (tracker["collection"] == "checked" and result_path.is_file()
                and hashlib.sha256(result_path.read_bytes()).hexdigest() == tracker.get("resultSha256")):
            result = read(result_path)
            if result.get("status") == "sidecar_pair_checked":
                label = f"Slurm {job_id} · exact output and token parity · Lean accepted the candidate token chain"
            else:
                label = f"Slurm {job_id} · {result['status']} stock/candidate token-chain verdict"
        hardware_checks.append({**pair, "title": "Rhea GLM OpenEngine sidecar comparison", "cluster": "rhea",
                                "collection": tracker["collection"], "status": label,
                                **recorded_receipt(f"{GLM_RUBIN_MODEL_PAIR}-{job_id}.json")})
    for name, title in ((GLM_RUBIN_HANDOFF_LOAD, "Rhea GLM first-token handoff at two loads"),
                        (GLM_RUBIN_HANDOFF_STAGES, "Rhea GLM receive and scheduler timing on warmed traffic"),
                        (GLM_RUBIN_HANDOFF_PHASES, "Rhea GLM timing before the KV fetch")):
        if not (handoff := cluster_job(state, f"{name}.json")):
            continue
        job_id = handoff["jobId"]
        tracker = read(state / f"{name}.json")
        path = state / name / job_id / "result.json"
        label = f"Slurm {job_id} {handoff['state'].lower()} · serial and four-request bursts on one Rubin tray"
        if (tracker["collection"] == "checked" and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == tracker.get("resultSha256")):
            result = read(path)
            joined = sum(block["leanVerdict"]["details"].get("joinedOffers", 0) for block in result["blocks"])
            total = sum(block["offeredRequests"] for block in result["blocks"])
            status = "timing checked" if result["status"] == "timing_checked" else result["status"]
            label = f"{status} · Lean joined {joined}/{total} first-token paths"
            if not result["exactCompletionParity"]:
                parity_label = ("some background completions differed" if result.get("focalCompletionParity")
                                else "completion parity failed")
                label += f" · {parity_label}"
            if name in (GLM_RUBIN_HANDOFF_STAGES, GLM_RUBIN_HANDOFF_PHASES):
                complete = sum(block["leanVerdict"]["details"].get("receiveStageOffers", 0) for block in result["blocks"])
                label += f" · {complete}/{total} complete receive-stage traces"
                if tracker.get("requireLocalReady"):
                    ready = sum(block["leanVerdict"]["details"].get("localReadyStageOffers", 0) for block in result["blocks"])
                    label += f" · {ready}/{total} observed before rank consensus"
                if result.get("focalCompletionParity"):
                    label += " · focal output matched"
                if name == GLM_RUBIN_HANDOFF_PHASES:
                    details = [block["leanVerdict"]["details"] for block in result["blocks"]]
                    coverage = sum(item.get("beforePostOffers", 0) for item in details)
                    label += f" · {coverage}/{total} traced through activation, admission and peer setup"
                    if medians := result.get("beforePostMediansNs"):
                        phases = {
                            "receiveToActivation": "RPC receipt to activation",
                            "activationToAdmission": "activation to admission",
                            "admissionToRelease": "admission to receive release",
                            "releaseToPeerOpen": "release to peer open",
                            "peerOpenToPost": "peer open to fetch post",
                        }
                        longest = max(phases, key=medians["burst"].get)
                        burst = medians["burst"][longest] / 1e6
                        serial = medians["serial"][longest] / 1e6
                        label += f" · {phases[longest]} median {serial:.1f} ms serial, {burst:.1f} ms burst"
                elif result["status"] == "timing_checked" and tracker.get("requireLocalReady"):
                    for mode in ("serial", "burst"):
                        rows = [row for block in result["blocks"] if block["mode"] == mode
                                for row in block["leanVerdict"]["details"]["receiveStageIntervalsNs"]]
                        posting = median(row["receiveToPost"] for row in rows) / 1e6
                        ready = median(row["postToLocalReady"] for row in rows) / 1e6
                        label += f" · {mode} median {posting:.1f} ms before posting, {ready:.1f} ms from posting to observed readiness"
            elif joined == total and all(block["httpLoadConfirmed"] for block in result["blocks"]):
                for mode in ("serial", "burst"):
                    p90s = [b["leanVerdict"]["details"]["decodeReceiveToImportP90Ns"] / 1e6
                             for b in result["blocks"] if b["mode"] == mode]
                    label += f" · {mode} receive-to-import p90 {min(p90s):.2f}–{max(p90s):.2f} ms"
        hardware_checks.append({**handoff, "title": title,
                                "collection": tracker["collection"], "status": label,
                                **recorded_receipt(f"{name}-{job_id}.json")})
    if batch := cluster_job(state, f"{GLM_RUBIN_IDLE_BATCH}.json"):
        job_id = batch["jobId"]
        tracker = read(state / f"{GLM_RUBIN_IDLE_BATCH}.json")
        path = state / GLM_RUBIN_IDLE_BATCH / job_id / "result.json"
        label = f"Slurm {job_id} {batch['state'].lower()} · stock vs. four milliseconds of idle intake batching"
        if (tracker["collection"] == "checked" and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == tracker.get("resultSha256")):
            receipt = read(path)
            burst_savings = [row["firstTokenP90SavedNs"] / 1e6 for row in receipt["pairs"] if row["load"] == "burst"]
            serial_changes = [-row["firstTokenP90SavedNs"] / 1e6 for row in receipt["pairs"] if row["load"] == "serial"]
            response_changes = [(row["idle4"]["responseP90Ns"] - row["stock"]["responseP90Ns"]) / 1e6
                                for row in receipt["pairs"]]
            passing_pairs = receipt["leanVerdict"]["details"]["passingPairs"]
            label = (f"{receipt['status'].replace('_', ' ')} · {passing_pairs}/{len(receipt['pairs'])} pairs passed · "
                     f"burst first-token p90 savings {min(burst_savings):.1f} to {max(burst_savings):.1f} ms · "
                     f"maximum serial first-token and full-response p90 changes "
                     f"{max(serial_changes):+.1f} and {max(response_changes):+.1f} ms")
        hardware_checks.append({**batch, "title": "Rhea GLM idle intake batching", "collection": tracker["collection"],
                                "status": label, **recorded_receipt(f"{GLM_RUBIN_IDLE_BATCH}-{job_id}.json")})
    hardware_checks.extend(glm_rubin_handoff_rows(state))
    padding_headroom_name = "glm-rubin-padding-headroom-280256.json"
    padding_headroom = read(campaign_dashboard.RESULTS / padding_headroom_name)
    if padding_headroom.get("status") == "checked_archive":
        bursts = padding_headroom["bursts"]
        gaps = [row["remainingGapToObservedNs"] / 1e6 for row in bursts]
        followers = [offer for row in bursts for offer in row["offers"] if not offer["stockFirstPost"]]
        overlapping = sum(offer["stock"]["overlapWithRealWorkForwardNs"] > 0 for offer in followers)
        hardware_checks.append({"title": "Rubin GLM padding skip and deferred receives", "state": "CHECKED",
                                "collection": "Native archive replay",
                                "status": (f"{overlapping}/{len(followers)} stock follower waits overlapped useful forwards · "
                                           f"direct pad deletion left {min(gaps):.1f}–{max(gaps):.1f} ms of the observed p90 change"),
                                **recorded_receipt(padding_headroom_name)})
    dep16_name = "glm-rubin-dep16-padding-qualification.json"
    dep16 = read(campaign_dashboard.RESULTS / dep16_name)
    if dep16.get("leanVerdict", {}).get("status") == "accepted":
        counts = dep16["leanVerdict"]["details"]
        hardware_checks.append({"title": "Rubin GLM AgentX decode padding vote",
                                "status": (f"{counts['passed']}/{counts['cases']} native scheduler cases on CPU · "
                                           f"{dep16['world']} simulated ranks · one 64-bit word per vote · awaiting serving validation"),
                                "state": "CHECKED", "collection": "CPU qualification",
                                **recorded_receipt(dep16_name)})
    observer_rehearsal_name = "glm-rubin-dep16-observer-rehearsal.json"
    observer_rehearsal = read(campaign_dashboard.RESULTS / observer_rehearsal_name)
    if observer_rehearsal.get("status") == "locally_qualified":
        hardware_checks.append({"title": "Rubin GLM AgentX padding opportunity capture",
                                "status": "Stock / observe / stock rendered · seven matched hosts · verified image required to submit",
                                "state": "CHECKED", "collection": "Local packet and trace rehearsal",
                                **recorded_receipt(observer_rehearsal_name)})
    receive_fence_name = "glm-rubin-dep16-fence-qualification.json"
    receive_fence = read(campaign_dashboard.RESULTS / receive_fence_name)
    if receive_fence.get("leanVerdict", {}).get("status") == "accepted":
        hardware_checks.append({"title": "Rubin GLM AgentX receive-fence capture rehearsal",
                                "status": (f"{len(receive_fence['nativePollingCases'])} CPU cases preserved queries and receives · "
                                           "three arms rendered · live incidence and overhead pending"),
                                "state": "CHECKED", "collection": "CPU and packet qualification",
                                **recorded_receipt(receive_fence_name)})
    recovery_name = "glm-rubin-bootstrap-recovery-280149-280190.json"
    recovery = read(campaign_dashboard.RESULTS / recovery_name)
    if recovery.get("status") == "startup_failure_retried":
        names = {"padding-elision": "GLM padding skip startup", "receive-poll": "GLM receive readiness startup"}
        for job in recovery["jobs"]:
            hardware_checks.append({"title": names[job["profile"]], "jobId": job["jobId"], "state": "FAILED",
                                    "collection": "Startup failure",
                                    "status": f"Overlay digest mismatch · retried as {job['retryJobId']}",
                                    **recorded_receipt(recovery_name)})
    padding_fixture_name = "glm-adp-elision-cpu.json"
    padding_fixture = read(campaign_dashboard.RESULTS / padding_fixture_name)
    padding_verdict = padding_fixture.get("leanVerdict", {})
    if padding_fixture.get("status") == "cpu_qualified" and padding_verdict.get("status") == "accepted":
        detail = padding_verdict["details"]
        hardware_checks.append({"title": "Rhea GLM padding-only skip CPU fixture", "state": "CHECKED",
                                "collection": "Pinned executor · CPU replay",
                                "status": (f"{detail['passed']}/{detail['cases']} cases checked · skipped only "
                                           f"{len(detail['elided'])} fresh dummy-only case · GPU effect unmeasured"),
                                **recorded_receipt(padding_fixture_name)})
    loaded_packet = "glm-c640-first-token-sidecar-packet.json"
    recipe = read(campaign_dashboard.RESULTS / loaded_packet)
    if recipe.get("status") == "recipe_schema_checked":
        plan = recipe["allocation"]
        recorder = recipe.get("firstTokenRecorder", {})
        recorder_status = (f" · {recorder['eventsPerProcess']:,} host events per process"
                           if recorder.get("truncatedTraceRejected") else "")
        hardware_checks.append({"title": "GB300 GLM first-token trace recipe", "state": "CHECKED",
                                "collection": "Sealed recipe · GPU run pending",
                                "status": (f"{plan['gpus']} GPUs · concurrency {plan['concurrency']} · "
                                           f"matched sidecars and pinned SRT schema verified{recorder_status}"),
                                **recorded_receipt(loaded_packet)})
    full_prefill_packet = "glm-c640-full-prefill-host-packet.json"
    full_prefill = read(campaign_dashboard.RESULTS / full_prefill_packet)
    if full_prefill.get("status") == "recipe_schema_checked":
        allocation = full_prefill["allocation"]
        host = full_prefill["hostCapture"]
        hardware_checks.append({"title": "GB300 GLM full-run prefill host trace recipe", "state": "CHECKED",
                                "collection": "Sealed recipe and CPU fixture · GPU run pending",
                                "status": (f"{allocation['prefillWorkers']} prefill workers × "
                                           f"{allocation['ranksPerPrefillWorker']} ranks · unsampled host trace · "
                                           f"{host['eventsPerProcess']:,} events per process · separate sampled CUDA profile"),
                                **recorded_receipt(full_prefill_packet)})
    joint_prefill_packet = "glm-c640-joint-host-packet.json"
    joint_prefill = read(campaign_dashboard.RESULTS / joint_prefill_packet)
    if joint_prefill.get("status") == "recipe_schema_checked":
        hardware_checks.append({"title": "GB300 GLM joint prefill and first-token trace", "state": "CHECKED",
                                "collection": "Sealed recipe and CPU fixture · GPU run pending",
                                "status": "48 GPUs · same-offer KV, response gather and formatter timing · exact-output and stock controls",
                                **recorded_receipt(joint_prefill_packet)})
    merged_flush_name = "glm-c640-merged-flush-qualification.json"
    merged_flush = read(campaign_dashboard.RESULTS / merged_flush_name)
    native_flush = merged_flush.get("nativeFixture", {})
    if (native_flush.get("nativeDeliveryPreserved")
            and native_flush.get("mergedFlushCeilingFixture", {}).get("invalidQueueOrderRejected")
            and len(merged_flush.get("renderedArms", {})) == 4 and merged_flush.get("identicalStockControls")):
        hardware_checks.append({"title": "GLM c640 first-token transfer flush", "state": "CHECKED",
                                "collection": "Pinned CPU fixture and offline recipes · GPU run pending",
                                "status": (f"{native_flush['nativeCases']} queue paths preserved delivery · "
                                           f"{merged_flush['archiveRequiredCrossings']:,} extra offers needed at the archived cutoff · "
                                           "first content and first output checked separately"),
                                **recorded_receipt(merged_flush_name)})
    first_token_vote_name = "glm-first-token-queue-vote-qualification.json"
    first_token_vote = read(campaign_dashboard.RESULTS / first_token_vote_name)
    if first_token_vote.get("leanVerdict", {}).get("status") == "accepted":
        details = first_token_vote["leanVerdict"]["details"]
        native_paths = len(first_token_vote.get("nativeReadinessPaths", []))
        readiness = f" · {native_paths} pinned receive and response paths" if native_paths else ""
        hardware_checks.append({"title": "GLM first-token response gather vote", "state": "CHECKED",
                                "collection": "Pinned executor and Lean model · CPU qualification",
                                "status": (f"{details['cases']} cases on {details['world']} fixture ranks · "
                                           f"unchanged vote width{readiness}"),
                                **recorded_receipt(first_token_vote_name)})
    selective_flush_name = "glm-first-token-flush-qualification.json"
    selective_flush = read(campaign_dashboard.RESULTS / selective_flush_name)
    if selective_flush.get("leanVerdict", {}).get("reason") == "first_token_flush_checked":
        details = selective_flush["leanVerdict"]["details"]
        hardware_checks.append({"title": "GLM selective first-token publication", "state": "CHECKED",
                                "collection": "Pinned executor and 32-rank CPU fixture",
                                "status": (f"{details['cases']} cases · per-request order and terminal cleanup preserved · "
                                           f"{details['emptyEarlyGathers']} authorized cases gathered no early token"),
                                **recorded_receipt(selective_flush_name)})
    selective_cost_name = "glm-c640-selective-cost-qualification.json"
    selective_cost = read(campaign_dashboard.RESULTS / selective_cost_name)
    cost_fixture = selective_cost.get("nativeFixture", {}).get("selectiveFlushCostFixture", {})
    if (cost_fixture.get("eligibleAndHeldResponsesDifferentiated") and cost_fixture.get("eligibilityWithoutMergeRejected")
            and selective_cost.get("identicalStockControls") and len(selective_cost.get("renderedArms", {})) == 4):
        hardware_checks.append({"title": "GLM c640 selective gather cost screen", "state": "CHECKED",
                                "collection": "CPU fixture and offline recipes · GPU run pending",
                                "status": (f"{selective_cost['archiveRequiredCrossings']:,} extra offers needed at the archived cutoff · "
                                           "eligible first content and output checked against local and fleet-wide cost"),
                                **recorded_receipt(selective_cost_name)})
    owner_packet = "glm-c640-gather-owner-qualification.json"
    owner = read(campaign_dashboard.RESULTS / owner_packet)
    owner_fixture = owner.get("gatherOwnershipFixture", {})
    if (owner_fixture.get("uniqueOwnerObserved") and owner_fixture.get("duplicateOwnerObserved")
            and owner_fixture.get("rootAndProducerOrdinalsMatch") and len(owner.get("renderedArms", {})) == 4):
        hardware_checks.append({"title": "GLM c640 response ownership", "state": "CHECKED",
                                "collection": "Pinned CPU fixture and offline recipes · GPU run pending",
                                "status": "32 rank contributions checked · duplicate and missing owners get no selective savings",
                                **recorded_receipt(owner_packet)})
    rank_timing_name = "glm-c640-rank-timing-qualification.json"
    rank_timing = read(campaign_dashboard.RESULTS / rank_timing_name)
    if (rank_timing.get("fixture", {}).get("completeRankVectorVerified")
            and rank_timing.get("busyPeerCreditedZero") and rank_timing.get("missingPeerDataUncredited")):
        partial = rank_timing.get("partialRankEvidence", {})
        verified_ceiling = (partial.get("withZeroWaitPeer", {}).get("coverageDecision")
                            == "incomplete_observations_can_change_target_decision"
                            and partial.get("withInsufficientProducerWait", {}).get("coverageDecision")
                            == "optimistic_selective_release_misses_target")
        groups = rank_timing.get("clockGroupEvidence", {})
        verified_groups = (rank_timing["fixture"].get("sameClockTimestampsPreserved")
                           and groups.get("latePeerOnSameClock", {}).get("coverageDecision")
                           == "optimistic_selective_release_misses_target"
                           and groups.get("peerOnIndependentClock", {}).get("coverageDecision")
                           == "incomplete_observations_can_change_target_decision"
                           and groups.get("earlyPeerOnSameClock", {}).get("coverageDecision")
                           == "covered_free_release_reaches_target")
        status = "Requires all 32 rank timings for the modeled advance"
        if verified_ceiling:
            status = "All 32 timings required for the modeled advance · producer wait caps the optimistic gain"
        if verified_groups:
            status = "Shared-clock rank order tightens the bound · independent clocks retain uncertainty"
        hardware_checks.append({"title": "GLM c640 slowest-rank gather check", "state": "CHECKED",
                                "collection": "CPU fixtures and offline recipes · GPU run awaiting submission",
                                "status": status,
                                **recorded_receipt(rank_timing_name)})
    rank_scale_name = "glm-c640-rank-tape-scale.json"
    rank_scale = read(campaign_dashboard.RESULTS / rank_scale_name)
    if rank_scale.get("missingRankAndWrongIterationUncredited"):
        stock, dense = (rank_scale["median"][arm] for arm in ("stock", "dense"))
        hardware_checks.append({"title": "GLM rank timing collector scale", "state": "CHECKED",
                                "collection": "Matched desk CPU runs with archive-sized synthetic journals",
                                "status": (f"{rank_scale['matchedVectors']:,} identical vectors · peak memory "
                                           f"{stock['peakRssKiB'] / 1024:.0f} to {dense['peakRssKiB'] / 1024:.0f} MiB · "
                                           f"{stock['wallNs'] / 1e9:.2f} to {dense['wallNs'] / 1e9:.2f} s"),
                                **recorded_receipt(rank_scale_name)})
    bracket_name = "glm-c640-host-bracket-launch-qualification.json"
    bracket = read(campaign_dashboard.RESULTS / bracket_name)
    if (bracket.get("sameHostsInBothFollowups") and bracket.get("failedOrMismatchedArmStoppedAdvance")
            and bracket.get("ambiguousSubmissionStoppedRetry")):
        hardware_checks.append({"title": "GLM c640 matched stock bracket", "state": "CHECKED",
                                "collection": "Offline Slurm rehearsal · GPU run awaiting submission",
                                "status": "Stock, traced, then stock · both follow-ups pinned to the first 12 hosts",
                                **recorded_receipt(bracket_name)})
    pool_tail_name = "glm-c640-pool-read-tail-screen.json"
    pool_tail = read(campaign_dashboard.RESULTS / pool_tail_name)
    slow_reads = next((row for row in pool_tail.get("screens", []) if row["readThresholdMs"] == 2000), None)
    if slow_reads and slow_reads.get("includingUncoveredOffers", {}).get("leanVerdict", {}).get("status") == "accepted":
        screen = slow_reads["includingUncoveredOffers"]["leanVerdict"]["details"]["screen"]
        budget = screen["decodeCases"][0]["prefillAfterDecode"]
        longest = slow_reads["longestReadAcrossAllRankLogsNs"]
        full_read = next(row for row in budget["caps"] if row["capNs"] == longest)
        hardware_checks.append({"title": "GLM c640 slow KV pool reads", "state": "CHECKED",
                                "collection": "Archived GB300 counters and Lean counterfactual",
                                "status": (f"{full_read['additionalCrossings']:,} projected cutoff crossings at the "
                                           f"{longest / 1e9:.2f} s largest recorded read · "
                                           f"{screen['additionalCrossingsRequired']:,} needed"),
                                **recorded_receipt(pool_tail_name)})
    pool_control_name = "glm-c640-pool-control-screen.json"
    pool_control = read(campaign_dashboard.RESULTS / pool_control_name)
    reports = next((row for row in pool_control.get("screens", []) if row["timer"] == "poll_reports"), None)
    if reports and reports.get("leanVerdict", {}).get("status") == "accepted":
        screen = reports["leanVerdict"]["details"]["screen"]
        maximum = screen["decodeCases"][0]["prefillAfterDecode"]["maximumAdditionalCrossings"]
        hardware_checks.append({"title": "GLM c640 pool executor timers", "state": "CHECKED",
                                "collection": "Archived GB300 counters and Lean counterfactual",
                                "status": (f"Eliminating observed report draining credits at most {maximum:,} of "
                                           f"{screen['additionalCrossingsRequired']:,} crossings · "
                                           "order handling and release need repeated exposed waits"),
                                **recorded_receipt(pool_control_name)})
    host_scale_receipt = "glm-prefill-host-scale-qualification.json"
    host_scale = read(campaign_dashboard.RESULTS / host_scale_receipt)
    if host_scale.get("fullLeanReplay", {}).get("reason") == "serving_trace_tail_checked":
        old, new = (host_scale["median"][mode] for mode in ("whole-tape", "per-worker"))
        hardware_checks.append({"title": "GLM full-run host trace collector scale",
                                "status": (f"{host_scale['offers']:,} offers and every rank checked · peak memory "
                                           f"{old['peakRssKiB'] / 1024:,.0f} to {new['peakRssKiB'] / 1024:,.0f} MiB · "
                                           f"join time {old['wallNs'] / 1e9:.2f} to {new['wallNs'] / 1e9:.2f} s"),
                                "state": "CHECKED", "collection": "Matched synthetic collector benchmark",
                                **recorded_receipt(host_scale_receipt)})
    observer_receipt = "glm-prefill-observer-envelope-qualification.json"
    timing_qualification_name = "glm-c640-offer-timing-qualification.json"
    timing_qualification = read(campaign_dashboard.RESULTS / timing_qualification_name)
    if timing_qualification.get("status") == "checked":
        timing = timing_qualification["outsideStock"]["details"]["offerTiming"]["profiling"]
        hardware_checks.append({"title": "GB300 GLM AgentX matched offer timing",
                                "state": "CHECKED", "collection": "Archived starts with synthetic timing shifts",
                                "status": (f"{timing['offers']:,} profiled offers checked · "
                                           f"{timing_qualification['additionalGpuShiftedOffers']:,} shifted offers made the capture inconclusive"),
                                **recorded_receipt(timing_qualification_name)})
    observer_record = read(campaign_dashboard.RESULTS / observer_receipt)
    observer = observer_record.get("cases", {})
    if (observer.get("observerDelayed", {}).get("details", {}).get("metricsOutsideStockRange") == ["TTFT"]
            and observer.get("changedRequestBody", {}).get("details", {}).get("classification") == "workload_changed"
            and observer.get("changedAllocation", {}).get("reason") == "invalid_prefill_observer_controls"):
        hardware_checks.append({"title": "GLM prefill observer overhead checks",
                                "status": "Stock-repeat comparison flagged a TTFT shift, a changed request body, and different nodes",
                                "state": "CHECKED", "collection": "Synthetic calibration controls · live measurements pending",
                                **recorded_receipt(observer_receipt)})
    if strict := observer_record.get("profileOutputParityQualification"):
        cases = strict["cases"]
        if (cases["matchedProfile"]["status"] == "accepted"
                and cases["changedCompletionTokens"]["status"] == "inconclusive"
                and cases["gpuProfileDelayed"]["status"] == "inconclusive"):
            placement = observer_record.get("placementLaunchQualification", {})
            placement_note = " · twelve-host launch rehearsal passed" if placement.get("sameHostsForFollowups") else ""
            hardware_checks.append({"title": "GLM c640 stock controls for GPU attribution",
                                    "status": (f"Exact outputs and both diagnostics checked against stock repeats · "
                                               f"{len(cases) - 1} mismatched or perturbed cases withheld{placement_note}"),
                                    "state": "CHECKED", "collection": "Pinned AgentX parser and synthetic four-arm reports",
                                    **recorded_receipt(observer_receipt)})
    if corpus := observer_record.get("corpusPinQualification"):
        if (corpus["nativeLoader"]["changedBytesRejected"] and corpus["fourArmFixture"]["workloadSourceMatched"]
                and corpus["fourArmFixture"]["missingLeanSource"] == "workload_source_changed_or_missing"):
            hardware_checks.append({"title": "GLM c640 AgentX corpus pin",
                                    "status": ("All four arms require the same verified dataset digest and a native marker from each job · "
                                               "changed bytes and foreign markers withheld"),
                                    "state": "CHECKED", "collection": "Pinned client and synthetic four-arm rehearsal · live capture pending",
                                    **recorded_receipt(observer_receipt)})
    arrivals_receipt = "glm-c640-arrival-replay.json"
    arrivals = read(campaign_dashboard.RESULTS / arrivals_receipt)
    arrival_verdict = arrivals.get("leanVerdict", {})
    if arrival_verdict.get("status") == "accepted" and arrivals.get("independentReplayMatched"):
        scenario = next(row for row in arrival_verdict["details"]["scenarios"] if row["addedServiceNs"] == 25_000_000)
        warmup, timed = (scenario["zeroClientDispatch"][phase]["lateOffers"] for phase in ("warmup", "profiling"))
        carried = arrivals["links"]["warmup->profiling"]
        hardware_checks.append({"title": "GLM c640 AgentX continuation arrivals",
                                "status": (f"{carried:,} executions crossed into profiling · a modeled 25 ms response delay moved "
                                           f"{warmup:,} warmup and {timed:,} timed starts beyond 10 ms"),
                                "state": "CHECKED", "collection": "Archived GB300 timestamps and modeled continuation delays",
                                **recorded_receipt(arrivals_receipt)})
    journal_receipt = "glm-agentx-journal-write-qualification.json"
    journal = read(campaign_dashboard.RESULTS / journal_receipt)
    if journal.get("journalBytesIdentical") and journal.get("nativeLoopback", {}).get("clientAndPeerDigestsMatched"):
        original, reused = (journal["median"][mode]["cpuNs"] / 1e6 for mode in ("original", "reused"))
        hardware_checks.append({"title": "AgentX HTTP journal recorder cost",
                                "status": (f"{journal['sends']:,} local writes · CPU time {original:.0f} to {reused:.0f} ms · "
                                           "identical journals and verified native HTTP digests"),
                                "state": "CHECKED", "collection": "Paired desk filesystem benchmark and pinned loopback",
                                **recorded_receipt(journal_receipt)})
    for previous_id, cause in (("276924", "offline model registration"), ("276973", "prefill metrics port collision")):
        if model_smoke and model_smoke["jobId"] == previous_id:
            continue
        receipt_name = f"{GLM_RUBIN_MODEL_TOKEN}-{previous_id}.json"
        previous = read(campaign_dashboard.RESULTS / receipt_name)
        if previous.get("slurmState") == "FAILED":
            hardware_checks.append({"title": "GLM-5.3 NVFP4 diagnostic startup", "cluster": "rhea", "jobId": previous_id,
                                    "state": "FAILED", "collection": "job_failed",
                                    "status": f"Slurm {previous_id} stopped during {cause}", **recorded_receipt(receipt_name)})
    provenance_receipt = "kimi-k31-mooncake-provenance-fixture.json"
    provenance = read(campaign_dashboard.RESULTS / provenance_receipt)
    provenance_verdict = provenance.get("leanVerdict", {})
    if (provenance_verdict.get("reason") == "prefill_reuse_shadow_classification_checked"
            and provenance.get("inconsistentMissRejected") is True):
        details = provenance_verdict["details"]
        misses = details["routerZerosWithNativeZeroAndCheckedStoreMiss"]
        other = details["routerZerosWithNativeZeroWithoutCheckedStoreMiss"]
        hardware_checks.append({"title": "Kimi cache lookup provenance",
                                "status": (f"{details['checkedOffers']} matched native-code fixture cases · "
                                           f"{misses} checked misses and {other} other zero-reuse cases · GB300 capture pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(provenance_receipt)})
    mooncake_receipt = "kimi-k31-mooncake-lookup-audit.json"
    mooncake = read(campaign_dashboard.RESULTS / mooncake_receipt)
    if (mooncake.get("positiveControlDelta") == [16, False]
            and mooncake.get("zeroResultEncodingHex") == dict.fromkeys(
                ("queriedMiss", "storeException", "hierarchicalProbeException", "transportTimeout", "openCircuitBreaker"),
                "00000000")):
        hardware_checks.append({"title": "Kimi cache lookup ambiguity",
                                "status": ("Pinned native code fixture · a checked miss and four failure paths share a zero result · "
                                           "live miss provenance pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(mooncake_receipt)})
    prefill_shadow_receipt = "kimi-prefill-reuse-shadow-native-fixture.json"
    prefill_shadow = read(campaign_dashboard.RESULTS / prefill_shadow_receipt)
    if prefill_shadow.get("leanVerdict", {}).get("reason") == "prefill_reuse_shadow_classification_checked":
        summary = prefill_shadow["coldPrefillShadow"]
        hardware_checks.append({"title": "Kimi prefill reuse shadow fixture",
                                "status": (f"{summary['checkedOffers']} scripted requests · router zero preserved as unconfirmed "
                                           "until native reuse is known · live GB300 shadow pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(prefill_shadow_receipt)})
    stage_timing_receipt = "kimi-prefill-stage-timing-fixture.json"
    stage_timing = read(campaign_dashboard.RESULTS / stage_timing_receipt)
    stage_verdict = stage_timing.get("leanVerdict", {})
    if stage_verdict.get("reason") == "prefill_stage_timing_checked" and stage_timing.get("matchedNativeOutcomes"):
        hardware_checks.append({"title": "Kimi native prefill timing qualification",
                                "status": (f"{stage_verdict['details']['joinedTimingOffers']} joined scripted offers · "
                                           "Lean checked queue, lookup and remote completion spans · loaded capture pending"),
                                "state": "CHECKED", "collection": "Pinned engine code with a scripted clock",
                                **recorded_receipt(stage_timing_receipt)})
    gate_receipt = "kimi-prefill-queue-gates-fixture.json"
    gate_fixture = read(campaign_dashboard.RESULTS / gate_receipt)
    gate_verdict = gate_fixture.get("leanVerdict", {})
    if gate_verdict.get("reason") == "prefill_stage_timing_checked" and gate_fixture.get("matchedNativeOutcomes"):
        gates = gate_verdict["details"]["timingByReuse"]["cacheHit"]["pendingQueueGates"]
        hardware_checks.append({"title": "Kimi scheduler gates during pending KV", "state": "CHECKED",
                                "collection": "Pinned vLLM waiting-queue excerpts with scripted requests",
                                "status": (f"{gates['sampledOffers']} matched cases · separates capacity stops from "
                                           "polls that clear initial queue checks · loaded capture pending"),
                                **recorded_receipt(gate_receipt)})
    load_timing_receipt = "kimi-prefill-store-load-timing-fixture.json"
    load_fixture = read(campaign_dashboard.RESULTS / load_timing_receipt)
    load_verdict = load_fixture.get("leanVerdict", {})
    if load_verdict.get("reason") == "prefill_stage_timing_checked" and load_fixture.get("matchedNativeOutcomes"):
        transfers = load_verdict["details"]["timingByReuse"]["cacheHit"]["storeTransferTiming"]
        hardware_checks.append({"title": "Kimi Mooncake reads and scheduler notification", "state": "CHECKED",
                                "collection": "Pinned worker methods with scripted transport and clocks",
                                "status": (f"{transfers['offers']} scripted offers · {transfers['completeOffers']} complete "
                                           f"rank sets · {transfers['sameClockDeliveryOffers']} comparable with scheduler"),
                                **recorded_receipt(load_timing_receipt)})
    cross_clock_receipt = "kimi-causal-store-clocks-fixture.json"
    cross_clock = read(campaign_dashboard.RESULTS / cross_clock_receipt)
    clock_verdict = cross_clock.get("leanVerdict", {})
    if clock_verdict.get("reason") == "prefill_stage_timing_checked" and cross_clock.get("matchedNativeOutcomes"):
        bounds = clock_verdict["details"]["causalStoreDelivery"]
        hardware_checks.append({"title": "Kimi store delivery across worker clocks", "state": "CHECKED",
                                "collection": "Pinned rank aggregation with scripted clock domains",
                                "status": (f"{bounds['offers']} offers bounded in the scheduler clock · "
                                           "missing or contradictory rank evidence gets no interval"),
                                **recorded_receipt(cross_clock_receipt)})
    destination_receipt = "kimi-store-destination-fixture.json"
    destination = read(campaign_dashboard.RESULTS / destination_receipt)
    destination_verdict = destination.get("leanVerdict", {})
    if destination_verdict.get("reason") == "prefill_stage_timing_checked" and destination.get("matchedNativeOutcomes"):
        matches = destination_verdict["details"]["timingByReuse"]["cacheHit"]["storeDestination"]
        hardware_checks.append({"title": "Kimi loaded blocks at first host forward", "state": "CHECKED",
                                "collection": "Pinned allocator and model-runner excerpts with scripted workers",
                                "status": (f"{matches['allRanksMatchedFirstHostForward']} of {matches['offers']} cases "
                                           "matched through host dispatch · recycled block IDs withheld"),
                                **recorded_receipt(destination_receipt)})
    device_forward_receipt = "kimi-device-forward-fixture.json"
    forward = read(campaign_dashboard.RESULTS / device_forward_receipt)
    forward_verdict = forward.get("leanVerdict", {})
    if forward_verdict.get("reason") == "prefill_stage_timing_checked" and forward.get("matchedNativeOutcomes"):
        checked = forward_verdict["details"]["timingByReuse"]["cacheHit"]["storeDestination"]
        hardware_checks.append({"title": "Kimi device stream at first prefill forward", "state": "CHECKED",
                                "collection": "Pinned forward hooks with scripted CUDA event completion",
                                "status": (f"{checked['allRanksMatchedDeviceForward']} of {checked['offers']} "
                                           "cases matched through stream completion · loaded verification pending"),
                                **recorded_receipt(device_forward_receipt)})
    stock_screen_receipt = "kimi-stock-prefill-screen-fixture.json"
    stock_screen = read(campaign_dashboard.RESULTS / stock_screen_receipt)
    screen_verdict = stock_screen.get("receipt", {}).get("leanVerdict", {})
    if screen_verdict.get("reason") == "prefill_stock_screen_checked" and stock_screen.get("matchedNativeOutcomes"):
        checked = screen_verdict["details"]["stockPrefillScreen"]
        hardware_checks.append({"title": "Kimi fixed-stock prefill ceiling", "state": "CHECKED",
                                "collection": "Pinned native result hook with scripted stock arrivals",
                                "status": (f"{sum(window['completeOffers'] for window in checked.values())} scripted native "
                                           "endpoints · read-only ceiling and whole pending interval checked separately"),
                                **recorded_receipt(stock_screen_receipt)})
    agentx_stock_receipt = "kimi-agentx-stock-prefill-fixture.json"
    agentx_stock = read(campaign_dashboard.RESULTS / agentx_stock_receipt)
    agentx_verdict = agentx_stock.get("receipt", {}).get("leanVerdict", {})
    if agentx_verdict.get("reason") == "prefill_stock_screen_checked" and agentx_stock.get("matchedNativeOutcomes"):
        checked = agentx_verdict["details"]["stockPrefillScreen"]
        hardware_checks.append({"title": "Kimi GB300 AgentX stock prefill observer", "state": "CHECKED",
                                "collection": "AgentX image scheduler revision with scripted arrivals",
                                "status": (f"{sum(window['completeOffers'] for window in checked.values())} scripted native "
                                           "endpoints · full async wait ceiling only · loaded GB300 result pending"),
                                **recorded_receipt(agentx_stock_receipt)})
    agentx_attempt_receipt = "kimi-agentx-stock-prefill-attempt-fixture.json"
    attempts = read(campaign_dashboard.RESULTS / agentx_attempt_receipt)
    if (attempts.get("completeControlVerdict", {}).get("reason") == "prefill_stock_screen_checked"
            and attempts.get("refusedRetainedWithAndWithoutClientRecord")):
        windows = attempts["refusedControlVerdict"]["details"]["stockFrontendTtftScreen"]
        full = windows["fullRun"]
        control = attempts["completeControlVerdict"]["details"]["stockFrontendTtftScreen"]
        stage_check = " · native prefill stage split checked" if control["discovery"].get("nativeZeroReuse") else ""
        hardware_checks.append({"title": "Kimi AgentX full-run stock offer coverage", "state": "CHECKED",
                                "collection": "Pinned client over CPU loopback with scripted worker endpoints",
                                "status": (f"{full['completeOffers']}/{full['offers']} fixture offers joined · refused "
                                           f"connection retained · affected p90 windows inconclusive{stage_check}"),
                                **recorded_receipt(agentx_attempt_receipt)})
    for layout, receipt in (("1P3D", "kimi-agentx-lyris-stock-launch-fixture.json"),
                            ("1P5D", "kimi-agentx-lyris-1p5d-stock-launch-fixture.json")):
        launch = read(campaign_dashboard.RESULTS / receipt)
        if (launch.get("archiveSettingsPreserved") and launch.get("installedSourceDriftRejected")
                and launch.get("localSlurmDryRunPassed") and launch.get("archivedFrontendCompletionsJoinedToOneWorker")):
            hardware_checks.append({"title": f"Kimi GB300 AgentX {layout} stock launch", "state": "CHECKED",
                                    "collection": "Offline Slurm render, engine import and archived registration check",
                                    "status": (f"{launch['slurmNodes']} nodes · {launch['allocatedGpus']} GPUs per arm · "
                                               "stock, observer, stock · awaiting Lyris preflight and submission"),
                                    **recorded_receipt(receipt)})
    prefix_replay_receipt = "kimi-agentx-prefix-replay-fixture.json"
    prefix_replay = read(campaign_dashboard.RESULTS / prefix_replay_receipt)
    if (prefix_replay.get("stockBehaviorPreserved") and prefix_replay.get("invalidTokenPositionRejected")
            and prefix_replay.get("invalidReplayCountRejected")
            and prefix_replay.get("leanVerdict", {}).get("status") == "accepted"):
        decisions = prefix_replay["leanVerdict"]["details"]["prefixReplay"]
        hardware_checks.append({"title": "Kimi AgentX prefill prefix replay classification", "state": "CHECKED",
                                "collection": "Pinned vLLM scheduler paths with scripted request and store state",
                                "status": (f"{decisions['schedulerDecisions']} native decisions checked · cache window replay, "
                                           "restored windows, failed reads and last-token sampling distinguished"),
                                **recorded_receipt(prefix_replay_receipt)})
    prefix_forward_receipt = "kimi-agentx-prefix-forward-fixture.json"
    prefix_forward = read(campaign_dashboard.RESULTS / prefix_forward_receipt)
    if (prefix_forward.get("nativeOutputsPreserved") and prefix_forward.get("incompleteRankStayedIncomplete")
            and prefix_forward.get("wrongPositionBatchRankAndClockRejected")
            and set(prefix_forward.get("verifiedModes", {})) == {"eager", "piecewise", "full"}):
        hardware_checks.append({"title": "Kimi AgentX prefill batch and stream evidence", "state": "CHECKED",
                                "collection": "Pinned model-runner code with scripted CUDA events",
                                "status": "Eager and both graph paths checked · missing rank stays incomplete · live device evidence pending",
                                **recorded_receipt(prefix_forward_receipt)})
        ends = prefix_forward.get("promptEndCases", {})
        if (set(ends) == {"cold", "local-bounded", "remote-full-hit", "remote-full-hit-padded"}
                and all(case["allEightRanksCompleted"] == 1 for case in ends.values())
                and ends["remote-full-hit-padded"].get("allEightRanksCompletedWithPlaceholders") == 1
                and prefix_forward.get("paddedSchedule") == {"scheduledTokens": 5, "placeholderTokens": 4, "promptTokens": 1}
                and prefix_forward.get("fixedMixedBatchObserved")
                and prefix_forward.get("adaptiveRealDraftAndWrongPackedWidthWithheld")
                and prefix_forward.get("firstChunkMissingRankAndMissingResultWithheld")
                and prefix_forward.get("wrongPromptEndPositionRankProcessAndClockRejected")
                and prefix_forward.get("resumedBeyondPromptWithheld")
                and prefix_forward.get("devicePaddingMaskNotTruthTested")):
            hardware_checks.append({"title": "Kimi AgentX last prompt chunk on all eight ranks", "state": "CHECKED",
                                    "collection": "Pinned model-runner code with scripted CUDA events",
                                    "status": ("Cold, partial and both full-hit paths checked · one prompt token separated from "
                                               "four placeholders · adaptive draft widths remain unresolved"),
                                    **recorded_receipt(prefix_forward_receipt)})
    prefix_destination_receipt = "kimi-agentx-prefix-destination-fixture.json"
    prefix_destination = read(campaign_dashboard.RESULTS / prefix_destination_receipt)
    destination_cases = prefix_destination.get("cases", {})
    if (prefix_destination.get("nativeStoreOutcomesPreserved") and len(destination_cases) == 6
            and destination_cases.get("split-retained", {}).get("matchedSplitLoads") == 1
            and sum(case["sameLeaseAndAllRankSlots"] for case in destination_cases.values()) == 1):
        hardware_checks.append({"title": "Kimi AgentX prefill KV allocation and runner slots", "state": "CHECKED",
                                "collection": "Pinned allocator, Mooncake worker and runner with scripted state",
                                "status": "All-rank split load matched through first result · five broken or incomplete cases did not qualify",
                                **recorded_receipt(prefix_destination_receipt)})
    causal_reports_receipt = "kimi-agentx-causal-reports-fixture.json"
    causal_reports = read(campaign_dashboard.RESULTS / causal_reports_receipt)
    if (causal_reports.get("stockAggregationPreserved") and causal_reports.get("reportedTokenTamperRejected")
            and causal_reports.get("unrelatedFailedAndMismatchedReportsWithheld")):
        hardware_checks.append({"title": "Kimi AgentX Mooncake completion across worker clocks", "state": "CHECKED",
                                "collection": "Pinned connector output path with scripted clocks",
                                "status": ("Mooncake-specific reports preserve stock aggregation · "
                                           "unrelated NIXL, failed reads and mismatched reports leave no timing bound"),
                                **recorded_receipt(causal_reports_receipt)})
    decode_handoff_receipt = "kimi-agentx-decode-handoff-fixture.json"
    decode_handoff = read(campaign_dashboard.RESULTS / decode_handoff_receipt)
    if (decode_handoff.get("stockResultsPreserved") and decode_handoff.get("failedAndOtherConnectorWithheld")
            and decode_handoff.get("wrongAttemptAndLocalOrderRejected") and decode_handoff.get("missingRankWithheld")
            and decode_handoff.get("repeatedLoadWithheld")
            and decode_handoff.get("mixedClockVerdict", {}).get("allEightNixlReturns") == 1):
        hardware_checks.append({"title": "Kimi AgentX decode NIXL readiness and admission", "state": "CHECKED",
                                "collection": "Pinned decode scheduler and NIXL worker with scripted state and clocks",
                                "status": ("Eight receive reports joined to the exact prefill attempt · scheduler intervals "
                                           "checked on one clock · loaded GPU measurements pending"),
                                **recorded_receipt(decode_handoff_receipt)})
    device_receipt = "kimi-agentx-decode-device-fixture.json"
    device = read(campaign_dashboard.RESULTS / device_receipt)
    device_launch = device.get("launchQualification", {})
    if (device_launch.get("decodeDeviceForward") and device_launch.get("localSlurmDryRunPassed")
            and set(device.get("modes", {})) == {"eager", "full", "piecewise"}
            and all(row.get("allEightDeviceForwards") == 1 for row in device["modes"].values())
            and device.get("missingRank", {}).get("allEightDeviceForwards") == 0):
        hardware_checks.append({"title": "Kimi AgentX first decode forward after KV receive", "state": "STAGED",
                                "collection": "Pinned runner with scripted CUDA events and local Slurm dry run",
                                "status": ("Lean joined eight rank-local KV returns to the same first forward in eager and both graph modes · "
                                           f"{device_launch['allocatedGpus']} GB300 GPUs per arm · live measurement pending"),
                                **recorded_receipt(device_receipt)})
    capacity_receipt = "kimi-agentx-decode-capacity-fixture.json"
    capacity = read(campaign_dashboard.RESULTS / capacity_receipt)
    if (capacity.get("overlappingActiveSlotAndSharedBudgetsRejected") and capacity.get("partialRanksWithheld")
            and capacity.get("missingTurnPauseAndDuplicateOfferRejected")):
        hardware_checks.append({"title": "Kimi AgentX earlier decode admission capacity", "state": "CHECKED",
                                "collection": "Pinned scheduler hooks with scripted stock batches and NIXL readiness",
                                "status": ("One spare active slot supports one earlier admission · overlapping slot and "
                                           "batch budget claims rejected · loaded capacity measurements pending"),
                                **recorded_receipt(capacity_receipt)})
    if (capacity.get("sharedTurnUpperBound", {}).get("maxAdditionalCrossings") == 1
            and capacity.get("alternatePlacementUpperBound", {}).get("maxAdditionalCrossings") == 2
            and capacity.get("missingTurnUpperBound", {}).get("unscoredLateOffersGranted") == 2
            and capacity.get("invalidCutAndOverbookedMatchingRejected")
            and capacity.get("variablePaddingPreservedInUpperBound")):
        hold = capacity.get("mandatorySlotHold", {})
        threshold = hold.get("twoCrossingsRequired", {})
        upper = threshold.get("crossingUpperBound", {})
        status = ("Two contenders and one spare turn bound to one crossing · alternate placement "
                  "can recover both · missing turns receive optimistic credit")
        if (threshold.get("crossingsNeeded") == 2 and upper.get("relaxedPlacementCrossings") == 2
                and upper.get("maxAdditionalCrossings") == 1 and hold.get("foreignEngineCannotConstrain")):
            status = ("Two earlier batches compete for the same slot on a later turn · one of two needed "
                      "crossings possible in the fixture · missing turns receive optimistic credit")
        hardware_checks.append({"title": "Kimi AgentX upper bound across earlier decode placements", "state": "CHECKED",
                                "collection": "Pinned scheduler fixture and capacity certificates checked in Lean",
                                "status": status,
                                **recorded_receipt(capacity_receipt)})
    before_report = capacity.get("beforeReport", {})
    decode_launch = capacity.get("beforeReportLaunch", {})
    if (decode_launch.get("decodeBeforeReport") and decode_launch.get("localSlurmDryRunPassed")
            and before_report.get("spareSlot", {}).get("additionalCrossings") == 1
            and before_report.get("fullBatch", {}).get("additionalCrossings") == 0):
        timing_status = "Earlier batch recovered · one crossing with a spare slot · zero with a full batch"
        anchor_checks = before_report.get("rankClockAnchors", {})
        if (decode_launch.get("decodeRankClockAnchors")
                and anchor_checks.get("earlierReportReference", {}).get("additionalCrossings") == 1
                and anchor_checks.get("laterPendingReference", {}).get("crossingUpperBound", {}).get("maxAdditionalCrossings") == 0):
            timing_status = "Split-host replay · one crossing with an earlier completion bound · zero with a later readiness bound"
        tied = before_report.get("turnOpenCoincidesWithReady", {})
        replay = tied.get("replay", {})
        if (tied.get("forcedPlacementRejected") == "invalid_kimi_decode_capacity_witness"
                and replay.get("additionalCrossings") == 0
                and replay.get("crossingUpperBound", {}).get("maxAdditionalCrossings") == 1):
            timing_status += " · equal readiness and turn timestamps earn zero checked crossings"
        hardware_checks.append({"title": "Kimi AgentX decode capacity before the KV completion report",
                                "state": "STAGED", "collection": "C56 ten-offer CPU replay and local Slurm dry run",
                                "status": (f"{timing_status} · "
                                           f"{decode_launch['allocatedGpus']} GB300 GPUs per arm · live measurement pending"),
                                **recorded_receipt(capacity_receipt)})
    winning = read(campaign_dashboard.RESULTS / "kimi-agentx-winning-decode-attempt-fixture.json")
    winning_controls = winning.get("controls", {})
    if (winning.get("status") == "checked" and winning.get("logOrderReversed")
            and winning_controls.get("positive", {}).get("additionalCrossings") == 1
            and all(winning_controls.get(case, {}).get("additionalCrossings") == 0 for case in (
                "only_losing_scheduler_row", "gpu_issue_unchanged", "frontend_first_token_unchanged"))):
        hardware_checks.append({"title": "Kimi AgentX winning decode attempt to first token", "state": "CHECKED",
                                "collection": "Pinned worker handler and scripted CPU timing",
                                "status": (f"{winning['checkedCases']} Lean checks · one crossing with the winning attempt "
                                           "and earlier GPU issue and first token · live serving measurement pending")})
    kimi_arrival_receipt = "kimi-agentx-archive-arrival-replay.json"
    kimi_arrivals = read(campaign_dashboard.RESULTS / kimi_arrival_receipt)
    arrival_points = kimi_arrivals.get("points", [])
    if (kimi_arrivals.get("kind") == "kimi-agentx-archive-arrival-replay" and len(arrival_points) == 2
            and all(point.get("independentReplayMatched") and point.get("leanVerdict", {}).get("status") == "accepted"
                    for point in arrival_points)):
        timed = sum(point["archiveRequestCounts"]["profiling"] for point in arrival_points)
        delayed = [
            scenario["retainClientDispatch"]["profiling"]["lateOffers"]
            for point in arrival_points for scenario in point["leanVerdict"]["details"]["scenarios"]
            if scenario["addedServiceNs"] == 25_000_000
        ]
        if len(delayed) == len(arrival_points):
            hardware_checks.append({"title": "Kimi AgentX continuation arrivals", "state": "CHECKED",
                                    "collection": "Archived GB300 timestamps and modeled continuation delays",
                                    "status": (f"{timed:,} timed offers across two stock archives · a modeled 25 ms longer "
                                               f"response moved {delayed[0]:,} and {delayed[1]:,} timed sends beyond 10 ms"),
                                    **recorded_receipt(kimi_arrival_receipt)})
    bracket_receipt = "kimi-agentx-observer-bracket-fixture.json"
    bracket = read(campaign_dashboard.RESULTS / bracket_receipt)
    if (bracket.get("matchedRepeatsAccepted") and bracket.get("differentRepeatedOutputOrderWithheld")
            and bracket.get("changedFinishReasonWithheld") and bracket.get("offerTimingDriftWithheld")
            and bracket.get("wrongGpuAllocationRejected") and bracket.get("changedGpuSetWithheld")):
        hardware_checks.append({"title": "Kimi AgentX stock observer bracket checks", "state": "CHECKED",
                                "collection": "Pinned AgentX parser and scripted native-shaped journals",
                                "status": ("Matching repeats accepted · wrong GPU counts, changed outputs, finish reasons "
                                           "or offered-load drift invalidate the comparison · hardware runs pending"),
                                **recorded_receipt(bracket_receipt)})
    agentx_get_receipt = "kimi-agentx-store-get-fixture.json"
    agentx_get = read(campaign_dashboard.RESULTS / agentx_get_receipt)
    get_verdict = agentx_get.get("leanVerdict", {})
    if get_verdict.get("reason") == "prefill_stock_screen_checked" and agentx_get.get("rpcBoundariesChecked"):
        transfer = get_verdict["details"]["timingByReuse"]["cacheHit"]["storeTransferTiming"]
        hardware_checks.append({"title": "Kimi GB300 AgentX Mooncake GET timing", "state": "CHECKED",
                                "collection": "AgentX image worker revision with scripted store calls",
                                "status": (f"{transfer['completeOffers']} of {transfer['offers']} scripted offers had all-rank "
                                           "return evidence · live read exposure unresolved"),
                                **recorded_receipt(agentx_get_receipt)})
    agentx_archive_receipt = "kimi-agentx-archived-frontend-timing.json"
    agentx_archive = read(campaign_dashboard.RESULTS / agentx_archive_receipt)
    if agentx_archive.get("outcome") == "observed_latency_and_fixed_stage_ceilings":
        for point in agentx_archive["points"]:
            full = point["windows"]["fullRun"]
            opening = point["windows"]["opening"]
            reuse = opening["prefillCeilingsByClientCacheReport"]["reportedReuse"]
            hardware_checks.append({"title": f"Kimi GB300 AgentX prefill latency in {point['layout']}",
                                    "state": "CHECKED", "jobId": point["slurmJobId"],
                                    "collection": "Archived stock run with matched client and Dynamo frontend traces",
                                    "status": (f"{full['offers']:,} measured offers · whole-run client p90 "
                                               f"{full['clientTtftP90Ns'] / 1e9:.2f} s · reported-reuse prefill ceiling crosses "
                                               f"{reuse['afterRemovingStage']['additionalCrossings']}/"
                                               f"{reuse['targetCrossingsRequired']} needed in the opening window"),
                                    **recorded_receipt(agentx_archive_receipt)})
    agentx_worker_receipt = "kimi-agentx-worker-prefill-otel.json"
    agentx_worker = read(campaign_dashboard.RESULTS / agentx_worker_receipt)
    worker_points = agentx_worker.get("points", [])
    if (agentx_worker.get("outOfOrderSpanRejected") and {point["layout"] for point in worker_points} == {"1P3D", "1P5D"}
            and all(point["leanVerdict"]["reason"] == "worker_prefill_windows_checked" for point in worker_points)):
        for point in worker_points:
            full = point["leanVerdict"]["details"]["fullRun"]
            opening = point["leanVerdict"]["details"]["opening"]
            hardware_checks.append({"title": f"Kimi GB300 AgentX worker prefill stages in {point['layout']}",
                                    "state": "CHECKED", "jobId": point["slurmJobId"],
                                    "collection": "Archived worker OpenTelemetry and fixed-request replay",
                                    "status": (
                                        f"{full['offers']:,} checked offers · removing Dynamo worker admission and dispatch "
                                        f"crosses {opening['removeAdmissionAndDispatch']['additionalCrossings']}/"
                                        f"{opening['crossingsNeeded']} opening and "
                                        f"{full['removeAdmissionAndDispatch']['additionalCrossings']}/"
                                        f"{full['crossingsNeeded']} whole-run thresholds for 10% lower p90 first-token latency"),
                                    **recorded_receipt(agentx_worker_receipt)})
    decode_ceiling_receipt = "kimi-agentx-archived-decode-ceiling.json"
    decode_points = read(campaign_dashboard.RESULTS / decode_ceiling_receipt).get("points", [])
    for point in decode_points:
        reuse = point["cohorts"]["reportedReuse"]
        status = (f"{reuse['eraseEverythingAfterDecodeDispatch']['additionalCrossings']} possible crossings "
                  f"against {point['crossingsNeeded']} needed")
        if (tail := reuse.get("firstUniformTailThatMissesNs")) is not None:
            status += (f" · {reuse['decodeWorkersNeededWithZeroTail']} decode workers needed even with zero time "
                       f"after dispatch · retained time of about {tail / 1e6:.3f} ms per eligible offer misses target")
        hardware_checks.append({"title": f"Kimi AgentX decode-only first-token ceiling in {point['layout']}",
                                "state": "CHECKED", "jobId": point["slurmJobId"],
                                "collection": "Archived stock traces and fixed-offer Lean replay",
                                "status": status,
                                **recorded_receipt(decode_ceiling_receipt)})
    store_ceiling_receipt = "kimi-mooncake-stage-ceiling.json"
    store_ceiling = read(campaign_dashboard.RESULTS / store_ceiling_receipt)
    windows = store_ceiling.get("windows", [])
    if windows and all(window.get("leanVerdict", {}).get("status") == "accepted" for window in windows):
        burst = windows[0]
        capped = [next(cell for cell in window["sensitivities"] if cell["capMs"] == 5000) for window in windows]
        misses = sum(cell["additionalCrossings"] < window["crossingsNeeded"]
                     for cell, window in zip(capped, windows, strict=True))
        hardware_checks.append({"title": "Kimi Mooncake direct prefill savings ceiling",
                                "status": (f"Up to 5 s per store hit crosses {capped[0]['additionalCrossings']} of "
                                           f"{burst['crossingsNeeded']} needed · misses the 10% p90 target in "
                                           f"{misses}/{len(windows)} archived windows"),
                                "state": "CHECKED", "collection": "Original ranks and all other observed time held fixed",
                                **recorded_receipt(store_ceiling_receipt)})
    store_rank_name = "kimi-store-rank-holdout.json"
    store_rank = read(campaign_dashboard.RESULTS / store_rank_name).get("leanVerdict", {})
    if store_rank.get("status") == "accepted":
        capped = next(cell for cell in store_rank["details"]["scenarios"] if cell["capMs"] == 8940)
        hardware_checks.append({"title": "Kimi rank selection on held-out arrivals", "state": "CHECKED",
                                "collection": "Checked archive replay · fixed placement and per-request savings ceiling",
                                "status": (f"Two ranks reach the burst target · same ranks cross "
                                           f"{capped['heldOutSelectedCrossings']} of {capped['heldOutCrossingsNeeded']} "
                                           f"held out · all ranks cross {capped['heldOutAllRankCrossings']}"),
                                **recorded_receipt(store_rank_name)})
    store_wait_name = "kimi-store-exposed-wait.json"
    store_wait = read(campaign_dashboard.RESULTS / store_wait_name).get("archiveLeanVerdict", {})
    windows = store_wait.get("details", {})
    if (store_wait.get("reason") == "kimi_store_exposed_wait_bounds_checked" and
            set(windows) == {"discovery", "heldOut"} and
            all(window.get("decision") == "unresolved" for window in windows.values())):
        offers = sum(window["offers"] for window in windows.values())
        witnessed = sum(window["witnessedOffers"] for window in windows.values())
        hardware_checks.append({"title": "Kimi KV wait on the prefill critical path", "state": "CHECKED",
                                "collection": "Pinned GB300 archive replay and separate scripted clocks",
                                "status": (f"{offers:,} archived offers · {witnessed} with joined native clocks · "
                                           "10% p90 opportunity unresolved in both windows"),
                                **recorded_receipt(store_wait_name)})
    lookup_timing_receipt = "kimi-k31-mooncake-timing-fixture.json"
    lookup_timing = read(campaign_dashboard.RESULTS / lookup_timing_receipt)
    lookup_verdict = lookup_timing.get("leanVerdict", {})
    if lookup_verdict.get("reason") == "prefill_stage_timing_checked" and lookup_timing.get("matchedNativeOutcomes"):
        summary = lookup_verdict["details"]["timingByReuse"]["cacheHit"]["storeLookupPipeline"]
        hardware_checks.append({"title": "Kimi Mooncake executor and scheduler lookup timing",
                                "status": (f"{summary['timedLookups']} consumed lookup timelines checked · "
                                           "replacement and timeout controls passed · loaded capture pending"),
                                "state": "CHECKED", "collection": "Pinned client with scripted transport and clock",
                                **recorded_receipt(lookup_timing_receipt)})
    cold_receipt = "kimi-k31-gb300-cold-prefill-replay.json"
    cold_prefill = read(campaign_dashboard.RESULTS / cold_receipt)
    if cold_prefill.get("leanVerdict", {}).get("reason") == "cold_prefill_replay_checked":
        summary = cold_prefill["prefillReplaySummary"]
        hardware_checks.append({"title": "Archived GB300 Kimi prefill burst and cold placement replay",
                                "status": (f"{summary['coldUncachedShare']:.1%} of uncached work from zero-reuse offers · "
                                           f"{summary['observedPrefillP90Ns'] / 1e9:.2f} s observed prefill p90 · "
                                           "placement replay awaits live calibration"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(cold_receipt)})
        if wait_screen := cold_prefill.get("warmWaitBudgetScreen"):
            first = wait_screen["cases"][0]
            low, high = first["burstP90ReductionRange"]
            worst = wait_screen["pressureOnlyMaxWarmExtraRangeMs"][1]
            hardware_checks.append({"title": "Kimi cold placement with a warm wait limit",
                                    "status": (f"{first['warmWaitBudgetMs']} ms warm wait limit · {low:.1%} to {high:.1%} "
                                               f"modeled burst p90 reduction · pressure-only worst warm delay {worst / 1000:.1f} s"),
                                    "state": "CHECKED", "collection": "Archived arrivals and fixed-rate queue model",
                                    **recorded_receipt(cold_receipt)})
    idle_prefill_receipt = "kimi-cold-prefill-idle-spill-replay.json"
    idle_prefill = read(campaign_dashboard.RESULTS / idle_prefill_receipt)
    if (summary := idle_prefill.get("summary")) and idle_prefill.get("models") and all(
            cell["leanVerdict"]["reason"] == "cold_prefill_spill_schedule_checked" for cell in idle_prefill["models"]):
        low, high = summary["burstCrossingsNeededRange"]
        maximum = summary["upperCrossingsRange"][1]
        hardware_checks.append({"title": "Kimi cold prefill capacity in idle queue slots",
                                "status": (f"At most {maximum} additional burst requests fit by "
                                           f"{idle_prefill['targetBurstP90Ms'] / 1e3:.2f} s · {low} to {high} needed"),
                                "state": "CHECKED", "collection": "Archived arrivals and reserved stock intervals",
                                **recorded_receipt(idle_prefill_receipt)})
    kimi_stage_receipt = "kimi-prefill-stage-budget-replay.json"
    kimi_stage = read(campaign_dashboard.RESULTS / kimi_stage_receipt)
    if kimi_stage.get("scenarios"):
        hit_wait = next(cell for cell in kimi_stage["scenarios"] if cell["cohort"] == "warm"
                        and cell["interval"] == "beforeFirstSchedule")
        ten_percent = next(target for target in hit_wait["targets"] if target["requestedP90ReductionPct"] == 10)
        minimum = ten_percent["minimumFractionBasisPoints"]
        if minimum is not None:
            hardware_checks.append({"title": "Kimi observed prefill stage sensitivity",
                                    "status": (f"{minimum / 100:.2f}% less pre-schedule wait on cache hits reaches "
                                               f"{ten_percent['targetMs'] / 1000:.3f} s p90 in replay · "
                                               f"{kimi_stage['burstOffers']:,} archived burst requests"),
                                    "state": "CHECKED", "collection": "Archived timings with other work held fixed",
                                    **recorded_receipt(kimi_stage_receipt)})
    ranked_receipt = "kimi-k31-ranked-worker-scope-validation.json"
    ranked = read(campaign_dashboard.RESULTS / ranked_receipt)
    if ranked.get("controlVerdicts") == {"withSyntheticCuda": "accepted", "nativeCpuOnly": "rejected",
                                        "missingRank": "rejected", "wrongExpectedWorkerScope": "rejected",
                                        "workerWithWrongScopeEmittedMarker": False}:
        hardware_checks.append({"title": "Kimi vLLM first-decode trace qualification",
                                "status": (f"{ranked['checkedRankObservations']} CPU profiler processes across "
                                           f"{ranked['decodeWorkerScopes']} workers · synthetic CUDA events · GB300 capture pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(ranked_receipt)})
    push_receipt = "kimi-k31-ranked-nixl-push-qualification.json"
    push = read(campaign_dashboard.RESULTS / push_receipt)
    push_controls = push.get("leanFixtureVerdicts", {})
    if ({name: result.get("status") for name, result in push_controls.items()} ==
            {"sameClock": "accepted", "differentClocks": "accepted", "wrongAttempt": "inconclusive",
             "invertedLocalOrder": "rejected", "reportBeforeRankReady": "rejected"} and
            push.get("nativeCpuFixture", {}).get("fullPush", {}).get("boundaries") ==
            ["push-notifications", "connector-ready"]):
        hardware_checks.append({"title": "Kimi NIXL receive-to-scheduler trace qualification",
                                "status": ("Pinned vLLM CPU fixture checked partial and failed receives · "
                                           "Lean checked rank and clock joins with synthetic CUDA events · GB300 capture pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(push_receipt)})
    native_forward_receipt = "kimi-k31-ranked-native-forward-qualification.json"
    native_forward = read(campaign_dashboard.RESULTS / native_forward_receipt)
    if (native_forward.get("leanFixtureVerdict", {}).get("reason") == "ranked_native_forward_windows_checked"
            and native_forward.get("controls", {}).get("busyStopDiscardedWithoutWait") is True):
        hardware_checks.append({"title": "Kimi native CUDA forward capture qualification",
                                "status": ("Pinned worker control and rank joins passed a CPU fixture · "
                                           "CUDA event cost and Kimi serving A/A pending"),
                                "state": "COMPLETED", "collection": "checked",
                                **recorded_receipt(native_forward_receipt)})
    cadence_receipt = "gb300-qwen8b-native-forward-cadence.json"
    cadence = read(campaign_dashboard.RESULTS / cadence_receipt)
    cadence_captures = cadence.get("captures", [])
    if (cadence.get("sameModeInstrumentationWithinAa") is False
            and {capture.get("sequence") for capture in cadence_captures} == {"abba", "baab"}
            and all(capture.get("leanVerdict", {}).get("reason") == "native_forward_cadence_partition_checked"
                    for capture in cadence_captures)):
        reductions = [capture["meanReductionMs"] for capture in cadence_captures]
        producing = sorted(parts["producingForward"] for parts in reductions)
        total = sorted(parts["total"] for parts in reductions)
        hardware_checks.append({"title": "Qwen3-8B native forward cadence",
                                "status": (f"{producing[0]:.2f}–{producing[-1]:.2f} ms of the "
                                           f"{total[0]:.2f}–{total[-1]:.2f} ms shorter gap fell inside the "
                                           "producing forward's recorded span · observer exceeded A/A variation"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(cadence_receipt)})
    ergo_receipt = "ergo-sglang-hybrid-window-reuse.json"
    ergo = read(campaign_dashboard.RESULTS / ergo_receipt)
    ergo_sweeps = [row.get("verdict", {}) for row in ergo.get("sweeps", [])]
    if (len(ergo_sweeps) == 2 and all(row.get("reason") == "hybrid_window_reuse_checked" for row in ergo_sweeps)
            and ergo.get("rejectedOverrides") and set(ergo["rejectedOverrides"].values()) == {"rejected"}):
        layouts = sum(row["details"]["checkedOffers"] for row in ergo_sweeps)
        rejected = len(ergo["rejectedOverrides"])
        status = f"{layouts:,} synthetic layouts matched the pinned SGLang validator · {rejected} invalid cases rejected"
        trace_name = "ergo-arm64-native-prefill-trace.json"
        trace = read(campaign_dashboard.RESULTS / trace_name)
        hook = trace.get("cpuHook", {}).get("leanVerdict", {})
        if hook.get("reason") == "ergo_prefill_trace_checked" and hook.get("status") == "accepted":
            status += " · released ARM64 trace checked at two CPU call sites"
            ergo_receipt = trace_name
        joined_name = "ergo-prefill-serving-join.json"
        joined = read(campaign_dashboard.RESULTS / joined_name)
        verdict = joined.get("leanVerdict", {})
        if (verdict.get("reason") == "ergo_prefill_trace_checked" and verdict.get("status") == "accepted"
                and verdict.get("details", {}).get("checkedOffers") == 2
                and joined.get("rejectedMutations") == {"wrongWorker": True, "wrongNativeRank": True,
                                                        "duplicateDispatch": True, "missingNativeAttempt": True}):
            status += " · client-to-prefill join passed two loopback offers"
            ergo_receipt = joined_name
        hardware_checks.append({"title": "Ergo hybrid-window cache reuse qualification",
                                "status": f"{status} · serving measurement pending",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(ergo_receipt)})
    dispatch_receipt = "gb300-ranked-dispatch-validation.json"
    dispatch = read(campaign_dashboard.RESULTS / dispatch_receipt)
    checked_arms = dispatch.get("checkedArms", 0)
    if checked_arms and dispatch.get("controls") == {"wrongRegisteredWorkerRejected": checked_arms,
                                                    "missingFrontendOfferRejected": checked_arms}:
        hardware_checks.append({"title": "Archived GB300 frontend dispatch joined to decode attempts",
                                "status": (f"{dispatch['checkedOffers']} Qwen offers across {checked_arms} benchmark arms · "
                                           "exact frontend and engine attempt IDs"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(dispatch_receipt)})
    kimi_wait_receipt = "kimi-k31-gb300-decode-wait-audit.json"
    kimi_wait = read(campaign_dashboard.RESULTS / kimi_wait_receipt)
    kimi_cohorts = kimi_wait.get("cohorts", [])
    if ([cohort.get("concurrency") for cohort in kimi_cohorts] == [512, 1280] and
            all(cohort["leanVerdict"].get("reason") == "archived_decode_wait_arithmetic_checked"
                for cohort in kimi_cohorts)):
        durations = [cohort["leanVerdict"]["details"] for cohort in kimi_cohorts]
        copy = " / ".join(f"{detail['copy']['p90Ns'] / 1e6:.1f}" for detail in durations)
        ready = " / ".join(f"{detail['readyToSchedule']['p90Ns'] / 1e6:.2f}" for detail in durations)
        hardware_checks.append({"title": "Archived GB300 Kimi K3.1 Pro decode wait",
                                "status": (f"AgentX c512 / c1280 · KV fetch report interval p90 {copy} ms · "
                                           f"reported ready to schedule p90 {ready} ms"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(kimi_wait_receipt)})
        ht1 = kimi_wait.get("originalHt1", {})
        initial = durations[1].get("screenedEndToEnd")
        stages = durations[1].get("screenedPrefill")
        if ht1 and initial and stages:
            baseline = initial["observedP90Ns"] / 1e9
            load = stages["p90WithoutStoreLoadNs"] / 1e9
            queue = stages["p90WithoutQueueAndLookupNs"] / 1e9
            full = ht1.get("fullProfileTtftP90NsAsReported")
            full_context = f" · full run reported {full / 1e9:.3f} s p90" if full else ""
            hardware_checks.append({"title": "Kimi c1280 archived prefill queue and store-load sensitivity",
                                    "state": "CHECKED", "collection": "SOLIS vLLM Rust frontend · partial archive joined by prompt length and time",
                                    "status": (f"{durations[1]['screenedJoins']:,} offers · p90 {baseline:.3f} s · "
                                               f"{load:.3f} s without reported store load · {queue:.3f} s without queue and lookup"
                                               f"{full_context}"),
                                    **recorded_receipt(kimi_wait_receipt)})
        ht1_build = ht1.get("documentedBuild", {})
        ht1_lookup_name = "kimi-ht1-lookup-service-qualification.json"
        ht1_lookup = read(campaign_dashboard.RESULTS / ht1_lookup_name)
        if (ht1_build.get("verifiedOverlaySourceTree") and ht1_lookup.get("matchedNativeOutcomes") is True
                and ht1_lookup.get("engineRevision") == ht1_build.get("overlayRevision")
                and ht1_lookup.get("leanVerdict", {}).get("status") == "accepted"):
            mode = ht1_lookup.get("lookupCapacityCeiling", {}).get("screen", {}).get("heldOut", {}).get("stockMode")
            lookup_status = " · compute and async-load gates checked" if mode else ""
            hardware_checks.append({"title": "Original Kimi AgentX c1280 lookup observer",
                                    "state": "STAGED", "collection": "Exact vLLM source from the SOLIS bundle · CPU replay",
                                    "status": (f"Overlay {ht1_lookup['engineRevision'][:9]} · {len(ht1_lookup['cases'])} native CPU cases"
                                               f"{lookup_status} · "
                                               "live image receipt and exact offer ledger pending"),
                                    **recorded_receipt(ht1_lookup_name)})
        ht1_handoff_name = "kimi-ht1-handoff-identity-qualification.json"
        ht1_handoff = read(campaign_dashboard.RESULTS / ht1_handoff_name)
        identity = ht1_handoff.get("leanVerdict", {})
        if (ht1_handoff.get("manifest", {}).get("engineRevision") == ht1_build.get("overlayRevision")
                and identity.get("reason") == "original_ht1_handoff_identity_checked"
                and ht1_handoff.get("httpRequestsAndResponsesUnchanged") is True):
            hardware_checks.append({"title": "Original Kimi AgentX c1280 request identity",
                                    "state": "STAGED", "collection": "Original router over loopback · pinned NIXL methods on CPU",
                                    "status": (f"{identity['details']['joinedCount']} offers joined to native attempts · "
                                               "stock HTTP and transfer IDs preserved · loaded trace pending"),
                                    **recorded_receipt(ht1_handoff_name)})
    store_pressure_receipt = "kimi-mooncake-store-pressure.json"
    store_pressure = read(campaign_dashboard.RESULTS / store_pressure_receipt)
    store_pressure_verdict = store_pressure.get("leanVerdict", {})
    if (store_pressure_verdict.get("reason") == "mooncake_store_pressure_admission_checked"
            and store_pressure_verdict.get("status") == "accepted"
            and store_pressure.get("negativeControls") == {"duplicatePin": "rejected", "impossibleRankCount": "rejected",
                                                           "falseAdmission": "rejected", "missingRef": "rejected"}):
        scenarios = store_pressure_verdict["details"]["scenarios"]
        before, after = scenarios["shared-store-only"][0], scenarios["shared-store-only"][-1]
        hardware_checks.append({"title": "Kimi Mooncake store pins can delay KV allocation",
                                "state": "CHECKED", "collection": "Pinned C56 vLLM allocator on CPU · scripted store acknowledgements",
                                "status": (f"{sum(map(len, scenarios.values()))} checked states · {before['free']} → {after['free']} free blocks "
                                           "after both saves finished · next allocation admitted · live effect unmeasured"),
                                **recorded_receipt(store_pressure_receipt)})
    store_observer_receipt = "kimi-mooncake-pressure-observer-qualification.json"
    store_observer = read(campaign_dashboard.RESULTS / store_observer_receipt)
    launch = store_observer.get("launchQualification", {})
    if (launch.get("localSlurmDryRunPassed") and launch.get("storePressure")
            and store_observer.get("joinedProfilingWindows") == 4 and store_observer.get("wrongFrontendWorkerRejected")):
        hardware_checks.append({"title": "Kimi AgentX prefill allocation observer",
                                "state": "STAGED", "collection": "C56 CPU replay and local Slurm dry run",
                                "status": (f"Full-request and per-step gates checked · {launch['layout']} on "
                                           f"{launch['allocatedGpus']} GB300 GPUs per arm · live submission pending"),
                                **recorded_receipt(store_observer_receipt)})
    lookup_receipt = "kimi-agentx-lookup-service-qualification.json"
    lookup_observer = read(campaign_dashboard.RESULTS / lookup_receipt)
    lookup_launch = lookup_observer.get("launchQualification", {})
    if (lookup_launch.get("localSlurmDryRunPassed") and lookup_launch.get("lookupService")
            and lookup_observer.get("matchedNativeOutcomes")
            and lookup_observer.get("leanVerdict", {}).get("status") == "accepted"):
        timing = lookup_observer["leanVerdict"]["details"]["timingByReuse"]["cacheHit"]["storeLookupPipeline"]
        capacity = timing.get("capacitySamples")
        check_status = f"{len(lookup_observer['cases'])} native CPU cases checked"
        if capacity is not None:
            check_status += f" · {capacity} scripted scheduler capacity checks"
        if lookup_observer.get("lookupCapacityCeiling", {}).get("screen", {}).get("fullRun"):
            check_status += " · first-token headroom check qualified on CPU"
        hardware_checks.append({"title": "Kimi AgentX Mooncake lookup timing",
                                "state": "STAGED", "collection": "C56 CPU replay and local Slurm dry run",
                                "status": (f"{check_status} · "
                                           f"{lookup_launch['allocatedGpus']} GB300 GPUs per arm · live submission pending"),
                                **recorded_receipt(lookup_receipt)})
    sglang_reference_receipt = "gb300-sglang-qwen8b-compact-reference-stage.json"
    sglang_reference = read(campaign_dashboard.RESULTS / sglang_reference_receipt)
    if reference_job := cluster_job(state, SGLANG_QWEN8B + "reference.json"):
        descriptor = read(state / (SGLANG_QWEN8B + "reference.json"))
        reference_job["collection"] = descriptor.get("collection")
        namespace = SGLANG_QWEN8B + "reference"
        if reference_job["collection"] == "checked":
            checked = linked_result(state, namespace, reference_job, descriptor)
            packet = state / namespace / reference_job["jobId"] / "comparison/comparison-stage.json"
            if checked:
                reference_job["status"] = f"Eager reference {checked['status']}"
                if packet.is_file():
                    reference_job["status"] += " · ABBA and BAAB packets staged"
        hardware_checks.append({"title": "SGLang Qwen3-8B mixed-length eager reference", **reference_job})
    elif (sglang_reference.get("checks", {}).get("stagedCudaDevicesChecked")
            and sglang_reference["checks"].get("tokenDriftWithheldReference")):
        hardware_checks.append({"title": "SGLang Qwen3-8B mixed-length eager reference",
                                "state": "STAGED", "collection": "Sealed inputs and scripted CPU checks",
                                "status": (f"{sglang_reference['referenceOffers']} reference prompts · "
                                           f"{sglang_reference['holdoutOffers']} mixed offers · GB300 reference submission pending"),
                                **recorded_receipt(sglang_reference_receipt)})
    sglang_qwen8b_fixture = "gb300-sglang-qwen8b-compact-comparison-fixture.json"
    qwen8b_check = read(campaign_dashboard.RESULTS / sglang_qwen8b_fixture)
    if qwen8b_check.get("checks", {}).get("missingRealNineWithheldGain"):
        hardware_checks.append({"title": "SGLang Qwen3-8B matched graph verification",
                                "state": "CHECKED", "collection": "Scripted CPU rehearsal · both run orders",
                                "status": "720 offers per arm · checked nine-slot engagement and eager drift · live reference pending",
                                **recorded_receipt(sglang_qwen8b_fixture)})
    activity_receipt = "gb300-archived-decode-device-activity.json"
    activity_captures = read(campaign_dashboard.RESULTS / activity_receipt).get("captures", [])
    if len(activity_captures) == 4 and all(
            capture.get("leanVerdict", {}).get("reason") == "decode_device_activity_partition_checked"
            for capture in activity_captures):
        windows = [capture["leanVerdict"]["details"] for capture in activity_captures]
        gaps = [window["noObservedActivity"]["p50Ns"] / 1e6 for window in windows]
        activity_status = (f"{sum(window['checkedBatches'] for window in windows)} profiled vLLM batches · "
                           f"median {min(gaps):.1f}–{max(gaps):.1f} ms per capture without observed device activity "
                           "inside the kernel span")
        submission_receipt = "gb300-archived-decode-submission-gaps.json"
        submission_captures = read(campaign_dashboard.RESULTS / submission_receipt).get("captures", [])
        if ([capture.get("rawTraceSha256") for capture in submission_captures] ==
                [capture["rawTraceSha256"] for capture in activity_captures] and
                all(capture.get("leanVerdict", {}).get("reason") == "decode_device_activity_partition_checked"
                    and capture.get("leanVerdict", {}).get("details", {}).get("submissionGaps", {}).get("checkedGaps", 0) > 0
                    for capture in submission_captures)):
            measurements = [capture["leanVerdict"]["details"] for capture in submission_captures]
            before = [row["submissionGaps"]["totalBeforeApiEntryNs"] /
                      (row["totalSpanNs"] - row["totalObservedActivityNs"]) for row in measurements]
            activity_status += f" · {min(before):.1%}–{max(before):.1%} of gap time before the next CUDA API entry"
            activity_receipt = submission_receipt
        hardware_checks.append({"title": "Archived GB300 decode device activity",
                                "status": activity_status + " · Kimi capture pending",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(activity_receipt)})
    registration_receipt = "kimi-k31-rubin-peer-registration.json"
    registration_runs = read(campaign_dashboard.RESULTS / registration_receipt).get("runs", [])
    if ([run.get("site") for run in registration_runs] == ["Rhea", "Hecate"] and
            all(run.get("leanVerdict", {}).get("reason") == "archived_decode_peer_registration_checked"
                for run in registration_runs)):
        rhea, hecate = (run["leanVerdict"]["details"] for run in registration_runs)
        hardware_checks.append({"title": "Kimi Rubin decode peer registration",
                                "status": (f"All {rhea['observedRanks']} ranks registered in "
                                           f"{rhea['registrationSpreadSeconds']} s on clean Rhea · "
                                           f"{hecate['registrationSpreadSeconds']} s on Hecate with transfer errors · "
                                           "archived logs"),
                                "state": "COMPLETED", "collection": "checked",
                                **recorded_receipt(registration_receipt)})
    scoped_receipt = "gb300-scoped-device-timeline-validation.json"
    scoped = read(campaign_dashboard.RESULTS / scoped_receipt)
    scoped_verdict = scoped.get("scopedLeanVerdict", {})
    if scoped_verdict.get("status") == "accepted" and scoped_verdict.get("reason") == "scoped_decode_device_timeline_conforms":
        summary = scoped_verdict["details"]
        hardware_checks.append({"title": "First decode GPU timeline across archived GB300 captures",
                                "status": (f"{summary['checkedOffers']} Qwen diagnostic offers · "
                                           f"{summary['clockDomains']} clock domains · {scoped['sharedBatchIds']} reused batch IDs"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(scoped_receipt)})
    conditional = conditional_run(state, CONDITIONAL_TRACKER)
    conditional_repeat = conditional_run(state, CONDITIONAL_REPEAT_TRACKER)
    if conditional:
        hardware_checks.append({"title": "GB300 conditional prefill/decode A/B", **conditional})
    if conditional_repeat:
        hardware_checks.append({"title": "Independent GB300 conditional routing repeat", **conditional_repeat})
    length_holdouts = {order: conditional_holdout(state, order) for order in ("abba", "baab")}
    guarded_holdouts = {order: conditional_holdout(state, order, SHORT_LOAD_EXPERIMENT + "-") for order in ("abba", "baab")}
    trt_overlap = trtllm_overlap(state)
    for title, job in (
        ("GB300 prompt-length holdout", length_holdouts["abba"]),
        ("GB300 prompt-length holdout repeat", length_holdouts["baab"]),
        ("GB300 guarded short-load serving", guarded_holdouts["abba"]),
        ("GB300 guarded short-load serving repeat", guarded_holdouts["baab"]),
        ("GB300 TensorRT-LLM prefill overlap", trt_overlap),
    ):
        if job:
            hardware_checks.append({"title": title, **{key: val for key, val in job.items() if key != "result"}})
    if job := cluster_job(state, "gb300-conditional-length-build.json"):
        hardware_checks.append({"title": "GB300 prompt-length comparator ARM64 build", **job})
    if job := cluster_job(state, "gb300-conditional-short-load-build.json"):
        hardware_checks.append({"title": "GB300 guarded short-load ARM64 build", **job})
    for kind, title in ((NIXL_RECEIVE, "GB300 stock NIXL receive-to-schedule diagnostic"),
                        (NIXL_CORE_RECEIVE, "GB300 EngineCore receive boundary diagnostic"),
                        (NIXL_QUEUE_RECEIVE, "GB300 EngineCore receive queue timing")):
        if job := cluster_job(state, kind + ".json"):
            descriptor = read(state / (kind + ".json"))
            job["collection"] = descriptor.get("collection")
            if job["collection"] == "checked":
                receipt = linked_result(state, kind, job, descriptor)
                if receipt.get("kind") == kind:
                    fields = ("offers", "boundedOffers", "medianNs", "scope", "workerAndSchedulerReportedSamePid",
                              "engineStepPaths", "receiveBoundaryLeanVerdict", "receivedInLaterStep")
                    job["result"] = {key: receipt[key] for key in fields if key in receipt}
            hardware_checks.append({"title": title, **job})
    for prefix, rate in EARLY_RECEIVE_COHORTS.items():
        title = f"GB300 early receive at {rate} requests/s" if rate else "GB300 early receive"
        if prefix == QWEN8B_COHORT:
            title += " on Qwen3-8B"
        if prefix == GRAPH_COHORT:
            title = "GB300 early receive with decode-only CUDA graphs on Qwen3-8B"
        if prefix == NATIVE_GRAPH_COHORT:
            title = "GB300 early receive with native FlashInfer decode graphs"
        if prefix == CONTEXT_GRAPH_COHORT:
            title = "GB300 early receive with a smaller decode graph context bound"
        if prefix == ISOLATED_GRAPH_COHORT:
            title = "GB300 early receive disabled for the 272-token decode graph comparison"
        if prefix == GRAPH_ATTRIBUTION_COHORT:
            title = "GB300 vLLM decode graph submission timing"
        if prefix == NATIVE_CHECKPOINT_COHORT:
            title = "GB300 vLLM decode graph native checkpoints"
        if prefix == GUARDED_GRAPH_COHORT:
            title = "GB300 early receive disabled for guarded CUDA graphs on mixed contexts"
        if prefix == LENGTH_BATCH_COHORT:
            title = "GB300 vLLM decode batches grouped by context length"
        if prefix == READY_LENGTH_BATCH_COHORT:
            title = "GB300 vLLM decode batches with ready-aware fallback"
        if prefix == SHUFFLED_LENGTH_BATCH_COHORT:
            title = "GB300 vLLM decode batches with shuffled length arrivals"
        if prefix == CAPACITY_COHORT:
            title = "GB300 decode admission at 96 requests/s"
        if prefix == FIXED24_COHORT:
            title = "GB300 early receive at 24 active decode requests"
        if prefix == STREAM_COHORT:
            title = "GB300 early receive with client chunk timing"
        if prefix == DEVICE_COHORT:
            title = "GB300 early receive with decode GPU trace"
        if prefix == PASSIVE_COHORT:
            title = "GB300 early receive with passive handoff timing"
        if prefix == FORWARD_COHORT:
            title = "GB300 early receive with decode GPU forward timing"
        if prefix == OUTPUT_COHORT:
            title = "GB300 early receive with first token output timing"
        if prefix == PRIORITY_COHORT:
            title = "GB300 early receive with ready first-token priority"
        for order in ("abba", "baab"):
            kind = prefix + order
            if job := cluster_job(state, kind + ".json"):
                tracker = read(state / (kind + ".json"))
                job["collection"] = tracker.get("collection")
                if job["collection"] == "checked":
                    checked = linked_result(state, kind, job, tracker)
                    if checked.get("kind") == EARLY_RECEIVE + "order":
                        job["result"] = {key: checked[key] for key in ("qualityClear", "engagement", "signedAa", "signedContrasts")}
                        for key in ("decodeCapacity", "fixedDecodeCapacity", "deviceTiming", "passiveTiming",
                                    "shortGraphAttribution"):
                            if key in checked:
                                job["result"][key] = checked[key]
                        job["result"]["arms"] = {arm: early_receive_arm_summary(row)
                                                  for arm, row in checked["comparison"]["arms"].items()}
                        job.update(recorded_receipt(f"{kind}-{job['jobId']}.json"))
                hardware_checks.append({"title": title + " " + order.upper(), **job})
        if pair := read(state / (prefix + "pair.json")):
            summary = {key: value for key, value in pair.items() if key != "matchedInputs"}
            summary["p95ChangeMs"] = {metric: {phase: [round(value, 3) if value is not None else None for value in values]
                for phase, values in phases.items()} for metric, phases in pair["p95ChangeMs"].items()}
            name = f"{prefix}pair-{'-'.join(pair['jobs'])}.json"
            receipt = recorded_receipt(name)
            if receipt and "guardedArms" in summary.get("decodeGraph", {}):
                # Detailed per-arm observations live in the linked checked receipt.
                summary["decodeGraph"] = {key: value for key, value in summary["decodeGraph"].items()
                                          if key != "guardedArms"}
            if receipt and "shuffledArrivalTtftCrossings" in summary:
                # Keep per-offer predecessor evidence in the linked benchmark receipt.
                summary["shuffledArrivalTtftCrossings"] = {
                    order: [{key: value for key, value in contrast.items() if key != "predecessorCells"}
                            for contrast in contrasts]
                    for order, contrasts in summary["shuffledArrivalTtftCrossings"].items()
                }
            if prefix == DEVICE_COHORT:
                for order, job_id in zip(("abba", "baab"), pair["jobs"], strict=True):
                    clock = read(campaign_dashboard.RESULTS / f"{prefix}ingress-{order}-{job_id}.json")
                    timing = summary["deviceTiming"][order]
                    digests = {arm: row["rawTraceSha256"] for arm, row in timing["arms"].items()}
                    archive = campaign_dashboard.RESULTS / f"{prefix}{order}-{job_id}.json"
                    if (clock.get("kind") == "frontend-to-decode-device-timing" and clock.get("slurmJobId") == job_id
                            and clock.get("pairedOffers") == timing["pairedOffers"] and clock.get("rawTraceSha256") == digests
                            and archive.is_file() and hashlib.sha256(archive.read_bytes()).hexdigest() == clock["deviceReceiptSha256"]):
                        for arm, metrics in clock["pairedMediansMs"].items():
                            timing["pairedMediansMs"][arm] = {**timing["pairedMediansMs"][arm], **metrics}
                        timing["pairedChangeMs"] = clock["pairedChangeMs"]
                        timing["offersWithEarlierDeviceKernel"] = clock["offersWithEarlierDeviceKernel"]
            hardware_checks.append({"title": title + " replication", "state": "COMPLETED", "collection": "checked",
                                    "result": summary, **receipt})
    for prefix, title in (
        (SGLANG_GRAPH, "GB300 SGLang decode-only CUDA graphs"),
        (SGLANG_COMPACT_SERVING, "GB300 SGLang decode-only CUDA graphs with nine-slot capture"),
        (SGLANG_QWEN8B, "GB300 SGLang Qwen3-8B compact graph holdout"),
    ):
        sglang_graph_arms = {}
        for order in ("abba", "baab"):
            namespace = prefix + order
            if job := cluster_job(state, namespace + ".json"):
                tracker = read(state / (namespace + ".json"))
                job["collection"] = tracker.get("collection")
                if job["collection"] == "checked":
                    checked = linked_result(state, namespace, job, tracker)
                    if checked.get("kind") == prefix + "order":
                        arms = checked["comparison"]["arms"]
                        window_us = SGLANG_QWEN8B_WINDOW_US if prefix == SGLANG_QWEN8B else SGLANG_GRAPH_WINDOW_US
                        gpu_seconds = 4 * window_us / 1_000_000
                        job["result"] = {"arms": {key: early_receive_arm_summary({
                            **row, "qualityValidatedGoodputPerGpuSecond": row["qualityQualified"] / gpu_seconds
                            if row["qualityQualified"] is not None else None}) for key, row in arms.items()}}
                        job.update(recorded_receipt(f"{namespace}-{job['jobId']}.json"))
                        sglang_graph_arms[order] = {
                            key: {mode: sum(worker[mode] for worker in row["graphBatchesByWorker"])
                                  for mode in ("FULL", "NONE")} | {"PIECEWISE": 0} for key, row in arms.items()}
                hardware_checks.append({"title": title + " " + order.upper(), **job})
        if pair := read(state / (prefix + "pair.json")):
            if pair.get("kind") == prefix + "pair" and len(sglang_graph_arms) == 2:
                name = prefix + f"pair-{'-'.join(pair['slurmJobIds'])}.json"
                controls = pair["p95ChangeMs"]["meanItlMs"]["calibration"]
                summary = {**{key: value for key, value in pair.items() if key != "strata"},
                    "maxAbsAa": max(map(abs, pair["controlGoodputCounts"])), "decodeGraph": {
                    "arms": sglang_graph_arms,
                    "controlP95MeanItlMs": max((abs(value) for value in controls if value is not None), default=None),
                }}
                hardware_checks.append({"title": title + " replication", "state": "COMPLETED", "collection": "checked",
                                        "result": summary, **recorded_receipt(name)})
    for prefix, title in (
        (SGLANG_STEP_TRACE, "GB300 SGLang token differences by graph replay bucket"),
        (SGLANG_LOADED_STEP_TRACE, "GB300 SGLang token differences under continuous arrivals"),
        (SGLANG_PEER_REPLAY, "GB300 SGLang token differences with a controlled peer swap"),
        (SGLANG_GRAPH_PADDING, "GB300 SGLang token differences with nine vs twelve graph slots"),
    ):
        for order in ("abba", "baab"):
            namespace = prefix + order
            if job := cluster_job(state, namespace + ".json"):
                tracker = read(state / (namespace + ".json"))
                job["collection"] = tracker.get("collection")
                if job["collection"] == "checked" and linked_result(state, namespace, job, tracker):
                    job.update(recorded_receipt(f"{namespace}-{job['jobId']}.json"))
                hardware_checks.append({"title": f"{title} {order.upper()}", **job})
        if pair := read(state / (prefix + "pair.json")):
            name = prefix + f"pair-{'-'.join(pair['slurmJobIds'])}.json"
            hardware_checks.append({"title": title + " replication", "state": "COMPLETED", "collection": "checked",
                                    "result": pair, **recorded_receipt(name)})
    for ready_name, title in ((COHORT_READINESS, "GB300 vLLM decode batches with KV readiness timing"),
                              (COHORT_FIRST_TOKEN, "GB300 vLLM 1,024-token handoff and output timing")):
        ready_tracker = read(state / f"{ready_name}.json")
        if not ready_tracker:
            continue
        ready_status = read(state / f"{ready_name}-status.json")
        ready_ids = []
        for order in ("abba", "baab"):
            submitted = ready_tracker.get("runs", {}).get(order, {})
            job_id = submitted.get("jobId", "")
            if not isinstance(job_id, str) or not job_id.isascii() or not job_id.isdecimal():
                continue
            ready_ids.append(job_id)
            job = ready_status.get("jobs", {}).get(order, {})
            if job.get("jobId") != job_id:
                job = {}
            row = {"title": f"{title} {order.upper()}", "jobId": job_id,
                   "state": job.get("slurmState", "SUBMITTED"), "collection": job.get("collection", "pending"),
                   "updatedAt": job.get("updatedAt", ready_tracker.get("updatedAt"))}
            row.update(recorded_receipt(f"{ready_name}-{order}-{job_id}.json"))
            hardware_checks.append(row)
        if ready_name == COHORT_FIRST_TOKEN and not ready_ids:
            hardware_checks.append({"title": title, "state": "PREPARED", "collection": "Both GB300 orders staged · live preflight pending",
                                    **recorded_receipt("gb300-cohort-first-token-path-qualification.json")})
        if ready_status.get("collection") == "checked" and len(ready_ids) == 2:
            pair_id = "-".join(ready_ids)
            path = state / ready_name / "paired" / pair_id / "results.json"
            pair = ready_status["pair"]
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == pair.get("evidenceSha256"):
                summary = {key: value for key, value in pair.items() if key != "evidence"}
                summary.update(kind="gb300-cohort-readiness-observation-pair", probeStatus=pair["status"],
                               status="checked_device_diagnostic" if pair["status"] == "checked_observation" else "inconclusive")
                hardware_checks.append({"title": title + " replication", "state": "COMPLETED", "collection": "checked",
                                        "result": summary, **recorded_receipt(f"{ready_name}-pair-{pair_id}.json")})
    cohort_wait_receipt = "gb300-cohort-wait-headroom-4095206-4095210.json"
    cohort_wait = read(campaign_dashboard.RESULTS / cohort_wait_receipt)
    if cohort_wait.get("leanVerdict", {}).get("status") == "accepted" and cohort_wait.get("independentRescoreMatched"):
        arms = cohort_wait["leanVerdict"]["details"]["arms"]
        advances = [arm["everyOpposingWait"]["goodput"] - arm["observed"]["goodput"] for arm in arms]
        tail_offers = cohort_wait["sameShapeTimings"]["overTtftTarget"]["offers"]
        hardware_checks.append({"title": "GB300 vLLM payoff from eliminating cohort waits",
                                "status": (f"Optimistic replay recovers {min(advances)}–{max(advances)} offers per start · "
                                           f"only {sum(x > cohort_wait['stockGoodputVariation'] for x in advances)} of {len(arms)} "
                                           f"clear stock variation · {tail_offers} long prompts still miss first-token target"),
                                "state": "CHECKED", "collection": "Archived instrumented runs · modeled bound only",
                                **recorded_receipt(cohort_wait_receipt)})
    for namespace, title in (
        (QWEN8B_REFERENCE, "GB300 Qwen3-8B stock output qualification"),
        (QWEN8B_MIXED_REFERENCE, "GB300 Qwen3-8B mixed-context eager output qualification"),
    ):
        job = cluster_job(state, namespace + ".json")
        if not job:
            continue
        tracker = read(state / (namespace + ".json"))
        job["collection"] = tracker.get("collection")
        if job["collection"] == "checked":
            checked = linked_result(state, namespace, job, tracker)
            mixed = namespace == QWEN8B_MIXED_REFERENCE
            if checked.get("kind") == QWEN8B_REFERENCE and checked.get("decodeGraphMixedWorkload", False) is mixed:
                job["result"] = {key: checked[key] for key in ("model", "status", "referenceOffers", "completedByArm",
                                                              "isolatedByArm", "mismatchedOfferIds")}
                if mixed:
                    job["result"]["eagerContextTokens"] = checked["eagerContextTokens"]
                    job.update(recorded_receipt(f"{namespace}-{job['jobId']}.json"))
        hardware_checks.append({"title": title, **job})
    if job := cluster_job(state, TRT_STOCK_REFERENCE + ".json"):
        tracker = read(state / (TRT_STOCK_REFERENCE + ".json"))
        if tracker.get("collection") == "checked":
            path = state / TRT_STOCK_REFERENCE / job["jobId"] / "results.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if receipt.get("kind") == TRT_STOCK_REFERENCE and receipt.get("slurmJobId") == job["jobId"]:
                    phases = receipt["phases"]
                    job["result"] = {
                        "status": receipt["status"], "loadedCompleted": sum(phase["completed"] for phase in phases.values()),
                        "loadedTokenMismatches": sum(phase["completionTokenMismatches"] for phase in phases.values()),
                        "isolatedChecksExact": receipt["isolatedChecksExact"],
                        "reproducedAlternativeVectors": len(receipt["reproducedAlternatives"]),
                    }
        hardware_checks.append({"title": "GB300 TensorRT-LLM stock reference stability", **job})
    for job, directory, title in (
        (sglang_loaded, SGLANG_RESULTS, "GB300 SGLang 72 requests/s"),
        (sglang_reverse, SGLANG_REVERSE_RESULTS, "GB300 SGLang 72 requests/s, reverse order"),
    ):
        if not job:
            continue
        hardware_checks.append({"title": title, **job})
        path = state / directory / job["jobId"] / "checked/results.json"
        if result := checked_scheduling(state, job, path):
            result["runtime"] = {arm: {key: row[key] for key in ("advertisedBatchTokens", "peakSampledPending")}
                                 for arm, row in result["runtime"].items()}
            job["result"] = result
    rubin_context = cluster_job(state, RUBIN_TRACKER)
    if rubin_context:
        rubin_tracker = read(state / RUBIN_TRACKER)
        cluster = {"rhea": "Rhea", "hecate": "Hecate"}.get(rubin_tracker.get("cluster"), "Rubin")
        title = f"{cluster} one-tray long-context qualification"
        status = f"Slurm {rubin_context['state'].lower()} · 983,040-token prompt and a separate c16 window"
        receipt = read(state / RUBIN_RESULTS / rubin_context["jobId"] / "checked/results.json")
        if (rubin_context["state"] == "COMPLETED" and receipt.get("kind") == RUBIN_RESULTS
                and receipt.get("slurmJobId") == rubin_context["jobId"] and receipt.get("verified") is True):
            rubin_context["result"] = receipt
            status = (f"Verified · {receipt['nearLimitPromptTokens']:,} prompt tokens "
                      f"and {receipt['completedConcurrentRequests']} concurrent completions")
        elif rubin_tracker.get("collection") == "check_failed":
            status = "Completed allocation · serving evidence check failed"
        hardware_checks.append({"title": title, **rubin_context})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": rubin_context["jobId"],
        }]}
    rubin_budget = cluster_job(state, RUBIN_BUDGET_TRACKER)
    if rubin_budget:
        title = "Rhea fixed-workload batch budget comparison"
        tracker = read(state / RUBIN_BUDGET_TRACKER)
        status = f"Slurm {rubin_budget['state'].lower()} · 8,192 vs. 16,384 batched tokens"
        if rubin_budget["state"] == "PREEMPTED" and rubin_budget["jobId"] == "253479":
            partial = read(campaign_loop.ROOT / "experiments/results/vera-rubin-batch-budget-253479-partial.json")
            if partial.get("kind") == "vera-rubin-batch-budget-preemption" and partial.get("slurmJobId") == rubin_budget["jobId"]:
                keys = ("capturedArms", "expectedArms", "visibleOutputMatches", "visibleOutputsCompared", "performanceVerdict")
                rubin_budget["partial"] = {key: partial[key] for key in keys}
                status = (f"Preempted after {partial['capturedArms']} of {partial['expectedArms']} arms · "
                          f"{partial['visibleOutputMatches']} of {partial['visibleOutputsCompared']} visible outputs matched · "
                          "scheduler-counter check inconclusive")
        path = state / RUBIN_BUDGET_RESULTS / rubin_budget["jobId"] / "checked/results.json"
        if tracker.get("collection") in {"checked", "checked_not_engaged"} and path.is_file():
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if receipt.get("slurmJobId") == rubin_budget["jobId"]:
                    flags = ("stepEngagementPassed", "visibleOutputsMatched", "reportedKvCapacityMatched")
                    metrics = ("budget", "kvTokenSlotsReported", "nearLimitFirstTextMs", "concurrentFirstTextMedianMs",
                               "concurrentFirstTextMaxMs", "concurrentElapsedMs")
                    rubin_budget["result"] = {key: receipt[key] for key in flags}
                    rubin_budget["result"]["arms"] = [
                        {key: arm[key] for key in metrics} | {
                            scope: {"stepsAbove8192": arm[scope]["stepsAbove8192"]}
                            for scope in ("isolated", "concurrent")
                        }
                        for arm in receipt["arms"]
                    ]
                    if not receipt["stepEngagementPassed"]:
                        status = "Checked · the experiment did not verify larger engine steps"
                    elif not all(receipt[key] for key in flags):
                        status = "Larger engine steps checked · output or KV capacity differed"
                    else:
                        status = "Checked · larger engine steps and matched visible outputs and KV capacity"
        hardware_checks.append({"title": title, **rubin_budget})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": rubin_budget["jobId"],
        }]}
    if agentx_prep := cluster_job(state, RUBIN_AGENTX_TRACKER):
        title = "Hecate offline ARM64 AgentX preparation"
        tracker = read(state / RUBIN_AGENTX_TRACKER)
        status = f"Slurm {agentx_prep['state'].lower()} · CPU-only input and runtime validation"
        if tracker.get("collection") == "checked":
            path = state / RUBIN_AGENTX_PREP / agentx_prep["jobId"] / "checked/results.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if (receipt.get("kind") == RUBIN_AGENTX_PREP and receipt.get("slurmJobId") == agentx_prep["jobId"]
                        and receipt.get("traceCount") == 393):
                    status = f"Checked · validated all 393 official traces with AgentX {receipt['agentxVersion']} on ARM64"
                    agentx_prep["result"] = {key: receipt[key] for key in ("traceCount", "agentxVersion", "crickWheelSha256")}
        elif tracker.get("collection") == "check_failed":
            status = "Completed allocation · AgentX input or runtime verification failed"
        hardware_checks.append({"title": title, **agentx_prep})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": agentx_prep["jobId"],
        }]}
    if agentx_serving := cluster_job(state, RUBIN_AGENTX_SERVING_TRACKER):
        title = "Hecate 60-second AgentX serving qualification"
        tracker = read(state / RUBIN_AGENTX_SERVING_TRACKER)
        status = f"Slurm {agentx_serving['state'].lower()} · native replay and natural-output smoke"
        if tracker.get("collection") in {"checked", "gate_failed"}:
            path = state / RUBIN_AGENTX_SERVING / agentx_serving["jobId"] / "checked/results.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if (receipt.get("kind") == "vera-rubin-agentx-serving-qualification"
                        and receipt.get("slurmJobId") == agentx_serving["jobId"] and receipt.get("submissionValid") is False):
                    status = "Checked · replay and quality smoke passed" if receipt["verified"] else "Checked · qualification gate failed"
                    agentx_serving["result"] = {key: receipt[key] for key in ("verified", "submissionValid", "replay", "qualitySmoke")}
        elif tracker.get("collection") == "check_failed":
            status = "Completed allocation · AgentX serving evidence failed verification"
        elif tracker.get("collection") == "job_failed":
            name = f"vera-rubin-agentx-qualification-{agentx_serving['jobId']}.json"
            receipt = read(campaign_dashboard.RESULTS / name)
            if (receipt.get("kind") == "vera-rubin-agentx-qualification-postmortem"
                    and receipt.get("slurmJobId") == agentx_serving["jobId"]
                    and receipt.get("inputManifestSha256") == tracker.get("inputsSha256")
                    and receipt.get("protocolSha256") == tracker.get("protocolSha256")
                    and receipt.get("qualification") == "quality_gate_failed"):
                quality, replay = receipt["qualitySmoke"], receipt["nativeReplay"]
                status = (f"{replay['measuredRequests']} measured requests · GSM8K {quality['gsm8kCorrect']}/"
                          f"{quality['gsm8kTotal']} with {quality['gsm8kRequired']} required · qualification failed")
                agentx_serving.update(result={"qualification": receipt["qualification"], "qualitySmoke": quality,
                                              "nativeReplay": replay}, **recorded_receipt(name))
        hardware_checks.append({"title": title, **agentx_serving})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": agentx_serving["jobId"],
        }]}
    if job := cluster_job(state, "vera-rubin-agentx-qualification-v2.json"):
        title = "Hecate AgentX baseline qualification with a 4,096-token quality cap"
        tracker = read(state / "vera-rubin-agentx-qualification-v2.json")
        status = f"Slurm {job['state'].lower()} · fixed GSM8K and authored prompts"
        if tracker.get("collection") in {"checked", "gate_failed"}:
            name = f"vera-rubin-agentx-qualification-v2-{job['jobId']}.json"
            path = campaign_dashboard.RESULTS / name
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == tracker.get("resultSha256"):
                receipt = read(path)
                if (receipt.get("kind") == "vera-rubin-agentx-serving-qualification"
                        and receipt.get("slurmJobId") == job["jobId"]
                        and receipt.get("protocolSha256") == tracker.get("protocolSha256")
                        and receipt.get("submissionValid") is False):
                    quality, replay = receipt["qualitySmoke"], receipt["replay"]
                    outcome = "qualification passed" if receipt["verified"] else "qualification gate failed"
                    status = (f"Checked · GSM8K {quality['gsm8kCorrect']}/{quality['gsm8kTotal']} · "
                              f"{replay['requests']} measured requests · {outcome}")
                    job.update(result={"qualitySmoke": quality, "replay": replay, "verified": receipt["verified"]},
                               **recorded_receipt(name))
                    audit_name = f"vera-rubin-agentx-replay-audit-{job['jobId']}.json"
                    audit = read(campaign_dashboard.RESULTS / audit_name)
                    if (audit.get("kind") == "vera-rubin-agentx-qualification-replay-audit"
                            and audit.get("slurmJobId") == job["jobId"]
                            and audit.get("checkedReceiptSha256") == tracker["resultSha256"]
                            and audit.get("nativeRecordsSha256") == replay["nativeRecordsSha256"]):
                        measured = audit["phaseUsage"]["profiling"]
                        status += (f" · {measured['cachedPromptTokens']:,}/{measured['promptTokens']:,} prompt tokens cached"
                                   f" · {measured['reasoningTokens']:,}/{measured['completionTokens']:,} completion tokens reported as reasoning")
                        job["result"]["replayAudit"] = {"phaseUsage": audit["phaseUsage"],
                                                        **recorded_receipt(audit_name)}
        hardware_checks.append({"title": title, "collection": tracker.get("collection"), **job})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": job["jobId"],
        }]}
    normal_guard_receipt = "deepseek-v41-one-turn-affinity-normal-path.json"
    normal_guard = read(campaign_dashboard.RESULTS / normal_guard_receipt).get("leanVerdict", {})
    if normal_guard.get("status") == "accepted":
        details = normal_guard["details"]
        hardware_checks.append({"title": "DeepSeek one-turn affinity dispatch on native CPU router",
                                "status": f"Lean checked {details['checkedReplayCases']} requests · "
                                          f"{details['committedMoves']} authorized move completed · "
                                          f"{details['rejectedWrongRank']} wrong-rank send stopped before output · "
                                          f"{details['liveBookings']} bookings left",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(normal_guard_receipt)})
    wheel_rehearsal_receipt = "deepseek-v41-affinity-wheel-rehearsal.json"
    wheel_rehearsal = read(campaign_dashboard.RESULTS / wheel_rehearsal_receipt).get("leanVerdict", {})
    if wheel_rehearsal.get("status") == "accepted":
        hardware_checks.append({"title": "DeepSeek wheel readback on x86 CPU Mocker",
                                "status": "Stock and profile modes served · mismatched stack rejected · ARM64 build staged",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(wheel_rehearsal_receipt)})
    fenced_transport_http = "deepseek-v41-affinity-transport-fence-http-cpu.json"
    tail_receipt = "deepseek-affinity-tail-qualification.json"
    tail = read(campaign_dashboard.RESULTS / tail_receipt)
    sparse = tail.get("singleEligibleMove", {}).get("verdict", {})
    dense = tail.get("twoEligibleMoves", {}).get("verdict", {})
    if (sparse.get("reason") == dense.get("reason") == "affinity_tail_screen_checked"
            and sparse.get("details", {}).get("optimisticHeadroomExceedsAa") is False
            and dense.get("details", {}).get("optimisticHeadroomExceedsAa") is True):
        hardware_checks.append({"title": "DeepSeek stock-tail routing screen",
                                "status": ("Lean checked the whole-run p90 screen and retained missing first tokens · "
                                           "controlled fixtures · c128 serving measurement pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(tail_receipt)})
    native_tail_name = "deepseek-affinity-native-tail-qualification.json"
    native_tail = read(campaign_dashboard.RESULTS / native_tail_name)
    if (native_tail.get("kind") == "deepseek-affinity-native-tail-qualification"
            and native_tail.get("stockJoin", {}).get("qualified") and len(native_tail.get("warmCases", [])) == 2
            and all(case["leanVerdict"]["reason"] == "affinity_native_tail_screen_checked"
                    for case in native_tail["warmCases"])):
        hardware_checks.append({"title": "DeepSeek native queue evidence for stock-tail screening",
                                "status": "CPU vLLM enqueue, cache reuse and first issue joined to the same booking · "
                                          "two warm captures checked · c128 serving capture pending" + (
                                              " · stock observer source packet sealed"
                                              if native_tail.get("stockObserverSourcePacket", {}).get("state") ==
                                              "local_source_packet_verified" else ""),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(native_tail_name)})
    peer_gate_name = "deepseek-affinity-peer-receipt-and-post-issue-control.json"
    peer_gate = read(campaign_dashboard.RESULTS / peer_gate_name)
    if (peer_gate.get("kind") == "deepseek-affinity-peer-receipt-and-post-issue-control"
            and len(peer_gate.get("fixedArms", {})) == 2
            and all(row["details"]["optimisticHeadroomNs"] == 0 for row in peer_gate["fixedArms"].values())):
        hardware_checks.append({"title": "DeepSeek routing replay with peer and first-token controls",
                                "status": "Two modeled client cohorts · missing peer evidence earns zero queue credit · post-issue delay erases modeled gain",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(peer_gate_name)})
    observer_receipt = "deepseek-affinity-stock-observer.json"
    observer = read(campaign_dashboard.RESULTS / observer_receipt)
    if (observer.get("leanVerdict", {}).get("reason") == "affinity_stock_observations_checked"
            and observer.get("ordinaryStockRouteStayedHome")):
        hardware_checks.append({"title": "DeepSeek stock router cache and load observer",
                                "status": ("Native CPU fixture checked by Lean · stock route and bookings preserved · "
                                           "warm peer and busy peer distinguished · GPU capture pending"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(observer_receipt)})
    http_affinity_receipts = (fenced_transport_http, "deepseek-v41-affinity-home-recovery-http-cpu.json",
                              "deepseek-v41-affinity-http-fenced-cpu.json",
                              "deepseek-v41-affinity-http-cpu.json")
    http_affinity_receipt = next((name for name in http_affinity_receipts
                                  if (campaign_dashboard.RESULTS / name).is_file()), http_affinity_receipts[-1])
    http_affinity = read(campaign_dashboard.RESULTS / http_affinity_receipt)
    http_verdict = http_affinity.get("leanVerdict", {})
    if http_verdict.get("status") == "accepted" and http_verdict.get("details", {}).get("positiveInBothOrders"):
        arms = [arm for order in http_affinity["receipt"]["orders"] for arm in order[2:]]
        stock_ms, profiled_ms = (median(arm["firstTokenNs"] for arm in arms if arm["mode"] == mode) / 1e6
                                 for mode in ("A", "B"))
        title = ("DeepSeek queue-checked routing over HTTP on x86 CPU Mocker" if http_affinity_receipt != http_affinity_receipts[-1]
                 else "DeepSeek routing candidate over HTTP on x86 CPU Mocker")
        hardware_checks.append({"title": title,
                                "status": (f"Synthetic returning turn · median first token {stock_ms:,.1f} → "
                                           f"{profiled_ms:,.1f} ms · 4 matched pairs · session binding preserved"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(http_affinity_receipt)})
    calibration_rehearsal_receipt = "deepseek-v41-affinity-calibration-readiness.json"
    calibration_rehearsal = read(campaign_dashboard.RESULTS / calibration_rehearsal_receipt).get("rehearsal", {})
    if calibration_rehearsal.get("status") == "accepted":
        hardware_checks.append({"title": "DeepSeek affinity calibration rehearsal with synthetic inputs",
                                "status": f"Lean checked {calibration_rehearsal['heldOutPairs']} held-out fixture pairs · "
                                          f"{calibration_rehearsal['alteredReceiptsRejected']} invalid receipts rejected · GPU calibration awaits quality",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(calibration_rehearsal_receipt)})
    live_affinity_receipt = "deepseek-v41-live-retained-affinity.json"
    live_affinity = read(campaign_dashboard.RESULTS / live_affinity_receipt).get("leanVerdict", {})
    if live_affinity.get("status") == "accepted":
        details = live_affinity["details"]
        hardware_checks.append({"title": "DeepSeek opt-in affinity under native CPU router load",
                                "status": f"Lean checked {details['checkedTurns']} turns · "
                                          f"{details['peerTurns']} retained peer route · late eviction stopped before send",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(live_affinity_receipt)})
    load_fence_receipt = "deepseek-v41-affinity-dispatch-load.json"
    load_fence = read(campaign_dashboard.RESULTS / load_fence_receipt).get("leanVerdict", {})
    if load_fence.get("reason") == "dispatch_load_fence_rejects_changed_loads" and load_fence.get("status") == "accepted":
        hardware_checks.append({"title": "DeepSeek affinity dispatch after a queue change on native CPU router",
                                "status": "Home cleared or peer took another booking · stale peer sends 4 → 0 · binding preserved",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(load_fence_receipt)})
    home_recovery_receipt = "deepseek-v41-affinity-home-recovery.json"
    home_recovery = read(campaign_dashboard.RESULTS / home_recovery_receipt).get("leanVerdict", {})
    if home_recovery.get("reason") == "stale_affinity_turn_recovers_at_home_once" and home_recovery.get("status") == "accepted":
        recovery = home_recovery["details"]
        hardware_checks.append({"title": "DeepSeek stale affinity recovery on native CPU router",
                                "status": (f"{recovery['recoveredRequests']} turns served once at home · "
                                           f"{recovery['cancelledWithoutDispatch']} cancelled without a send · no retained bookings"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(home_recovery_receipt)})
    transport_boundary_receipt = "deepseek-v41-affinity-transport-boundary.json"
    transport_source = read(campaign_dashboard.RESULTS / transport_boundary_receipt)
    transport_boundary = transport_source.get("leanVerdict", {})
    if (transport_boundary.get("reason") == "stale_affinity_peer_send_reproduced_after_response_association"
            and transport_boundary.get("status") == "accepted"):
        details = transport_boundary["details"]
        transport_fence_receipt = "deepseek-v41-affinity-transport-fence.json"
        transport_fence = read(campaign_dashboard.RESULTS / transport_fence_receipt)
        candidate = transport_fence.get("leanVerdict", {})
        if (candidate.get("status") == "accepted"
                and candidate.get("reason") == "late_affinity_home_dispatch_reproduced_after_response_association"
                and transport_fence.get("baseSourceManifestSha256") == transport_source["baseSourceManifestSha256"]
                and candidate["details"]["freshStarts"] == details["freshStarts"]):
            status = (f"Stale peer sends {details['stalePeerSends']} → 0 in matched local runs · "
                      f"{candidate['details']['homeSendsAfterLateDrain']} turns sent once to home · "
                      "live GPU comparison pending")
            if (http_affinity_receipt == fenced_transport_http
                    and http_verdict.get("status") == "accepted"
                    and http_verdict.get("details", {}).get("positiveInBothOrders")
                    and http_affinity.get("candidatePatchSha256") == transport_fence["candidatePatchSha256"]):
                status += f" · CPU Mocker median first token {stock_ms:,.1f} → {profiled_ms:,.1f} ms under scripted load"
            evidence = transport_fence_receipt
            tcp_receipt = "deepseek-v41-affinity-transport-tcp-delivery.json"
            tcp = read(campaign_dashboard.RESULTS / tcp_receipt)
            tcp_verdict = tcp.get("leanVerdict", {})
            if (tcp_verdict.get("reason") == "late_affinity_home_delivery_checked_on_shared_tcp"
                    and tcp_verdict.get("status") == "accepted"
                    and tcp.get("candidatePatchSha256") == transport_fence["candidatePatchSha256"]
                    and "actualPeerPathWithHomeMetadata" in tcp.get("rejectedControls", [])):
                status += " · native TCP confirmed the receiving handler and rejected the peer-path control"
                evidence = tcp_receipt
                ancestry_receipt = "deepseek-v41-affinity-booking-ancestry.json"
                ancestry = read(campaign_dashboard.RESULTS / ancestry_receipt)
                ancestry_verdict = ancestry.get("leanVerdict", {})
                declined = ancestry.get("nativeDeclinedParentControl", {}).get("leanVerdict", {})
                if (ancestry_verdict.get("status") == "accepted"
                        and ancestry_verdict.get("reason") == "late_affinity_replacement_booking_checked_on_shared_tcp"
                        and ancestry.get("candidatePatchSha256") == transport_fence["candidatePatchSha256"]
                        and declined.get("reason") == "affinity_replacement_booking_ancestry_mismatch"):
                    status += " · Lean checked the live home booking at TCP queue and worker entry"
                    evidence = ancestry_receipt
                    engine_receipt = "deepseek-v41-affinity-engine-bridge.json"
                    engine = read(campaign_dashboard.RESULTS / engine_receipt)
                    runs = engine.get("runs", [])
                    if (engine.get("kind") == "affinity-engine-bridge-qualification"
                            and engine.get("dynamoSourceRevision") == ancestry.get("dynamoSourceRevision")
                            and [(row.get("case"), row.get("leanVerdict", {}).get("status")) for row in runs]
                            == [("replacementParent", "accepted"), ("staleParent", "rejected"),
                                ("staleParent", "rejected"), ("replacementParent", "accepted")]
                            and all(row.get("outputTokens") == runs[0].get("outputTokens") for row in runs)):
                        status += " · native CPU vLLM queued and issued both valid bookings · two stale parents rejected with identical tokens"
                        evidence = engine_receipt
                        pressure_receipt = "deepseek-v41-affinity-engine-peer-pressure.json"
                        pressure = read(campaign_dashboard.RESULTS / pressure_receipt)
                        pressure_runs = pressure.get("runs", [])
                        stable, busy = ("stable-peer", "peer"), ("late-peer-busy", "home")
                        if (pressure.get("kind") == "affinity-engine-peer-pressure-qualification"
                                and pressure.get("dynamoSourceRevision") == engine.get("dynamoSourceRevision")
                                and [(row.get("case"), row.get("leanVerdict", {}).get("details", {}).get("selectedRole"))
                                     for row in pressure_runs] == [stable, busy, busy, stable]
                                and all(row.get("leanVerdict", {}).get("status") == "accepted" for row in pressure_runs)):
                            status += " · a peer that took another booking before send recovered once at home in both CPU runs"
                            evidence = pressure_receipt
        else:
            status = (f"{details['stalePeerSends']} stale peer sends in {details['freshStarts']} native fixture starts "
                      "· home became idle after stream association · live frequency unknown")
            evidence = transport_boundary_receipt
        hardware_checks.append({"title": "DeepSeek late affinity dispatch race",
                                "status": status, "state": "COMPLETED", "collection": "checked",
                                **recorded_receipt(evidence)})
    prefix_receipt = "deepseek-v41-affinity-engine-prefix.json"
    prefix = read(campaign_dashboard.RESULTS / prefix_receipt)
    prefix_runs = prefix.get("runs", [])
    if (prefix.get("kind") == "affinity-engine-prefix-qualification"
            and [(row.get("case"), row.get("leanVerdict", {}).get("status")) for row in prefix_runs] == [
                ("stable-peer", "accepted"), ("late-peer-busy", "accepted"), ("stale-peer-cache", "rejected"),
                ("stale-peer-cache", "rejected"), ("late-peer-busy", "accepted"), ("stable-peer", "accepted")]
            and [row.get("cachedOutputTokens") for row in prefix_runs] == [32, 32, 0, 0, 32, 32]):
        detail = ("Stable peers and fallback homes reused 32 of 33 prompt tokens in independent CPU vLLM workers · "
                  "two withheld peer-clear events forced full prefill with identical outputs")
        race = next((row for row in hardware_checks if row.get("title") == "DeepSeek late affinity dispatch race"), None)
        if race is not None:
            race["status"] += " · " + detail
            race.update(recorded_receipt(prefix_receipt))
        hardware_checks.append({"title": "DeepSeek affinity prefix reuse on two native CPU vLLM workers",
                                "status": detail,
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(prefix_receipt)})
    clear_receipt = "deepseek-v41-affinity-engine-cache-clear.json"
    cache_clear = read(campaign_dashboard.RESULTS / clear_receipt)
    clear_runs = cache_clear.get("runs", [])
    if (cache_clear.get("kind") == "affinity-engine-cache-clear-qualification"
            and [(row.get("case"), row.get("leanVerdict", {}).get("status"), row.get("cachedOutputTokens"))
                 for row in clear_runs] == [("withheld-peer-clear", "rejected", 0), ("applied-peer-clear", "accepted", 32),
                                           ("applied-peer-clear", "accepted", 32), ("withheld-peer-clear", "rejected", 0)]):
        detail = ("Both delivered peer clears sent the request once to warm home and reused 32 tokens · "
                  "both withheld clears sent to the cold peer and issued all 33 · fixed CPU replay load and identical outputs")
        race = next((row for row in hardware_checks if row.get("title") == "DeepSeek late affinity dispatch race"), None)
        if race is not None:
            race["status"] = "Native TCP checked late-drain recovery and booking ownership · " + detail
            race.update(recorded_receipt(clear_receipt))
        hardware_checks.append({"title": "DeepSeek peer cache clear at the send boundary", "status": detail,
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(clear_receipt)})
    reset_wire_name = "deepseek-v41-affinity-native-reset-wire.json"
    reset_wire = read(campaign_dashboard.RESULTS / reset_wire_name)
    wire_trials = reset_wire.get("trials", [])
    if (reset_wire.get("kind") == "affinity-native-reset-wire-qualification" and len(wire_trials) == 2
            and all(trial.get("leanVerdict", {}).get("status") == "accepted" for trial in wire_trials)):
        details = [trial["leanVerdict"]["details"] for trial in wire_trials]
        observed_ms = [ns / 1e6 for trial in details for ns in trial["flushObservedNs"]]
        stale_ms = min(trial["stockStaleForAtLeastNs"] for trial in details) / 1e6
        detail = (f"Native CPU vLLM left the router cache match stale for at least {stale_ms:.0f} ms while idle · "
                  f"flushing through the real publisher and router cleared it in {min(observed_ms):.1f}–"
                  f"{max(observed_ms):.1f} ms in four checked comparisons")
        race = next((row for row in hardware_checks if row.get("title") == "DeepSeek late affinity dispatch race"), None)
        if race is not None:
            race["status"] += " · " + detail
            race.update(recorded_receipt(reset_wire_name))
        hardware_checks.append({"title": "Idle vLLM prefix reset through the native Dynamo event path", "status": detail,
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(reset_wire_name)})
    reset_scheduler_name = "deepseek-v41-affinity-native-reset-scheduler.json"
    reset_scheduler = read(campaign_dashboard.RESULTS / reset_scheduler_name)
    reset_verdict = reset_scheduler.get("leanVerdict", {})
    if (reset_scheduler.get("kind") == "affinity-native-reset-scheduler-qualification"
            and reset_verdict.get("status") == "accepted"
            and reset_verdict.get("details", {}).get("schedulerContractCases") == 10):
        details = reset_verdict["details"]
        observed = [ns / 1e6 for ns in details["flushObservedNs"]]
        detail = (f"Isolated vLLM scheduler patch cleared stale router matches in {min(observed):.1f}–"
                  f"{max(observed):.1f} ms · stock retained the match for at least "
                  f"{details['stockStaleForAtLeastNs'] / 1e6:.0f} ms · CPU source crossover and 10 Lean-checked reset cases")
        race = next((row for row in hardware_checks if row.get("title") == "DeepSeek late affinity dispatch race"), None)
        if race is not None:
            race["status"] += " · " + detail
            race.update(recorded_receipt(reset_scheduler_name))
        hardware_checks.append({"title": "Idle vLLM prefix clear from the scheduler source", "status": detail,
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(reset_scheduler_name)})
    reset_port_name = "deepseek-v41-rubin-reset-source-port.json"
    reset_port = read(campaign_dashboard.RESULTS / reset_port_name)
    if (reset_port.get("kind") == "rubin-vllm-idle-reset-source-port" and reset_port.get("status") == "passed"
            and len(reset_port.get("checks", {})) == 10 and all(reset_port["checks"].values())
            and len(reset_port.get("stagedManifestSha256", "")) == 64):
        detail = "Both scheduler mounts staged and checksummed on Rhea for the verified Rubin image · source checks passed"
        race = next((row for row in hardware_checks if row.get("title") == "DeepSeek late affinity dispatch race"), None)
        if race is not None:
            race["status"] += " · " + detail
        hardware_checks.append({"title": "Rubin staging for idle vLLM prefix reset", "status": detail,
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(reset_port_name)})
    home_tracking_receipt = "deepseek-v41-affinity-home-tracker.json"
    home_tracking = read(campaign_dashboard.RESULTS / home_tracking_receipt).get("leanVerdict", {})
    if home_tracking.get("reason") == "home_recovery_reports_the_worker_that_served" and home_tracking.get("status") == "accepted":
        tracking = home_tracking["details"]
        hardware_checks.append({"title": "DeepSeek recovered worker attribution on native CPU router",
                                "status": (f"{tracking['correctedWorkerReports']} worker reports match the backend · "
                                           f"{tracking['cancelledWithoutWorkerReport']} cancelled without a worker report"),
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(home_tracking_receipt)})
    residency_fence_receipt = "deepseek-v41-primary-residency-fence.json"
    residency_fence = read(campaign_dashboard.RESULTS / residency_fence_receipt).get("leanVerdict", {})
    if residency_fence.get("status") == "accepted":
        rejected_snapshots = residency_fence["details"]["staleSnapshotsRejected"]
        hardware_checks.append({"title": "DeepSeek physical KV residency fence on native CPU routers",
                                "status": f"Lean checked both local indexers · {rejected_snapshots} stale snapshots rejected",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(residency_fence_receipt)})
    observation_receipt = "deepseek-v41-live-route-pair-observation.json"
    observation = read(campaign_dashboard.RESULTS / observation_receipt).get("leanVerdict", {})
    if observation.get("status") == "accepted":
        checked_controls = observation["details"]["checkedControls"]
        hardware_checks.append({"title": "DeepSeek load and KV observation on native CPU router",
                                "status": f"Lean checked {checked_controls} controls · settled residency fence · read-only fixture",
                                "state": "COMPLETED", "collection": "checked", **recorded_receipt(observation_receipt)})
    pressure_audit = read(campaign_dashboard.RESULTS / "deepseek-v41-frontend-pressure-cpu-mocker.json")
    pressure_verdict = pressure_audit.get("leanVerdict", {})
    wire_control = read(campaign_dashboard.RESULTS / "deepseek-v41-event-wire-cpu-mocker.json")
    for tracker_name, title, scope in (
        ("deepseek-v41-routing.json", "GB300 DeepSeek V4.1 Flash routing qualification", "two TP2 workers and hard-affinity checks"),
        ("deepseek-v41-1017-crossover.json", "GB300 DeepSeek V4.1 Flash 1017 affinity crossover", "two TP2 workers with bound and unbound turns"),
        ("deepseek-v41-1017-event-residency.json", "GB300 DeepSeek V4.1 Flash 1017 KV event audit", "event index versus pinned worker cache reuse"),
        ("deepseek-v41-1017-event-wire.json", "GB300 DeepSeek V4.1 Flash 1017 KV wire capture", "raw vLLM frames, Dynamo relay counters and router overlap"),
        ("deepseek-v41-1017-event-ipc.json", "GB300 DeepSeek V4.1 Flash 1017 private KV event socket", "vLLM IPC listener, raw store events and router-to-engine residency"),
        ("deepseek-v41-1017-native-pressure.json", "GB300 DeepSeek V4.1 Flash 1017 load calibration", "alternating pinned load and native vLLM counters"),
        ("deepseek-v41-1017-same-worker-quality.json", "GB300 DeepSeek V4.1 Flash 1017 quality controls", "same-worker cold and warm output repeats with default and fixed seeds"),
        ("deepseek-v41-1017-dspark-crossover.json", "GB300 DeepSeek V4.1 Flash 1017 DSpark output crossover", "DSpark on and off across the same two physical TP2 pairs"),
        ("deepseek-v41-1017-affinity-calibration.json", "GB300 DeepSeek V4.1 Flash 1017 affinity calibration",
         "independent first-token training and holdout probes on both TP2 pairs"),
        ("deepseek-v41-1017-affinity-wheel-build.json", "DeepSeek V4.1 Flash 1017 ARM64 wheel build",
         "compile and check startup in the pinned GB300 image"),
    ):
        job = cluster_job(state, tracker_name)
        if not job:
            continue
        tracker = read(state / tracker_name)
        ipc_capture = tracker_name == "deepseek-v41-1017-event-ipc.json"
        wire_capture = ipc_capture or tracker_name == "deepseek-v41-1017-event-wire.json"
        residency = tracker_name == "deepseek-v41-1017-event-residency.json" or wire_capture
        native_pressure = tracker_name == "deepseek-v41-1017-native-pressure.json"
        native_quality = tracker_name == "deepseek-v41-1017-same-worker-quality.json"
        draft_crossover = tracker_name == "deepseek-v41-1017-dspark-crossover.json"
        affinity_calibration = tracker_name == "deepseek-v41-1017-affinity-calibration.json"
        affinity_wheel_build = tracker_name == "deepseek-v41-1017-affinity-wheel-build.json"
        status = f"Slurm {job['state'].lower()} · {scope}"
        if job["state"] == "PENDING" and tracker.get("reason") == "Priority":
            status = f"Waiting for Slurm priority · {scope}"
        if tracker.get("collection") == "checked" and tracker.get("leanVerdict") == "accepted":
            if residency:
                status = (f"Lean checked · {tracker['checkedPrefixes']} isolated prefixes · "
                          f"engine reuse matched the event index in {tracker['checkedPinnedReplays']} pinned replays")
            elif native_pressure:
                status = (f"Lean checked · {tracker['checkedPressureContrasts']} isolated load contrasts · "
                          f"{tracker['matchedTimingPairs']} output- and cache-matched timing pairs")
            elif native_quality:
                status = (f"Lean checked · {tracker['checkedQualityCases']} same-worker controls · "
                          f"cold repeatable in {tracker['coldRepeatableCases']} · warm repeatable in {tracker['warmRepeatableCases']} · "
                          f"cold and warm matched in {tracker['coldWarmEqualCases']}")
                quality = read(campaign_dashboard.RESULTS / f"deepseek-v41-routing-{job['jobId']}.json")
                details = quality.get("leanVerdict", {}).get("details", {})
                if type(first_drift := details.get("sameSaltFirstTokenDifferences")) is int:
                    status += f" · first-token drift in {first_drift}/{2 * tracker['checkedQualityCases']} same-salt contrasts"
            elif draft_crossover:
                status = (f"Lean checked {tracker['matchedDraftPairs']} slot-matched cases · "
                          f"fully repeatable with DSpark in {tracker['dsparkRepeatableCases']} and without in "
                          f"{tracker['noDraftRepeatableCases']}")
            elif affinity_calibration:
                status = (f"Lean accepted bounds from {tracker['trainingPairs']} training pairs · "
                          f"{tracker['heldOutPairs']} held-out pairs matched · no serving A/B yet")
            elif affinity_wheel_build:
                status = f"Lean checked {tracker['checkedStartupCases']} ARM64 frontend startup cases"
            else:
                status = (f"Lean checked · {tracker['completedRequests']} requests finished · "
                          f"{tracker['directWorkers']} workers responded · {tracker['retainedSessions']} sessions kept their worker")
            if type(tracker.get("engagedControls")) is int:
                status += f" · {tracker['engagedControls']} unbound controls chose the other worker"
                deltas = tracker.get("coldMinusWarmFirstTokenNs", [])
                if deltas and all(type(delta) is int for delta in deltas):
                    low, high = min(deltas) / 1e6, max(deltas) / 1e6
                    status += (f" · {len(deltas)}/{tracker['engagedControls']} token-matched cache contrasts · "
                               f"cold minus warm TTFT {low:+.2f} to {high:+.2f} ms")
            job.update(recorded_receipt(f"deepseek-v41-routing-{job['jobId']}.json"))
        if tracker.get("collection") == "rejected":
            status = "Slurm completed · Lean rejected the receipt"
            receipt_name = f"deepseek-v41-routing-{job['jobId']}.json"
            job.update(recorded_receipt(receipt_name))
            if residency and tracker.get("missedWarmPrefixes", 0) > 0:
                status = (f"Lean rejected KV residency · router missed {tracker['missedWarmPrefixes']} warm prefixes · "
                          f"vLLM reported {tracker['engineWarmCachedTokens']} reused tokens per prefix")
            evidence = read(campaign_dashboard.RESULTS / receipt_name)
            diagnostics = evidence.get("residencyRecheck", {}).get("details", {})
            if (residency and diagnostics.get("missedWarmPrefixes", 0) > 0 and
                    evidence.get("kind") == "deepseek-v41-event-residency-checked"):
                status = (f"Lean rejected KV residency · router missed {diagnostics['missedWarmPrefixes']} warm prefixes · "
                          f"vLLM reported {diagnostics['engineWarmCachedTokens']} reused tokens per prefix")
        if tracker.get("collection") == "inconclusive":
            if residency:
                status = "Slurm completed · incomplete cache residency evidence"
            elif native_pressure:
                status = "Slurm completed · incomplete matched load or timing evidence"
                if contrasts := tracker.get("checkedPressureContrasts", 0):
                    status += f" · {tracker['matchedTimingPairs']}/{contrasts} load pairs matched native output and reuse"
            elif native_quality:
                status = (f"Slurm completed · {tracker.get('checkedQualityCases', 0)}/"
                          f"{tracker.get('offeredQualityCases', 8)} quality controls had cache and native token evidence")
            elif draft_crossover:
                status = (f"Slurm completed · {tracker.get('matchedDraftPairs', 0)}/8 DSpark contrasts had "
                          "matched native output and cache accounting")
                job.update(recorded_receipt(f"deepseek-v41-routing-{job['jobId']}.json"))
            else:
                status = "Slurm completed · unbound routing did not exercise the affinity contrast"
        if tracker.get("collection") == "failed":
            status = f"Slurm {job['state'].lower()} · routing qualification incomplete"
        if native_pressure and (controls := tracker.get("sameWorkerCacheControls", 0)):
            matches = tracker["sameWorkerMatchedCachePairs"]
            status += f" · {matches}/{controls} same-worker cold/warm pairs matched"
            if deltas := tracker.get("sameWorkerColdMinusWarmFirstTokenNs"):
                low, high = min(deltas) / 1e6, max(deltas) / 1e6
                status += f" · cold minus warm TTFT {low:+.2f} to {high:+.2f} ms"
            job.update(recorded_receipt(f"deepseek-v41-routing-{job['jobId']}.json"))
        if wire_capture:
            wire_stages = tracker.get("wireStageCounts", {})
            if wire_stages.get("relay_filtered_all_stores") == 4:
                status += " · relay filtered all observed stores in 4/4 seed windows"
            if wire_stages.get("relay_accepted_stores_but_index_stayed_empty") == 4:
                status += " · relay accepted stores in all 4 windows with zero indexed blocks"
            if wire_stages.get("store_seen_on_wire_without_relay_count") == 4:
                status += " · stores captured in 4/4 windows without a matching relay count"
            if wire_stages.get("incomplete_wire_capture") == 4:
                status += " · wire capture incomplete in 4/4 windows"
            if wire_stages.get("publisher_socket_not_present") == 4:
                status += " · publisher socket missing in all 4 seed windows"
        if job["state"] in {"PENDING", "RUNNING"}:
            if ipc_capture and (campaign_dashboard.RESULTS / "deepseek-v41-ipc-publisher-cpu.json").is_file():
                status += " · pinned CPU publisher reached the native relay through IPC"
            elif wire_capture and wire_control.get("status") == "passed" and wire_control.get("checkedSeeds") == 4:
                status += " · CPU Mocker wire capture matched in 4/4 controls"
            elif (residency and not wire_capture and pressure_verdict.get("status") == "accepted" and
                    pressure_verdict.get("details", {}).get("matchedTimingPairs") == 4):
                status += " · CPU Mocker frontend pressure matched in 4/4 controls"
            # The collector rewrites this time only after a successful Slurm poll.
            try:
                last_seen = datetime.fromisoformat(job.get("updatedAt") or "")
                poll_age = (datetime.now(timezone.utc) - last_seen).total_seconds()
            except (TypeError, ValueError):
                poll_age = None
            if poll_age is None or poll_age > 180:
                status = f"Last known: {job['state'].lower()} · waiting for a fresh Slurm update · {scope}"
        hardware_checks.append({"title": title, "status": status, **job})
    if job := cluster_job(state, "vera-rubin-native-output-controls.json"):
        tracker = read(state / "vera-rubin-native-output-controls.json")
        cluster = {"hecate": "Hecate", "rhea": "Rhea"}.get(tracker.get("cluster"), "Vera Rubin")
        title = f"{cluster} same-tray native output controls"
        status = f"Slurm {job['state'].lower()} · 8,192-token budget with fixed and default seeds"
        result = tracker.get("result")
        if tracker.get("collection") == "checked" and result:
            status = f"Checked · {result['checkedOffers']} offers joined to native tokens"
            if result.get("sameNativeAcrossSeeds") is False:
                status += f" · both seeds repeat and differ at token {result['firstCrossSeedDifference']}"
            job["result"] = {key: result[key] for key in ("checkedOffers", "sameNativeDifferentVisible", "bySamplingSeed",
                                                         "sameNativeAcrossSeeds", "firstCrossSeedDifference", "slurmState")
                             if key in result}
            job.update(recorded_receipt(f"vera-rubin-native-output-controls-{job['jobId']}.json"))
        hardware_checks.append({"title": title, "collection": tracker.get("collection"), **job})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": job["jobId"],
        }]}
    if job := cluster_job(state, RUBIN_FIXED_SEED + ".json"):
        tracker = read(state / (RUBIN_FIXED_SEED + ".json"))
        title = "Hecate fixed-seed scheduler issue and worker completion"
        result = tracker.get("result")
        status = f"Slurm {job['state'].lower()} · seed 42 and 8,192-token budget"
        if tracker.get("collection") in {"checked", "checked_partial"} and result:
            job["result"] = result
            status = "Checked · " + (result.get("status", "partial native control")).replace("_", " ")
            if result.get("nativeCapsClear") and result.get("exactReferenceParity"):
                scheduler = result["arms"]["on"]["scheduler"]
                status += f" · {scheduler['nonemptySteps']} positive returns, maximum {scheduler['maxIssued']:,} tokens"
                if result.get("histogramMatchesPositiveReturns") is False:
                    status += " · histogram count differs from scheduler returns"
            job.update(recorded_receipt(f"{RUBIN_FIXED_SEED}-{job['jobId']}.json"))
        hardware_checks.append({"title": title, "collection": tracker.get("collection"), **job})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": job["jobId"],
        }]}
    if job := cluster_job(state, RUBIN_BUDGET_CROSSOVER + ".json"):
        tracker = read(state / (RUBIN_BUDGET_CROSSOVER + ".json"))
        cluster = {"hecate": "Hecate", "rhea": "Rhea"}.get(tracker.get("cluster"), "Vera Rubin")
        title = f"{cluster} fixed-seed prefill budget crossover"
        status = f"Slurm {job['state'].lower()} · 8,192 / 16,384 / 8,192 tokens on one tray"
        if job["completedArms"] is not None and job["state"] in {"RUNNING", "COMPLETING"}:
            status += f" · {job['completedArms']}/3 starts recorded"
            live = tracker.get("liveArms", {})
            if isinstance(live, dict) and live:
                labels = {"control-before": "first control", "candidate": "candidate", "control-after": "second control"}
                status += " · " + " / ".join(f"{labels[mode]} {live[mode]['firstTextMs'] / 1000:.2f} s to first text"
                                             for mode in labels if mode in live)
                if any(arm.get("nativeReferenceMatches") is False for arm in live.values()):
                    status += " · archived native token parity failed"
        prefix_name = f"vera-rubin-native-reference-prefix-{job['jobId']}.json"
        prefix = read(campaign_dashboard.RESULTS / prefix_name)
        if (prefix.get("kind") == "rubin-native-reference-prefix-diagnostic"
                and prefix.get("job") == job["jobId"]):
            job.update(recorded_receipt(prefix_name))
        collection = tracker.get("collection")
        if collection in {"checked", "checked_partial"}:
            path = state / RUBIN_BUDGET_CROSSOVER / job["jobId"] / "result.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if receipt.get("slurmJobId") == job["jobId"]:
                    job["result"] = receipt
                    status = "Checked · " + receipt["status"].replace("_", " ")
                    if receipt["status"] == "checked_diagnostic":
                        counts = receipt["workerOutputSteps"]
                        times = " / ".join(f"{receipt['arms'][arm]['firstTextMs']:,.0f}"
                                           for arm in ("control-before", "candidate", "control-after"))
                        status += (f" · {counts['control-before']} / {counts['candidate']} / "
                                   f"{counts['control-after']} scheduler returns · first text {times} ms")
                    elif (verdict := receipt.get("leanBudgetCrossover", {})).get("status") == "accepted":
                        detail = verdict["details"]
                        if detail["archivedParity"] is False:
                            status += " · archived native token parity failed"
                        if detail["withinTrayControlsRepeat"] is True:
                            status += " · same-tray controls matched exactly"
                        else:
                            status += " · same-tray control outputs differed"
        hardware_checks.append({"title": title, "status": status, "collection": collection, **job})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": job["jobId"],
        }]}
    primer_budget = cluster_job(state, RUBIN_AGENTX_PRIMER + ".json")
    if primer_budget:
        tracker = read(state / (RUBIN_AGENTX_PRIMER + ".json"))
        primer_budget.update(phase=tracker.get("phase"), collection=tracker.get("collection"))
        title = "Hecate AgentX cold-prefill budget"
        status = f"Slurm {primer_budget['state'].lower()} · 8,192 / 16,384 / 8,192 tokens on one tray"
        if primer_budget["collection"] in {"checked", "inconclusive"}:
            path = state / RUBIN_AGENTX_PRIMER / primer_budget["jobId"] / "result.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if receipt.get("kind") == RUBIN_AGENTX_PRIMER and receipt.get("slurmJobId") == primer_budget["jobId"]:
                    verdict = receipt["leanVerdict"]
                    primer_budget["result"] = verdict
                    status = ("Checked · " + verdict["details"]["outcome"].replace("_", " ")
                              if verdict["status"] == "accepted" else "Inconclusive · primers did not match")
        hardware_checks.append({"title": title, "status": status, **primer_budget})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": primer_budget["jobId"],
        }]}
    if scheduler_issue := cluster_job(state, RUBIN_SCHEDULER_ISSUE + ".json"):
        title = "Rhea same-setting scheduler-counter diagnostic"
        tracker = read(state / (RUBIN_SCHEDULER_ISSUE + ".json"))
        status = f"Slurm {scheduler_issue['state'].lower()} · 8,192-token control followed by the scheduler probe"
        if tracker.get("collection") in {"checked", "checked_declined"}:
            path = state / RUBIN_SCHEDULER_ISSUE / scheduler_issue["jobId"] / "results.json"
            raw = path.read_bytes() if path.is_file() else b""
            if hashlib.sha256(raw).hexdigest() == tracker.get("resultSha256"):
                receipt = json.loads(raw)
                if (receipt.get("kind") == "vera-rubin-isolated-scheduler-diagnostic"
                        and receipt.get("slurmJobId") == scheduler_issue["jobId"]):
                    status = "Checked · both diagnostic starts qualified" if receipt["bothQualified"] else "Checked · diagnostic gate declined"
                    scheduler_issue["result"] = {key: receipt[key] for key in ("completedPhaseReceipts", "bothQualified")}
                    if receipt["arms"].get("off", {}).get("sameSettingHistoricalVisibleControl") is False:
                        status = "Checked · untapped 8,192-token output differed from the earlier same-setting run"
                        scheduler_issue["result"]["sameSettingHistoricalVisibleControl"] = False
        elif tracker.get("collection") == "check_failed":
            status = "Scheduler diagnostic evidence failed verification"
        hardware_checks.append({"title": title, **scheduler_issue})
        rubin = {**rubin, "workloads": [*rubin.get("workloads", []), {
            "model": "DeepSeek V4.1 Flash", "workload": title, "status": status, "jobId": scheduler_issue["jobId"],
        }]}
    if trtllm_smoke:
        hardware_checks.append({"title": "GB300 TensorRT-LLM split-serving qualification", **trtllm_smoke})
        if trtllm_smoke["state"] == "COMPLETED":
            receipt = read(state / TRTLLM_RESULTS / trtllm_smoke["jobId"] / "checked/results.json")
            if (receipt.get("kind") == TRTLLM_RESULTS and receipt.get("slurmJobId") == trtllm_smoke["jobId"]
                    and receipt.get("verified") is True):
                trtllm_smoke["result"] = receipt
    for title, job in (("GB300 scheduling repeat", repeat), ("GB300 sustained load", sustained),
                       ("GB300 higher-load holdout", holdout), ("GB300 client concurrency repeat", client_control),
                       ("GB300 96 requests/s scheduling", midpoint), ("GB300 SGLang scheduling", sglang_scheduling),
                       ("GB300 SGLang 48 requests/s", sglang_reference),
                       ("GB300 aggregate vs disaggregate", topology)):
        if not job:
            continue
        check = {"title": title, **job}
        if result := checked_scheduling(state, job):
            job["result"] = result
            if not active:
                phase = f"{title} · job {job['jobId']} checked"
        elif job is topology and job["state"] in ("PENDING", "RUNNING") and not active:
            phase = f"{title} · job {job['jobId']} {job['state'].lower()}"
        hardware_checks.append(check)
    if isolation:
        hardware_checks.append({"title": "GB300 isolated handoff output", **isolation})
        if isolation["state"] == "COMPLETED":
            receipt = read(campaign_dashboard.RESULTS / f"gb300-handoff-isolation-{isolation['jobId']}.json")
            if (receipt.get("kind") == "gb300-handoff-isolation"
                    and str(receipt.get("slurmJobId")) == str(isolation["jobId"])
                    and receipt.get("leanVerdict", {}).get("status") == "accepted"):
                isolation["result"] = {key: receipt[key] for key in ("offersPerArm", "sourceSlurmJobId", "arms")}
        if not active and (isolation["state"] in ("RUNNING", "PENDING") or isolation.get("result")):
            status = "checked" if isolation.get("result") else isolation["state"].lower()
            phase = f"GB300 isolated handoff output · job {isolation['jobId']} {status}"
    for title, job in (("GB300 TTFT candidate comparison", ttft_pair), ("ARM64 TTFT candidate build", ttft_build),
                       ("GB300 TTFT comparison under load", loaded_ttft),
                       ("ARM64 response ITL candidate build", itl_build),
                       ("GB300 response ITL comparison under load", loaded_itl)):
        if job:
            hardware_checks.append({"title": title, **job})
            if not active and job["state"] in ("PENDING", "RUNNING"):
                phase = f"{title} · job {job['jobId']} {job['state'].lower()}"
    if ttft_pair and ttft_pair["state"] == "COMPLETED":
        receipt = read(campaign_dashboard.RESULTS / f"gb300-ttft-pair-{ttft_pair['jobId']}.json")
        if (receipt.get("kind") == "gb300-ttft-pair" and receipt.get("slurmJobId") == ttft_pair["jobId"]
                and receipt.get("identicalOutputs") is True
                and all(receipt.get("lean", {}).get(build, {}).get("verdict") == "accepted"
                        for build in ("baseline", "candidate"))):
            ttft_pair["result"] = {key: receipt[key] for key in (
                "timingGatePassed", "identicalOutputs", "offersPerArm", "arms", "candidateP95ErrorLimitMs",
            )}
            if not active:
                phase = f"GB300 TTFT candidate comparison · job {ttft_pair['jobId']} checked"
    if loaded_ttft and loaded_ttft["state"] == "COMPLETED":
        receipt = read(campaign_dashboard.RESULTS / f"gb300-loaded-ttft-pair-{loaded_ttft['jobId']}.json")
        if (receipt.get("kind") == "gb300-loaded-ttft-pair"
                and receipt.get("slurmJobId") == loaded_ttft["jobId"]
                and receipt.get("arms", {}).keys() == live_engine_codesign.ARMS.keys()
                and all(receipt.get("lean", {}).get(build, {}).get("verdict") == "accepted"
                        for build in ("baseline", "candidate"))):
            loaded_ttft["result"] = {key: receipt[key] for key in (
                "primaryPassed", "secondaryPassed", "offersPerArm", "arms", "gate",
            )}
            if not active:
                phase = f"GB300 TTFT comparison under load · job {loaded_ttft['jobId']} checked"
    if loaded_itl and loaded_itl["state"] == "COMPLETED":
        receipt = read(campaign_dashboard.RESULTS / f"gb300-loaded-itl-pair-{loaded_itl['jobId']}.json")
        if (receipt.get("kind") == "gb300-loaded-itl-pair"
                and receipt.get("slurmJobId") == loaded_itl["jobId"]
                and receipt.get("arms", {}).keys() == live_engine_codesign.ARMS.keys()
                and all(receipt.get("lean", {}).get(build, {}).get("verdict") == "accepted"
                        for build in ("baseline", "candidate"))):
            loaded_itl["result"] = {key: receipt[key] for key in ("primaryPassed", "secondaryPassed", "offersPerArm", "itlGate")}
            loaded_itl["result"]["arms"] = {
                arm: {build: receipt["arms"][arm][build]["routes"].get(route) for build in ("baseline", "candidate")}
                for arm, route in (("baseline", "aggregate"), ("routerOnly", "remotePrefill"),
                                   ("engineOnly", "aggregate"), ("joint", "remotePrefill"))
            }
            loaded_itl["result"]["clientQualified"] = {
                arm: {build: pair[build]["qualified"] for build in ("baseline", "candidate")}
                for arm, pair in receipt["arms"].items()
            }
            if not active:
                phase = f"GB300 response ITL comparison · job {loaded_itl['jobId']} checked"
    split_budgets = {"jobs": split_jobs} if any(split_jobs.values()) else None
    for direction, job in split_jobs.items():
        if job:
            hardware_checks.append({"title": f"GB300 independent prefill and decode budgets ({direction})", **job})
    if all(job and job["state"] == "COMPLETED" for job in split_jobs.values()):
        ids = {direction: job["jobId"] for direction, job in split_jobs.items()}
        receipt = read(campaign_dashboard.RESULTS / f"gb300-split-budget-pair-{ids['forward']}-{ids['reverse']}.json")
        if (receipt.get("kind") == "gb300-split-budget-pair"
                and all(receipt.get("runs", {}).get(direction, {}).get("slurmJobId") == job_id
                        and receipt["runs"][direction].get("leanVerdict") == "accepted"
                        for direction, job_id in ids.items())):
            split_budgets["result"] = {key: receipt[key] for key in ("offersPerArm", "minimumQualifiedGain", "decodeOnlyGatePassed")}
            split_budgets["result"]["runs"] = {direction: {key: run[key] for key in ("decodeOnlyQualifiedGain", "arms")}
                                                for direction, run in receipt["runs"].items()}
            if not active:
                phase = "GB300 independent prefill and decode budgets · both runs checked"
    decode_readiness = cluster_job(state, "gb300-decode-readiness.json")
    if decode_readiness:
        hardware_checks.append({"title": "GB300 decode readiness", **decode_readiness})
        if decode_readiness["state"] == "COMPLETED":
            receipt = read(campaign_dashboard.RESULTS / f"gb300-decode-readiness-{decode_readiness['jobId']}.json")
            if (receipt.get("kind") == "gb300-decode-readiness-qualification"
                    and receipt.get("slurmJobId") == decode_readiness["jobId"]
                    and receipt.get("servingLeanVerdict") == "accepted"
                    and receipt.get("arms", {}).keys() == live_engine_codesign.ARMS.keys()
                    and all(receipt["arms"][arm].get("readinessLeanVerdict") == "accepted"
                            for arm in ("routerOnly", "joint"))):
                decode_readiness["result"] = receipt
                if not active:
                    phase = f"GB300 decode readiness · job {decode_readiness['jobId']} checked"
    loaded_readiness = cluster_job(state, LOADED_READINESS_TRACKER)
    if loaded_readiness:
        hardware_checks.append({"title": "GB300 loaded decode readiness", **loaded_readiness})
        if loaded_readiness["state"] == "COMPLETED":
            job_id = loaded_readiness["jobId"]
            receipt = (read(state / LOADED_READINESS_RESULTS / job_id / "checked/results.json")
                       or read(campaign_dashboard.RESULTS / f"gb300-loaded-decode-readiness-{job_id}.json"))
            if (receipt.get("kind") == "gb300-loaded-decode-readiness"
                    and receipt.get("slurmJobId") == loaded_readiness["jobId"]
                    and receipt.get("phases", {}).keys() == {"forward", "reverse"}
                    and all(run.get("servingLeanVerdict") == "accepted"
                            and run.get("arms", {}).keys() == live_engine_codesign.ARMS.keys()
                            for run in receipt["phases"].values())):
                fields = ("budgets", "qualified", "completed", "qualityMismatches", "ttftMs",
                          "readinessQualified", "readyToScheduleMedianMs", "readyToScheduleP95Ms",
                          "routerHandoffMedianMs", "joinedReadyToSchedule", "ttftMisses",
                          "ttftMissesExceedingObservedReadyWait")
                runs = {name: {arm: {key: row[key] for key in fields if key in row}
                               for arm, row in run["arms"].items()} for name, run in receipt["phases"].items()}
                loaded_readiness["result"] = {key: receipt[key] for key in (
                    "offersPerArm", "readinessQualified", "phaseReceiptSha256",
                )} | {"phases": runs, "prefillTtftCrossingsAtDecode512": {
                    name: run["prefillTtftCrossingsAtDecode512"] for name, run in receipt["phases"].items()
                    if "prefillTtftCrossingsAtDecode512" in run
                }}
        if not active:
            status = loaded_readiness["state"].lower()
            if verdict := loaded_readiness.get("result"):
                status = "checked" if verdict["readinessQualified"] else "readiness incomplete"
            phase = f"GB300 loaded decode readiness · job {loaded_readiness['jobId']} {status}"
    crossover = cluster_job(state, CROSSOVER_TRACKER)
    if crossover:
        hardware_checks.append({"title": "GB300 prefill probe crossover", **crossover})
        status = crossover["state"].lower()
        if crossover["state"] == "COMPLETED":
            job_id = crossover["jobId"]
            receipt = read(state / CROSSOVER_RESULTS / job_id / "checked/results.json")
            if (receipt.get("kind") == CROSSOVER_RESULTS and receipt.get("slurmJobId") == job_id
                    and receipt.get("phases", {}).keys() == {"forward", "reverse"}
                    and all(run.get("servingLeanVerdict") == "accepted" for run in receipt["phases"].values())):
                crossover["result"] = {key: receipt[key] for key in (
                    "offersPerArm", "readinessQualified", "adjacentStockBaseline", "crossoverReceiptSha256",
                )}
                crossover["result"]["phases"] = {
                    order: {key: run[key] for key in ("prefillProbeOff", "prefillProbeOn",
                                                     "probeEffectAtPrefill512", "probeEffectAtPrefill1024")}
                    for order, run in receipt["phases"].items()
                }
                for order, run in receipt["phases"].items():
                    crossover["result"]["phases"][order]["arms"] = {
                        arm: {key: row[key] for key in ("qualified", "qualityMismatches")}
                        for arm, row in run["arms"].items()
                    }
                status = "checked" if receipt["readinessQualified"] else "handoff check incomplete"
        if not active:
            phase = f"GB300 prefill probe crossover · job {crossover['jobId']} {status}"
    for title, job in (("GB300 KVCR smoke", kvcr), ("GB300 KVCR distinct-build smoke", kvcr_distinct)):
        if job:
            hardware_checks.append({"title": title, **job})
            if result := checked_kvcr(job):
                job["result"] = result
    if kvcr_build:
        hardware_checks.append({"title": "ARM64 KVCR candidate rebuild", **kvcr_build})
    if kvcr_runtime := cluster_job(state, f"{KVCR_SERVING_ARM64}.json"):
        descriptor = campaign_dashboard.read_json(state / f"{KVCR_SERVING_ARM64}.json")
        collection = descriptor.get("collection", "pending")
        hardware_checks.append({"title": "Rhea KVCR vLLM 0.35 runtime preflight", **kvcr_runtime, "collection": collection,
                                "status": "Three pinned builds imported and checked on CUDA" if collection == "checked"
                                else f"Rhea {kvcr_runtime['state']} · one-node runtime check",
                                **recorded_receipt(KVCR_SERVING_PACKET)})
    if gds := cluster_job(state, KVCR_RUBIN_GDS_TRACKER):
        descriptor = campaign_dashboard.read_json(state / KVCR_RUBIN_GDS_TRACKER)
        status = f"Rhea {gds['state']} · native GDS byte check"
        if descriptor.get("collection") in {"checked", "unqualified"}:
            path = state / KVCR_RUBIN_GDS / gds["jobId"] / "result.json"
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == descriptor.get("resultSha256"):
                receipt = campaign_dashboard.read_json(path)
                if receipt.get("status") == "exact-gds-backend-read":
                    status = "Checked two exact GPU layer reads through GDS_MT"
                elif receipt.get("phase") == "init-gds":
                    status = "GDS backend initialization failed before any GPU read"
                else:
                    status = f"Unqualified GDS preflight at {receipt['phase']}"
        hardware_checks.append({"title": "Rubin KVCR sparse SSD-to-GPU read probe", **gds, "status": status,
                                **recorded_receipt(f"{KVCR_RUBIN_GDS}-{gds['jobId']}.json")})
    if graph := cluster_job(state, KVCR_SGLANG_GRAPH_TRACKER):
        descriptor = campaign_dashboard.read_json(state / KVCR_SGLANG_GRAPH_TRACKER)
        path = state / KVCR_SGLANG_GRAPH / graph["jobId"] / "result.json"
        status = f"Rhea {graph['state']} · pinned SGLang graph layer waits and KVCR disk reads"
        if (descriptor.get("collection") == "checked" and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == descriptor.get("resultSha256")):
            verdict = campaign_dashboard.read_json(path)["leanVerdict"]["details"]
            status = (f"CUDA graph read pending layers in {verdict['stockPrematureReadArms']} stock arms and "
                      f"{verdict['candidatePrematureReadArms']} fixed arms · eager first-layer read preserved")
        elif descriptor.get("collection") in ("unqualified", "job_failed"):
            status = "Native graph reproducer unqualified · see checked CPU source replay"
        receipt = recorded_receipt(f"{KVCR_SGLANG_GRAPH}-{graph['jobId']}.json")
        hardware_checks.append({"title": "SGLang KVCR graph waits for out-of-order layers", **graph, "status": status,
                                **(receipt or recorded_receipt(f"{KVCR_SGLANG_GRAPH}-cpu.json"))})
    if disk_return := cluster_job(state, KVCR_G3_RETURN_TRACKER):
        descriptor = campaign_dashboard.read_json(state / KVCR_G3_RETURN_TRACKER)
        path = state / KVCR_G3_RETURN / disk_return["jobId"] / "result.json"
        status = f"Rhea {disk_return['state']} · fixed Dynamo/vLLM offers with G3 restore or recompute"
        if (descriptor.get("collection") == "checked" and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == descriptor.get("resultSha256")):
            compared = campaign_dashboard.read_json(path)["comparisons"]
            status = "Isolated client TTFT with disk bypass · " + " · ".join(
                f"{length} tokens {row['pairedChangeMs']:+.2f} ms" for length, row in compared.items())
        elif descriptor.get("collection") in ("unqualified", "job_failed"):
            status = f"Rhea {disk_return['state']} · disk serving comparison unqualified"
        hardware_checks.append({"title": "Dynamo/vLLM disk restore versus recompute", **disk_return, "status": status,
                                **recorded_receipt(f"{KVCR_G3_RETURN}-{disk_return['jobId']}.json")})
    read_policy_name = "kvcr-vllm-g3-read-policy.json"
    read_policy = read(campaign_dashboard.RESULTS / read_policy_name)
    if read_policy.get("leanVerdict", {}).get("status") == "accepted":
        hardware_checks.append({"title": "vLLM and KVCR preserve disk exclusion through delivery", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "Native POSIX and UCX replay · peer bytes verified · failed loads preserved the destination",
                                **recorded_receipt(read_policy_name)})
    peer_eligibility_name = "kvcr-vllm-peer-eligibility.json"
    peer_eligibility = read(campaign_dashboard.RESULTS / peer_eligibility_name)
    if peer_eligibility.get("leanVerdict", {}).get("status") == "accepted":
        hardware_checks.append({"title": "KVCR strict delivery preserves per-key peer eligibility", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "Native UCX and POSIX replay · ineligible dispatch prevented · eligible peer and default disk bytes preserved",
                                **recorded_receipt(peer_eligibility_name)})
    peer_projection_name = "kvcr-peer-hit-projections.json"
    peer_projection = read(campaign_dashboard.RESULTS / peer_projection_name)
    if peer_projection.get("status") == "rejected":
        hardware_checks.append({"title": "KVCR peer claim projection performance screen", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "Candidate shelved · native p95 within stock variation and source CPU slower",
                                **recorded_receipt(peer_projection_name)})
    guard_disk_name = "kvcr-guard-disk-generation.json"
    guard_disk = read(campaign_dashboard.RESULTS / guard_disk_name)
    if guard_disk.get("leanVerdict", {}).get("details", {}).get("wrongSuccessfulDiskReads") == 1:
        hardware_checks.append({"title": "KVCR Guard handback can return another key's disk bytes", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "Reproduced with real KVCR service and Guard processes · host bytes stayed exact",
                                **recorded_receipt(guard_disk_name)})
    guard_fallback_name = "kvcr-guard-disk-fallback.json"
    guard_fallback = read(campaign_dashboard.RESULTS / guard_fallback_name)
    if guard_fallback.get("leanVerdict", {}).get("status") == "accepted":
        hardware_checks.append({"title": "KVCR Guard drops disk addresses it cannot verify", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "Six native recovery pairs · 3 wrong disk hits prevented, 3 valid disk hits lost, all host bytes preserved",
                                **recorded_receipt(guard_fallback_name)})
    short_read_name = "kvcr-posix-short-read-cleanup.json"
    short_read = read(campaign_dashboard.RESULTS / short_read_name)
    if short_read.get("leanVerdict", {}).get("status") == "accepted":
        hardware_checks.append({"title": "KVCR POSIX short reads retire their native claim", "state": "COMPLETED",
                                "collection": "checked",
                                "status": "3 matched fault pairs · candidate recovered reusable buffers and clean shutdown on NIXL 1.5.0 Linux AIO",
                                **recorded_receipt(short_read_name)})
    for kind, tracker, title in (
        (KVCR_G3_LOADED, KVCR_G3_LOADED_TRACKER, "Dynamo/vLLM G3 bypass under fixed offered load"),
        (KVCR_G3_BATCH_INVARIANT, KVCR_G3_BATCH_INVARIANT_TRACKER, "Dynamo/vLLM G3 bypass with batch invariance"),
        *((kind, f"{kind}.json", f"Dynamo/vLLM G3 bypass at {rate} requests/s")
          for rate, kind in KVCR_G3_BATCH_INVARIANT_RUNS.items() if kind != KVCR_G3_BATCH_INVARIANT),
        (KVCR_G3_NATIVE_POLICY, KVCR_G3_NATIVE_POLICY_TRACKER, "Dynamo/vLLM native KVCR disk read policy"),
    ):
        disk_load = cluster_job(state, tracker)
        if not disk_load:
            continue
        descriptor = campaign_dashboard.read_json(state / tracker)
        path = state / kind / disk_load["jobId"] / "result.json"
        status = (f"Rhea {disk_load['state']} · {descriptor.get('offeredRps', 96)} requests/s"
                  " · 60 cold offers and 60 disk-resident prefixes per arm")
        if (descriptor.get("collection") in ("checked", "unqualified") and path.is_file()
                and hashlib.sha256(path.read_bytes()).hexdigest() == descriptor.get("resultSha256")):
            measured = campaign_dashboard.read_json(path)
            if measured["status"] == "qualified":
                comparisons = measured["comparisons"]
                paired_metrics = []
                paired_counts = []
                for pair in comparisons["pairs"]:
                    before, after = (comparisons["rounds"][pair[key] - 1]
                                     for key in ("referenceRound", "candidateRound"))
                    stock, skip = (arm["goodputPerAllocatedGpuSecond"] for arm in (before, after))
                    paired_metrics.append(f"{stock:.2f} → {skip:.2f}")
                    paired_counts.append(f"{before['onTime']} → {after['onTime']}")
                status = "On-time goodput per allocated GPU-second · " + " · ".join(paired_metrics)
                details = measured["leanVerdict"]["details"]
                if "onTimeCountGainBeyondControlDrift" in details:
                    status += " · matched on-time counts " + " / ".join(paired_counts)
                if details["goodputGainBeyondControlDrift"] and details.get("onTimeCountGainBeyondControlDrift", True):
                    status += " · gain passed Lean and stock drift checks"
                elif kind == KVCR_G3_NATIVE_POLICY:
                    drift = details["sameBuildOnTimeCountDrift"]
                    status += f" · inconclusive goodput against a {drift}-offer stock drift"
            elif measured["status"] == "diagnostic":
                comparisons = measured["comparisons"]
                pairs = comparisons["pairs"]
                changes = " · ".join(f"{row['delta']['offerTtftP90Ms']:+.2f} ms" for row in pairs
                                     if row["delta"]["offerTtftP90Ms"] is not None)
                if measured["leanVerdict"]["details"]["qualityMatches"]:
                    status = "Diagnostic · restore path or credited reuse gate open"
                else:
                    status = f"Diagnostic TTFT p90 {changes} · exact output check failed"
        hardware_checks.append({"title": title, **disk_load, "status": status,
                                **recorded_receipt(f"{kind}-{disk_load['jobId']}.json")})
    for tracker, kind, comparison, title in (
        (KVCR_RUBIN_STAGED_TRACKER, KVCR_RUBIN_STAGED, "AB", "Rubin KVCR host-staged SSD to CUDA"),
        (KVCR_RUBIN_BATCHED_TRACKER, KVCR_RUBIN_BATCHED, "AC", "Rubin KVCR early layer with batched tail"),
        (KVCR_RUBIN_BATCHED_REPEAT_TRACKER, KVCR_RUBIN_BATCHED_REPEAT, "AC", "Rubin KVCR batched tail on a second node"),
    ):
        staged = cluster_job(state, tracker)
        if not staged:
            continue
        descriptor = campaign_dashboard.read_json(state / tracker)
        status = f"Rhea {staged['state']} · matched KVCR staging comparison"
        if descriptor.get("collection") == "checked":
            path = state / kind / staged["jobId"] / "result.json"
            if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == descriptor.get("resultSha256"):
                result = campaign_dashboard.read_json(path)["comparisons"]["allLayers"]
                first = result[comparison]["firstLayer"]["medianPairedPercent"]
                all_layers = result[comparison]["allRequestedLayers"]["medianPairedPercent"]
                control = result["AA"]["firstLayer"]["medianPairedPercent"]
                status = f"Rubin GPU-ready p50 with 16 layers: first {first:+.1f}%, all {all_layers:+.1f}% · first-layer stock drift {control:+.1f}%"
        elif descriptor.get("collection") == "unqualified":
            status = f"Unqualified staged transfer comparison at {descriptor.get('probePhase') or 'evidence check'}"
        hardware_checks.append({"title": title, **staged, "status": status,
                                **recorded_receipt(f"{kind.removesuffix('-repeat')}-{staged['jobId']}.json")})
    if kvcr_calibration := cluster_job(state, f"{KVCR_ENGINE_CALIBRATION}.json"):
        descriptor = campaign_dashboard.read_json(state / f"{KVCR_ENGINE_CALIBRATION}.json")
        collection = descriptor.get("collection", "pending")
        status = "Native GPU vLLM headroom and pressure checked" if collection == "checked" else (
            f"Rhea {kvcr_calibration['state']} · stock cache calibration")
        if collection != "checked" and descriptor.get("tritonProbe", {}).get("verifiedIntegers") == 32:
            status += " · native Triton probe passed"
        receipt_name = f"{KVCR_ENGINE_CALIBRATION}-{kvcr_calibration['jobId']}.json"
        receipt = campaign_dashboard.read_json(campaign_dashboard.RESULTS / receipt_name)
        if collection == "checked" and receipt.get("qualified") is True:
            profiles = receipt["profiles"]
            evictions = [profiles[profile]["verdict"]["details"]["measuredEvictions"]
                         for profile in ("headroom", "steadyEviction")]
            status = f"Lean checked {evictions[0]} headroom evictions and {evictions[1]} at sustained pressure"
        hardware_checks.append({"title": "Rhea Dynamo/vLLM G2 serving calibration", **kvcr_calibration,
                                "collection": collection, "status": status, **recorded_receipt(receipt_name)})
    for order in ("abba", "baab"):
        tracker = f"{KVCR_ENGINE_TIMED}-{order}.json"
        job = cluster_job(state, tracker)
        if not job:
            continue
        descriptor = campaign_dashboard.read_json(state / tracker)
        collection = descriptor.get("collection", "pending")
        name = f"{KVCR_ENGINE_TIMED}-{job['jobId']}.json"
        status = f"Rhea {job['state'].lower()} · claim-safe parent vs allocator candidate"
        row = {"title": f"Rhea KVCR fixed-offer serving {order.upper()}", **job, "collection": collection}
        if collection == "checked":
            captured = state / KVCR_ENGINE_TIMED / str(job["jobId"]) / "result.json"
            try:
                raw = captured.read_bytes()
                receipt = json.loads(raw) if hashlib.sha256(raw).hexdigest() == descriptor.get("resultSha256") else {}
            except (OSError, ValueError):
                receipt = {}
            if receipt.get("slurmJobId") == job["jobId"] and receipt.get("exactOutputLedgersMatched") is True:
                status = ("Lean checked all offers · matched native writes" if receipt["matchedNativeWrites"]
                          else "Lean checked all offers · native cache write volumes differed")
                row["result"] = {key: receipt[key] for key in
                                 ("offersPerRound", "offeredRps", "sameBuildControl", "medianPairedChangePercent",
                                  "matchedNativeWrites", "rounds")}
        elif collection == "unqualified":
            status = "Capture did not pass the serving comparison checks"
        hardware_checks.append({**row, "status": status, **recorded_receipt(name)})
    isolation = kvcr_output_isolation_snapshot(state)
    if isolation:
        hardware_checks.append(isolation)
    loaded_studies = [(rate, drained, False, False) for rate in KVCR_LOAD_RATES for drained in (False, True)]
    loaded_studies += [(96, True, True, False), *((rate, True, False, True) for rate in KVCR_LOAD_RATES)]
    for rate, drained, capacity, budget in loaded_studies:
        filename = kvcr_loaded_tracker(rate, drained, capacity=capacity, budget=budget)
        job = cluster_job(state, filename)
        if not job:
            continue
        descriptor = campaign_dashboard.read_json(state / filename)
        collection = descriptor.get("collection", "pending")
        track = KVCR_BUDGET if budget else KVCR_CAPACITY if capacity else KVCR_LOADED
        name = f"{track}-{job['jobId']}.json"
        row = {"title": f"Rhea KVCR mixed-prefix at {rate} requests/s", **job, "collection": collection, "rate": rate}
        setup = ("two KVCR reservations per offer and key, with 128 MiB staging" if budget else
                 "128 MiB vs 448 MiB primary host staging" if capacity else
                 "verified store after each seed" if drained else "initial priming procedure")
        status = f"Rhea {job['state'].lower()} · {setup} and a same-build control"
        if collection == "checked":
            path = state / track / str(job["jobId"]) / "result.json"
            try:
                raw = path.read_bytes()
                receipt = json.loads(raw) if hashlib.sha256(raw).hexdigest() == descriptor.get("resultSha256") else {}
            except (OSError, ValueError):
                receipt = {}
            if receipt.get("slurmJobId") == job["jobId"] and len(receipt.get("rounds", [])) == 6:
                row["result"] = receipt
                if capacity or budget:
                    status = f"Lean checked all offers · {setup}"
                else:
                    status = ("Lean checked all offers · G2 reads reduced in both pairs" if receipt["readsReducedInBothPairs"]
                              else "Lean checked all offers · G2 read reduction differed between pairs")
        elif collection == "unqualified":
            if budget:
                status = "The KVCR retry benchmark did not pass its serving evidence checks"
                name = f"{KVCR_BUDGET}-diagnostic-{job['jobId']}.json"
                path = state / track / str(job["jobId"]) / "diagnostic.json"
                try:
                    raw = path.read_bytes()
                    diagnostic = json.loads(raw) if hashlib.sha256(raw).hexdigest() == descriptor.get("diagnosticSha256") else {}
                except (OSError, ValueError):
                    diagnostic = {}
                if diagnostic.get("slurmJobId") == job["jobId"]:
                    row["diagnostic"] = diagnostic
                    native = {item["round"]: item["native"]["localRestoredBlocks"] for item in diagnostic["rounds"]}
                    pairs = diagnostic["pairs"]
                    if all(not item["errors"] for item in diagnostic["rounds"]) and any(pair["differentOutputs"] for pair in pairs):
                        status = "All offers completed · exact outputs differed"
                        if all(native[pair["comparisonRound"]] < native[pair["controlRound"]] for pair in pairs[1:]):
                            status += " · fewer KVCR blocks copied in both run orders"
            elif descriptor.get("reason") == "The native worker did not retain the full priming and churn ledger":
                status = "The warm cache did not retain every priming block"
                name = f"kvcr-loaded-priming-diagnostic-{job['jobId']}.json"
            else:
                status = "The loaded comparison did not pass its evidence checks"
                name = f"kvcr-loaded-response-diagnostic-{job['jobId']}.json"
                if capacity and descriptor.get("reason") == "Output token digests or the matched study order changed":
                    diagnostic = campaign_dashboard.read_json(campaign_dashboard.RESULTS / name)
                    if diagnostic.get("slurmJobId") == job["jobId"]:
                        row["diagnostic"] = diagnostic
                        pairs = diagnostic.get("digestComparisons", [])
                        if pairs and pairs[0].get("differentOutputDigests"):
                            status = "All offers completed · output digests differed even between stock runs"
        if isolation and budget and job["jobId"] == isolation["sourceBudgetJobId"]:
            status += f" · {isolation['status']}"
        hardware_checks.append({**row, "status": status, **recorded_receipt(name)})
    if job := cluster_job(state, KVCR_PROMOTION_TRACE_TRACKER):
        descriptor = campaign_dashboard.read_json(state / KVCR_PROMOTION_TRACE_TRACKER)
        collection = descriptor.get("collection", "pending")
        row = {"title": "Rhea KVCR mixed-prefix at 96 requests/s", **job, "collection": collection, "rate": 96}
        status = f"Rhea {job['state'].lower()} · exact output tokens, scheduler batches and promotion ownership"
        if collection == "checked":
            path = state / KVCR_PROMOTION_TRACE / str(job["jobId"]) / "result.json"
            try:
                payload = path.read_bytes()
                trace = json.loads(payload) if hashlib.sha256(payload).hexdigest() == descriptor.get("resultSha256") else {}
            except (OSError, ValueError):
                trace = {}
            if trace.get("slurmJobId") == job["jobId"]:
                row["diagnostic"] = trace
                copies = max(round_["leanVerdict"]["details"]["sameOfferRepeatedBlocks"] for round_ in trace["rounds"])
                status = f"Lean checked the promotion history · up to {copies:,} repeated same-offer blocks in one round"
        elif collection == "unqualified":
            status = "The trace did not pass its observation checks"
        name = f"{KVCR_PROMOTION_TRACE}-{job['jobId']}.json"
        hardware_checks.append({**row, "status": status, **recorded_receipt(name)})
    for track, title in ((KVCR_RETURNING, "Rhea KVCR returning-turn restore"),
                         (KVCR_SELECTIVE, "Rhea KVCR selective restore")):
        job = cluster_job(state, f"{track}.json")
        if not job:
            continue
        descriptor = campaign_dashboard.read_json(state / f"{track}.json")
        collection = descriptor.get("collection", "pending")
        name = f"{track}-{job['jobId']}.json"
        row = {"title": title, **job, "collection": collection}
        scenario = ("same prompt with a retained or absent G2 prefix" if track == KVCR_RETURNING
                    else "stock and selective restore use the same seeded prefixes")
        status = f"Rhea {job['state'].lower()} · {scenario}"
        if collection == "checked":
            path = state / track / str(job["jobId"]) / "result.json"
            try:
                raw = path.read_bytes()
                receipt = json.loads(raw) if hashlib.sha256(raw).hexdigest() == descriptor.get("resultSha256") else {}
            except (OSError, ValueError):
                receipt = {}
            if receipt.get("slurmJobId") == job["jobId"] and receipt.get("leanVerdict", {}).get("status") == "accepted":
                status = "Lean checked identical output and G2 restore versus recompute"
                row["result"] = receipt["byPrefixTokens"]
        elif collection == "unqualified":
            status = "Capture did not pass the returning-turn checks"
        hardware_checks.append({**row, "status": status, **recorded_receipt(name)})
    triton_probe_name = "kvcr-rubin-triton-269113.json"
    triton_probe = campaign_dashboard.read_json(campaign_dashboard.RESULTS / triton_probe_name)
    if (triton_probe.get("kind") == "kvcr-rubin-triton-probe"
            and triton_probe.get("nativeProbe", {}).get("verifiedIntegers") == 32):
        hardware_checks.append({"title": "Vera Rubin native Triton kernel", "state": "COMPLETED", "collection": "checked",
                                "status": "Pinned SM107a assembler and exact GPU outputs checked",
                                **recorded_receipt(triton_probe_name)})
    kvcr_warmup_name = "kvcr-engine-warmup-269227.json"
    kvcr_warmup = campaign_dashboard.read_json(campaign_dashboard.RESULTS / kvcr_warmup_name)
    if kvcr_warmup.get("kind") == "kvcr-engine-warmup" and kvcr_warmup.get("completedOffers") == 20:
        hardware_checks.append({"title": "Real Dynamo KVCR serving warmup", "state": "COMPLETED", "collection": "checked",
                                "status": "20 replies · 90 live G2 keys · measured phase pending",
                                **recorded_receipt(kvcr_warmup_name)})
    pressure_fixture = "kvcr-serving-pressure-qualification.json"
    pressure = campaign_dashboard.read_json(campaign_dashboard.RESULTS / pressure_fixture)
    if pressure.get("kind") == "kvcr-serving-pressure-qualification":
        hardware_checks.append({"title": "KVCR measured-window G2 pressure gate", "state": "COMPLETED",
                                "collection": "checked", "status": "Native CPU adapter calibration · 160 capacity evictions per build",
                                **recorded_receipt(pressure_fixture)})
    if nixl_smoke:
        hardware_checks.append({"title": "GB300 NIXL prefill/decode smoke", **nixl_smoke})
        if nixl_smoke["state"] == "COMPLETED":
            receipt = read(campaign_dashboard.RESULTS / f"gb300-nixl-smoke-{nixl_smoke['jobId']}.json")
            if (receipt.get("kind") == "gb300-nixl-handoff-smoke" and receipt.get("verified") is True
                    and str(receipt.get("slurmJobId")) == str(nixl_smoke["jobId"])):
                nixl_smoke["result"] = {key: receipt[key] for key in (
                    "transfers", "transferredBytes", "externalPromptTokens", "decodeComputedPromptTokens",
                )}
    if sglang_smoke:
        hardware_checks.append({"title": "GB300 SGLang qualification", **sglang_smoke})
        if sglang_smoke["state"] == "COMPLETED":
            receipt = read(campaign_dashboard.RESULTS / f"gb300-sglang-smoke-{sglang_smoke['jobId']}.json")
            if (receipt.get("kind") == "gb300-sglang-scheduler-smoke" and receipt.get("verified") is True
                    and str(receipt.get("slurmJobId")) == str(sglang_smoke["jobId"])):
                sglang_smoke["result"] = {key: receipt[key] for key in (
                    "sglang", "completionTokens", "advertisedPrefillTokens", "schedulerSettings",
                )}
    live_checks = [f"{job['title']} {job['jobId']} {job['state'].lower()}"
                   for job in hardware_checks if job["state"] in ("SUBMITTED", "PENDING", "RUNNING")]
    if live_checks:
        current = [phase] if active or (review and review["state"] == "reviewing") else []
        phase = " · ".join(current + live_checks)

    hardware = []
    hardware_pairs = []
    for _job, run, receipt, _rows in agentx_dashboard.verified_pairs(state):
        metrics = []
        for metric, label in HARDWARE_METRICS.items():
            before = receipt["results"]["baseline"][metric]
            after = receipt["results"]["candidate"][metric]
            metrics.append({"label": label, "baseline": before, "candidate": after,
                            "delta": 100 * (after / before - 1)})
        hardware_pairs.append({"first": run["order"][0], "metrics": metrics})
    if hardware_pairs:
        hardware = hardware_pairs[0]["metrics"]
    status = read(state / "agentx" / "status.json").get("state", "")
    hardware_status = status if status in {
        "Profile pending", "Profile running", "Completed and verified", "Cluster status unavailable",
        "Awaiting Slurm status", "Awaiting valid paired evidence", "Profile failed", "Profile cancelled",
        "Profile timeout",
    } else ""
    handoff = read(campaign_dashboard.RESULTS / "vllm-handoff-scheduler-probe.json")
    guard = read(campaign_dashboard.RESULTS / "kv-continuation-guard.json")
    codesign = read(campaign_dashboard.RESULTS / "engine-codesign-replay.json")
    sweep = read(campaign_dashboard.RESULTS / "queue-threshold-sweep.json")
    threshold_profiles = [{
        "promptTokens": profile["inputTokens"], "arrivalIntervalMs": profile["arrivalIntervalMs"],
        "cells": [{
            "tokenThreshold": case["nominalThresholdTokens"],
            "qualified": median(run["qualified"] for run in case["samples"]),
            "queued": median(run["queued"] for run in case["samples"]),
        } for case in profile["cases"] if case["backendModel"] == "vllm" and case["engineBudget"] == 96],
    } for profile in sweep.get("profiles", [])]
    sglang = read(campaign_dashboard.RESULTS / "sglang-queue-engagement.json")
    sglang_profiles = [{
        "promptTokens": profile["promptTokens"], "arrivalIntervalMs": profile["arrivalIntervalMs"],
        "cells": [{
            "chunkTokens": case["chunkTokens"], "tokenThreshold": case["nominalThresholdTokens"],
            "qualified": median(run["qualified"] for run in case["samples"]),
            "queued": median(run["queued"] for run in case["samples"]),
            "ttftP95Ms": median(run["ttftP95Us"] for run in case["samples"]) / 1000,
        } for case in profile["cases"] if case["nominalThresholdTokens"] in (None, 64.0)],
    } for profile in sglang.get("profiles", [])]
    readmissions = read(campaign_dashboard.RESULTS / "vllm-kv-readmissions.json")
    readmission_profiles = [{
        "promptTokens": profile["promptTokens"], "arrivalIntervalMs": profile["arrivalIntervalMs"],
        "kvBlocksPerRank": profile["kvBlocksPerRank"],
        "qualified": median(sample["qualified"] for sample in cell["samples"]),
        "readmitted": median(sample["readmitted"] for sample in cell["samples"]),
    } for profile in readmissions.get("kvSweep", []) for cell in profile["cells"]
        if cell["effectivePrefillThreshold"] == 240]
    timer, next_run = campaign_dashboard.timer_status()
    if (deepseek_crossover := cluster_job(state, "deepseek-v41-1017-crossover.json")) and deepseek_crossover["state"] == "RUNNING":
        phase = f"GB300 DeepSeek V4.1 Flash 1017 affinity crossover · job {deepseek_crossover['jobId']} running"
    elif (residency := cluster_job(state, "deepseek-v41-1017-event-residency.json")) and residency["state"] == "RUNNING":
        phase = f"GB300 DeepSeek V4.1 Flash 1017 KV event audit · job {residency['jobId']} running"
    elif (deepseek := cluster_job(state, "deepseek-v41-routing.json")) and deepseek["state"] == "RUNNING":
        phase = f"GB300 DeepSeek V4.1 Flash routing qualification · job {deepseek['jobId']} running"
    return {"schema": 1, "updatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "phase": phase, "timer": f"{timer} · {next_run}" if next_run else timer,
            "serving": serving, "component": components, "hardware": hardware,
            "slotRoutingTests": slot_routing_tests or None,
            "generatedKvTests": kv_test_counts or None,
            "kvcrJournal": kvcr_journal_snapshot(state),
            "hardwarePairs": hardware_pairs[:12], "hardwareStatus": hardware_status,
            "portfolio": portfolio, "review": review, "handoffProbe": handoff or None,
            "kvContinuationGuard": guard or None,
            "codesignReplay": codesign or None, "queueThresholdReplay": threshold_profiles,
            "sglangQueueReplay": sglang_profiles, "vllmReadmissionReplay": readmission_profiles,
            "gb300Codesign": gb300, "gb300CodesignRepeat": repeat,
            "gb300CodesignSustained": sustained, "gb300CodesignHoldout": holdout,
            "gb300CodesignClientControl": client_control, "gb300CodesignMidpoint": midpoint,
            "gb300SglangSmoke": sglang_smoke, "gb300SglangScheduling": sglang_scheduling,
            "gb300SglangReference": sglang_reference,
            "gb300SglangLoaded": sglang_loaded, "gb300SglangReverse": sglang_reverse, "gb300TrtllmSmoke": trtllm_smoke,
            "veraRubinLongContext": rubin_context,
            "parallelEngineReplays": parallel_engine_replays(),
            "gb300NixlSmoke": nixl_smoke, "gb300Topology": topology, "gb300HandoffIsolation": isolation,
            "gb300TtftBuild": ttft_build, "gb300TtftPair": ttft_pair, "gb300LoadedTtft": loaded_ttft,
            "gb300ItlBuild": itl_build, "gb300LoadedItl": loaded_itl, "gb300SplitBudgets": split_budgets,
            "gb300DecodeReadiness": decode_readiness,
            "gb300LoadedDecodeReadiness": loaded_readiness,
            "gb300PrefillProbeCrossover": crossover,
            "veraRubin": {key: rubin.get(key) for key in ("status", "workloads", "updatedAt")} if rubin else None,
            "gb300KvcrSmoke": kvcr, "gb300KvcrDistinctSmoke": kvcr_distinct,
            "hardwareChecks": hardware_checks, "gb300ConditionalRoutes": conditional, "veraRubinBatchBudget": rubin_budget,
            "veraRubinAgentXPrimerBudget": primer_budget,
            "gb300ConditionalRoutesRepeat": conditional_repeat,
            "gb300ConditionalLengthHoldout": {**length_holdouts, **{f"guarded {order}": run for order, run in guarded_holdouts.items()}},
            "gb300TrtllmPrefillOverlap": trt_overlap}


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def display_precision(value):
    if isinstance(value, float):
        return float(format(value, ".7g"))
    if isinstance(value, list):
        return [display_precision(item) for item in value]
    if isinstance(value, dict):
        return {key: display_precision(item) for key, item in value.items()}
    return value


def publish(data: dict, credential: Path) -> None:
    if credential.stat().st_mode & 0o077:
        raise PermissionError("The Sites service credential requires owner-only access")
    keys = json.loads(credential.read_text())
    payload = json.dumps(display_precision(data), allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    request = Request(f"{SITE}/snapshot", method="PUT", headers={
        "OAI-Sites-Authorization": f"Bearer {keys['service']}",
        "X-Campaign-Write-Key": keys["writer"], "Content-Type": "application/json",
    }, data=payload)
    try:
        with build_opener(NoRedirects).open(request, timeout=10) as response:
            if response.status != 204:
                raise OSError(f"Unexpected Sites response {response.status}")
    except HTTPError as error:
        if error.code == 413:
            raise OSError(f"Sites rejected the {len(payload):,}-byte campaign snapshot as too large") from error
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=campaign_dashboard.DEFAULT_STATE)
    parser.add_argument("--credential", type=Path, help="owner-only Sites service credential file")
    parser.add_argument("--collect-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.collect_only:
        from concurrent.futures import ThreadPoolExecutor

        collectors = (("KVCR ARM64", collect_kvcr_arm64), ("KVCR serving runtime", collect_kvcr_serving),
                      ("KVCR engine calibration", collect_kvcr_engine), ("Rubin AgentX primer", collect_agentx_primer),
                      ("KVCR returning-turn pilot", collect_kvcr_returning),
                      ("KVCR selective-restore pilot", partial(collect_kvcr_returning, kind=KVCR_SELECTIVE)),
                      *((f"KVCR loaded {rate} requests/s, drained={drained}",
                         partial(collect_kvcr_loaded, rate=rate, drained=drained))
                        for rate in KVCR_LOAD_RATES for drained in (False, True)),
                      ("KVCR primary host staging", partial(collect_kvcr_loaded, rate=96, drained=True, capacity=True)),
                      *((f"KVCR promotion budget at {rate} requests/s",
                         partial(collect_kvcr_loaded, rate=rate, drained=True, budget=True)) for rate in KVCR_LOAD_RATES),
                      ("KVCR promotion trace", collect_kvcr_promotion_trace),
                      ("KVCR output isolation", collect_kvcr_output_isolation), ("Rubin KVCR GDS", collect_kvcr_rubin_gds),
                      ("Rubin SGLang graph G3", collect_kvcr_sglang_graph),
                      ("Rubin KVCR disk returning turn", collect_kvcr_g3_return),
                      ("Rubin KVCR disk bypass at fixed load", collect_kvcr_g3_loaded),
                      *((f"Rubin KVCR disk bypass with batch invariance at {rate} requests/s",
                         partial(collect_kvcr_g3_batch_invariant, rate=rate)) for rate in KVCR_G3_BATCH_INVARIANT_RUNS),
                      ("Rubin KVCR native disk read policy", collect_kvcr_g3_native_policy),
                      ("Rubin KVCR staged CUDA", collect_kvcr_rubin_staged),
                      ("Rubin KVCR batched tail CUDA", collect_kvcr_rubin_batched),
                      ("Rubin KVCR batched tail repeat", partial(collect_kvcr_rubin_batched, kind=KVCR_RUBIN_BATCHED_REPEAT)),
                      ("KVCR engine ABBA", partial(collect_kvcr_timed, mode="abba")),
                      ("KVCR engine BAAB", partial(collect_kvcr_timed, mode="baab")))
        if (args.state / f"{GLM_PAIR_WITNESS}.json").is_file():
            collectors += (("GLM native pair witness", partial(collect_glm_native, name=GLM_PAIR_WITNESS)),)
        if (args.state / f"{GLM_NATIVE_CONSUMER}.json").is_file():
            collectors += (("GLM native GPU consumer", partial(collect_glm_native, name=GLM_NATIVE_CONSUMER)),)
        if (args.state / f"{GLM_NATIVE_CONSUMER_REPEAT}.json").is_file():
            collectors += (("GLM native GPU consumer repeat", partial(collect_glm_native, name=GLM_NATIVE_CONSUMER_REPEAT)),)
        if (args.state / f"{SCALA_RUBIN_COPY}.json").is_file():
            collectors += (("SCALA Rubin copy benchmark", collect_scala_rubin_copy),)
        if (args.state / f"{SCALA_K3_RESIDENCY}.json").is_file():
            collectors += (("SCALA Kimi K3 residency benchmark", collect_scala_k3_residency),)
        if (args.state / f"{SGLANG_QWEN8B}reference.json").is_file():
            collectors += (("SGLang Qwen3-8B reference and holdout", partial(collect_sglang_graph, prefix=SGLANG_QWEN8B)),)
        if (args.state / f"{GLM_RUBIN_BASE}.json").is_file():
            collectors += (("GLM Rubin build base image", collect_glm_rubin_base),)
        if (args.state / f"{GLM_RUBIN_RELEASE_BASE}.json").is_file():
            collectors += (("GLM Rubin release image build probe",
                            partial(collect_glm_rubin_base, name=GLM_RUBIN_RELEASE_BASE)),)
        if (args.state / f"{GLM_RUBIN_RELEASE_DEPENDENCIES}.json").is_file():
            collectors += (("GLM Rubin release image build dependencies",
                            partial(collect_glm_rubin_base, name=GLM_RUBIN_RELEASE_DEPENDENCIES)),)
        if (args.state / f"{GLM_RUBIN_RELEASE_ENGINE}.json").is_file():
            collectors += (("GLM Rubin alternate engine image",
                            partial(collect_glm_rubin_base, name=GLM_RUBIN_RELEASE_ENGINE)),)
        if (args.state / f"{GLM_RUBIN_RELEASE_READBACK}.json").is_file():
            collectors += (("GLM Rubin release scheduler readback",
                            partial(collect_glm_rubin_base, name=GLM_RUBIN_RELEASE_READBACK)),)
        if (args.state / f"{GLM_RUBIN_SRT_RUNTIME}.json").is_file():
            collectors += (("Rubin AgentX SRT runtime", partial(collect_glm_rubin_base, name=GLM_RUBIN_SRT_RUNTIME)),)
        if (args.state / f"{GLM_FRONTEND_ARM64}.json").is_file():
            collectors += (("GLM ARM64 frontend token smoke", collect_glm_frontend_arm64),)
        if (args.state / f"{GLM_RUBIN_MODEL_TOKEN}.json").is_file():
            collectors += (("GLM model-backed token smoke", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_MODEL_TOKEN)),)
        if (args.state / f"{GLM_RUBIN_MODEL_PAIR}.json").is_file():
            collectors += (("GLM stock and candidate token chain", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_MODEL_PAIR)),)
        if (args.state / f"{GLM_RUBIN_HANDOFF_LOAD}.json").is_file():
            collectors += (("GLM first-token handoff under load",
                            partial(collect_glm_frontend_arm64, name=GLM_RUBIN_HANDOFF_LOAD)),)
        if (args.state / f"{GLM_RUBIN_HANDOFF_STAGES}.json").is_file():
            collectors += (("GLM warmed receive stages", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_HANDOFF_STAGES)),)
        if (args.state / f"{GLM_RUBIN_HANDOFF_PHASES}.json").is_file():
            collectors += (("GLM timings before KV fetch", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_HANDOFF_PHASES)),)
        if (args.state / f"{GLM_RUBIN_EARLY_RECEIVE}.json").is_file():
            collectors += (("GLM ready-only receives before forward", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_EARLY_RECEIVE)),)
        if (args.state / f"{GLM_RUBIN_RECEIVE_POLL}.json").is_file():
            collectors += (("GLM poll-bracket crossover", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_RECEIVE_POLL)),)
        if (args.state / f"{GLM_RUBIN_PADDING}.json").is_file():
            collectors += (("GLM stock padding-forward trace", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_PADDING)),)
        if (args.state / f"{GLM_RUBIN_PADDING_ELISION}.json").is_file():
            collectors += (("GLM matched padding-forward skip", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_PADDING_ELISION)),)
        if (args.state / f"{GLM_RUBIN_IDLE_BATCH}.json").is_file():
            collectors += (("GLM idle intake batching", partial(collect_glm_frontend_arm64, name=GLM_RUBIN_IDLE_BATCH)),)
        if (args.state / f"{GLM_OPENENGINE_ARM64}.json").is_file():
            collectors += (("GLM matched OpenEngine sidecar build", collect_glm_openengine_arm64),)
        if (args.state / f"{COHORT_FIRST_TOKEN}.json").is_file():
            collectors += (("GB300 first-token path", lambda state: collect_cohort_readiness(state / f"{COHORT_FIRST_TOKEN}.json")),)

        def refresh(item):
            name, collect = item
            try:
                collect(args.state)
            except (subprocess.SubprocessError, OSError, ValueError, KeyError) as error:
                print(f"{name} observation deferred ({type(error).__name__})", file=sys.stderr)
        with ThreadPoolExecutor(max_workers=len(collectors)) as workers:
            list(workers.map(refresh, collectors))
        return
    if args.credential:
        # Preserve time to publish the last checked state if cluster queries stall.
        try:
            subprocess.run([sys.executable, "-B", "-m", "experiments.campaign_site", "--state", str(args.state),
                            "--collect-only"], timeout=8, check=True)
        except subprocess.SubprocessError as error:
            print(f"Cluster observation deferred ({type(error).__name__})", file=sys.stderr)
    data = snapshot(args.state)
    if args.credential:
        publish(data, args.credential)
    else:
        print(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
