"""Compare the full prefill observer with its two repeated stock controls."""

import argparse
from datetime import datetime
from io import TextIOWrapper
import json
from pathlib import Path
import re
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import PROFILE_WINDOW, check
from .check_glm_c640_serving_result import file_sha256, nanos, profile_counts, read_json
from .check_glm_pair_witness import LEAN
from .glm_agentx_send_capture import JOURNAL_DIR, SENDS_DIR
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_JOURNAL, OUTPUT_KIND
from .glm_fixed_offers import audit_observed_sends
from .pin_glm_rubin_dataset import WORKLOAD, verify_markers
from .prepare_glm_c640_capture import BASELINE_SHA, HOST_PHASES as PHASES, PHASES as PROFILE_PHASES
from .prepare_glm_c640_overlap import REFERENCE_STACK


COMMAND = "check-prefill-observer-envelope"
CLIENT_LOG = "conc_640/benchmark.log"


def read_completion_digests(directory, job):
    outcomes = {}
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                request = row["requestId"]
                if (row.get("kind") != OUTPUT_KIND or row.get("jobId") != job
                        or not isinstance(request, str) or not request or request in outcomes):
                    raise ValueError("completion journal has a foreign or duplicate request")
                result = row["result"]
                if result is None:
                    raise ValueError("completion journal includes a response with missing token IDs or stop reason")
                count, digest, finish = (result[key] for key in (
                    "completionTokenCount", "completionTokenSha256", "finishReason"))
                if (type(count) is not int or count <= 0 or not isinstance(digest, str)
                        or not re.fullmatch(r"[0-9a-f]{64}", digest) or not isinstance(finish, str) or not finish):
                    raise ValueError("invalid exact completion fingerprint")
                outcomes[request] = (count, digest, finish)
    return outcomes or None


def observed_arm(directory, phase, packet):
    native = read_json(directory / "job.json")
    benchmark = read_json(directory / "benchmark.json")
    allocation = packet["allocation"]
    job = str(native["slurm_job_id"])
    versions = native["versions"]
    runtime = packet["identity"]
    if (not job.isascii() or not job.isdecimal() or native["outcome"] != "success"
            or native["conc"] != allocation["concurrency"] or benchmark["conc"] != allocation["concurrency"]
            or benchmark["num_gpus"] != allocation["gpus"] or native["topology"]["node_count"] != allocation["nodes"]
            or native["recipe_fingerprint"] != benchmark["recipe_fingerprint"] or not native["nodes"]
            or native["model"] != runtime["model"]["repo"] or native["image"] != runtime["container"]["image"]
            or [versions[key] for key in ("inferencex_sha", "srt_slurm_sha", "agentx_harness")]
            != [REFERENCE_STACK[key] for key in ("inferencex", "srtSlurm", "agentxHarness")]):
        raise ValueError(f"{phase} does not match the native reports and sealed runtime")
    allocated, released = (nanos(datetime.fromisoformat(native[key]).timestamp(), "s")
                           for key in ("slurm_started_at", "slurm_ended_at"))
    client = directory / "client.zip"
    workload = packet.get("workload")
    with ZipFile(client) as archive:
        window = json.loads(archive.read(PROFILE_WINDOW))
        if workload is not None:
            dataset = benchmark["dataset"]
            if (not isinstance(dataset, dict) or dataset.get("hf_dataset_name") != workload["dataset"]
                    or dataset.get("hf_split") != "train" or CLIENT_LOG not in archive.namelist()):
                raise ValueError(f"{phase} is missing its pinned dataset or native AgentX client log")
            with TextIOWrapper(archive.open(CLIENT_LOG), encoding="utf-8", errors="replace") as log:
                verify_markers(log, job, workload)
    begun = nanos(window["benchmark_start_time_unix"], "s")
    finished = nanos(window["benchmark_end_time_unix"], "s")
    if not allocated <= begun < finished <= released or window["max_concurrency"] != allocation["concurrency"]:
        raise ValueError(f"{phase} profiling window does not belong to the measured allocation")
    outcomes = read_completion_digests(directory / OUTPUT_JOURNAL, job) if "outputParityJournal" in packet else None
    sends = audit_observed_sends(directory / JOURNAL_DIR, client, job, (allocated, released),
                                 completion_digests=outcomes, capture_timing=packet.get("verifyOfferTiming", False))
    counts, _, _, ttft, itl = profile_counts(client, None)
    accounting = benchmark["request_accounting"]
    if (counts["error"] or accounting["records_error_dropped"] or window["completed"] != counts["profiling"]
            or (counts["profiling"], counts["warmup"], sum(counts.values())) != (
                accounting["records_profiled"], accounting["records_warmup_dropped"], accounting["records_total"])
            or sends["capturedByPhase"] != {phase_name: counts[phase_name] for phase_name in ("warmup", "profiling")}):
        raise ValueError(f"{phase} needs a complete and successful observed client ledger")
    stack = {key: native[key] for key in ("cluster", "nodes", "image", "model", "topology")}
    stack["dataset"] = benchmark["dataset"]
    return {"phase": phase, "jobId": job, "offers": counts["profiling"], "begunNs": begun, "finishedNs": finished,
            "ttftP90Ns": ttft, "itlP90Ns": itl, "stackSha256": sha256(json_bytes(stack)),
            "turnBodyMultisetSha256": sends["turnBodyMultisetSha256"], "sendReceiptSha256": sends["sendReceiptSha256"],
            "turnOutputsSha256": sends.get("turnOutputsSha256"),
            **({"arrivalOffsets": sends["arrivalOffsets"]} if "arrivalOffsets" in sends else {}),
            **({"workloadSourceSha256": workload["traceSha256"]} if workload is not None else {}),
            "inputSha256": {"job": file_sha256(directory / "job.json"),
                            "benchmark": file_sha256(directory / "benchmark.json"), "client": file_sha256(client)}}


def qualify(packet_dir, runs, lean=LEAN, *, host_only=False):
    raw = (packet_dir / "packet.json").read_bytes()
    packet = json.loads(raw)
    if (packet.get("kind") != "glm-c640-capture-packet" or packet.get("archivedConfigSha256") != BASELINE_SHA
            or not packet.get("fullPrefillHostCapture") or packet.get("httpSendJournal") != SENDS_DIR):
        raise ValueError("use the sealed native GLM prefill host packet with HTTP journals in all arms")
    output_parity = packet.get("outputParityJournal")
    if output_parity not in (None, OUTPUT_DIRECTORY):
        raise ValueError("unexpected exact output parity journal")
    offer_timing = packet.get("verifyOfferTiming", False)
    if type(offer_timing) is not bool or (offer_timing and output_parity is None):
        raise ValueError("the offer timing control requires the sealed exact-output packet")
    if host_only and output_parity is None:
        raise ValueError("the host ceiling requires a sealed exact-output packet")
    if output_parity is not None and packet.get("workload") != WORKLOAD:
        raise ValueError("the four-arm prefill capture must pin the native AgentX workload")
    phases = PROFILE_PHASES if output_parity is not None and not host_only else PHASES
    for phase in phases:
        name = f"{phase}.yaml"
        if sha256((packet_dir / name).read_bytes()) != packet["fileSha256"][name]:
            raise ValueError(f"the sealed {phase} recipe changed")
    arms = [observed_arm(runs / phase, phase, packet) for phase in phases]
    payload = {"schemaVersion": 1, "kind": "prefill-observer-envelope", "arms": arms,
               **({"requireExactOutputs": True} if host_only else {}),
               **({"requireOfferTiming": True} if offer_timing else {})}
    verdict = check(lean, payload, ("accepted", "rejected", "inconclusive"), command=COMMAND)
    timing_receipt = {}
    if offer_timing:
        # The raw timing vectors can be rebuilt from the native profile and journal.
        timing_receipt["leanInputSha256"] = sha256(json_bytes(payload))
        for arm in arms:
            arm["arrivalOffsetsSha256"] = sha256(json_bytes(arm.pop("arrivalOffsets")))
    return {**payload, "packetSha256": sha256(raw), "leanVerdict": verdict,
            **timing_receipt,
            "scope": ("Closed-loop comparison of a pinned AgentX corpus, observed bodies, exact outputs and stock p90 metrics"
                      if output_parity is not None else
                      "Closed-loop comparison using observed stock repeats, request body multisets, and native p90 metrics")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "runs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    parser.add_argument("--host-only", action="store_true", help="check the exact-output host trace and its two stock controls")
    args = parser.parse_args()
    result = qualify(args.packet, args.runs, args.lean, host_only=args.host_only)
    args.output.write_bytes(json_bytes(result))
    return int(result["leanVerdict"]["details"].get("classification") != "within_stock_repeat_range")


if __name__ == "__main__":
    raise SystemExit(main())
