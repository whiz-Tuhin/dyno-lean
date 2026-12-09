"""Verify four GLM serving arms from native profiles, then score them with Lean."""

import argparse
from collections import Counter
from datetime import datetime
from decimal import Decimal
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import PROFILE, PROFILE_WINDOW, load_one, sha256 as file_sha256
from .check_glm_c640_overlap import qualify
from .check_glm_pair_witness import LEAN
from .glm_agentx_send_capture import JOURNAL_DIR
from .glm_fixed_offers import check_sends, normalize_journals, sealed_plan
from .pin_glm_rubin_dataset import verify_log as verify_rubin_workload
from .prepare_glm_c640_overlap import MODES
from .prepare_glm_rubin_overlap import ALLOCATION as RUBIN_ALLOCATION, PACKET_KIND as RUBIN_KIND, WORKLOAD as RUBIN_WORKLOAD


def nanos(value, unit, *, allow_zero=False):
    magnitude = Decimal(str(value))
    if not magnitude.is_finite() or magnitude < 0 or (magnitude == 0 and not allow_zero):
        raise ValueError("invalid measured latency or duration")
    return round(magnitude * {"ms": 1_000_000, "s": 1_000_000_000}[unit])


def p90(values):
    values.sort()
    if not values:
        raise ValueError("expected a nonempty measured latency distribution")
    lower, remainder = divmod(9 * (len(values) - 1), 10)
    upper = min(lower + 1, len(values) - 1)
    return (values[lower] * (10 - remainder) + values[upper] * remainder + 5) // 10


def profile_counts(client, slo):
    counts = Counter()
    tokens = qualified = 0
    keys = set()
    first_token, inter_token = [], []
    with ZipFile(client) as archive, archive.open(PROFILE) as stream:
        for line in stream:
            row = json.loads(line)
            meta = row["metadata"]
            request = meta["x_request_id"]
            phase = meta["benchmark_phase"]
            if not isinstance(request, str) or not request or request in keys or phase not in ("profiling", "warmup"):
                raise ValueError("the client export has a missing, repeated, or unclassified request")
            keys.add(request)
            metrics = row["metrics"]
            if meta["was_cancelled"] or meta["context_overflow_skip"] or row.get("error"):
                counts["error"] += 1
                continue
            counts[phase] += 1
            if phase != "profiling":
                continue
            output = metrics["output_token_count"]
            if output["unit"] != "tokens" or type(output["value"]) is not int or output["value"] < 0:
                raise ValueError("expected the native output-token count for every successful offer")
            tokens += output["value"]
            ttft = metrics["time_to_first_token"]
            ttft_ns = nanos(ttft["value"], ttft["unit"])
            first_token.append(ttft_ns)
            if output["value"] > 1:
                decode = metrics["decode_duration"]
                inter_token.append(round(nanos(decode["value"], decode["unit"], allow_zero=True) / (output["value"] - 1)))
            if slo is not None:
                total = metrics["request_latency"]
                if (ttft_ns <= slo["ttftNs"]
                        and nanos(total["value"], total["unit"]) <= slo["responseNs"]):
                    qualified += 1
    return counts, tokens, qualified if slo is not None else None, p90(first_token), p90(inter_token)


def read_json(path):
    return load_one(path) if path.suffix == ".zip" else json.loads(path.read_bytes())


def require_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected a SHA-256 digest from the realized run")
    return value


def normalize_arm(packet, phase, directory, slo, window_path, *, lean=LEAN):
    planned = read_json(packet / "packet.json")
    rubin = planned.get("kind") == RUBIN_KIND
    if "pairWitnessStride" not in planned or planned.get("kind") not in ("glm-c640-overlap-serving-packet", RUBIN_KIND):
        raise ValueError("GLM serving needs a sealed native peer-witness packet")
    allocation = RUBIN_ALLOCATION if rubin else {"nodes": 12, "gpus": 48, "concurrency": 640}
    if planned["allocation"] != allocation or (rubin and (planned["cluster"] != "rhea" or planned["workload"] != RUBIN_WORKLOAD)):
        raise ValueError("unexpected GLM allocation or workload")
    concurrency, gpu_count = allocation["concurrency"], allocation["gpus"]
    native_job = read_json(directory / "job.json")
    benchmark = read_json(directory / "benchmark.json")
    identity = read_json(directory / "identity.json")
    evaluation = read_json(directory / "evaluation.json")
    client = directory / "client.zip"
    job = str(native_job["slurm_job_id"])
    if (native_job["outcome"] != "success" or native_job["conc"] != concurrency or benchmark["conc"] != concurrency
            or benchmark["num_gpus"] != gpu_count or native_job["recipe_fingerprint"] != benchmark["recipe_fingerprint"]):
        raise ValueError(f"the native reports disagree or do not describe GLM c{concurrency} in {phase}")
    versions = native_job["versions"]
    if rubin:
        reference = planned["rheaEngineBuild"]
        expected = {"tensorrtLlm": planned["engineRevision"], "srtSlurm": planned["srtRevision"],
                    "agentxAiperf": planned["clientRevision"]}
        runtime = {"imageSha256": reference["imageSha256"], "workload": planned["workload"], "stack": expected}
        if versions["srt_slurm_sha"] != expected["srtSlurm"]:
            raise ValueError(f"the native SRT revision differs from the sealed Rubin recipe in {phase}")
        verify_rubin_workload(directory / "client.log", job, planned["workload"])
    else:
        expected = planned["referenceWorkloadStack"]
        runtime = planned["identity"]
        if (versions["image_digest"] != runtime["container"]["image"].split("@", 1)[1]
                or [versions[k] for k in ("inferencex_sha", "srt_slurm_sha", "agentx_harness")]
                != [expected[k] for k in ("inferencex", "srtSlurm", "agentxHarness")]):
            raise ValueError(f"the image or workload stack differs from the sealed recipe in {phase}")
    if (str(identity["jobId"]) != job or str(evaluation["jobId"]) != job or
            identity["runtimeIdentity"] != runtime or evaluation["valid"] is not True):
        raise ValueError(f"missing runtime identity or valid evaluation in {phase}")
    gpus = identity["gpusByHost"]
    all_gpus = [gpu for host in gpus.values() for gpu in host]
    if len(gpus) != allocation["nodes"] or any(len(host) != 4 for host in gpus.values()) or len(set(all_gpus)) != gpu_count:
        raise ValueError("the allocation must record four distinct GPUs per physical host")
    with ZipFile(client) as archive:
        window_path.write_bytes(archive.read(PROFILE_WINDOW))
    window = read_json(window_path)
    start, end = window["benchmark_start_time_unix"], window["benchmark_end_time_unix"]
    allocated, released = (datetime.fromisoformat(native_job[field]).timestamp()
                           for field in ("slurm_started_at", "slurm_ended_at"))
    if not allocated <= start < end <= released:
        raise ValueError(f"the measured window belongs outside the Slurm allocation in {phase}")
    readback = qualify(packet, phase, job, window_path, sorted(directory.glob("prefill-*.log")), lean=lean)
    if not set(readback["measuredLoadsByHost"]) <= set(gpus):
        raise ValueError("the live prefill readback originates outside the sealed GPU inventory")
    counts, tokens, qualified, p90_ttft, p90_itl = profile_counts(client, slo)
    accounting = benchmark["request_accounting"]
    if (counts["profiling"], counts["warmup"], counts["error"], sum(counts.values())) != tuple(
            accounting[field] for field in ("records_profiled", "records_warmup_dropped",
                                             "records_error_dropped", "records_total")):
        raise ValueError(f"the native client export and request accounting differ in {phase}")
    if window["completed"] != counts["profiling"]:
        raise ValueError("the measured engagement window identifies a different request count")
    metrics = benchmark["request_metrics"]
    duration = Decimal(str(metrics["throughput"]["duration_seconds"]))
    rate = Decimal(str(metrics["throughput"]["output"]["tokens_per_second"]))
    duration_ns = nanos(duration, "s")
    if not rate.is_finite() or rate < 0 or abs(tokens - rate * duration) > (
            (rate + duration) * Decimal("0.00001") + 1):
        raise ValueError("the independently counted tokens differ from the rounded native rate")
    # The native export rounds seconds to five decimal places.
    for name, measured in (("ttft", p90_ttft), ("itl", p90_itl)):
        if abs(nanos(metrics["latency"][name]["p90"], "s") - measured) > 5_001:
            raise ValueError(f"the independently measured {name} percentile differs from the rounded native report")
    contract = {"workloadSha256": require_digest(identity["workloadSha256"]),
                "evaluationSuiteSha256": require_digest(evaluation["suiteSha256"]),
                "runtimeIdentity": identity["runtimeIdentity"], "stack": expected, "dataset": benchmark["dataset"]}
    offer_match = None
    if plan := sealed_plan(packet, planned):
        sends = normalize_journals(plan, directory / JOURNAL_DIR, client, job)
        offer_match = check_sends(plan, json_bytes(sends), client, job,
                                  (nanos(allocated, "s"), nanos(released, "s")))
    return {
        "jobId": job, "contractSha256": sha256(json_bytes(contract)), "gpuInventorySha256": sha256(json_bytes(gpus)),
        "overlayManifestSha256": readback["overlayManifestSha256"],
        "nativeBenchmarkSha256": file_sha256(directory / "benchmark.json"),
        "evaluationReceiptSha256": file_sha256(directory / "evaluation.json"),
        "identityReceiptSha256": file_sha256(directory / "identity.json"),
        "clientExportSha256": file_sha256(client), "gpuCount": gpu_count, "concurrency": concurrency,
        "overlapMode": readback["overlapMode"], "overlappedPeerPairs": readback["overlappedPeerPairs"],
        **({"pairWitness": readback["pairWitness"]} if "pairWitness" in readback else {}),
        "records": sum(counts.values()), "completed": counts["profiling"], "errors": counts["error"],
        "warmup": counts["warmup"], "durationNs": duration_ns, "outputTokens": tokens,
        "ttftP90Ns": p90_ttft, "itlP90Ns": p90_itl,
        "measuredWindow": {"startNs": nanos(start, "s"), "endNs": nanos(end, "s")},
        "qualifiedRequests": qualified, "evaluation": evaluation["cases"], "matchedOffers": offer_match,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "arm-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reverse-arm-root", type=Path, help="second run with overlap at both endpoints")
    parser.add_argument("--goodput-slo", type=Path)
    parser.add_argument("--lean", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    slo = read_json(args.goodput_slo) if args.goodput_slo else None
    if slo is not None and (set(slo) != {"ttftNs", "responseNs"} or
                            not all(type(value) is int and value > 0 for value in slo.values())):
        raise ValueError("provide the fixed TTFT and response thresholds in nanoseconds")
    with TemporaryDirectory(prefix="dyno-glm-serving-") as temp:
        window = Path(temp) / "window.json"
        arms = [normalize_arm(args.packet, mode, args.arm_root / mode, slo, window, lean=args.lean) for mode in MODES]
        reverse = [normalize_arm(args.packet, mode, args.reverse_arm_root / mode, slo, window, lean=args.lean)
                   for mode in MODES] if args.reverse_arm_root is not None else None
        payload = {"schemaVersion": 1, "kind": "glm-serving-overlap", "arms": arms,
                   "reverseArms": reverse, "requireBalancedOrder": True,
                   "goodputContractSha256": sha256(json_bytes(slo)) if slo is not None else None}
        receipt = Path(temp) / "observations.json"
        receipt.write_bytes(json_bytes(payload))
        run = subprocess.run([str(args.lean), "check-glm-serving-overlap", str(receipt)],
                             capture_output=True, text=True, timeout=45)
        verdict = json.loads(run.stdout)
    args.output.write_bytes(json_bytes({**payload, "goodputSlo": slo, "leanVerdict": verdict}))
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
