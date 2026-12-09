"""Verify the G3 load crossover's native priming, outcomes and fixed clock."""

import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from .campaign_loop import ROOT
from .collect_kvcr_engine_calibration import offload_configuration
from .collect_kvcr_loaded_restore import response_tokens
from .collect_kvcr_rubin_gds import collect_probe
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g3_loaded import (ARMS, COMPLETION_SLO_NS, G2_SLOTS, G3_SLOTS, GATE_REQUEST, LARGE_PRIMARY_BYTES,
                             OFFERS, RATE, RATES, TTFT_SLO_NS, disk_seeds, inputs)
from .kvcr_g3_returning_turn import BLOCK_BYTES, case_metrics
from .kvcr_returning_turn import payload
from .kvcr_serving_pressure import HEX, read_history
from .kvcr_smoke import counter_delta, counters
from .live_http_ab import percentile

KIND = "kvcr-g3-loaded"
TRACKER = f"{KIND}.json"
BATCH_INVARIANT_KIND = f"{KIND}-batch-invariant"
BATCH_INVARIANT_TRACKER = f"{BATCH_INVARIANT_KIND}.json"
BATCH_INVARIANT_RUNS = {rate: BATCH_INVARIANT_KIND if rate == RATE else f"{BATCH_INVARIANT_KIND}-{rate}"
                        for rate in RATES}
NATIVE_POLICY_KIND = f"{KIND}-native-policy"
NATIVE_POLICY_TRACKER = f"{NATIVE_POLICY_KIND}.json"
NATIVE_POLICY_RATE = 192
NATIVE_SOURCES = {"vllmAdapter": "runner/native-vllm/manager.py", "kvcrApi": "runner/native-kvcr/kvcr/api.py",
                  "kvcrCore": "runner/native-kvcr/kvcr/runtime/core.py"}
ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(ARMS, 1))
DISK_OPERATIONS = {"diskCompletedOperations": ("vllm:kvcr_duration_seconds_count", "scope", "g3_deliver")}
FILES = ("order.txt", "inputs.sha256", "image-sha256.txt", "storage.json", "gpus.csv", "batch-invariant.json",
         *(f"{name}/{file}" for name in ROUNDS for file in (
             "probe.json", "backend.txt", "connector.json", "g3-admission.txt", "history.log", "end-history.ack",
             "priming.json", "loaded-offers.json", "before.prom", "after.prom", "worker.log")))


def checked(capture):
    with tempfile.TemporaryDirectory(prefix="kvcr-g3-loaded-check-") as directory:
        path = Path(directory) / "receipt.json"
        path.write_text(json.dumps(capture))
        run = subprocess.run([ROOT / ".lake/build/bin/dyno-lean", "check-kvcr-g3-loaded", path],
                             capture_output=True, check=False, timeout=30)
    verdict = json.loads(run.stdout)
    if run.returncode or verdict["status"] != "accepted":
        raise ValueError(verdict["reason"])
    return verdict


def hash_request(tokens):
    return hashlib.sha256(payload("/model", tokens)).hexdigest()


def assess_round(files, name, arm, widths, seeds, churn, offers, rate):
    milestone = json.loads(files[f"{name}/priming.json"])
    ack = json.loads(files[f"{name}/end-history.ack"])
    owner, history = read_history(files[f"{name}/history.log"].decode(), ack["agent"])
    if (owner["pid"] != ack["pid"] or ack["through"] != len(history) or milestone["historyThrough"] != len(history)
            or [row["sequence"] for row in history] != list(range(1, len(history) + 1))):
        raise ValueError("The native key history was incomplete or continued into the timed window")
    primed = {int(i): (start, stop) for i, (start, stop) in milestone["checkpoints"].items()}
    ordered = list(primed.values())
    if (list(primed) != list(seeds) or any(not 0 <= start < stop <= len(history) for start, stop in ordered)
            or any(a[1] != b[0] for a, b in zip(ordered, ordered[1:]))):
        raise ValueError("The per-offer disk priming checkpoints changed")
    expected = disk_seeds(history, primed, widths, len(history))
    if ({str(i): keys for i, keys in expected.items()} != milestone["diskKeysByOffer"]
            or milestone["setupSha256"] != [hash_request(tokens) for tokens in (*seeds.values(), *churn, GATE_REQUEST)]):
        raise ValueError("Disk residency or seeded request identity changed")
    data = json.loads(files[f"{name}/loaded-offers.json"])
    hashes = [hash_request(tokens) for tokens in offers]
    if (data["arm"] != arm or data["model"] != "/model" or data["offeredRps"] != rate or data["prefixWidths"] != widths
            or data["requestSha256"] != hashes or len(data["observations"]) != OFFERS):
        raise ValueError("A measured round changed its engine, intended offers, or treatment")
    ledger = []
    for row, digest in zip(data["observations"], hashes, strict=True):
        tokens = response_tokens(row)
        if tokens is not None and row["payloadSha256"] != digest:
            raise ValueError("The client observed a response to a different offer")
        ledger.append({"ordinal": row["ordinal"], "dispatchDelayNs": row["dispatchDelayNs"],
                       "ttftNs": row.get("ttftNs", 0), "elapsedNs": row.get("elapsedNs", 0), "outputIds": tokens or []})
    before, after = (files[f"{name}/{phase}.prom"].decode() for phase in ("before", "after"))
    for state in (before, after):
        gauges = g2_gauges(state)
        if gauges is None or gauges["local_g2_total_slots"] != G2_SLOTS or gauges["in_flight_ops"]:
            raise ValueError("The measurement counters did not bracket a drained worker")
    operations = counter_delta(counters(before, DISK_OPERATIONS), counters(after, DISK_OPERATIONS), DISK_OPERATIONS)
    return {"arm": arm, "keysByOffer": [expected.get(i, []) for i in range(OFFERS)],
            "historyThrough": len(history), "wallNs": data["wallNs"], "offers": ledger,
            "metrics": {**case_metrics(before, after), **operations}}


def summarize(capture, verdict):
    rows = []
    details = verdict["details"]
    widths = capture["prefixWidths"]
    qualified = zip(details["onTimeByRound"], details["onTimeByPrefixWidth"], strict=True)
    for arm, (count, by_width) in zip(capture["rounds"], qualified, strict=True):
        complete = [offer for offer in arm["offers"] if len(offer["outputIds"]) == 2]
        on_time = [offer for offer in complete if offer["ttftNs"] + offer["dispatchDelayNs"] <= TTFT_SLO_NS
                   and offer["elapsedNs"] + offer["dispatchDelayNs"] <= COMPLETION_SLO_NS]
        cohorts = (0, 256, 768)
        independent = [sum(widths[offer["ordinal"]] == width for offer in on_time) for width in cohorts]
        if len(on_time) != count or independent != by_width:
            raise ValueError("The independent SLO count disagrees with Lean")
        by_prefix = {}
        for width, on_time_count in zip(cohorts, by_width, strict=True):
            cohort = [offer for offer in complete if widths[offer["ordinal"]] == width]
            by_prefix[str(width)] = {
                "offered": widths.count(width), "completed": len(cohort), "onTime": on_time_count,
                "offerTtftP90Ms": percentile([o["ttftNs"] + o["dispatchDelayNs"] for o in cohort], .9) if cohort else None,
                "offerCompletionP90Ms": percentile([o["elapsedNs"] + o["dispatchDelayNs"] for o in cohort], .9) if cohort else None,
            }
        rows.append({"arm": arm["arm"], "onTime": count, "failedOffers": OFFERS - len(complete),
                     "byPrefixWidth": by_prefix,
                     "goodputPerAllocatedGpuSecond": count * 1e9 / (capture["allocatedGpus"] * arm["wallNs"]),
                     "offerTtftP90Ms": percentile([o["ttftNs"] + o["dispatchDelayNs"] for o in complete], .9) if complete else None,
                     "offerCompletionP90Ms": percentile([o["elapsedNs"] + o["dispatchDelayNs"] for o in complete], .9) if complete else None,
                     "diskReadBlocks": arm["metrics"]["diskDeliveredBlocks"],
                     "diskCompletedOperations": arm["metrics"]["diskCompletedOperations"],
                     "externalPromptTokens": arm["metrics"]["externalPromptTokens"]})

    def compare(ref, candidate):
        base, new = rows[ref], rows[candidate]
        metrics = ("goodputPerAllocatedGpuSecond", "offerTtftP90Ms", "offerCompletionP90Ms", "onTime", "diskReadBlocks")
        different_outputs = [index for index, (before, after) in enumerate(zip(
            capture["rounds"][ref]["offers"], capture["rounds"][candidate]["offers"], strict=True))
                             if before["outputIds"] != after["outputIds"]]
        return {"referenceRound": ref + 1, "candidateRound": candidate + 1,
                "outputDifferences": [{"ordinal": index, "prefixWidth": widths[index]} for index in different_outputs],
                "delta": {name: new[name] - base[name] if new[name] is not None and base[name] is not None else None
                          for name in metrics}}

    if capture["offeredRps"] != RATE:
        per_offer_second = capture["offeredRps"] / (OFFERS * capture["allocatedGpus"])
        for row in rows:
            row["onTimeRateInFixedOfferWindow"] = row["onTime"] * per_offer_second
    return {"sameBuildControl": compare(0, 1), "pairs": [compare(2, 3), compare(5, 4)], "rounds": rows}


def inspect(files, job, runtime):
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]):
        raise ValueError("The loaded G3 experiment used different sealed inputs or runtime")
    native = job.get("nativeReadPolicy") is True
    kind = NATIVE_POLICY_KIND if native else KIND
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        return {"kind": kind, "jobId": job["jobId"], "phase": "serving", "status": "unqualified", "exitCode": job["exitCode"],
                "startedRounds": files["order.txt"].decode().splitlines()}
    if files["order.txt"].decode().splitlines() != [f"{name}:stock" for name in ROUNDS]:
        raise ValueError("The loaded disk comparison changed its arm order")
    invariant = job.get("batchInvariant") is True
    rate = job.get("offeredRps", RATE)
    if type(rate) is not int or rate not in RATES or (rate != RATE and not invariant):
        raise ValueError("Unexpected fixed-load experiment rate")
    if native and (not invariant or rate != NATIVE_POLICY_RATE):
        raise ValueError("The native G3 policy trial requires the fixed 192 requests/s batch-invariant workload")
    if invariant:
        if json.loads(files["batch-invariant.json"]) != {
                "enabled": True, "attentionBackend": "TRITON_ATTN", "backendSupportsBatchInvariance": True}:
            raise ValueError("The requested batch-invariant backend did not qualify")
    elif "batch-invariant.json" in files:
        raise ValueError("Unexpected batch-invariant evidence in the default comparison")
    if native:
        replay = json.loads((ROOT / "experiments/results/kvcr-vllm-g3-read-policy.json").read_bytes())
        sources = replay["sources"]
        entries = set(files["inputs.sha256"].decode().splitlines())
        if any(f"{sources[key]}  {path}" not in entries for key, path in NATIVE_SOURCES.items()):
            raise ValueError("The sealed source packet differs from the checked peer-policy replay")

    widths, seeds, churn, offers = inputs()
    configs, rounds, adapters = [], [], set()
    for name, arm in zip(ROUNDS, ARMS, strict=True):
        if (json.loads(files[f"{name}/probe.json"]) != runtime["observations"]["stock"]
                or b"TRITON_ATTN" not in files[f"{name}/backend.txt"]):
            raise ValueError("The worker did not use the qualified stack and attention settings")
        acknowledgment = json.loads(files[f"{name}/end-history.ack"])
        if acknowledgment.get("batchInvariant", False) is not invariant:
            raise ValueError("The priming worker and planned batch-invariant modes differ")
        config = json.loads(files[f"{name}/connector.json"])
        extra = config["kv_connector_extra_config"]
        [kvcr] = extra["secondary_tiers"]
        if (offload_configuration(config) != G2_SLOTS or extra["cpu_bytes_to_use"] != LARGE_PRIMARY_BYTES
                or kvcr["policy"] != "g3_fifo" or kvcr.pop("g3") != {"backend": "POSIX",
                    "capacity_bytes_per_file": G3_SLOTS * BLOCK_BYTES, "paths": [f"/output/{name}/g3.data"]}):
            raise ValueError("Disk and host tier geometry differs from the frozen G3 workload")
        if native:
            expected_policy = arm == "restore"
            if (kvcr.pop("allow_g3_reads", None) is not expected_policy
                    or acknowledgment.get("allowG3Reads") is not expected_policy):
                raise ValueError("The connector and worker did not agree on native G3 admission")
        elif "allow_g3_reads" in kvcr or "allowG3Reads" in acknowledgment:
            raise ValueError("Unexpected native policy in the stock-adapter trial")
        configs.append(config)
        prefix = "DYNO_LEAN_KVCR_G3_ADMISSION "
        hooks = [json.loads(line.removeprefix(prefix)) for line in files[f"{name}/g3-admission.txt"].decode().splitlines()
                 if line.startswith(prefix)]
        if not hooks or any(item["mode"] != arm or not HEX.fullmatch(item["adapterSha256"]) for item in hooks):
            raise ValueError("The worker did not load the expected G3-only treatment")
        if native:
            if any(item.get("nativeSources") != sources or item["adapterSha256"] != sources["vllmAdapter"] for item in hooks):
                raise ValueError("The worker did not import the checked native KVCR and vLLM sources")
        elif any("nativeSources" in item for item in hooks):
            raise ValueError("Unexpected native source evidence in the stock-adapter trial")
        adapters.update(item["adapterSha256"] for item in hooks)
        rounds.append(assess_round(files, name, arm, widths, seeds, churn, offers, rate))
    if len(adapters) != 1 or any(config != configs[0] for config in configs):
        raise ValueError("Source or serving configuration changed across treatment arms")
    gpus = [line for line in files["gpus.csv"].decode().splitlines() if line.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("The allocation did not record distinct GPU identities")
    capture = {"kind": KIND, "schemaVersion": 1, "offeredRps": rate, "blockBytes": BLOCK_BYTES,
               "ttftSloNs": TTFT_SLO_NS, "completionSloNs": COMPLETION_SLO_NS, "allocatedGpus": len(gpus),
               "prefixWidths": widths, "rounds": rounds}
    verdict = checked(capture)
    details = verdict["details"]
    qualified = details["qualityMatches"] and details["storageEngaged"] and details["creditedReuseInEveryRestore"]
    return {**capture, "kind": kind, "jobId": job["jobId"], "adapterSha256": adapters.pop(),
            **({"batchInvariant": True} if invariant else {}),
            **({"nativeReadPolicy": True, "nativeSources": sources} if native else {}),
            "scope": "fixed real Dynamo/vLLM offers with pre-verified disk keys and priming history disabled in the measured window",
            "filesystem": json.loads(files["storage.json"])["filesystems"][0]["fstype"],
            "phase": "complete", "status": "qualified" if qualified else "diagnostic",
            "leanVerdict": verdict, "comparisons": summarize(capture, verdict)}


def collect(state):
    return collect_probe(state, kind=KIND, tag="serving-g3-loaded", output_tag="g3-loaded", files_to_collect=FILES,
                         result_name="order.txt", check=inspect, success_status="qualified", max_size=4_194_304)


def collect_batch_invariant(state, rate=RATE):
    kind = BATCH_INVARIANT_RUNS[rate]
    output = kind.removeprefix("kvcr-")
    tag = f"serving-{output}" if rate == RATE else "g3-load-holdout"
    return collect_probe(state, kind=kind, tag=tag, output_tag=output, files_to_collect=FILES,
                         result_name="order.txt", check=inspect, success_status="qualified", max_size=4_194_304)


def collect_native_policy(state):
    output = NATIVE_POLICY_KIND.removeprefix("kvcr-")
    return collect_probe(state, kind=NATIVE_POLICY_KIND, tag=f"serving-{output}", output_tag=output,
                         files_to_collect=FILES, result_name="order.txt", check=inspect,
                         success_status="qualified", max_size=4_194_304)


def verify_archive(path, receipt, runtime):
    if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["rawSha256"]:
        raise ValueError("The archived fixed-offer disk capture changed")
    with tarfile.open(path, mode="r:gz") as archive:
        files = {}
        for member in archive:
            if member.name not in FILES or member.name in files or not member.isfile() or member.size > 4_194_304:
                raise ValueError("Unexpected fixed-offer disk evidence member")
            files[member.name] = archive.extractfile(member).read()
    job = {"jobId": receipt["jobId"], "inputManifestSha256": receipt["inputManifestSha256"], **receipt["clusterJob"]}
    job["offeredRps"] = receipt["offeredRps"]
    if receipt.get("batchInvariant") is True:
        job["batchInvariant"] = True
    if receipt.get("nativeReadPolicy") is True:
        job["nativeReadPolicy"] = True
    observed = inspect(files, job, runtime)
    if any(receipt.get(key) != value for key, value in observed.items()):
        raise ValueError("The published fixed-offer comparison differs from the archive")
    return observed
