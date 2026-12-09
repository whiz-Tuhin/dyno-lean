"""Verify fixed-load selective G2 restore from sealed native Rubin measurements."""

import csv
import hashlib
import json
import re
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from .campaign_loop import now, write_json
from .collect_kvcr_engine_calibration import offload_configuration
from .collect_kvcr_returning_turn import SELECTIVE, scheduler_hashes_from_log
from .collect_kvcr_serving_arm64 import SSH
from .collect_kvcr_serving_arm64 import TRACKER as RUNTIME
from .collect_rubin_fixed_seed import TERMINAL
from .kvcr_engine_calibration import g2_gauges
from .kvcr_g2_single_slot import CHECKER
from .kvcr_loaded_restore import (
    ARM_ORDER,
    BUDGET_ARM_ORDER,
    CAPACITY_ARM_ORDER,
    COMPLETION_SLO_NS,
    G2_SLOTS,
    LARGE_PRIMARY_BYTES,
    OFFERS,
    PREFIXES,
    PRIMARY_BYTES,
    RATES,
    TTFT_SLO_NS,
    inputs,
)
from .kvcr_promotion_budget import LIMIT
from .kvcr_returning_turn import (
    BLOCK_BYTES,
    BLOCK_TOKENS,
    OUTPUT_TOKENS,
    delta,
    payload,
)
from .kvcr_serving_pressure import HEX
from .kvcr_smoke import counter_delta, counters
from .live_http_ab import percentile

TRACKER = "kvcr-loaded-restore"
CAPACITY = "kvcr-loaded-primary-capacity"
BUDGET = "kvcr-loaded-promotion-budget"
ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(ARM_ORDER, 1))
CAPACITY_ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(CAPACITY_ARM_ORDER, 1))
BUDGET_ROUNDS = tuple(f"{arm}-{i}" for i, arm in enumerate(BUDGET_ARM_ORDER, 1))
PROMOTION_COUNTERS = {
    "successfulVllmPromotions": ("vllm:kv_offload_tiering_promotion_latency_seconds_count", "tier", "1:kvcr"),
    "successfulKvcrDeliveries": ("vllm:kvcr_duration_seconds_count", "scope", "local_deliver"),
}


def tracker_name(rate, drained=False, *, capacity=False, budget=False):
    if budget:
        return f"{BUDGET}-{rate}.json"
    if capacity:
        return f"{CAPACITY}-{rate}.json"
    return f"{TRACKER}-{rate}{'-drained' if drained else ''}.json"


def names_for(capacity, *, budget=False):
    rounds = BUDGET_ROUNDS if budget else CAPACITY_ROUNDS if capacity else ROUNDS
    files = ("probe.json", "backend.txt", "policy.txt", "connector.json", "setup.json", "before.prom",
             "after.prom", "loaded-offers.json")
    if budget:
        files += ("budget.txt",)
    return ("order.txt", "inputs.sha256", "image-sha256.txt", "gpus.csv",
            *(f"{name}/{file}" for name in rounds for file in files))


def extract(raw, capacity=False, *, budget=False):
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as archive:
        files = {}
        for name in names_for(capacity, budget=budget):
            member = archive.getmember(name)
            if not member.isfile() or member.size > 4 * 1024 * 1024:
                raise ValueError("Unexpected loaded restore archive member")
            files[name] = archive.extractfile(member).read()
    return files


def checked_serving(rows):
    with TemporaryDirectory(prefix="kvcr-loaded-lean-") as temp:
        path = Path(temp) / "offers.json"
        path.write_text(json.dumps({
            "schemaVersion": 1, "kind": "fixed-offer-http", "requests": OFFERS, "outputTokens": OUTPUT_TOKENS,
            "ttftSloNs": TTFT_SLO_NS, "responseSloNs": COMPLETION_SLO_NS, "observations": rows,
        }))
        run = subprocess.run([CHECKER, "check-live-serving", path], capture_output=True, text=True,
                             check=False, timeout=15)
    verdict = json.loads(run.stdout)
    if verdict["status"] != "accepted" or run.returncode:
        raise ValueError("Lean did not accept the fixed-offer response ledger")
    return verdict


def native_promotions(before, after):
    samples = [
        {key: {labels: value for labels, value in series.items() if dict(labels).get("result") == "success"}
         for key, series in counters(exposition, PROMOTION_COUNTERS).items()}
        for exposition in (before, after)
    ]
    return counter_delta(*samples, PROMOTION_COUNTERS)


def response_tokens(row):
    if "error" in row:
        return None
    tokens = row.get("outputIds")
    if (not isinstance(tokens, list) or len(tokens) != OUTPUT_TOKENS or row.get("completionTokens") != OUTPUT_TOKENS
            or row.get("finish") != "length" or any(type(token) is not int or token < 0 for token in tokens)
            or hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest() != row["outputSha256"]):
        raise ValueError("The output token IDs do not match the streamed digest")
    return tokens


def inspect_workload(files, name, rate, *, allow_failures=False):
    def read(file):
        return files[f"{name}/{file}"]

    record = json.loads(read("loaded-offers.json"))
    setup = json.loads(read("setup.json"))
    widths, seeds, churn, returning = inputs()
    actual = [*seeds, *churn]
    if record["model"] != "/model" or record["offeredRps"] != rate or record["prefixWidths"] != widths:
        raise ValueError("The loaded model, rate or prefix mix changed")
    model = record["model"]
    if len(setup) != len(actual) or any(
        row["payloadSha256"] != hashlib.sha256(payload(model, tokens)).hexdigest()
        or row["usage"]["prompt_tokens"] != len(tokens) or row["finish"] != "length"
        or row["completionTokens"] != OUTPUT_TOKENS
        for row, tokens in zip(setup, actual, strict=True)
    ):
        raise ValueError("The seeded setup and churn ledger changed")
    rows = record["observations"]
    hashes = [hashlib.sha256(payload(model, tokens)).hexdigest() for tokens in returning]
    if (len(rows) != OFFERS or [row["ordinal"] for row in rows] != list(range(OFFERS))
            or (not allow_failures and any("error" in row for row in rows))
            or record["requestSha256"] != hashes
            or any(row.get("payloadSha256") != digest or not HEX.fullmatch(row.get("outputSha256", ""))
                   for row, digest in zip(rows, hashes, strict=True) if "error" not in row)):
        raise ValueError("The matched measured request or output ledger is incomplete")
    wall = record["wallNs"]
    if (type(wall) is not int or wall < (OFFERS - 1) * 1_000_000_000 // rate
            or max(row["dispatchDelayNs"] for row in rows) > 15_000_000):
        raise ValueError("The client did not sustain the fixed offer clock")

    return record, widths, actual, returning


def inspect_round(files, name, rate, allocated_gpus):
    record, widths, actual, returning = inspect_workload(files, name, rate)
    rows = record["observations"]
    before, after = (files[f"{name}/{phase}.prom"].decode() for phase in ("before", "after"))
    seeded_blocks = sum(len(tokens) // BLOCK_TOKENS for tokens in actual)
    initial, final = (g2_gauges(scrape) for scrape in (before, after))
    if any(gauges is None or gauges["local_g2_total_slots"] != G2_SLOTS or gauges["in_flight_ops"]
           for gauges in (initial, final)) or initial["local_g2_allocated_slots"] != seeded_blocks:
        raise ValueError("The native worker did not retain the full priming and churn ledger")
    traffic = delta(before, after)
    computed = traffic["computedPromptTokens"]
    external = traffic["externalPromptTokens"]
    gpu_cached = traffic["gpuCachedPromptTokens"]
    transferred = traffic["localRestoredBlocks"]
    if (computed + external + gpu_cached != sum(map(len, returning)) or gpu_cached != 0
            or external > transferred * BLOCK_TOKENS or traffic["tierReadBytes"] != transferred * BLOCK_BYTES):
        raise ValueError("Native KVCR bytes or vLLM prompt-token sources do not balance")
    verdict = checked_serving(rows)
    p90 = percentile([r["ttftNs"] + r["dispatchDelayNs"] for r in rows], .9)
    tail = percentile([r["elapsedNs"] + r["dispatchDelayNs"] for r in rows], .9)
    return {"quality": [row["outputSha256"] for row in rows], "leanVerdict": verdict, "native": traffic,
            "offerTtftP90Ms": p90, "offerCompletionP90Ms": tail,
            "p90ByPrefixMs": {str(prefix): percentile(
                [r["ttftNs"] + r["dispatchDelayNs"] for r, width in zip(rows, widths, strict=True) if width == prefix], .9)
                for prefix in PREFIXES},
            "goodputPerAllocatedGpuSecond": verdict["details"]["qualified"] * 1e9 / (record["wallNs"] * allocated_gpus)}


def summarize(rounds, capacity=False, *, budget=False):
    arms = BUDGET_ARM_ORDER if budget else CAPACITY_ARM_ORDER if capacity else ARM_ORDER
    if [row["arm"] for row in rounds] != list(arms) or any(row["quality"] != rounds[0]["quality"] for row in rounds):
        raise ValueError("Output token digests or the matched study order changed")

    def compare(control, candidate):
        a, b = rounds[control], rounds[candidate]
        return {"controlRound": control + 1, "comparisonRound": candidate + 1,
                "ttftP90ChangeMs": b["offerTtftP90Ms"] - a["offerTtftP90Ms"],
                "completionP90ChangeMs": b["offerCompletionP90Ms"] - a["offerCompletionP90Ms"],
                "goodputChange": b["goodputPerAllocatedGpuSecond"] - a["goodputPerAllocatedGpuSecond"],
                "externalTokenChange": b["native"]["externalPromptTokens"] - a["native"]["externalPromptTokens"],
                "kvcrReadBlockChange": b["native"]["localRestoredBlocks"] - a["native"]["localRestoredBlocks"],
                "promotionAllocationFailureChange": (b["native"]["promotionAllocationFailures"]
                                                     - a["native"]["promotionAllocationFailures"]),
                "ttftP90ChangeByPrefixMs": {
                    str(width): b["p90ByPrefixMs"][str(width)] - a["p90ByPrefixMs"][str(width)] for width in PREFIXES}}

    pairs = [compare(2, 3), compare(5, 4)]
    return {"sameBuildControl": compare(0, 1), "pairs": pairs,
            "medianTtftP90ChangeMs": median(row["ttftP90ChangeMs"] for row in pairs),
            "medianGoodputChange": median(row["goodputChange"] for row in pairs),
            "readsReducedInBothPairs": all(row["kvcrReadBlockChange"] < 0 for row in pairs),
            "allocationFailuresReducedInBothPairs": all(row["promotionAllocationFailureChange"] < 0 for row in pairs),
            "externalTokenReuseIncreasedInBothPairs": all(row["externalTokenChange"] > 0 for row in pairs),
            "rounds": [{k: v for k, v in row.items() if k != "quality"} for row in rounds]}


def qualify_inputs(files, job, runtime, qualification, capacity=False, *, budget=False):
    names = BUDGET_ROUNDS if budget else CAPACITY_ROUNDS if capacity else ROUNDS
    arms = BUDGET_ARM_ORDER if budget else CAPACITY_ARM_ORDER if capacity else ARM_ORDER
    if (hashlib.sha256(files["inputs.sha256"]).hexdigest() != job["inputManifestSha256"]
            or files["image-sha256.txt"].decode().strip() != runtime["imageSha256"]
            or files["order.txt"].decode().splitlines() != [f"{name}:stock" for name in names]
            or qualification["kind"] != SELECTIVE or qualification["leanVerdict"]["status"] != "accepted"):
        raise ValueError("The loaded runtime, study order, or selective qualifier changed")
    gpu_rows = list(csv.reader(files["gpus.csv"].decode().splitlines()))
    devices = len({row[1].strip() for row in gpu_rows})
    if len(gpu_rows) != devices or devices != job["allocatedGpuCount"]:
        raise ValueError("Loaded allocation GPU count is wrong")
    rounds = []
    shared_config = None
    for name, arm in zip(names, arms, strict=True):
        config = json.loads(files[f"{name}/connector.json"])
        actual_bytes = config["kv_connector_extra_config"].pop("cpu_bytes_to_use")
        expected_bytes = LARGE_PRIMARY_BYTES if arm == "large" else PRIMARY_BYTES
        if (actual_bytes != expected_bytes or offload_configuration(config) != G2_SLOTS
                or (shared_config is not None and config != shared_config)):
            raise ValueError("The loaded KVCR tier settings changed")
        shared_config = config
        policy_arm = "control" if capacity or budget else arm
        if (json.loads(files[f"{name}/probe.json"]) != runtime["observations"]["stock"]
                or b"TRITON_ATTN" not in files[f"{name}/backend.txt"]
                or scheduler_hashes_from_log(files[f"{name}/policy.txt"], policy_arm) != {qualification["schedulerSha256"]}):
            raise ValueError("A loaded arm used an unqualified vLLM scheduler or policy")
        if budget:
            label = b"DYNO_LEAN_KVCR_BUDGET "
            rows = files[f"{name}/budget.txt"].splitlines()
            expected = {"mode": arm, "reservationLimit": LIMIT if arm == "bounded" else None,
                        "managerSha256": job["managerSha256"]}
            if not rows or any(not row.startswith(label) or json.loads(row[len(label):]) != expected for row in rows):
                raise ValueError("A KVCR retry arm used another manager or reservation limit")
        rounds.append((name, arm, actual_bytes))
    return devices, rounds


def inspect(files, job, runtime, qualification, capacity=False, *, budget=False):
    devices, planned = qualify_inputs(files, job, runtime, qualification, capacity, budget=budget)
    rounds = []
    for name, arm, primary_bytes in planned:
        row = {"arm": arm, "primaryBytes": primary_bytes, **inspect_round(files, name, job["rate"], devices)}
        if budget:
            for offer in json.loads(files[f"{name}/loaded-offers.json"])["observations"]:
                response_tokens(offer)
        if capacity or budget:
            row["native"].update(native_promotions(*(files[f"{name}/{phase}.prom"].decode()
                                                  for phase in ("before", "after"))))
        rounds.append(row)
    return {"schemaVersion": 1, "kind": BUDGET if budget else CAPACITY if capacity else TRACKER,
            "slurmJobId": job["jobId"], "offeredRps": job["rate"],
            "offersPerRound": OFFERS, "allocatedGpuCount": devices, "activeGpuCount": 1,
            "ttftSloNs": TTFT_SLO_NS, "completionSloNs": COMPLETION_SLO_NS, "g2Slots": G2_SLOTS,
            "selectiveQualificationJobId": job["selectiveQualificationJobId"], **summarize(rounds, capacity, budget=budget)}


def budget_diagnostic(files, job, runtime, qualification, reason):
    _, plan = qualify_inputs(files, job, runtime, qualification, budget=True)
    rounds = []
    outputs = []
    for name, arm, primary_bytes in plan:
        record, widths, setup, _ = inspect_workload(files, name, job["rate"], allow_failures=True)
        rows = record["observations"]
        before, after = (files[f"{name}/{phase}.prom"].decode() for phase in ("before", "after"))
        initial, final = (g2_gauges(metrics) for metrics in (before, after))
        if (not initial or not final or initial["in_flight_ops"] or final["in_flight_ops"]
                or initial["local_g2_allocated_slots"] != sum(len(tokens) // BLOCK_TOKENS for tokens in setup)):
            raise ValueError("Retry experiment lost priming or had undrained native transfers")
        outputs.append([response_tokens(row) for row in rows])
        rounds.append({"round": name, "arm": arm, "primaryBytes": primary_bytes, "offered": len(rows),
                       "errors": [{"ordinal": row["ordinal"], "prefixTokens": widths[row["ordinal"]],
                                   "error": row["error"]} for row in rows if "error" in row],
                       "native": {**delta(before, after), **native_promotions(before, after)}})
    comparisons = []
    for control, comparison in ((0, 1), (2, 3), (5, 4)):
        different = [{"ordinal": i, "prefixTokens": widths[i], "controlOutputIds": a, "comparisonOutputIds": b}
                     for i, (a, b) in enumerate(zip(outputs[control], outputs[comparison], strict=True))
                     if a is not None and b is not None and a != b]
        comparisons.append({"controlRound": plan[control][0], "comparisonRound": plan[comparison][0],
                            "differentOutputs": different})
    return {"schemaVersion": 1, "kind": BUDGET + "-diagnostic", "slurmJobId": job["jobId"], "offeredRps": job["rate"],
            "limit": LIMIT, "sourcePromotionTraceJobId": job["sourcePromotionTraceJobId"],
            "qualificationFailure": reason, "rounds": rounds, "pairs": comparisons}


def collect(state, rate, drained=False, *, capacity=False, budget=False):
    path = state / tracker_name(rate, drained, capacity=capacity, budget=budget)
    if not path.is_file():
        return
    job = json.loads(path.read_bytes())
    if job.get("collection") != "pending":
        return
    job_id, digest = job["jobId"], job["inputManifestSha256"]
    if (rate not in RATES or (capacity and rate != 96) or rate != job["rate"] or (capacity and budget)
            or job.get("drainedPriming", False) != drained or job.get("capacity", False) != capacity
            or job.get("budget", False) != budget or (budget and not HEX.fullmatch(job["managerSha256"]))
            or job["cluster"] != "rhea" or not re.fullmatch(r"\d+", job_id) or not HEX.fullmatch(digest)):
        raise ValueError("Invalid loaded restore job identity")
    if job["state"] not in TERMINAL:
        query = f"sacct -X -j {job_id} -nP -o JobIDRaw,State,ExitCode,NodeList,Account,Partition"
        rows = subprocess.check_output([*SSH, query], timeout=15, text=True).splitlines()
        matches = [row.split("|") for row in rows if row.startswith(job_id + "|")]
        if len(matches) != 1:
            return
        _, status, code, node, account, partition = matches[0]
        if (account, partition) != (job["account"], job["partition"]):
            raise ValueError("The loaded job used another account or partition")
        job.update(state=status.split()[0].rstrip("+"), exitCode=code, node=node, updatedAt=now())
        write_json(path, job)
    if job["state"] not in TERMINAL:
        return
    if job["state"] != "COMPLETED" or job["exitCode"] != "0:0":
        job.update(collection="job_failed")
        write_json(path, job)
        return
    destination = state / (BUDGET if budget else CAPACITY if capacity else TRACKER) / job_id
    destination.mkdir(parents=True, exist_ok=True)
    mode = "retry" if budget else "capacity" if capacity else "loaded"
    stage = f"/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-kvcr-{mode}-{digest[:12]}/{mode}-{rate}-{job_id}"
    native = subprocess.check_output([*SSH, f"cd {stage} && tar -czf - {' '.join(names_for(capacity, budget=budget))}"], timeout=30)
    (destination / "native.tar.gz").write_bytes(native)
    provenance = {"nativeArchiveSha256": hashlib.sha256(native).hexdigest(), "inputManifestSha256": digest}
    runtime = json.loads((state / RUNTIME / job["runtimeJobId"] / "result.json").read_bytes())
    qualification = json.loads((state / SELECTIVE / job["selectiveQualificationJobId"] / "result.json").read_bytes())
    try:
        files = extract(native, capacity, budget=budget)
        receipt = inspect(files, job, runtime, qualification, capacity, budget=budget)
    except (KeyError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        job.update(collection="unqualified", reason=str(error))
        if budget and job["reason"] in ("The matched measured request or output ledger is incomplete",
                                       "Output token digests or the matched study order changed"):
            diagnostic_path = destination / "diagnostic.json"
            try:
                diagnostic = budget_diagnostic(files, job, runtime, qualification, job["reason"])
            except (KeyError, ValueError) as diagnostic_error:
                job.update(diagnosticFailure=str(diagnostic_error))
            else:
                write_json(diagnostic_path, {**diagnostic, **provenance})
                job.update(diagnosticSha256=hashlib.sha256(diagnostic_path.read_bytes()).hexdigest())
    else:
        receipt.update(**provenance, drainedPriming=drained)
        if budget:
            receipt.update(limit=LIMIT, sourcePromotionTraceJobId=job["sourcePromotionTraceJobId"], managerSha256=job["managerSha256"])
        write_json(destination / "result.json", receipt)
        job.update(collection="checked", resultSha256=hashlib.sha256((destination / "result.json").read_bytes()).hexdigest())
    write_json(path, job)
