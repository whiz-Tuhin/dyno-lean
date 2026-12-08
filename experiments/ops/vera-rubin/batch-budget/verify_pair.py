"""Check a fixed-workload Rubin budget comparison from its original receipts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


WINDOWS = ("before", "after-near-limit", "after-concurrency")
BOUNDS = (8192, 16384, float("inf"))
HISTOGRAM = re.compile(r'^vllm:iteration_tokens_total_bucket\{([^}]+)\}\s+(\S+)$')


def read_json(path):
    return json.loads(path.read_bytes())


def histogram(path):
    series = {}
    buckets = {}
    for line in path.read_text().splitlines():
        if match := HISTOGRAM.fullmatch(line):
            labels = dict(re.findall(r'(\w+)="([^"]*)"', match[1]))
            bound = float(labels.pop("le"))
            if bound in BOUNDS:
                if buckets and labels != series or bound in buckets:
                    raise ValueError(f"{path}: expected one aggregated vLLM engine series")
                series = labels
                value = float(match[2])
                if value < 0 or not value.is_integer():
                    raise ValueError(f"{path}: invalid engine-step count")
                buckets[bound] = int(value)
    if buckets.keys() != set(BOUNDS):
        raise ValueError(f"{path}: missing the vLLM 8192, 16384 or +Inf iteration bucket")
    return series, buckets


def interval(before, after):
    labels, first = before
    later_labels, last = after
    if labels != later_labels:
        raise ValueError("the engine histogram labels changed during the phase")
    low, high, total = (last[bound] - first[bound] for bound in BOUNDS)
    if any(last[bound] < first[bound] for bound in BOUNDS) or not 0 <= low <= high <= total or total <= 0:
        raise ValueError("the engine counters reset or did not record the measured phase")
    return {"steps": total, "stepsAbove8192": total - low, "stepsAbove16384": total - high}


def measure_arm(path, budget, plan):
    result = read_json(path / "long-context.json")
    stats = (path / "worker.log").read_text()
    runtime = read_json(path / "probe_results.json")
    budgets = {int(value) for value in re.findall(r"max_num_batched_tokens=(\d+)", stats)}
    if (result["kind"] != "vera-rubin-fixed-workload-proxy-arm" or result["batchTokens"] != budget
            or result["contextLimit"] != 1048576 or result["model"] != plan["model"]
            or result["concurrency"] != 16 or budgets != {budget}
            or runtime["versions"] != plan["runtimeVersions"]):
        raise ValueError(f"{path.name}: the recorded runtime differs from the plan")
    near, wave = result["nearLimit"], result["concurrent"]
    measured = [near, *wave]
    fields = ("id", "promptTokens", "promptSha256", "completionTokens", "finishReason")
    if [{key: row[key] for key in fields} for row in measured] != plan["requests"]:
        raise ValueError(f"{path.name}: the checked Rubin offers or terminal accounting changed")
    if len(wave) != 16 or min(row["finishNs"] for row in wave) <= max(row["startNs"] for row in wave):
        raise ValueError(f"{path.name}: the concurrent wave did not reach 16 in-flight requests")
    before, middle, after = (histogram(path / f"{name}.prom") for name in WINDOWS)
    isolated, loaded = interval(before, middle), interval(middle, after)
    if max(isolated["stepsAbove16384"], loaded["stepsAbove16384"]):
        raise ValueError(f"{path.name}: observed processing above the larger configured budget")
    kv = re.findall(r"GPU KV cache size: ([\d,]+) tokens", stats)
    if len(kv) != 1:
        raise ValueError(f"{path.name}: expected the one-engine KV capacity")
    names = ["long-context.json", "probe_results.json", "worker.log", "gpu-uuids.txt",
             *(f"{name}.prom" for name in WINDOWS)]
    return {
        "budget": budget, "isolated": isolated, "concurrent": loaded,
        "kvTokenSlotsReported": int(kv[0].replace(",", "")),
        "nearLimitFirstTextMs": near["firstTextMs"],
        "concurrentFirstTextMedianMs": statistics.median(row["firstTextMs"] for row in wave),
        "concurrentFirstTextMaxMs": max(row["firstTextMs"] for row in wave),
        "concurrentElapsedMs": (max(row["finishNs"] for row in wave) - min(row["startNs"] for row in wave)) / 1e6,
        "visibleOutputHashes": {row["id"]: row["visibleTextSha256"] for row in measured},
        "receipts": {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in names},
    }


def verify(root):
    with (root / "gpus.csv").open() as file:
        gpus = list(csv.DictReader(file, skipinitialspace=True))
    if (len(gpus) != 4 or len({gpu["uuid"] for gpu in gpus}) != 4
            or any("NVIDIA VR" not in gpu["name"] for gpu in gpus)):
        raise ValueError("expected a single fixed four-GPU Rubin allocation")
    workload = (root / "workload.json").read_bytes()
    plan = json.loads(workload)
    if (plan["order"] != [8192, 16384, 16384, 8192]
            or (root / "image.sha256").read_text().split()[0] != plan["imageSha256"]):
        raise ValueError("the proxy must run in the sealed ABBA order")
    arms = []
    arm_uuids = None
    for index, budget in enumerate(plan["order"], 1):
        path = root / f"{index}-{budget}"
        uuids = (path / "gpu-uuids.txt").read_text().split()
        if len(uuids) != 4 or set(uuids) != {gpu["uuid"] for gpu in gpus} or arm_uuids not in (None, uuids):
            raise ValueError(f"{path.name}: GPU identities or order changed")
        arm_uuids = uuids
        arms.append(measure_arm(path, budget, plan))
    valid = all(
        arm["isolated"]["stepsAbove8192"] > 0 and arm["concurrent"]["stepsAbove8192"] > 0
        if arm["budget"] == 16384 else
        arm["isolated"]["stepsAbove8192"] == arm["concurrent"]["stepsAbove8192"] == 0
        for arm in arms
    )
    return {
        "schemaVersion": 1, "kind": "vera-rubin-fixed-workload-proxy",
        "slurmJobId": root.name.removeprefix("job-"), "model": plan["model"], "order": plan["order"],
        "imageSha256": plan["imageSha256"],
        "workloadSha256": hashlib.sha256(workload).hexdigest(),
        "stageManifestSha256": hashlib.sha256((root / "inputs.sha256").read_bytes()).hexdigest(),
        "reportedKvCapacityMatched": len({arm["kvTokenSlotsReported"] for arm in arms}) == 1,
        "stepEngagementPassed": valid,
        "visibleOutputsMatched": all(arm["visibleOutputHashes"] == arms[0]["visibleOutputHashes"] for arm in arms),
        "arms": arms,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    receipt = verify(args.output_dir)
    (args.output_dir / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return 0 if receipt["stepEngagementPassed"] else 65


if __name__ == "__main__":
    raise SystemExit(main())
