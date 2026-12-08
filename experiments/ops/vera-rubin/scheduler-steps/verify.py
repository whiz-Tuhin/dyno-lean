"""Qualify the frozen output control, the source-readback and joined scheduler-return ledger."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def read(path):
    return json.loads(path.read_bytes())


def joined_native(frontend, worker, offer):
    f = ANSI.sub("", frontend).splitlines()
    relevant = [l for l in f if f'x_request_id="{offer}"' in l]
    terminals = [l for l in relevant if "route request completed" in l]
    if (len(terminals) != 1 or "request.attempt=0" not in terminals[0]
            or "migration.is_retry=false" not in terminals[0] or 'request.outcome="success"' not in terminals[0]):
        raise ValueError("expected one successful physical offer dispatch")
    rows = [l for l in relevant if "request completed request_id=" in l and "status=success" in l]
    if len(rows) != 1:
        raise ValueError("expected one frontend count and native request ID")
    native = re.search(r"request completed request_id=([\w-]+)", rows[0]).group(1)
    target = re.search(r" worker_id=(\d+)", terminals[0]).group(1)
    if (f"prefill_worker_id={target} decode_worker_id={target}" not in rows[0]
            or f"request_id={native}" not in terminals[0]
            or not re.search(rf"request received request_id={re.escape(native)}\b", ANSI.sub("", worker))):
        raise ValueError("native frontend, physical aggregate worker and backend request disagree")
    return native


def check_ledger(ledger, offer, native, budget, source_hashes):
    expected_classes = {"vllm.v1.core.sched.scheduler.Scheduler", "vllm.v1.core.sched.async_scheduler.AsyncScheduler"}
    before, after = ledger["begin"], ledger["end"]
    rows = ledger["steps"]
    if (ledger["loadedSourceSha256"] != source_hashes or ledger["error"] or not isinstance(ledger["pid"], int) or ledger["pid"] <= 0
            or ledger["schedulerClass"] not in expected_classes
            or [r[0] for r in rows] != list(range(1, after["seq"] + 1))
            or not 0 <= before["seq"] < after["seq"]
            or not before["clockNs"] <= offer["startNs"] < offer["finishNs"] <= after["clockNs"]):
        raise ValueError("step coverage, clock bracket or engine identity failed")
    selected = rows[before["seq"]:]
    if any(r[1] > s[1] for r, s in zip(rows, rows[1:])):
        raise ValueError("non-monotonic scheduler return observations")
    counts = Counter()
    values = []
    caps = set()
    for _, stamp, cap, batch, total, items in selected:
        by_id = dict(items)
        if (not before["clockNs"] <= stamp <= after["clockNs"] or type(cap) is not int or cap <= 0 or batch != budget
                or len(items) != len(by_id) or total != sum(by_id.values()) or total < 0
                or any(type(n) is not int or n <= 0 for n in by_id.values())):
            raise ValueError("unmatched cap, native issued sum, time or request mapping")
        caps.add(cap)
        counts.update(by_id)
        values.append(total)
    if len(caps) != 1:
        raise ValueError("native scheduler cap changed during the single controlled start")
    native_cap, = caps
    if len(counts) != 1:
        raise ValueError("isolated window had no attributable request or additional scheduled traffic")
    identity, = counts
    if (not re.fullmatch(re.escape(native) + r"(?:-[0-9a-f]{8})?", identity)
            or ledger["requestLengths"][identity] != offer["promptTokens"]):
        raise ValueError("issued work cannot be joined to the measured offer")
    if sum(x > 0 for x in values) < 2:
        raise ValueError("too few nonempty steps to exercise chunked scheduling")
    if any(identity in dict(r[-1]) for r in rows[:before["seq"]]):
        raise ValueError("scored request already had scheduled work before the begin marker")
    observer_cpu_ns = after["observerThreadCpuNs"] - before["observerThreadCpuNs"]
    if observer_cpu_ns < 0:
        raise ValueError("observer CPU counter reset")
    return {"returnedSteps": len(values), "nonemptySteps": sum(x > 0 for x in values), "zeroSteps": values.count(0),
            "issuedTokens": sum(values), "maxIssued": max(values), "configuredBatchTokens": budget,
            "nativeScheduledCap": native_cap, "stepsAboveNativeCap": sum(x > native_cap for x in values),
            "stepsAboveConfiguredBatchTokens": sum(x > budget for x in values),
            "observerThreadCpuNs": observer_cpu_ns, "meanObserverCpuNsPerReturn": observer_cpu_ns / len(values),
            "nativeRequestId": native, "engineRequestId": identity}


def visible_check(offer, plan, workload):
    spec = workload["requests"][0]
    return (all(offer[k] == v for k, v in spec.items())
            and offer["visibleTextSha256"] == plan["historicalVisibleSha256"])


def result_for(root, mode):
    from histogram import histogram, interval

    directory = root / mode
    plan, workload, offer = read(root / "diagnostic.json"), read(root / "workload.json"), read(directory / "offer.json")
    with (root / "gpus.csv").open() as f:
        gpus = list(csv.DictReader(f, skipinitialspace=True))
    if (len(gpus) != 4 or any(r["name"] != "NVIDIA VR NVL72" for r in gpus)
            or len({r["uuid"] for r in gpus}) != 4
            or (directory / "gpu-uuids.txt").read_text().splitlines() != [r["uuid"] for r in gpus]):
        raise ValueError("expected the same four actual Rubin GPUs")
    worker = (directory / "worker.log").read_text()
    runtime = read(directory / "probe_results.json")
    imports = read(directory / "imports.json")
    expected = dict(plan["imageSources"])
    if mode == "on":
        expected["core/sched/scheduler.py"] = plan["instrumentedSchedulerSha256"]
    if (imports != {"mode": mode, "moduleDigests": expected, "asyncInheritsSchedule": True}
            or runtime["versions"] != workload["runtimeVersions"]
            or set(re.findall(r"max_num_batched_tokens=(\d+)", worker)) != {"8192"}):
        raise ValueError("unmatched image source, runtime or worker budget")
    native = joined_native((directory / "frontend.log").read_text(), worker, offer["id"])
    before, after = histogram(directory / "before.prom"), histogram(directory / "after.prom")
    metrics = interval(before, after)
    def histogram_sum(which):
        matches = []
        for line in (directory / which).read_text().splitlines():
            match = re.fullmatch(r'vllm:iteration_tokens_total_sum\{([^}]+)\}\s+(\S+)', line)
            if match and dict(re.findall(r'(\w+)="([^"]*)"', match[1])) == before[0]:
                value = float(match[2])
                if not value.is_integer():
                    raise ValueError("histogram sum is not an integer token count")
                matches.append(int(value))
        only, = matches
        return only
    token_sum = histogram_sum("after.prom") - histogram_sum("before.prom")
    if token_sum < 0:
        raise ValueError("token histogram sum reset during isolated window")
    ok = visible_check(offer, plan, workload)
    out = {"mode": mode, "sameSettingHistoricalVisibleControl": ok, "visibleTextSha256": offer["visibleTextSha256"],
           "clientElapsedMs": offer["elapsedMs"], "metricsSamples": metrics["steps"],
           "metricsSamplesAbove8192": metrics["stepsAbove8192"], "prometheusTokenSum": token_sum, "nativeRequestId": native}
    if mode == "on":
        off = read(root / "off" / "offer.json")
        ok = ok and visible_check(off, plan, workload)
        out["sameSettingVisibleOffOnMatch"] = offer["visibleTextSha256"] == off["visibleTextSha256"]
        details = check_ledger(read(directory / "schedule.json"), offer, native, plan["budget"],
                               {"schedule": plan["instrumentedSchedulerSha256"], "observer": plan["observerSha256"]})
        out.update(scheduler=details, clientOnMinusOffMs=offer["elapsedMs"]-off["elapsedMs"],
                   histogramCountEqualsScheduleReturns=metrics["steps"] == details["returnedSteps"])
        ok = ok and details["stepsAboveNativeCap"] == 0
    paths = ["imports.json", "offer.json", "before.prom", "after.prom", "probe_results.json", "worker.log", "frontend.log",
             "gpu-uuids.txt"] + (["schedule.json"] if mode == "on" else [])
    out["captureSha256"] = {p: sha256((directory / p).read_bytes()).hexdigest() for p in paths}
    (directory / "checked.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    if not ok:
        raise ValueError("same-setting output control or observed scheduler cap failed; see checked.json")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("off","on"))
    args = parser.parse_args()
    print(json.dumps(result_for(args.root, args.mode), sort_keys=True))
