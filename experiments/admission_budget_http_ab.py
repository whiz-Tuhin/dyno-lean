"""Measure HTTP deadline delivery and recovery on matched Dynamo frontends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time

from .live_http_ab import LOOPBACK, cpu_ticks, read_completion
from .paired_cpu import CHECKER, ROOT, paired_interval, sha256
from .qualify_admission_budget_http import (
    BUDGET_MS, DEADLINE, EXPIRIES, native_environment, series, stack, wait_for_busy_prefill,
)

SEED = 54271
MAX_DISPATCH_SKEW_NS = 50_000_000
OUTPUT_TOKENS = 4
REFERENCE_OUTPUTS = {"anchor": [22, 23, 24, 25], "recovery": [26, 27, 28, 29]}


def payload(model, tokens, replay=None):
    return json.dumps({
        "model": model, "prompt": tokens, "max_tokens": OUTPUT_TOKENS, "temperature": 0,
        "stream": True, "stream_options": {"include_usage": True},
        "nvext": {"extra_fields": ["completion_token_ids"],
                  "annotations": [f"output_replay_id:{replay}"] if replay else []},
    }, separators=(",", ":")).encode()


def offer(port, body, wave, ordinal, origin, gate=None):
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=25)
    tokens = []
    try:
        connection.connect()
        if gate is not None:
            gate.wait()
        sent = time.perf_counter_ns()
        connection.request("POST", "/v1/completions", body=body, headers={
            "Content-Type": "application/json", "X-Request-Id": f"admission-{wave}-{ordinal}",
        })
        response = connection.getresponse()
        if response.status == 200:
            completion = read_completion(response, sent, on_tokens=lambda _, ids: tokens.extend(ids))
            if completion["completionTokens"] != len(tokens):
                raise ValueError(f"stream token count differs from usage at {wave}/{ordinal}")
            elapsed = completion["elapsedNs"]
            ttft = completion["ttftNs"]
            deadline_exceeded = False
        else:
            error_body = response.read()
            elapsed = time.perf_counter_ns() - sent
            ttft = 0
            deadline_exceeded = (response.status == 429 and
                                 json.loads(error_body).get("message") == "request deadline exceeded")
        return {"outcome": {"offerId": ordinal, "status": response.status, "done": response.status == 200,
                            "deadlineExceeded": deadline_exceeded},
                "dispatchNs": sent - origin, "elapsedNs": elapsed, "ttftNs": ttft, "tokens": tokens,
                "payloadSha256": hashlib.sha256(body).hexdigest()}
    finally:
        connection.close()


def run_wave(port, model, pool, wave, contenders):
    rng = random.Random(SEED + wave)
    anchor_body = payload(model, rng.choices(range(16, 40), k=1024), replay="anchor")
    contender_bodies = [payload(model, rng.choices(range(16, 40), k=64)) for _ in range(contenders)]
    recovery_body = payload(model, rng.choices(range(16, 40), k=64), replay="recovery")
    policy_count = sum(series(port, EXPIRIES, DEADLINE))
    origin = time.perf_counter_ns()
    gate = threading.Barrier(contenders + 1, timeout=10)
    futures = [pool.submit(offer, port, body, wave, ordinal, origin, gate)
               for ordinal, body in enumerate(contender_bodies, 1)]
    anchor = pool.submit(offer, port, anchor_body, wave, 0, origin)
    try:
        active = wait_for_busy_prefill(port, anchor)
        gate.wait()
    except BaseException:
        gate.abort()
        raise
    expired = [future.result() for future in futures]
    completed = anchor.result()
    recovery = offer(port, recovery_body, wave, contenders + 1, origin)
    return {"waveId": wave, "activePrefillTokens": active, "anchor": completed, "contenders": expired,
            "recovery": recovery, "dueTimePassedCount": sum(series(port, EXPIRIES, DEADLINE)) - policy_count}


def run_arm(directory, label, server_env, worker_env, model_path, replay, waves, contenders):
    with (stack(directory, server_env, worker_env, model_path, True, replay) as (port, model, pid, policy_sha),
          ThreadPoolExecutor(max_workers=contenders + 1) as pool):
        warmup = offer(port, payload(model, [16, 17] * 32, replay="recovery"), "warmup", 0,
                       time.perf_counter_ns())
        if warmup["tokens"] != REFERENCE_OUTPUTS["recovery"]:
            raise RuntimeError("the Mocker did not load the frozen response replay")
        before = cpu_ticks(pid)
        observations = [run_wave(port, model, pool, wave, contenders) for wave in range(waves)]
        result = {"label": label, "cpuTicks": cpu_ticks(pid) - before, "policySha256": policy_sha,
                  "waves": observations}
    (directory / "observations.json").write_text(json.dumps(result) + "\n")
    return result


def p95(values):
    ordered = sorted(values)
    return ordered[(95 * len(ordered) + 99) // 100 - 1]


def arm_summary(arm):
    waves = arm["waves"]
    expired = [offer for wave in waves for offer in wave["contenders"]]
    return {"deadlineP95Ns": p95([offer["elapsedNs"] for offer in expired]),
            "recoveryP95Ns": p95([wave["recovery"]["ttftNs"] for wave in waves]),
            "dispatchSkewNs": max(max(row["dispatchNs"] for row in wave["contenders"])
                                  - min(row["dispatchNs"] for row in wave["contenders"]) for wave in waves)}


def matched_summary(control, comparisons):
    def ratio(pair, key):
        first, second = map(arm_summary, pair)
        if pair[0]["label"] == "candidate":
            first, second = second, first
        return second[key] / first[key]

    summaries = {}
    for key in ("deadlineP95Ns", "recoveryP95Ns"):
        drift = [ratio(pair, key) for pair in control]
        changes = [ratio(pair, key) for pair in comparisons]
        summaries[key] = {"controlRatios": drift, "candidateRatios": changes,
                          "maxControlDrift": max(abs(value - 1) for value in drift)}
        if changes:
            summaries[key].update(pairedMedian=statistics.median(changes),
                                  pairedInterval=paired_interval(changes, SEED))
    return summaries


def classify(summary):
    deadline = summary["deadlineP95Ns"]
    recovery = summary["recoveryP95Ns"]
    if not deadline["candidateRatios"]:
        return "stock_calibration"
    deadline_drift = deadline["maxControlDrift"]
    if all(ratio > 1 + deadline_drift for ratio in deadline["candidateRatios"]):
        return "slower_deadline_delivery"
    if (all(ratio < 1 - deadline_drift for ratio in deadline["candidateRatios"])
            and all(ratio <= 1 + recovery["maxControlDrift"] for ratio in recovery["candidateRatios"])):
        return "faster_deadline_delivery"
    return "mixed_or_within_stock_drift"


def run(args):
    args.output.mkdir()
    baseline_env, baseline_sha = native_environment(args.baseline, args.pythonpath)
    candidate_env, candidate_sha = native_environment(args.candidate, args.pythonpath)
    if args.pairs and baseline_sha == candidate_sha:
        raise ValueError("comparison requires distinct native binaries")
    envs = {"baseline": baseline_env, "candidate": candidate_env}
    replay = args.output / "mocker-output.jsonl"
    replay.write_text("".join(json.dumps({"request_id": label, "output_length": len(tokens),
                                         "output_token_ids": tokens}) + "\n"
                              for label, tokens in REFERENCE_OUTPUTS.items()))

    def pairs(phase, orders):
        captured = []
        for index, order in enumerate(orders):
            print(f"{phase} {index + 1}/{len(orders)} {order}", flush=True)
            captured.append([
                run_arm(args.output / f"{phase}-{index + 1}-{position + 1}-{label}", label, envs[label],
                        baseline_env, args.model, replay, args.waves, args.contenders)
                for position, label in enumerate(order)
            ])
        return captured

    control = pairs("aa", [("baseline", "baseline")] * args.controls)
    comparison = pairs("ab", [("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
                              for index in range(args.pairs)])
    observations = {"kind": "admission-budget-http-ab-observations", "schemaVersion": 1,
                    "contenders": args.contenders, "waves": args.waves, "budgetMs": BUDGET_MS,
                    "maxDispatchSkewNs": MAX_DISPATCH_SKEW_NS, "controls": control, "comparisons": comparison}
    ledger = args.output / "observations.json"
    ledger.write_text(json.dumps(observations, separators=(",", ":")) + "\n")
    checked = subprocess.run([CHECKER, "check-admission-budget-http-ab", ledger], capture_output=True,
                             text=True, timeout=30)
    verdict = json.loads(checked.stdout)
    (args.output / "verdict.json").write_text(checked.stdout)
    print(checked.stdout, end="", flush=True)
    checked.check_returncode()
    arm_summaries = [arm_summary(arm) for pair in control + comparison for arm in pair]
    if arm_summaries != verdict["details"]["arms"]:
        raise ValueError("Lean and Python disagree on per-arm observations")
    summary = matched_summary(control, comparison)
    report = {"kind": "dynamo-admission-budget-http-ab", "schemaVersion": 1,
              "measurementScope": "Dynamo HTTP deadline delivery and recovery with one same-build CPU Mocker worker",
              "outcome": classify(summary),
              "nativeSha256": {"baseline": baseline_sha, "candidate": candidate_sha, "worker": baseline_sha},
              "mockerOutputSha256": sha256(replay),
              "budgetMs": BUDGET_MS, "contendersPerWave": args.contenders, "wavesPerArm": args.waves,
              "controlPairs": args.controls, "comparisonPairs": args.pairs,
              "cpuAffinity": sorted(os.sched_getaffinity(0)), "clockTicksPerSecond": os.sysconf("SC_CLK_TCK"),
              "frontendCpuTicksByArm": [arm["cpuTicks"] for pair in control + comparison for arm in pair],
              "comparisons": summary, "leanVerdict": verdict}
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--pythonpath", required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "examples/live-mocker-tokenizer")
    parser.add_argument("--pairs", type=int, default=6, help="set zero for stock calibration only")
    parser.add_argument("--controls", type=int, default=4)
    parser.add_argument("--waves", type=int, default=4)
    parser.add_argument("--contenders", type=int, default=32)
    args = parser.parse_args()
    if args.pairs < 0 or args.controls < 1 or args.waves < 1 or not 1 <= args.contenders <= 64:
        parser.error("require at least one control and wave, 1–64 contenders, and nonnegative pairs")
    if args.pairs and (args.pairs < 2 or args.controls < 2):
        parser.error("a comparison requires both run orders and at least two stock pairs")
    for var in ("output", "baseline", "candidate", "model"):
        setattr(args, var, getattr(args, var).resolve())
    run(args)


if __name__ == "__main__":
    main()
