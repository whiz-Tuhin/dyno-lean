"""Check a drained vLLM G2 calibration window against native KVCR key history."""

import argparse
import gzip
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from .kvcr_g2_single_slot import CHECKER, PREFIX, ROOT
from .kvcr_vllm_deposit_pressure import (
    BATCHES,
    CAPACITY,
    WARMUP,
    core_identity,
    run_profile,
)

HISTORY = re.compile(r"KVCR_KEY_HISTORY event=(\w+) agent=(\S+) pid=(\d+) sequence=(\d+) "
                     r"batch_offset=(\d+) tier=(\S+) reason=(\S+) key_sha256=([0-9a-f,]+) request_id=\S+ op=\S+\s*$")
HEX = re.compile(r"[a-f0-9]{64}")
CHECK = "check-kvcr-g2-serving-pressure"
NAME = "kvcr-serving-pressure-qualification"


def read_history(log, agent):
    pid = None
    rows = []
    for line in log.splitlines():
        if "KVCR_KEY_HISTORY event=" not in line:
            continue
        match = HISTORY.search(line)
        if not match:
            raise ValueError("Incomplete KVCR key history line")
        event, source, process, sequence, _, tier, reason, digests = match.groups()
        if source != agent:
            continue
        if pid is not None and pid != process:
            raise ValueError("The requested KVCR agent changed process during its capture")
        pid = process
        keys = digests.split(",")
        if any(not HEX.fullmatch(key) for key in keys):
            raise ValueError("Invalid native KVCR key digest")
        rows.append({"sequence": int(sequence), "tier": tier, "event": event, "reason": reason, "keys": keys})
    if not rows:
        raise ValueError("Selected KVCR agent emitted no history")
    return {"agent": agent, "pid": int(pid)}, rows


def witness(log, agent, slots, before, after, expect_eviction):
    identity, events = read_history(log, agent)
    return {"worker": identity, "slots": slots, "warmupThrough": before["through"],
            "measuredThrough": after["through"], "measuredStartAllocated": before["allocated"],
            "measuredEndAllocated": after["allocated"], "expectEviction": expect_eviction,
            "events": [row for row in events if row["sequence"] <= after["through"]]}


def checked(witness, expected="accepted"):
    with TemporaryDirectory(prefix="dyno-lean-kvcr-pressure-") as directory:
        path = Path(directory) / "witness.json"
        path.write_text(json.dumps(witness))
        result = subprocess.run([CHECKER, CHECK, path], capture_output=True, timeout=15, check=False)
        verdict = json.loads(result.stdout)
    status = verdict["status"]
    if (status not in {"accepted", "rejected"} or (expected is not None and status != expected)
            or result.returncode != (0 if status == "accepted" else 1)):
        raise ValueError(f"Unexpected runtime pressure verdict: {verdict}")
    return verdict


def capture(checkout, adapter, cpus):
    sys.path.insert(0, str(checkout / "src"))
    from kvcr.runtime import core

    if Path(core.__file__).resolve() != checkout / "src/kvcr/runtime/core.py":
        raise ValueError("Native pressure capture loaded the wrong KVCR source")
    os.environ["KVCR_KEY_HISTORY"] = "1"
    history = logging.getLogger(core.__name__)
    history.setLevel(logging.DEBUG)
    records = {}
    agent = "kvcr-vllm-pressure"
    for profile, slots in CAPACITY.items():
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        snapshots = {}

        def checkpoint(batch, runner, *, stream=stream, slots=slots, snapshots=snapshots):
            if batch not in (WARMUP, WARMUP + BATCHES):
                return
            kvcr_core = runner._core
            pools = kvcr_core._local_dram._pools
            if kvcr_core._outstanding_operations or pools.source_operations:
                raise ValueError("Native store fixture had pending work at the phase boundary")
            _, events = read_history(stream.getvalue(), agent)
            capacity = pools.telemetry_state()
            if capacity["local_g2_total_slots"] != slots:
                raise ValueError("Native G2 slot gauge disagrees with the chosen capacity")
            snapshots[batch] = {"through": events[-1]["sequence"], "allocated": capacity["local_g2_allocated_slots"]}

        history.addHandler(handler)
        try:
            run_profile(adapter, slots, cpus, on_drained_batch=checkpoint)
        finally:
            history.removeHandler(handler)
        records[profile] = witness(stream.getvalue(), agent, slots, snapshots[WARMUP], snapshots[WARMUP + BATCHES],
                                   profile == "steadyEviction")
    print(PREFIX + json.dumps(records))


def qualify(stock, candidate, adapter, cpus):
    arms = {}
    for name, source in (("stock", stock), ("candidate", candidate)):
        before = core_identity(source)
        run = subprocess.run([sys.executable, "-B", "-m", "experiments.kvcr_serving_pressure", str(source), "--worker",
                              "--adapter", str(adapter), "--cpus", *map(str, cpus)], cwd=ROOT, timeout=60,
                             text=True, capture_output=True, check=False,
                             env=dict(os.environ, UCX_TLS="self,tcp", UCX_NET_DEVICES="lo", PYTHONHASHSEED="0"))
        if run.returncode:
            raise RuntimeError(run.stdout[-1500:] + run.stderr[-3500:])
        [line] = [line for line in run.stdout.splitlines() if line.startswith(PREFIX)]
        profiles = json.loads(line.removeprefix(PREFIX))
        if core_identity(source) != before:
            raise ValueError("KVCR source changed during replay")
        arms[name] = {"source": before, "profiles": {key: {"witness": row, "verdict": checked(row)}
                                                    for key, row in profiles.items()}}
    return arms


def summarize(arms):
    profiles = {}
    for arm, record in arms.items():
        profiles[arm] = {"source": record["source"]}
        for profile, data in record["profiles"].items():
            verdict = checked(data["witness"])
            if verdict != data["verdict"]:
                raise ValueError("Legacy calibration verdict changed")
            profiles[arm][profile] = verdict["details"]
    pressure = arms["candidate"]["profiles"]["steadyEviction"]["witness"]
    results = {}
    missing, stale, mismatched = (deepcopy(pressure) for _ in range(3))
    missing["events"].pop(2)
    missing["events"].append(deepcopy(missing["events"][-1]))
    next(row for row in stale["events"] if row["reason"] == "capacity_eviction")["keys"] = ["0" * 64]
    mismatched["measuredEndAllocated"] -= 1
    for name, item, reason in (("missingSequence", missing, "sequence"), ("unknownVictim", stale, "unknown_victim"),
                               ("drainedGaugeMismatch", mismatched, "final_gauge")):
        verdict = checked(item, expected="rejected")
        if verdict["reason"] != f"kvcr_g2_calibration_{reason}":
            raise ValueError(f"Negative control {name} rejected for the wrong reason")
        results[name] = verdict["reason"]
    return {"schemaVersion": 1, "kind": NAME, "scope": "Native local CPU vLLM adapter fixture",
            "profiles": profiles, "negativeControls": results}


def check_archive(root):
    output = root / "experiments/results"
    receipt = json.loads((output / f"{NAME}.json").read_bytes())
    archive = (output / f"{NAME}-raw.json.gz").read_bytes()
    if hashlib.sha256(archive).hexdigest() != receipt.pop("rawSha256"):
        raise ValueError("KVCR calibration archive changed")
    summary = summarize(json.loads(gzip.decompress(archive)))
    if summary != receipt:
        raise ValueError("KVCR calibration summary does not match the native witnesses")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--cpus", type=int, nargs=2, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        capture(args.stock.resolve(), args.adapter, args.cpus)
    else:
        if args.candidate is None or args.output is None:
            parser.error("Pass both checkouts and an output path")
        arms = qualify(args.stock.resolve(), args.candidate.resolve(), args.adapter, args.cpus)
        receipt = summarize(arms)
        archive = gzip.compress(json.dumps(arms, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
        receipt["rawSha256"] = hashlib.sha256(archive).hexdigest()
        with (args.output / f"{NAME}-raw.json.gz").open("xb") as output:
            output.write(archive)
        with (args.output / f"{NAME}.json").open("x") as output:
            json.dump(receipt, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
