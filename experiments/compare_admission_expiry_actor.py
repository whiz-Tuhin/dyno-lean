"""Measure the expiry shortcut through Dynamo's native scheduler actor."""

import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
from tempfile import TemporaryDirectory

from .paired_cpu import ADAPTER, CHECKER, DYNAMO, PATCHES, ROOT, cpu_provenance, output, paired_interval, sha256


ACTOR_SOURCE = Path("lib/router/scheduler/src/queue.rs")
ACTOR_BLOB = "47586264d06d3053c3375ee441b83d887df1ee43"
FIXTURE = Path(__file__).with_name("ops") / "admission_expiry_actor_fixture.rs"
PATCH = PATCHES / "pop-single-expired-shared-queue-root.patch"
BUDGET_PATCH = PATCHES / "batch-shared-class-budget-expiry.patch"
MARKER = "DYNO_LEAN_EXPIRY_ACTOR "
TEST = "queue::tests::dyno_lean_admission_expiry_actor"
MATRIX = (("timer", "shared", 128), ("timer", "shared", 8192),
          ("capacity", "shared", 128), ("capacity", "shared", 8192),
          ("capacity", "exact", 8192))
BUDGET_MATRIX = (("timer", "shared", 1), ("timer", "shared", 128), ("timer", "shared", 1024),
                 ("capacity", "shared", 1024), ("capacity", "exact", 1024))


def build(source, target, binary):
    completed = subprocess.run([
        "cargo", "test", "--locked", "--offline", "--release", "--no-run", "--lib",
        "--manifest-path", source / "Cargo.toml", "-p", "dynamo-scheduler", "--target-dir", target,
        "--message-format=json",
    ], stdout=subprocess.PIPE, text=True)
    messages = [json.loads(line) for line in completed.stdout.splitlines()]
    if completed.returncode:
        diagnostics = [row["message"]["rendered"] for row in messages
                       if row.get("reason") == "compiler-message" and row["message"]["level"] == "error"]
        raise RuntimeError("scheduler test build failed\n" + "\n".join(filter(None, diagnostics)))
    executables = [row["executable"] for row in messages if row.get("reason") == "compiler-artifact"
                   and row.get("executable") and row.get("target", {}).get("name") == "dynamo_scheduler"]
    artifact, = executables
    shutil.copy2(artifact, binary)


def invoke(binary, mode, **settings):
    env = dict(os.environ, DYNO_LEAN_EXPIRY_ACTOR_MODE=mode)
    env.update({f"DYNO_LEAN_EXPIRY_ACTOR_{name.upper()}": str(value) for name, value in settings.items()})
    result = subprocess.run([binary, "--exact", TEST, "--nocapture", "--test-threads", "1"], env=env,
                            capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise RuntimeError(f"{binary.name} actor fixture failed\n{result.stdout}\n{result.stderr}")
    lines = [line.split(MARKER, 1)[1] for line in result.stdout.splitlines() if MARKER in line]
    line, = lines
    return json.loads(line)


def observe(binary, path, class_budget=False):
    mode = "observe_budget" if class_budget else "observe"
    kind = "admission-budget-actor" if class_budget else "admission-expiry-actor"
    observations = {"schemaVersion": 1, "kind": f"{kind}-observations", **invoke(binary, mode)}
    path.write_text(json.dumps(observations, indent=2) + "\n")
    verdict = json.loads(output(CHECKER, f"check-{kind}", path))
    if verdict["status"] != "accepted":
        raise ValueError(f"unexpected actor verdict {verdict}")
    return verdict


def pair(binaries, wake, lane, backlog, pairs, iterations, seed, class_budget=False):
    raw, ratios = [], []
    mode = "bench_budget" if class_budget else "bench"
    size_key = "wave" if class_budget else "backlog"
    for index in range(pairs):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        samples = {}
        for arm in order:
            values = invoke(binaries[arm], mode, wake=wake, lane=lane, backlog=backlog,
                            iterations=iterations)["samplesNs"]
            if len(values) != iterations or not all(type(value) is int and value > 0 for value in values):
                raise ValueError(f"incomplete {arm} actor sample")
            samples[arm] = values
        medians = {arm: statistics.median(values) for arm, values in samples.items()}
        ratios.append(medians["candidate"] / medians["baseline"])
        raw.append({"order": order, "samplesNs": samples, "medianNs": medians})
    return {"wake": wake, "lane": lane, size_key: backlog, "pairs": raw,
            "medianBaselineNs": statistics.median(row["medianNs"]["baseline"] for row in raw),
            "medianCandidateNs": statistics.median(row["medianNs"]["candidate"] for row in raw),
            "medianPairedRatio": statistics.median(ratios), "pairedBootstrap95Interval": paired_interval(ratios, seed)}


def run(out, cpu, pairs, iterations, class_budget=False):
    revision = output("git", "rev-parse", "HEAD", cwd=DYNAMO)
    if output("git", "rev-parse", "HEAD:vendor/dynamo") != revision:
        raise ValueError("Dynamo checkout differs from the campaign pin")
    if output("git", "hash-object", ACTOR_SOURCE, cwd=DYNAMO) != ACTOR_BLOB:
        raise ValueError("scheduler actor fixture requires the pinned queue source")
    out.mkdir(parents=True)
    with TemporaryDirectory(prefix="actor-cpu-", dir=out) as folder:
        stage = Path(folder)
        checkout = stage / "dynamo"
        subprocess.run(["git", "clone", "--shared", "--no-checkout", DYNAMO, checkout], check=True)
        subprocess.run(["git", "checkout", "--detach", revision], cwd=checkout, check=True)
        path = checkout / ACTOR_SOURCE
        anchor = "    fn in_session(request: &mut SchedulingRequest, session_id: &str) {"
        raw = path.read_text()
        if raw.count(anchor) != 1:
            raise ValueError("cannot locate the scheduler test module")
        shutil.copy2(FIXTURE, path.with_name(FIXTURE.name))
        path.write_text(raw.replace(anchor, f'    include!("{FIXTURE.name}");\n\n{anchor}'))
        binaries = {arm: stage / f"admission-expiry-{arm}" for arm in ("baseline", "candidate")}
        target = ADAPTER / "target"
        patch = BUDGET_PATCH if class_budget else PATCH
        build(checkout, target, binaries["baseline"])
        subprocess.run(["git", "apply", "--check", patch], cwd=checkout, check=True)
        subprocess.run(["git", "apply", patch], cwd=checkout, check=True)
        build(checkout, target, binaries["candidate"])
        observations = {arm: out / f"{arm}.observations.json" for arm in binaries}
        verdicts = {arm: observe(binary, observations[arm], class_budget) for arm, binary in binaries.items()}
        if observations["baseline"].read_bytes() != observations["candidate"].read_bytes():
            raise ValueError("baseline and candidate scheduler outcomes differ")
        affinity = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {cpu})
        try:
            cases = []
            matrix = BUDGET_MATRIX if class_budget else MATRIX
            for seed, (wake, lane, backlog) in enumerate(matrix):
                result = pair(binaries, wake, lane, backlog, pairs, iterations, seed, class_budget)
                print(wake, lane, backlog, result["medianBaselineNs"], result["medianCandidateNs"], flush=True)
                cases.append(result)
        finally:
            os.sched_setaffinity(0, affinity)
        receipt_kind = "dynamo-admission-budget-actor-cpu" if class_budget else "dynamo-admission-expiry-actor-cpu"
        receipt = {"kind": receipt_kind, "schemaVersion": 1,
                   "measurementScope": "Native scheduler actor with paused Tokio deadlines and real CPU wall timing",
                   "dynamoRevision": revision, "actorBlobSha": ACTOR_BLOB, "fixtureSha256": sha256(FIXTURE),
                   "patchSha256": sha256(patch), "checkerSha256": sha256(CHECKER), "cpu": cpu_provenance(cpu),
                   "rustc": output("rustc", "-Vv", cwd=ROOT), "pairsPerCase": pairs, "turnsPerSample": iterations,
                   "nativeObservations": json.loads(observations["baseline"].read_bytes()), "leanVerdicts": verdicts,
                   "binarySha256": {arm: sha256(binary) for arm, binary in binaries.items()}, "cases": cases}
    (out / "results.json").write_text(json.dumps(receipt, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--turns", type=int, default=48)
    parser.add_argument("--class-budget", action="store_true", help="exercise a configured EDF class deadline")
    args = parser.parse_args()
    if args.cpu not in os.sched_getaffinity(0) or args.pairs < 2 or args.turns <= 0:
        parser.error("choose an allowed CPU, at least two pairs, and a positive turn count")
    run(args.output.resolve(), args.cpu, args.pairs, args.turns, args.class_budget)


if __name__ == "__main__":
    main()
