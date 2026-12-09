"""Stage a private same-tray seed-42 scheduler issuance diagnostic."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import runpy
import shutil
import subprocess


HERE = Path(__file__).resolve().parent
STEPS = HERE.parent
REFERENCE_RECEIPT = "ee66d87777d5346f2e87a1f8b7e53171f9e7f3eb383f5fff080817bab73ef58e"


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def reference_for(job, previous):
    receipt_raw = (job / "result.json").read_bytes()
    receipt = json.loads(receipt_raw)
    root = job / "captures"
    if (digest(receipt_raw) != REFERENCE_RECEIPT or receipt["job"] != "job-1509525"
            or receipt["checkedOffers"] != 8 or receipt["lean"]["status"] != "accepted"
            or receipt["bySamplingSeed"]["seed42"]["uniqueNativeVectors"] != 1
            or any(digest((directory / path).read_bytes()) != expected
                   for directory, path, expected in (
                       (root, "inputs.sha256", receipt["inputManifestSha256"]),
                       (previous, "inputs.sha256", receipt["inputManifestSha256"]),
                       (root, "output-plan.json", receipt["planSha256"]),
                       (previous, "runner/output-plan.json", receipt["planSha256"])))):
        raise ValueError("expected the independently checked seed-42 source receipt and measured packet")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "inputs.sha256"], cwd=previous, check=True)
    plan = read(root / "output-plan.json")
    vectors = set()
    for start, seeds in enumerate(plan["seedOrders"], 1):
        name = f"start-{start}/native.jsonl"
        raw = (root / name).read_bytes()
        if digest(raw) != receipt["captureSha256"][name]:
            raise ValueError("retained native capture differs from the checked source")
        for seed, row in zip(seeds, map(json.loads, raw.splitlines()), strict=True):
            tokens = row["tokenIds"]
            if (row["seed"] != seed or row["schedulerSha256"] != plan["schedulerSha256"]
                    or row["promptTokens"] != plan["promptTokens"] or row["temperature"] != 0
                    or row["maxTokens"] != 8 or row["finish"] != "length" or len(tokens) != 8
                    or any(type(token) is not int or token < 0 for token in tokens)):
                raise ValueError("source native output differs from the checked fixed offer")
            if seed == 42:
                vectors.add(digest(json.dumps(tokens, separators=(",", ":")).encode()))
    token_digest, = vectors
    return plan, {"sourceJob": receipt["job"], "sourceReceiptSha256": digest(receipt_raw),
                  "sourceManifestSha256": receipt["inputManifestSha256"], "sourcePlanSha256": receipt["planSha256"],
                  "sourceNativeSha256": {f"start-{i}/native.jsonl": receipt["captureSha256"][f"start-{i}/native.jsonl"]
                                         for i in (1, 2)}, "nativeTokenSha256": token_digest}


def tap_source(raw):
    source = raw.decode()
    anchors = {
        "class Scheduler(SchedulerInterface):":
            "from issued import observe as _rubin_issued, complete as _rubin_worker_return\n\n\n"
            "class Scheduler(SchedulerInterface):",
        "        return scheduler_output\n":
            "        _rubin_issued(self, scheduler_output)\n        return scheduler_output\n",
        "        sampled_token_ids = model_runner_output.sampled_token_ids\n":
            "        _rubin_worker_return(self, scheduler_output, model_runner_output)\n"
            "        sampled_token_ids = model_runner_output.sampled_token_ids\n",
    }
    if any(source.count(anchor) != 1 for anchor in anchors):
        raise ValueError("ambiguous scheduler issuance or output boundary")
    cls, = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "Scheduler"]
    for name, anchor in (("schedule", "return scheduler_output"),
                         ("update_from_output", "sampled_token_ids = model_runner_output.sampled_token_ids")):
        method, = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name]
        if anchor not in ast.get_source_segment(source, method):
            raise ValueError(f"scheduler marker moved out of {name}")
    for anchor, replacement in anchors.items():
        source = source.replace(anchor, replacement)
    compile(source, "scheduler.py", "exec")
    return source.encode()


def prepare(source, job, previous, out, *, budget_crossover=False):
    original = source.read_bytes()
    pinned = runpy.run_path(str(STEPS / "prepare.py"))["PINNED"]
    measured = previous / "runner"
    measured_plan, reference = reference_for(job, previous)
    untapped = (measured / "scheduler.py").read_bytes()
    if (digest(original) != pinned["core/sched/scheduler.py"]
            or digest(original) != measured_plan["baseSchedulerSha256"]
            or digest(untapped) != measured_plan["schedulerSha256"]):
        raise ValueError("expected stock image source and its measured native-token observer")
    tapped = tap_source(untapped)
    serve = (measured / "serve.sh").read_text()
    marker = 'python3 "$RUNNER_DIR/trials.py" "$MODEL_PATH" "$MODEL_ID" "$BASE_URL"\n'
    if serve.count(marker) != 1:
        raise ValueError("ambiguous measured serving workload boundary")
    serve = serve.replace(marker, 'python3 "$RUNNER_DIR/offer.py" "$MODEL_PATH" "$MODEL_ID" "$metrics_path" "$BASE_URL"\n')

    out.mkdir(mode=0o700)
    runner = out / "runner"
    runner.mkdir()
    for name in ("native_tokens.py", "probe.py", "trials.py"):
        shutil.copyfile(measured / name, runner / name)
    for name in ("issued.py", "offer.py"):
        shutil.copyfile(HERE / name, runner / name)
    shutil.copyfile(STEPS / "rubin_schedule_probe.py", runner / "rubin_schedule_probe.py")
    shutil.copyfile(STEPS / "verify.py", out / "step_verify.py")
    shutil.copyfile(STEPS.parent / "batch-budget/verify_pair.py", out / "histogram.py")
    shutil.copyfile(previous / "image.sha256", out / "image.sha256")
    for name in ("check.py", "launch.sbatch"):
        shutil.copyfile(HERE / name, out / name)
    (runner / "serve.sh").write_text(serve)
    plan = {"schemaVersion": 1, "kind": "rubin-fixed-seed-issued-step-diagnostic", "order": ["off", "on"],
            "seed": 42, "budget": measured_plan["batchTokens"], "prefixCaching": False, "outputTokens": 8,
            "model": measured_plan["model"], "promptTokens": measured_plan["promptTokens"],
            "promptSha256": measured_plan["promptSha256"], "runtimeVersions": measured_plan["runtimeVersions"],
            "imageSources": pinned, "reference": reference,
            "observerSha256": digest((runner / "rubin_schedule_probe.py").read_bytes()),
            "issueAuditSha256": digest((runner / "issued.py").read_bytes())}
    scripts = {"off": untapped, "on": tapped}
    if budget_crossover:
        if plan["budget"] != 8192:
            raise ValueError("budget crossover requires the checked 8192-token baseline")
        plan.update(kind="rubin-fixed-seed-budget-crossover",
                    order=["control-before", "candidate", "control-after"],
                    armBudgets={"control-before": 8192, "candidate": 16384, "control-after": 8192})
        scripts = dict.fromkeys(plan["order"], tapped)
    for arm, script in scripts.items():
        (runner / f"scheduler-{arm}.py").write_bytes(script)
    plan["schedulerSha256"] = {arm: digest(script) for arm, script in scripts.items()}
    (runner / "diagnostic.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    files = sorted(path for path in out.rglob("*") if path.is_file())
    (out / "inputs.sha256").write_text("".join(f"{digest(path.read_bytes())}  {path.relative_to(out)}\n" for path in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "job", "previous", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--budget-crossover", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.job, args.previous, args.out, budget_crossover=args.budget_crossover)
