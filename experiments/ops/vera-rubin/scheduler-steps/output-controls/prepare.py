"""Stage sealed same-tray Rubin output controls without changing the source packet."""

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PARENT = HERE.parents[1] / "batch-budget"
SCHEDULER_SHA256 = "b61fe4a8599fcafd8f35f644326b3926d36fc5aea1b73e9be754785fc1ff86ae"
ORIGINAL_MANIFEST_SHA256 = "5e8512b4f825bba89459e76a564182a6edba6e9817a80a8e40f631ba7c13815d"
SEED_ORDERS = ((None, 42, 42, None), (42, None, None, 42))


def digest(content):
    return sha256(content).hexdigest()


def insert_observer(raw):
    if digest(raw) != SCHEDULER_SHA256:
        raise ValueError("the source differs from the tested Rubin image")
    code = raw.decode()
    cls = "class Scheduler(SchedulerInterface):"
    anchor = "            if should_emit_output:\n                # Add EngineCoreOutput for this Request."
    if code.count(anchor) != 1 or code.count(cls) != 1:
        raise ValueError("ambiguous EngineCore observation boundary")
    tree = ast.parse(code)
    scheduler, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Scheduler"]
    method, = [node for node in scheduler.body if isinstance(node, ast.FunctionDef) and node.name == "update_from_output"]
    if anchor not in ast.get_source_segment(code, method):
        raise ValueError("observation boundary moved outside the scheduler output method")
    code = code.replace(cls, "from native_tokens import observe as _rubin_observe_tokens\n\n\n" + cls)
    code = code.replace(anchor, "            if should_emit_output:\n"
                        "                _rubin_observe_tokens(request, new_token_ids, finish_reason, __file__)\n"
                        "                # Add EngineCoreOutput for this Request.")
    compile(code, "scheduler.py", "exec")
    return code


def prepare(source, out):
    scheduler = insert_observer(source.read_bytes())
    if digest((PARENT / "inputs.sha256").read_bytes()) != ORIGINAL_MANIFEST_SHA256:
        raise ValueError("the source serving packet differs from the tested workload")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "inputs.sha256"], cwd=PARENT, check=True)
    workload = json.loads((PARENT / "runner" / "workload.json").read_bytes())
    near_limit = workload["requests"][0]
    if near_limit["id"] != "rubin-near-limit" or near_limit["promptTokens"] != 983040:
        raise ValueError("the source workload does not contain the expected long prompt")
    serve = (PARENT / "runner" / "serve.sh").read_text()
    slot = '  --model "$MODEL_PATH" \\\n'
    workload_start = 'python3 "$RUNNER_DIR/long_context.py"'
    if serve.count(slot) != 1 or serve.count(workload_start) != 1:
        raise ValueError("ambiguous launch or request boundary")
    serve = serve.split(workload_start)[0].replace(slot, slot + '  --no-enable-prefix-caching \\\n')
    serve += 'python3 "$RUNNER_DIR/trials.py" "$MODEL_PATH" "$MODEL_ID" "$BASE_URL"\n'

    out.mkdir(mode=0o700)
    runner = out / "runner"
    runner.mkdir()
    (runner / "scheduler.py").write_text(scheduler)
    (runner / "serve.sh").write_text(serve)
    for name in ("native_tokens.py", "trials.py"):
        shutil.copyfile(HERE / name, runner / name)
    shutil.copyfile(PARENT / "runner" / "probe.py", runner / "probe.py")
    shutil.copyfile(PARENT / "image.sha256", out / "image.sha256")
    shutil.copyfile(HERE / "launch.sbatch", out / "launch.sbatch")
    plan = {"schemaVersion": 1, "kind": "rubin-native-output-controls", "model": workload["model"],
            "seedOrders": SEED_ORDERS, "batchTokens": 8192, "prefixCaching": False,
            "promptSha256": near_limit["promptSha256"], "promptTokens": near_limit["promptTokens"],
            "runtimeVersions": workload["runtimeVersions"], "baseSchedulerSha256": SCHEDULER_SHA256,
            "schedulerSha256": digest(scheduler.encode()), "sourceManifestSha256": ORIGINAL_MANIFEST_SHA256}
    (runner / "output-plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    files = sorted(path for path in out.rglob("*") if path.is_file())
    (out / "inputs.sha256").write_text("".join(f"{digest(path.read_bytes())}  {path.relative_to(out)}\n" for path in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.out)
