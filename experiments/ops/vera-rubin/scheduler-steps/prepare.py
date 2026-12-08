"""Prepare a fresh two-start packet from the verified Rubin image's Scheduler source."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "batch-budget"
SCHED = "b61fe4a8599fcafd8f35f644326b3926d36fc5aea1b73e9be754785fc1ff86ae"
PINNED = {"core/sched/scheduler.py": SCHED,
          "core/sched/async_scheduler.py": "38d296e77e4d612e696241c67298eb1ca9b6a48b483cd33d35495bf31691032e",
          "engine/async_llm.py": "6305fcd464e3d76267fe0e28c68e0f16390850715e37fa4f6ab4030b02418646",
          "engine/input_processor.py": "a3b1578b1960a8ce33f419c4c117993ac5032e5e698a3d6388a7e4855f7897af",
          "request.py": "dd7c30bf8b0894dc123a739c299c0133566f8cc075b081e45905f1c29506e69d",
          "core/sched/output.py": "f0f1f278efb48f0ccd5190451d75374e47c752cb7ae26d8a8704c4538719a877",
          "metrics/loggers.py": "e0c91a1685c1df72efb24b8278b3239372458110b98c8e7bf87bd342a8e71602"}


def prepare(source, historical_capture, out):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SCHED:
        raise ValueError("expected scheduler from the measured Rhea image")
    tree = ast.parse(raw)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    schedule = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "schedule")
    returns = [n for n in ast.walk(schedule) if isinstance(n, ast.Return)]
    if len(returns) != 1 or ast.unparse(returns[0].value) != "scheduler_output":
        raise ValueError("scheduler has another return path")
    anchor = "        return scheduler_output\n"
    code = raw.decode()
    if code.count(anchor) != 1:
        raise ValueError("ambiguous scheduler hook anchor")
    # Module-level binding avoids import overhead on every step.
    marker = "class Scheduler(SchedulerInterface):"
    patched = code.replace(marker, "from rubin_schedule_probe import observe as _rubin_observe\n\n\n" + marker)
    patched = patched.replace(anchor, "        _rubin_observe(self, scheduler_output)\n" + anchor)
    compile(patched, str(source), "exec")
    parent_sha = sha256((PARENT / "inputs.sha256").read_bytes()).hexdigest()
    if parent_sha != "5e8512b4f825bba89459e76a564182a6edba6e9817a80a8e40f631ba7c13815d":
        raise ValueError("sealed original Rubin workload changed")
    subprocess.run(["sha256sum", "--strict", "-c", "inputs.sha256"], cwd=PARENT, check=True, stdout=subprocess.DEVNULL)
    capture = historical_capture.read_bytes()
    if sha256(capture).hexdigest() != "6ba45bf006e701c274587316015dcdd9c1ffa9a2037e45a248845cbea7d8f3c6":
        raise ValueError("expected the retained 8192 isolated offer from 253479")
    row = json.loads(capture)["nearLimit"]
    out.mkdir(mode=0o700)
    runner = out / "runner"
    runner.mkdir()
    (runner / "scheduler.py").write_text(patched)
    for name in ("rubin_schedule_probe.py", "isolated.py"):
        shutil.copyfile(HERE / name, runner / name)
    for name in ("probe.py", "long_context.py", "workload.json"):
        shutil.copyfile(PARENT / "runner" / name, runner / name)
    serve = (PARENT / "runner/serve.sh").read_text()
    span = serve.index('python3 "$RUNNER_DIR/long_context.py"')
    (runner / "serve.sh").write_text(serve[:span] + 'python3 "$RUNNER_DIR/isolated.py" "$MODEL_PATH" "$MODEL_ID" "$metrics_path" "$BASE_URL"\n')
    for name in ("launch.sbatch", "verify.py"):
        shutil.copyfile(HERE / name, out / name)
    shutil.copyfile(PARENT / "verify_pair.py", out / "histogram.py")
    shutil.copyfile(PARENT / "image.sha256", out / "image.sha256")
    planned = {"schemaVersion": 1, "kind": "rubin-scheduler-issue-diagnostic", "budget": 8192,
               "historicalVisibleSha256": row["visibleTextSha256"], "historicalCaptureSha256": sha256(capture).hexdigest(),
               "order": ["off", "on"], "imageSources": PINNED,
               "observerSha256": sha256((runner / "rubin_schedule_probe.py").read_bytes()).hexdigest(),
               "instrumentedSchedulerSha256": sha256(patched.encode()).hexdigest(), "originalManifestSha256": parent_sha}
    (runner / "diagnostic.json").write_text(json.dumps(planned, sort_keys=True, indent=2) + "\n")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "inputs.sha256").write_text("".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("historical_capture", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.historical_capture, args.out)
