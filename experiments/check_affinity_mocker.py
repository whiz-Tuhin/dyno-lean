"""Run the DeepSeek routing probe on the selected native Dynamo build with CPU Mocker."""

import argparse
import asyncio
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from .live_http_ab import free_port, process, wait_for_model


ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "experiments/ops/deepseek-v41-routing/probe.py"
CHECKER = ROOT / ".lake/build/bin/dyno-lean"


def run(output):
    spec = importlib.util.spec_from_file_location("deepseek_affinity_probe", PROBE)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    env.update(DYN_EVENT_PLANE="zmq", DYN_HOST_IP="127.0.0.1", DYN_EVENT_PLANE_HOST="127.0.0.1",
               DYN_LOG="warn", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    options = ["--discovery-backend", "file", "--request-plane", "tcp"]
    model_path = ROOT / "examples/live-mocker-tokenizer"
    mocker = [sys.executable, "-m", "dynamo.mocker", *options, "--model-path", str(model_path),
              "--endpoint", "dyn://dynamo.backend.generate", "--num-workers", "2", "--speedup-ratio", "1000000",
              "--block-size", "16"]

    arms = {}
    for name, ttl in (("affinityOn", ["--router-session-affinity-ttl-secs", "14400"]), ("affinityOff", [])):
        arm = output / name
        discovery = arm / "discovery"
        discovery.mkdir(parents=True)
        env["DYN_FILE_KV"] = os.environ["DYN_FILE_KV"] = str(discovery)
        port = free_port()
        frontend = [sys.executable, "-m", "dynamo.frontend", *options, "--http-host", "127.0.0.1",
                    "--http-port", str(port), "--router-mode", "kv", "--kv-cache-block-size", "16",
                    "--no-router-kv-events", "--router-temperature", "0", *ttl]
        with (process(mocker, {**env, "DYN_SYSTEM_PORT": "0"}, arm / "worker.log") as worker,
              process(frontend, env, arm / "frontend.log") as server):
            base = f"http://127.0.0.1:{port}"
            model = wait_for_model(port, (worker, server), timeout=30)
            ready = probe.wait_workers([worker.pid, server.pid], model, base=base, endpoint="dynamo.backend.generate")
            members = sorted(asyncio.run(asyncio.wait_for(ready, timeout=12)))
            receipt = probe.crossover(members, partial(probe.send, model=model, base=base))
        path = arm / "receipt.json"
        path.write_text(json.dumps(receipt, indent=2) + "\n")
        result = subprocess.run([CHECKER, "check-hard-affinity", path], capture_output=True, text=True, timeout=10)
        (arm / "lean.json").write_text(result.stdout)
        arms[name] = {"receipt": receipt, "leanVerdict": json.loads(result.stdout), "checkerExitCode": result.returncode}

    native = Path(importlib.util.find_spec("dynamo._core").origin)
    with native.open("rb") as binary:
        native_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    report = {"kind": "dynamo-cpu-mocker-affinity-crossover", "nativeSha256": native_sha,
              "probeSha256": hashlib.sha256(PROBE.read_bytes()).hexdigest(), "arms": arms}
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    if (arms["affinityOn"]["leanVerdict"]["reason"] != "hard_affinity_crossover_conforms"
            or arms["affinityOff"]["leanVerdict"]["reason"] != "hard_affinity_moved_a_session"
            or arms["affinityOff"]["leanVerdict"]["details"].get("engagedControls") != 4):
        raise RuntimeError(f"Affinity crossover controls did not separate as expected: {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    print({name: arm["leanVerdict"] for name, arm in run(output)["arms"].items()})


if __name__ == "__main__":
    main()
