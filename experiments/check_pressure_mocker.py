"""Check serving-frontend pressure against native CPU Mocker with fixed replay output."""

import argparse
import asyncio
from functools import partial
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys

from .check_affinity_mocker import CHECKER, PROBE, ROOT
from .live_http_ab import LOOPBACK, free_port, process, wait_for_model


def run(output):
    probe = run_path(str(PROBE))
    pressure_path = PROBE.with_name("pressure.py")
    pressure = run_path(str(pressure_path))
    replay = output / "output-replay.jsonl"
    fixed_output = list(range(22, 30))
    replay.write_text(json.dumps({"request_id": "pressure-probe", "output_length": len(fixed_output),
                                  "output_token_ids": fixed_output}) + "\n")
    discovery = output / "discovery"
    discovery.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    env.update(DYN_FILE_KV=str(discovery), DYN_EVENT_PLANE="zmq", DYN_HOST_IP=LOOPBACK,
               DYN_EVENT_PLANE_HOST=LOOPBACK, DYN_LOG="warn", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    os.environ.update({key: env[key] for key in ("DYN_FILE_KV", "DYN_EVENT_PLANE_HOST")})
    port = free_port()
    model_path = ROOT / "examples/live-mocker-tokenizer"
    options = ["--discovery-backend", "file", "--request-plane", "tcp"]
    mocker = [sys.executable, "-m", "dynamo.mocker", *options, "--model-path", str(model_path),
              "--endpoint", "dyn://dynamo.backend.generate", "--num-workers", "2", "--speedup-ratio", "1",
              "--decode-speedup-ratio", "0.035", "--max-num-seqs", "1", "--block-size", "16",
              "--response-replay-trace-path", str(replay)]
    frontend = [sys.executable, "-m", "dynamo.frontend", *options, "--http-host", LOOPBACK, "--http-port",
                str(port), "--router-mode", "kv", "--kv-cache-block-size", "16", "--no-router-kv-events",
                "--router-temperature", "0", "--router-session-affinity-ttl-secs", "14400"]
    with (process(mocker, {**env, "DYN_SYSTEM_PORT": "0"}, output / "worker.log") as worker,
          process(frontend, env, output / "frontend.log") as server):
        base = f"http://{LOOPBACK}:{port}"
        model = wait_for_model(port, (worker, server), timeout=30)
        ready = probe["wait_workers"]([worker.pid, server.pid], model, base=base, endpoint="dynamo.backend.generate")
        workers = sorted(asyncio.run(asyncio.wait_for(ready, timeout=12)))
        send = partial(probe["send"], model=model, base=base, annotations=("output_replay_id:pressure-probe",))
        receipt = pressure["audit"](workers, send, base=base)
    path = output / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2) + "\n")
    result = subprocess.run([CHECKER, "check-frontend-pressure", path], capture_output=True, text=True, timeout=10)
    native = Path(importlib.util.find_spec("dynamo._core").origin)
    with native.open("rb") as binary:
        native_sha = hashlib.file_digest(binary, "sha256").hexdigest()
    verdict = json.loads(result.stdout)
    record = {"kind": "dynamo-cpu-mocker-pressure-audit", "nativeSha256": native_sha,
              "probeSha256": hashlib.sha256(PROBE.read_bytes()).hexdigest(),
              "pressureReaderSha256": hashlib.sha256(pressure_path.read_bytes()).hexdigest(),
              "replayOutput": json.loads(replay.read_text()), "receipt": receipt, "leanVerdict": verdict}
    (output / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    if result.returncode != 0 or verdict["status"] != "accepted":
        raise RuntimeError(f"Pressure audit was not accepted: {verdict}")
    expected = hashlib.sha256(json.dumps(fixed_output).encode()).hexdigest()
    if any(row[side]["nativeOutputSha256"] != expected for row in receipt["cases"] for side in ("loadedProbe", "idleProbe")):
        raise RuntimeError("A pinned probe did not replay the required native output tokens")
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True)
    print(run(output))


if __name__ == "__main__":
    main()
