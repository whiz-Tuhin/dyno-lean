"""Run the sealed TRT-LLM A-B-B-A prefill overlap comparison inside one container."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

from dynosim.capture import json_bytes, sha256
from experiments.gb300_handoff_metrics import registered_split_budgets
from experiments.live_engine_codesign import observe, request_body
from experiments.live_http_ab import process, wait_for_model
from experiments.ops.trtllm_smoke.serve import free_port, free_system_port, model_cards, post

STAGE = Path(__file__).resolve().parent


def window(port, plan, *, observe_request=observe) -> dict:
    bodies = [request_body(plan["model"], row) for row in plan["requests"]]
    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
        offered_utc_ns, origin = time.time_ns(), time.perf_counter_ns()
        cutoff = origin + plan["windowUs"] * 1000
        futures = []
        for row, body in zip(plan["requests"], bodies, strict=True):
            remaining = origin + row["arrivalUs"] * 1000 - time.perf_counter_ns()
            if remaining > 0:
                time.sleep(remaining / 1e9)
            futures.append(pool.submit(observe_request, port, row, body, origin, cutoff, True))
        rows = [future.result() for future in futures]
        remaining = cutoff - time.perf_counter_ns()
        if remaining > 0:
            time.sleep(remaining / 1e9)
    return {"offeredUtcNs": offered_utc_ns, "offeredMonotonicNs": origin,
            "nominalEndMonotonicNs": cutoff, "finishedUtcNs": time.time_ns(),
            "finishedMonotonicNs": time.perf_counter_ns(), "outcomes": rows}


def run_phase(output, model_path, plan, plan_sha, phase, startup_timeout, *,
              capture_window=window, startup_smoke=post) -> dict:
    mode = plan["modes"][phase[0]]
    config = "prefill-off.yaml" if phase[0] == "A" else "prefill-on.yaml"
    directory = output / phase
    directory.mkdir()
    discovery = directory / "discovery"
    discovery.mkdir()
    port = free_port()
    system_ports = []
    for _ in range(2):
        system_ports.append(free_system_port({port, *system_ports}))
    env = {**os.environ, "DYN_DISCOVERY_BACKEND": "file", "DYN_FILE_KV": str(discovery),
           "DYN_REQUEST_PLANE": "tcp", "DYN_EVENT_PLANE": "zmq", "DYN_SYSTEM_HOST": "127.0.0.1",
           "DYN_LOG": "info", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TQDM_DISABLE": "1", "TZ": "UTC"}
    frontend = [sys.executable, "-m", "dynamo.frontend", "--router-mode", "kv",
                "--http-host", "127.0.0.1", "--http-port", str(port)]
    worker_arguments = {}
    start = time.perf_counter_ns()
    with tempfile.TemporaryDirectory(prefix="trt-overlap-", dir="/tmp") as native, ExitStack() as processes:
        children = [processes.enter_context(process(frontend, {**env, "DYN_SYSTEM_PORT": "0"},
                                                    directory / "frontend.log"))]
        for index, role in enumerate(("prefill", "decode")):
            name = config if role == "prefill" else "decode.yaml"
            module = ([str(STAGE / "prefill_metrics.py"), native] if role == "prefill"
                      else ["-m", "dynamo.trtllm"])
            args = [sys.executable, "-B", *module, "--model-path", str(model_path),
                    "--served-model-name", plan["model"], "--extra-engine-args", str(STAGE / name),
                    "--disaggregation-mode", role]
            if role == "prefill":
                args += ["--publish-kv-events", "--publish-metrics"]
            worker_arguments[role] = args
            worker_env = {**env, "CUDA_VISIBLE_DEVICES": str(plan["workerGpuOrdinal"][role]),
                          "DYN_SYSTEM_PORT": str(system_ports[index])}
            children.append(processes.enter_context(process(args, worker_env, directory / f"{role}.log")))
        if wait_for_model(port, children, timeout=startup_timeout) != plan["model"]:
            raise ValueError("the container served a different model")
        until = time.monotonic() + startup_timeout
        while len(cards := model_cards(discovery, plan["model"])) != 2:
            if any(child.poll() is not None for child in children) or time.monotonic() > until:
                raise RuntimeError("waiting for both split workers failed")
            time.sleep(.2)
        budgets = registered_split_budgets(cards)
        ids = {card["card_json"]["worker_type"]: card["instance_id"] for card in cards}
        if budgets != {"prefill": 1024, "decode": 1024} or len(set(ids.values())) != 2:
            raise ValueError("unexpected registered role, budget, or worker identity")
        smoke = startup_smoke(port, {"model": plan["model"], "prompt": "Write a short greeting.", "stream": False,
                                     "temperature": 0, "ignore_eos": True, "max_tokens": 8,
                                     "nvext": {"extra_fields": ["worker_id"]}})
        route = smoke["nvext"]["worker_id"]
        if (smoke["usage"]["completion_tokens"] != 8
                or any(route.get(f"{role}_worker_id") != identity for role, identity in ids.items())):
            raise ValueError("smoke did not match the registered split workers")

        for item in plan["requests"][:plan["policy"]["warmupRequests"]]:
            row = {**item, "id": "warmup-" + item["id"], "arrivalUs": 0}
            origin = time.perf_counter_ns()
            warm = observe(port, row, request_body(plan["model"], row), origin, origin + 30_000_000_000, True)
            if warm["status"] != "completed" or warm["tokenSha256"] != item["expectedTokenSha256"]:
                raise ValueError("isolated warmup drifted from the same-engine reference")
        native_log = Path(native) / "native-prefill-iterations.jsonl"
        metrics_deadline = time.monotonic() + 5
        witnessed = []
        while time.monotonic() < metrics_deadline:
            if native_log.is_file():
                # The publisher may be appending its final line while this warmup check reads.
                data = native_log.read_bytes()
                rows = [json.loads(line) for line in data[:data.rfind(b"\n") + 1].splitlines()]
                witnessed = [item for item in rows if (item.get("numCtxTokens") or 0) > 0]
                if witnessed:
                    break
            time.sleep(.05)
        if not witnessed or any(item.get("schedulerMode") != mode
                                or type(item.get("numQueuedContextRequests")) is not int for item in witnessed):
            raise RuntimeError("installed scheduler or native metrics schema failed warmup mode proof")
        loaded = capture_window(port, plan)
        if any(child.poll() is not None for child in children):
            raise RuntimeError("worker or frontend exited during the measured phase")
        time.sleep(.25)
        processes.close()
        for name in ("metrics-source.json", native_log.name):
            shutil.copyfile(Path(native) / name, directory / name)

    loaded.update(schemaVersion=1, kind="gb300-trtllm-prefill-overlap-capture", planSha256=plan_sha,
                  phase=phase, expectedMode=mode, startMonotonicNs=start, stopMonotonicNs=time.perf_counter_ns(),
                  workerArgs=worker_arguments, workerInstanceIds=ids, route=route, advertisedBudgets=budgets,
                  prefillConfigSha256=plan["configSha256"][config],
                  decodeConfigSha256=plan["configSha256"]["decode.yaml"])
    (directory / "capture.json").write_bytes(json_bytes(loaded))
    names = ("capture.json", "metrics-source.json", "native-prefill-iterations.jsonl",
             "frontend.log", "prefill.log", "decode.log")
    return {name: sha256((directory / name).read_bytes()) for name in names}


def main(*, capture_window=window, preflight=None, startup_smoke=post) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("/model"))
    parser.add_argument("--output", type=Path, default=Path("/output"))
    parser.add_argument("--startup-timeout", type=int, default=300)
    args = parser.parse_args()
    raw = (STAGE / "plan.json").read_bytes()
    plan = json.loads(raw)
    digest = sha256(raw)
    if (not os.environ.get("SLURM_JOB_ID") or platform.machine() != "aarch64"
            or version("tensorrt_llm") != plan["tensorrtLlmVersion"]):
        raise RuntimeError("comparison requires the qualified aarch64 TensorRT-LLM Slurm runtime")
    if sha256((args.model_dir / "config.json").read_bytes()) != plan["modelConfigSha256"]:
        raise ValueError("checkpoint config changed")
    for name, expected in plan["configSha256"].items():
        if sha256((STAGE / name).read_bytes()) != expected:
            raise ValueError(f"runtime config changed: {name}")
    if any(args.output.iterdir()):
        raise FileExistsError("expected an empty mounted output directory")
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name,uuid,driver_version",
                                    "--format=csv,noheader"], text=True).splitlines()
    if len(gpus) != plan["allocatedGpuCount"] or any("GB300" not in row for row in gpus):
        raise ValueError("expected one four-GPU GB300 allocation")
    extra_launch = preflight(plan, args.output) if preflight is not None else {}
    phases = {phase: run_phase(args.output, args.model_dir, plan, digest, phase, args.startup_timeout,
                               capture_window=capture_window, startup_smoke=startup_smoke)
              for phase in plan["modeOrder"]}
    (args.output / "launch.json").write_bytes(json_bytes(
        {"schemaVersion": 1, "kind": "gb300-trtllm-prefill-overlap-launch", "planSha256": digest,
         "modeOrder": plan["modeOrder"], "slurmJobId": os.environ["SLURM_JOB_ID"],
         "node": platform.node(), "containerImage": plan["containerImage"],
         "stageManifestSha256": sha256((STAGE / "inputs.sha256").read_bytes()),
         "modelConfigSha256": plan["modelConfigSha256"], "gpuInventory": gpus, "phases": phases,
         **extra_launch}))


if __name__ == "__main__":
    main()
