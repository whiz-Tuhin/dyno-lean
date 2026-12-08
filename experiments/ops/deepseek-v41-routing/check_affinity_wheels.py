"""Check the two wheels and exercise the real frontend's calibration startup."""

import argparse
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def wheel_readback(package_dir, wheel_dir, architecture):
    import dynamo._core as core
    import dynamo.frontend as frontend

    if platform.machine() != architecture:
        raise ValueError("wheel readback is running on the wrong architecture")
    if any(version(name) != "1.8.0" for name in ("ai-dynamo", "ai-dynamo-runtime")):
        raise ValueError("frontend and runtime versions do not match the source")
    native = Path(core.__file__).resolve()
    python = Path(frontend.__file__).resolve()
    if not native.is_relative_to(package_dir) or not python.is_relative_to(package_dir):
        raise ValueError("frontend and native library must import from the wheel overlay")
    runtime, = wheel_dir.glob(f"ai_dynamo_runtime-*-linux_{architecture}.whl")
    pure, = wheel_dir.glob("ai_dynamo-1.8.0-py3-none-any.whl")
    with ZipFile(runtime) as wheel, wheel.open("dynamo/_core.abi3.so") as entry:
        header = entry.read(20)
        entry.seek(0)
        native_wheel_digest = hashlib.file_digest(entry, "sha256").hexdigest()
    expected_machine = {"aarch64": 183, "x86_64": 62}[architecture]
    if header[:6] != b"\x7fELF\x02\x01" or int.from_bytes(header[18:20], "little") != expected_machine:
        raise ValueError("the native wheel does not contain the expected ELF architecture")
    if native_wheel_digest != digest(native):
        raise ValueError("the imported extension does not match the built wheel")
    with ZipFile(pure) as wheel:
        if wheel.read(python.relative_to(package_dir).as_posix()) != python.read_bytes():
            raise ValueError("the imported frontend does not match the Python wheel")
    return {"architecture": architecture, "dynamoVersion": version("ai-dynamo"),
            "nativeCoreSha256": digest(native), "runtimeWheelSha256": digest(runtime),
            "frontendWheelSha256": digest(pure)}


@contextmanager
def process(args, env, logfile):
    with logfile.open("wb") as stream:
        child = subprocess.Popen(args, env=env, stdout=stream, stderr=stream)
        try:
            yield child
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def log_find(log, text):
    return log.exists() and text.encode() in log.read_bytes()


def ready_models(base):
    try:
        with urlopen(base + "/v1/models", timeout=2) as response:
            return json.load(response)["data"]
    except (URLError, TimeoutError):
        return []


def wait_for_model(base, children, log):
    deadline = monotonic() + 40
    while monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError(f"frontend or worker exited during startup, see {log}")
        if models := ready_models(base):
            return models[0]["id"]
        sleep(0.1)
    raise TimeoutError(f"mocker model did not become ready, see {log}")


def profile(model, stack_id):
    common = {"promptTokens": 33, "deviceBlocks": 2, "activeDecodeBlocks": 0}
    busy = {**common, "activeRequests": 4, "activePrefillTokens": 100,
            "lowerFirstTokenNs": 15000000, "upperFirstTokenNs": 18000000}
    idle = {**common, "activeRequests": 0, "activePrefillTokens": 0,
            "lowerFirstTokenNs": 8000000, "upperFirstTokenNs": 12000000}
    return {"schemaVersion": 1, "kind": "dyno-lean-affinity-profile", "stackId": stack_id,
            "servedModel": model, "blockSize": 16, "maxAgeNs": 100000000,
            "minSavingsNs": 2000000, "regions": [busy, idle]}


def frontend_smoke(model_path, log_dir):
    options = ["--discovery-backend", "file", "--request-plane", "tcp"]
    worker_cmd = [sys.executable, "-m", "dynamo.mocker", *options, "--model-path", str(model_path),
                  "--endpoint", "dyn://dynamo.backend.generate", "--num-workers", "2", "--block-size", "16"]
    marker = "Dyno-Lean affinity profile loaded"
    mismatch = "affinity calibration does not match the configured serving stack"
    env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    env.update(DYN_EVENT_PLANE="zmq", DYN_EVENT_PLANE_HOST="127.0.0.1", DYN_HOST_IP="127.0.0.1",
               DYN_SYSTEM_PORT="0", DYN_LOG="info", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        discovery = root / "discovery"
        discovery.mkdir()
        env["DYN_FILE_KV"] = str(discovery)
        smoke_profile = root / "synthetic-profile.json"
        stack = "a" * 64
        with process(worker_cmd, env, log_dir / "mocker.log") as worker:
            for case in ("stock", "profile", "mismatched-stack"):
                port = free_port()
                base = f"http://127.0.0.1:{port}"
                frontend = [sys.executable, "-m", "dynamo.frontend", *options, "--http-host", "127.0.0.1",
                            "--http-port", str(port), "--router-mode", "kv", "--kv-cache-block-size", "16",
                            "--router-session-affinity-ttl-secs", "60"]
                frontend_env = dict(env)
                if case != "stock":
                    frontend_env.update(DYN_LEAN_AFFINITY_PROFILE=str(smoke_profile),
                                        DYN_LEAN_AFFINITY_STACK_ID=stack if case == "profile" else "b" * 64)
                log = log_dir / f"frontend-{case}.log"
                with process(frontend, frontend_env, log) as server:
                    if case == "mismatched-stack":
                        deadline = monotonic() + 40
                        while not log_find(log, mismatch) and monotonic() < deadline and server.poll() is None:
                            sleep(0.1)
                        if not log_find(log, mismatch) or log_find(log, marker) or ready_models(base):
                            raise RuntimeError(f"frontend did not reject the wrong stack, see {log}")
                        continue
                    model = wait_for_model(base, (worker, server), log)
                    if log_find(log, marker) != (case == "profile"):
                        raise RuntimeError(f"unexpected calibration activation, see {log}")
                    if case == "stock":
                        smoke_profile.write_text(json.dumps(profile(model, stack)) + "\n")
                    request = Request(base + "/v1/completions", json.dumps({
                        "model": model, "prompt": [1, 2, 3, 4], "max_tokens": 1, "temperature": 0,
                    }).encode(), {"Content-Type": "application/json"})
                    with urlopen(request, timeout=10) as response:
                        if json.load(response)["usage"]["completion_tokens"] != 1:
                            raise RuntimeError(f"mocker did not complete the startup request, see {log}")
    return {"stockServed": True, "profileLoadedAndServed": True, "mismatchedStackRejected": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("aarch64", "x86_64"), required=True)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--wheel-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    wheels = wheel_readback(args.package_dir.resolve(), args.wheel_dir, args.architecture)
    smoke = frontend_smoke(args.model_path.resolve(), args.output.parent)
    args.output.write_text(json.dumps({"schemaVersion": 1, "kind": "deepseek-affinity-wheel-readback", **wheels, **smoke},
                                     indent=2) + "\n")


if __name__ == "__main__":
    main()
