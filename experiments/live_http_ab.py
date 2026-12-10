"""Pair two Dynamo frontends against the same CPU Mocker worker over HTTP."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
import http.client
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import subprocess
import threading
import time

from . import live_transfer_worker


LOOPBACK = "127.0.0.1"


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind((LOOPBACK, 0))
        return listener.getsockname()[1]


def fetch(port: int, endpoint: str, *, timeout: float = 3) -> bytes:
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        conn.request("GET", endpoint)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{endpoint} returned HTTP {response.status}")
        return response.read()
    finally:
        conn.close()


@contextmanager
def process(args: list, env: dict[str, str], log: Path):
    with log.open("wb") as stream:
        child = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        try:
            yield child
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


def wait_for_model(port: int, children: tuple, timeout: int = 45) -> str:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("a Dynamo process exited during startup; see frontend and worker logs")
        try:
            models = json.loads(fetch(port, "/v1/models"))["data"]
            if len(models) == 1:
                return models[0]["id"]
        except (OSError, http.client.HTTPException, RuntimeError):
            pass
        time.sleep(0.25)
    raise TimeoutError("Dynamo model registration did not reach the frontend")


def payloads(args, model: str, count: int, seed: int, *, annotate_request_id: bool = False) -> list[bytes]:
    rng = random.Random(seed)
    shared = (live_transfer_worker.prompt_tokens() if args.transfer_fixture else
              [rng.randrange(args.token_min, args.token_max) for _ in range(args.shared_tokens)])
    extension = {"extra_fields": ["completion_token_ids"]}
    if annotate_request_id:
        extension["annotations"] = ["request_id"]
    bodies = []
    for _ in range(count):
        tail = [rng.randrange(args.token_min, args.token_max)
                for _ in range(args.prompt_tokens - len(shared))]
        bodies.append(json.dumps({
            "model": model, "prompt": shared + tail, "stream": True,
            "temperature": 0, "max_tokens": args.output_tokens,
            "stream_options": {"include_usage": True},
            "nvext": extension,
        }, separators=(",", ":")).encode())
    return bodies


def request(conn: http.client.HTTPConnection, payload: bytes, *, on_tokens=None, on_usage=None,
            deadline_ns: int | None = None, request_id: str | None = None,
            extra_headers: dict[str, str] | None = None, capture_server_id: bool = False) -> dict:
    start = time.perf_counter_ns()
    headers = {"Content-Type": "application/json", **(extra_headers or {})}
    if request_id is not None:
        headers["X-Request-Id"] = request_id
    conn.request("POST", "/v1/completions", body=payload, headers=headers)
    response = conn.getresponse()
    if response.status != 200:
        body = response.read()
        raise RuntimeError(f"HTTP {response.status}: {body[:240]!r}")
    return read_completion(response, start, on_tokens=on_tokens, on_usage=on_usage,
                           deadline_ns=deadline_ns, capture_server_id=capture_server_id)


def read_completion(response: http.client.HTTPResponse, start: int, *, on_tokens=None, on_usage=None,
                    deadline_ns: int | None = None, capture_server_id: bool = False) -> dict:
    first = None
    finish = None
    done = False
    output = None
    server_id = None
    server_event = False
    for line in iter(response.readline, b""):
        arrival = time.perf_counter_ns()
        if deadline_ns is not None and arrival >= deadline_ns:
            raise TimeoutError("observation window expired during response")
        if capture_server_id:
            if line.startswith(b"event:"):
                server_event = line[6:].strip() == b"request_id"
            elif line in (b"\n", b"\r\n"):
                server_event = False
            elif server_event and line.startswith(b":"):
                current = json.loads(line[1:].strip())
                if not isinstance(current, str) or not current or server_id is not None:
                    raise RuntimeError("invalid or duplicate Dynamo request_id annotation")
                server_id = current
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(f"SSE error: {chunk['error']!r}")
        if chunk.get("usage"):
            output = chunk["usage"]["completion_tokens"]
            if on_usage is not None:
                on_usage(chunk["usage"])
        if (first is None or on_tokens is not None) and (ids := (chunk.get("nvext") or {}).get("completion_token_ids")):
            if first is None:
                first = arrival
            if on_tokens is not None:
                on_tokens(arrival, ids)
        for choice in chunk.get("choices", []):
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    end = time.perf_counter_ns()
    if not done or first is None or finish is None or output is None or output <= 0:
        raise RuntimeError(f"incomplete stream: done={done}, finish={finish}, output={output}")
    if capture_server_id and server_id is None:
        raise RuntimeError("missing Dynamo request_id annotation")
    return {"ttftNs": first - start, "elapsedNs": end - start, "finish": finish,
            "completionTokens": output, **({"serverRequestId": server_id} if capture_server_id else {})}


def load(port: int, bodies: list[bytes], concurrency: int) -> tuple[int, list[dict]]:
    ready = threading.Barrier(concurrency + 1)

    def lane(index: int) -> list[dict]:
        conn = http.client.HTTPConnection(LOOPBACK, port, timeout=25)
        result = []
        ready.wait()
        try:
            for ordinal in range(index, len(bodies), concurrency):
                try:
                    row = request(conn, bodies[ordinal])
                except (OSError, http.client.HTTPException, RuntimeError, ValueError) as error:
                    conn.close()
                    row = {"error": str(error)}
                result.append({"ordinal": ordinal, **row})
        finally:
            conn.close()
        return result

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(lane, index) for index in range(concurrency)]
        start = time.perf_counter_ns()
        ready.wait()
        rows = [row for future in futures for row in future.result()]
        wall = time.perf_counter_ns() - start
    return wall, sorted(rows, key=lambda row: row["ordinal"])


def offer_batch(port, bodies, concurrency, rate, start, offset, stride, token_digests, capture_token_ids,
                capture_server_id):
    local = threading.local()
    connections = []

    def send(ordinal: int, due: int, body: bytes) -> dict:
        started = time.perf_counter_ns()
        delay = started - due
        if not hasattr(local, "connection"):
            local.connection = http.client.HTTPConnection(LOOPBACK, port, timeout=25)
            connections.append(local.connection)
        try:
            if token_digests or capture_token_ids:
                tokens = []

                def receive_tokens(_arrival, ids):
                    tokens.extend(ids)

                row = request(local.connection, body, on_tokens=receive_tokens, capture_server_id=capture_server_id)
                if len(tokens) != row["completionTokens"] or any(type(token) is not int or token < 0 for token in tokens):
                    raise ValueError("Stream token IDs disagree with the completion usage")
                row["outputSha256"] = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
                row["payloadSha256"] = hashlib.sha256(body).hexdigest()
                if capture_token_ids:
                    row["outputIds"] = tokens
            else:
                row = request(local.connection, body, capture_server_id=capture_server_id)
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as error:
            local.connection.close()
            row = {"error": str(error)}
        return {"ordinal": ordinal, "dispatchDelayNs": delay, **row}

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = []
            for index, body in enumerate(bodies):
                ordinal = offset + index * stride
                due = start + ordinal * 1_000_000_000 // rate
                remaining = due - time.perf_counter_ns()
                if remaining > 0:
                    time.sleep(remaining / 1e9)
                futures.append(pool.submit(send, ordinal, due, body))
            rows = [future.result() for future in futures]
            return time.perf_counter_ns(), rows
    finally:
        for connection in connections:
            connection.close()


def offer_process(sender, ready, start_signal, start, cpus, port, bodies, concurrency, rate, offset, stride,
                  token_digests, capture_token_ids, capture_server_id):
    with sender:
        os.sched_setaffinity(0, cpus)
        ready.wait()
        if not start_signal.wait(20):
            raise TimeoutError("the fixed-offer client did not receive its starting clock")
        sender.send(offer_batch(port, bodies, concurrency, rate, start.value, offset, stride,
                                token_digests, capture_token_ids, capture_server_id))


def offered_load(port: int, bodies: list[bytes], concurrency: int, rate: int, *, token_digests=False,
                 capture_token_ids=False, capture_server_id=False, client_processes=1) -> tuple[int, list[dict]]:
    """Offer every ordinal on one clock, including when all client lanes are busy."""
    if client_processes == 1:
        start = time.perf_counter_ns()
        end, rows = offer_batch(port, bodies, concurrency, rate, start, 0, 1, token_digests, capture_token_ids,
                                capture_server_id)
        return end - start, rows

    cpus = sorted(os.sched_getaffinity(0))
    if not 1 < client_processes <= min(concurrency, len(cpus), len(bodies)):
        raise ValueError("each client process needs a CPU, a connection lane, and offered work")
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Barrier(client_processes + 1, timeout=20)
    start_signal = ctx.Event()
    start = ctx.Value("Q", 0)
    processes, receivers = [], []
    try:
        for index in range(client_processes):
            receive, send = ctx.Pipe(duplex=False)
            receivers.append(receive)
            lanes = (concurrency + client_processes - index - 1) // client_processes
            child = ctx.Process(target=offer_process, args=(
                send, ready, start_signal, start, cpus[index::client_processes], port, bodies[index::client_processes],
                lanes, rate, index, client_processes, token_digests, capture_token_ids, capture_server_id))
            with send:
                child.start()
            processes.append(child)
        ready.wait()
        start.value = time.perf_counter_ns() + 25_000_000
        start_signal.set()
        end = start.value
        rows = []
        for receiver in receivers:
            if not receiver.poll(len(bodies) / rate + 35):
                raise TimeoutError("a fixed-offer client did not return its ledger")
            finished, batch = receiver.recv()
            end = max(end, finished)
            rows.extend(batch)
        if len(rows) != len(bodies):
            raise RuntimeError("the client processes did not account for every offer")
        return end - start.value, sorted(rows, key=lambda row: row["ordinal"])
    finally:
        for receiver in receivers:
            receiver.close()
        for child in processes:
            child.join(timeout=0.2)
            if child.is_alive():
                child.terminate()
                child.join(timeout=3)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def cpu_ticks(pid: int) -> int:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def router_metrics(port: int) -> dict[str, float]:
    totals: Counter[str] = Counter()
    names = tuple(
        f"router_overhead_{stage}_ms_{stat}"
        for stage in ("block_hashing", "seq_hashing", "scheduling", "total")
        for stat in ("count", "sum")
    )
    for line in fetch(port, "/metrics").decode().splitlines():
        if line.startswith("#"):
            continue
        for name in names:
            if name in line:
                totals[name] += float(line.rsplit(maxsplit=1)[-1])
                break
    return dict(totals)


def percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)] / 1_000_000


def qualify_ledger(args, rows: list[dict], output: Path) -> tuple[int, dict | None]:
    ttft = int(args.ttft_slo_ms * 1e6)
    response = int(args.e2e_slo_ms * 1e6)
    good = sum(row["dispatchDelayNs"] + row["ttftNs"] <= ttft
               and row["dispatchDelayNs"] + row["elapsedNs"] <= response for row in rows)
    payload = {"schemaVersion": 1, "kind": "fixed-offer-http", "requests": args.requests,
               "outputTokens": args.output_tokens, "ttftSloNs": ttft, "responseSloNs": response,
               "observations": rows}
    if args.transfer_fixture:
        expected = hashlib.sha256(json.dumps([live_transfer_worker.OUTPUT_TOKEN] * args.output_tokens,
                                             separators=(",", ":")).encode()).hexdigest()
        if any(row.get("outputSha256") != expected or row["finish"] != "length" for row in rows):
            raise RuntimeError("the KV fixture missed its exact completion reference")
        payload["reference"] = {"outputSha256": expected, "finish": "length"}
    if args.lean is None:
        return good, None
    path = output / "lean-observations.json"
    path.write_text(json.dumps(payload) + "\n")
    result = subprocess.run([args.lean, "check-live-serving", path], text=True, capture_output=True, timeout=30)
    (output / "lean-verdict.json").write_text(result.stdout)
    verdict = json.loads(result.stdout)
    if result.returncode or verdict.get("status") != "accepted" or verdict.get("reward") != good:
        raise RuntimeError("Lean rejected the fixed-offer ledger or disagreed with the SLO count")
    with args.lean.open("rb") as file:
        verdict["checkerSha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    return good, verdict


def measure(args, arm: str, output: Path) -> dict:
    output.mkdir()
    port = free_port()
    base_env = {key: value for key, value in os.environ.items() if not key.startswith("DYN_")}
    discovery = output / "discovery"
    discovery.mkdir()
    base_env.update(DYN_FILE_KV=str(discovery), DYN_EVENT_PLANE="zmq",
                    DYN_HOST_IP=LOOPBACK, DYN_EVENT_PLANE_HOST=LOOPBACK, RUST_LOG="error")
    if args.dynamo_log:
        base_env["DYN_LOG"] = args.dynamo_log
    # The unpatched worker build is shared across all measured frontend trials.
    worker_env = {**base_env, "DYN_SYSTEM_PORT": "0", "PYTHONPATH": os.pathsep.join((str(args.baseline), args.pythonpath))}
    frontend_env = {**base_env, "PYTHONPATH": os.pathsep.join((str(getattr(args, arm)), args.pythonpath))}
    if args.trace:
        frontend_env.update(
            DYN_REQUEST_TRACE="1", DYN_REQUEST_TRACE_RECORDS="request_end,router_selection",
            DYN_REQUEST_TRACE_SINKS="jsonl", DYN_REQUEST_TRACE_FILE_PATH=str(output / "trace.jsonl"),
            DYN_REQUEST_TRACE_ROUTER_SELECTION_TOP_K="0", DYN_REQUEST_TRACE_FILE_FLUSH_INTERVAL_MS="20",
        )
    runtime = Path(subprocess.check_output(
        [args.python, "-c", "import dynamo._core as core; print(core.__file__)"],
        env=frontend_env, text=True,
    ).strip()).resolve()
    expected = getattr(args, arm).resolve() / "dynamo" / "_core.abi3.so"
    if runtime != expected.resolve():
        raise RuntimeError(f"unexpected native frontend library for {arm}")
    with runtime.open("rb") as file:
        binary_sha = hashlib.file_digest(file, "sha256").hexdigest()
    if arm == "baseline" and args.baseline_sha256 and binary_sha != args.baseline_sha256:
        raise RuntimeError("baseline native digest changed since calibration")

    common = ["--discovery-backend", "file", "--request-plane", "tcp"]
    mocker = ["taskset", "-c", args.worker_cpus, args.python, "-m", "dynamo.mocker", *common,
              "--model-path", args.model, "--endpoint", "dyn://dynamo.backend.generate",
              "--num-workers", str(args.workers), "--speedup-ratio", "1000000",
              "--block-size", str(args.block_size)]
    frontend = ["taskset", "-c", args.frontend_cpus, args.python, "-m", "dynamo.frontend",
                *common, "--http-host", LOOPBACK, "--http-port", str(port), "--router-mode", "kv",
                "--kv-cache-block-size", str(args.block_size)]
    transfer_receipt = None
    with ExitStack() as stack:
        if args.transfer_fixture:
            policy = output / "policy.yaml"
            policy.write_text("worker_selection:\n  aggregated:\n    type: kvcr\n"
                              "    parameters:\n      shared_cache_multiplier: 0.5\n"
                              "      host_cache_hit_weight: 0.0\n")
            frontend.extend(["--router-policy-config", str(policy)])
            worker_count = len(live_transfer_worker.RESIDENCY)
            workers = tuple(stack.enter_context(process(
                ["taskset", "-c", args.worker_cpus, args.python,
                 str(Path(live_transfer_worker.__file__).resolve()), args.model, str(output), str(index)],
                worker_env, output / f"worker-{index}.log")) for index in range(worker_count))
        else:
            frontend.extend(["--router-assume-kv-reuse", "--router-temperature", str(args.router_temperature)])
            workers = (stack.enter_context(process(mocker, worker_env, output / "worker.log")),)
        with process(frontend, frontend_env, output / "frontend.log") as server:
            model = wait_for_model(port, (*workers, server))
            if args.transfer_fixture:
                ready = [output / f"worker-{index}.ready" for index in range(worker_count)]
                wait_for_files(ready, workers)
                time.sleep(2)  # Let the frontend subscribe to every new publisher before seeding.
                (output / "seed-ready").touch()
                time.sleep(0.75)
            _, warmup = load(port, payloads(args, model, args.warmup, 1), args.concurrency)
            if any("error" in row for row in warmup):
                (output / "warmup-errors.json").write_text(json.dumps(warmup))
                raise RuntimeError("warmup requests failed")
            capture_route = bool(args.transfer_fixture and args.offered_rps)
            bodies = payloads(args, model, args.requests, 2, annotate_request_id=capture_route)
            before = router_metrics(port)
            cpu_before = cpu_ticks(server.pid)
            if args.offered_rps:
                wall, rows = offered_load(port, bodies, args.concurrency, args.offered_rps,
                                         token_digests=args.transfer_fixture, capture_server_id=capture_route,
                                         client_processes=args.client_processes)
            else:
                wall, rows = load(port, bodies, args.concurrency)
            cpu_after = cpu_ticks(server.pid)
            after = router_metrics(port)
            counters = {key: value - before.get(key, 0.0) for key, value in after.items()}
            hashes = counters.get("router_overhead_block_hashing_ms_count", 0.0)
            if args.transfer_fixture:
                (output / "read-receipts").touch()
                paths = [output / f"worker-{index}.json" for index in range(worker_count)]
                wait_for_files(paths, workers)
                transfer_receipt = [json.loads(path.read_text()) for path in paths]

    measured_hint_requests = None
    if transfer_receipt is not None:
        worker_routes = [worker.pop("routes") for worker in transfer_receipt]
        for worker, routes in zip(transfer_receipt, worker_routes, strict=True):
            if len(routes) != worker["requests"]:
                raise RuntimeError("the fixture worker ledger did not preserve every routed request")
        if capture_route and not any("error" in row for row in rows):
            measured_hint_requests = join_transfer_routes(rows, worker_routes)
    with (output / "requests.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    if any("error" in row for row in rows):
        raise RuntimeError(f"{arm} has failed measured requests; see {output / 'requests.jsonl'}")
    if any(row["completionTokens"] != args.output_tokens for row in rows):
        raise RuntimeError(f"{arm} produced a different number of tokens than the fixed workload")
    if hashes < len(rows):
        raise RuntimeError(f"{arm} recorded {hashes} block-hashing observations for {len(rows)} requests")
    cpu_ms = (cpu_after - cpu_before) * 1000 / os.sysconf("SC_CLK_TCK")
    tokens = sum(row["completionTokens"] for row in rows)
    summary = {
        "arm": arm, "nativeSha256": binary_sha, "requests": len(rows), "errors": 0,
        "blockHashObservations": hashes, "completionTokens": tokens,
        "routerCounters": counters,
        "finishReasons": dict(Counter(row["finish"] for row in rows)),
        "wallNs": wall, "requestsPerSecond": len(rows) * 1e9 / wall,
        "outputTokensPerSecond": tokens * 1e9 / wall,
        "frontendCpuMsPerRequest": cpu_ms / len(rows),
        "ttftMs": {name: percentile([row["ttftNs"] for row in rows], fraction)
                   for name, fraction in (("p50", .50), ("p95", .95), ("p99", .99))},
        "e2eMs": {name: percentile([row["elapsedNs"] for row in rows], fraction)
                  for name, fraction in (("p50", .50), ("p95", .95), ("p99", .99))},
    }
    if args.offered_rps:
        good, verdict = qualify_ledger(args, rows, output)
        summary["offeredLoad"] = {
            "requestsPerSecond": args.offered_rps,
            "qualifiedRequests": good,
            "qualificationRate": good / len(rows),
            "goodputPerSecond": good * args.offered_rps / len(rows),
            "dispatchDelayP99Ms": percentile([row["dispatchDelayNs"] for row in rows], .99),
        }
        summary["workloadSha256"] = hashlib.sha256(b"\n".join(bodies)).hexdigest()
        if verdict:
            summary["leanVerdict"] = verdict
    if transfer_receipt is not None:
        total = args.requests + args.warmup
        hints = sum(worker["fetchHints"] for worker in transfer_receipt)
        hint_requests = sum(worker["requests"] - worker["requestsWithoutFetch"] for worker in transfer_receipt)
        measured_hint_floor = (measured_hint_requests if measured_hint_requests is not None
                               else max(0, hint_requests - args.warmup)) / args.requests
        summary["transferFixture"] = {"residency": live_transfer_worker.RESIDENCY,
                                      "workers": transfer_receipt, "expectedRequests": total,
                                      "fetchHintCount": hints,
                                      "measuredHintCoverageLowerBound": measured_hint_floor}
        if measured_hint_requests is not None:
            summary["transferFixture"]["measuredFetchRequests"] = measured_hint_requests
            summary["transferFixture"]["measuredWorkerCounts"] = dict(
                Counter(row["transferRoute"]["worker"] for row in rows))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if transfer_receipt is not None:
        served = sum(worker["requests"] for worker in transfer_receipt)
        if served != total or measured_hint_floor < .95:
            raise RuntimeError(f"{arm} delivered {hints} KV fetch hints for {served} of {total} requests")
    return summary


def join_transfer_routes(rows: list[dict], worker_routes: list[dict]) -> int:
    routes = {}
    for number, worker in enumerate(worker_routes):
        for request_id, sources in worker.items():
            if request_id in routes:
                raise RuntimeError("more than one worker handled the same fixture request")
            routes[request_id] = {"worker": number, "fetchSources": sources}
    ids = {row["serverRequestId"] for row in rows}
    if len(ids) != len(rows) or not ids <= routes.keys():
        raise RuntimeError("the frontend and backend fixture ledgers do not join one-to-one")
    for row in rows:
        row["transferRoute"] = routes[row["serverRequestId"]]
    return sum(bool(row["transferRoute"]["fetchSources"]) for row in rows)


def wait_for_files(paths, workers):
    deadline = time.monotonic() + 10
    while not all(path.is_file() and (path.suffix != ".json" or path.stat().st_size) for path in paths):
        if any(worker.poll() is not None for worker in workers) or time.monotonic() > deadline:
            raise RuntimeError("transfer fixture workers did not write expected files")
        time.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--pythonpath", required=True, help="common source and dependency paths")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-sha256", help="expected native digest from calibration")
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--aa", action="store_true", help="pair the baseline binary with itself")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--transfer-fixture", action="store_true",
                        help="seed CPU test workers with device and host KV continuation ranges")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dynamo-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frontend-cpus", default="2")
    parser.add_argument("--worker-cpus", default="4-5")
    parser.add_argument("--client-cpus", default="12-15")
    parser.add_argument("--client-processes", type=int, default=1, help="stripe fixed offers across independent clients")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--requests", type=int, default=1500)
    parser.add_argument("--offered-rps", type=int, help="issue a fixed number of requests per second")
    parser.add_argument("--ttft-slo-ms", type=float)
    parser.add_argument("--e2e-slo-ms", type=float)
    parser.add_argument("--lean", type=Path, help="verify each fixed-offer ledger independently")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prompt-tokens", type=int, default=16)
    parser.add_argument("--shared-tokens", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=4)
    parser.add_argument("--token-min", type=int, default=8)
    parser.add_argument("--token-max", type=int, default=44)
    parser.add_argument("--router-temperature", type=float, default=0)
    parser.add_argument("--dynamo-log", help="DYN_LOG filter for the frontend and Mocker workers")
    args = parser.parse_args()
    if args.transfer_fixture and (args.block_size != live_transfer_worker.BLOCK_SIZE or
                                  args.prompt_tokens != live_transfer_worker.BLOCKS * args.block_size):
        parser.error("the transfer fixture requires 224 prompt tokens with a block size of 16")
    if args.transfer_fixture:
        args.workers = len(live_transfer_worker.RESIDENCY)
    if args.trace and not args.smoke_only:
        parser.error("--trace requires --smoke-only")
    if args.aa:
        if args.candidate is not None or args.smoke_only:
            parser.error("--aa is a paired run using only --baseline")
        args.candidate = args.baseline
    if args.candidate is None and not args.smoke_only:
        parser.error("--candidate is required for a paired run")
    if (args.offered_rps is not None and args.offered_rps <= 0
            or args.offered_rps and (
                args.ttft_slo_ms is None or args.e2e_slo_ms is None
                or not math.isfinite(args.ttft_slo_ms) or not math.isfinite(args.e2e_slo_ms)
                or not 0 < args.ttft_slo_ms <= args.e2e_slo_ms)
            or args.offered_rps is None and any(value is not None for value in (args.ttft_slo_ms, args.e2e_slo_ms, args.lean))):
        parser.error("fixed offered load requires a positive rate and finite, ordered TTFT/response SLOs")
    if (args.pairs < 1 or args.concurrency < 1 or min(args.requests, args.warmup) < args.concurrency
            or not 0 <= args.shared_tokens <= args.prompt_tokens or args.token_max <= args.token_min):
        parser.error("invalid paired load or token range")
    output = args.output.resolve()
    output.mkdir(parents=True)
    # Bind only the client. Child taskset commands can select other allowed cores.
    allowed = os.sched_getaffinity(0)
    cpus = set()
    for item in args.client_cpus.split(","):
        first, sep, last = item.partition("-")
        cpus.update(range(int(first), int(last if sep else first) + 1))
    if not cpus or not cpus <= allowed:
        parser.error("client CPUs must be in the current affinity mask")
    if not 1 <= args.client_processes <= min(len(cpus), args.concurrency) or (args.client_processes > 1 and not args.offered_rps):
        parser.error("parallel clients need a fixed offer rate, one CPU and one connection lane each")
    os.sched_setaffinity(0, cpus)
    if args.smoke_only:
        print(json.dumps(measure(args, "baseline", output / "smoke")))
        return
    pairs = []
    for index in range(args.pairs):
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        pair = {arm: measure(args, arm, output / f"pair-{index + 1}-{arm}") for arm in order}
        baseline, candidate = pair["baseline"], pair["candidate"]
        if (baseline["nativeSha256"] == candidate["nativeSha256"]) != args.aa:
            raise RuntimeError("native binary digests do not match the selected A/A or A/B mode")
        if (baseline["completionTokens"], baseline["finishReasons"]) != (
                candidate["completionTokens"], candidate["finishReasons"]):
            raise RuntimeError("the serving arms produced different token counts or finish reasons")
        if baseline.get("workloadSha256") != candidate.get("workloadSha256"):
            raise RuntimeError("the serving arms used different offered workloads")
        pairs.append({"order": order, **pair})
        print(f"pair {index + 1}: {baseline['requestsPerSecond']:.1f} → "
              f"{candidate['requestsPerSecond']:.1f} requests/s", flush=True)
    ratios = {
        field: statistics.median(pair["candidate"][field] / pair["baseline"][field]
                                 for pair in pairs)
        for field in ("requestsPerSecond", "frontendCpuMsPerRequest")
    }
    for metric in ("ttftMs", "e2eMs"):
        for percentile_name in ("p50", "p95", "p99"):
            ratios[f"{metric}.{percentile_name}"] = statistics.median(
                pair["candidate"][metric][percentile_name] / pair["baseline"][metric][percentile_name]
                for pair in pairs
            )
    if args.offered_rps:
        ratios["offeredLoad.qualificationRateDelta"] = statistics.median(
            pair["candidate"]["offeredLoad"]["qualificationRate"]
            - pair["baseline"]["offeredLoad"]["qualificationRate"] for pair in pairs
        )
    profile = "transfer-fixture" if args.transfer_fixture else "mocker"
    results = {
        "schemaVersion": 1, "kind": f"dynamo-cpu-{profile}-http-{'aa' if args.aa else 'ab'}",
        "config": {key: value for key, value in vars(args).items()
                   if key not in {"python", "pythonpath", "baseline", "candidate", "output", "model", "lean"}},
        "pairs": pairs,
        "medianPairedRatios": ratios,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
