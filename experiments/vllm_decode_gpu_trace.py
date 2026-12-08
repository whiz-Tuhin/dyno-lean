"""Mark decode work in the pinned EngineCore and reduce a CUDA profiler trace."""

from collections import defaultdict
from base64 import urlsafe_b64decode, urlsafe_b64encode
from contextlib import nullcontext
import gzip
import http.client
import json
import os
from pathlib import Path
from statistics import median

from dynosim.capture import json_bytes, sha256
from .vllm_forward_events import SOURCE_SHA256
from .vllm_nixl_receive_probe import patch_source


BATCH = "dynolean.decode:"
READY = "dynolean.kv:"
MODEL_FORWARD = "dynolean.model-forward:"
MODEL_FORWARD_ENV = "DYNO_LEAN_TRACE_MODEL_FORWARD"
RECEIPT = "decode-device-trace.json"
PROFILE_ITERATIONS = 96
PROFILE_OFFERS = 96


def encode_marker(value) -> str:
    return urlsafe_b64encode(json_bytes(value)).decode("ascii")


def decode_marker(value: str):
    return json.loads(urlsafe_b64decode(value))


def model_forward_marker(mode: str):
    if os.environ.get(MODEL_FORWARD_ENV) != "1":
        return nullcontext()
    from torch.profiler import record_function

    return record_function(MODEL_FORWARD + mode)


def instrument_model_submission(source: Path) -> bytes:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_SHA256:
        raise ValueError("model-forward tracing requires the pinned vLLM GPU runner")
    imports = "from vllm.logger import init_logger"
    graph_forward = "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)"
    eager_forward = "                    model_output = self.model(**model_inputs)"
    return patch_source(raw.decode(), (
        (imports, "from experiments.vllm_decode_gpu_trace import model_forward_marker\n" + imports),
        (graph_forward, "            with model_forward_marker('graph'):\n    " + graph_forward),
        (eager_forward, "                    with model_forward_marker('kernel'):\n    " + eager_forward),
    ), source.name)


class DecodeMarkers:
    def __init__(self):
        from torch.profiler import record_function

        self.annotate = record_function
        self.external = {}
        self.batch = 0

    def remember(self, request):
        if request.external_req_id:
            self.external[request.request_id] = request.external_req_id

    def ready(self, output):
        kv = getattr(output, "kv_connector_output", None)
        if kv is not None and kv.finished_recving:
            attempts = sorted(set(kv.finished_recving) - set(kv.failed_recving or ()))
            if attempts:
                with self.annotate(READY + encode_marker(attempts)):
                    pass

    def execute(self, executor, scheduled):
        if not scheduled.total_num_scheduled_tokens:
            return executor.execute_model(scheduled, non_block=True)
        self.batch += 1
        members = [(attempt, self.external.get(attempt), tokens)
                   for attempt, tokens in scheduled.num_scheduled_tokens.items()]
        payload = encode_marker([self.batch, scheduled.total_num_scheduled_tokens, members])
        with self.annotate(BATCH + payload):
            return executor.execute_model(scheduled, non_block=True)


def profile_control(port: int, start: bool) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    action = "start_profile" if start else "stop_profile"
    try:
        connection.request("POST", f"/engine/control/{action}",
                           body=json_bytes({"profile_prefix": "dynolean"} if start else {}),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        body = json.loads(response.read())
        if response.status != 200 or body.get("status") != "ok":
            raise RuntimeError(f"decode worker {action} failed: {response.status} {body}")
    finally:
        connection.close()


def decode_batches(events: list[dict], *, require_model_marker: bool = False) -> tuple[list[dict], dict]:
    launches = defaultdict(list)
    launch_correlations = defaultdict(int)
    kernels = defaultdict(list)
    forwards = defaultdict(list)
    ready = {}
    marks = []
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        category = event.get("cat")
        correlation = event.get("args", {}).get("correlation")
        if category == "user_annotation" and name.startswith(BATCH):
            batch, tokens, members = decode_marker(name[len(BATCH):])
            marks.append((event, batch, tokens, members))
        elif category == "user_annotation" and name.startswith(READY):
            for attempt in decode_marker(name[len(READY):]):
                ready[attempt] = min(ready.get(attempt, event["ts"]), event["ts"])
        elif category == "user_annotation" and name.startswith(MODEL_FORWARD):
            forwards[(event["pid"], event["tid"])].append(event)
        elif type(correlation) is int and correlation > 0:
            if category in {"cuda_runtime", "cuda_driver"} and "launch" in name.lower():
                launches[(event["pid"], event["tid"])].append(event)
                launch_correlations[correlation] += 1
            elif category == "kernel":
                kernels[correlation].append(event)
    if not marks:
        return [], ready
    if len({(row["pid"], row["tid"]) for row, *_ in marks}) != 1:
        raise ValueError("decode markers span more than one CPU launching thread")
    scoped = bool(forwards) or require_model_marker
    rows = []
    for mark, batch, tokens, members in marks:
        begin, end = mark["ts"], mark["ts"] + mark["dur"]
        cpu = (mark["pid"], mark["tid"])
        calls = [event for event in forwards.get(cpu, ()) if begin <= event["ts"] and event["ts"] + event["dur"] <= end]
        if scoped and len(calls) > 1:
            raise ValueError("multiple model-forward annotations in one decode step")
        mode = None
        low, high = begin, end
        if calls:
            forward, = calls
            low, high = forward["ts"], forward["ts"] + forward["dur"]
            mode = forward["name"][len(MODEL_FORWARD):]
            if mode not in {"graph", "kernel"} or low >= high:
                raise ValueError("invalid model-forward annotation")
        batch_launches = ([launch for launch in launches[cpu] if low <= launch["ts"] < high
                           and (mode is None or ("graph" in launch["name"].lower()) == (mode == "graph"))]
                          if calls or not scoped else [])
        if scoped and any(launch_correlations[launch["args"]["correlation"]] != 1 for launch in batch_launches):
            raise ValueError("ambiguous CUDA launch correlation in model forward")
        pairs = [(launch, kernel) for launch in batch_launches
                 for kernel in kernels[launch["args"]["correlation"]]
                 if kernel["ts"] >= launch["ts"]]
        devices = {kernel.get("args", {}).get("device", kernel.get("pid")) for _, kernel in pairs}
        if len(devices) > 1:
            raise ValueError("one decode step matched more than one CUDA device")
        row = {"batch": batch, "tokens": tokens, "members": members, "schedulerUs": begin,
               "executeHostUs": mark["dur"], "device": next(iter(devices), None)}
        if calls:
            row["modelForwardHostUs"] = low
        if pairs:
            launch, first = min(pairs, key=lambda pair: pair[1]["ts"])
            row.update(launchUs=launch["ts"], deviceStartUs=first["ts"],
                       deviceEndUs=max(k["ts"] + k["dur"] for _, k in pairs),
                       launchMode="graph" if "graph" in launch["name"].lower() else "kernel")
        rows.append(row)
    rows.sort(key=lambda row: row["batch"])
    if len({row["batch"] for row in rows}) != len(rows):
        raise ValueError("duplicate decode batch markers")
    return rows, ready


def export_trace(directory: Path, target: Path, *, require_model_marker: bool = False) -> None:
    captures = []
    for path in sorted(directory.rglob("*.json*")):
        if not path.name.endswith((".json", ".json.gz")):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        rows, ready = decode_batches(events, require_model_marker=require_model_marker)
        if rows:
            captures.append((path, rows, ready))
    if len(captures) != 1:
        raise ValueError(f"expected one trace containing decode batch markers, received {len(captures)}")
    path, rows, ready = captures[0]
    target.write_bytes(json_bytes({"schemaVersion": 1, "kind": "vllm-decode-device-trace",
                                  "rawTraceSha256": sha256(path.read_bytes()), "rawTraceName": path.name,
                                  "batches": rows, "readyByAttempt": ready}))


def summarize(samples: list[dict]) -> dict:
    return {key: round(median(row[key] for row in samples) / 1000, 4)
            for key in ("kvToBatchUs", "batchToCudaApiUs", "cudaApiToDeviceUs", "kvToDeviceUs")}
