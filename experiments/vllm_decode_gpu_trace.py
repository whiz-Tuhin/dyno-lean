"""Mark decode work in the pinned EngineCore and reduce a CUDA profiler trace."""

from collections import defaultdict
from base64 import urlsafe_b64decode, urlsafe_b64encode
from bisect import bisect_left
from contextlib import nullcontext
import gzip
from hashlib import file_digest
import http.client
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from dynosim.capture import json_bytes, sha256
from .vllm_forward_events import SOURCE_SHA256
from .vllm_nixl_receive_probe import patch_source


BATCH = "dynolean.decode:"
READY = "dynolean.kv:"
MODEL_FORWARD = "dynolean.model-forward:"
MODEL_FORWARD_ENV = "DYNO_LEAN_TRACE_MODEL_FORWARD"
CLOCK_POINT = "dynolean.host-clock-point:"
CLOCK_BRACKET = "dynolean.host-clock-bracket:"
CLOCK_ANCHOR_INTERVAL = 64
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
    return add_model_submission_markers(raw, source.name)


def add_model_submission_markers(raw: bytes, filename: str) -> bytes:
    imports = "from vllm.logger import init_logger"
    graph_forward = "            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)"
    eager_forward = "                    model_output = self.model(**model_inputs)"
    return patch_source(raw.decode(), (
        (imports, "from experiments.vllm_decode_gpu_trace import model_forward_marker\n" + imports),
        (graph_forward, "            with model_forward_marker('graph'):\n    " + graph_forward),
        (eager_forward, "                    with model_forward_marker('kernel'):\n    " + eager_forward),
    ), filename)


class DecodeMarkers:
    def __init__(self):
        from torch.profiler import record_function

        self.annotate = record_function
        self.external = {}
        self.batch = 0
        self.clock_points = 0
        self.producer = None
        if os.environ.get(MODEL_FORWARD_ENV) == "1":
            from .vllm_token_production import trace

            self.producer = trace

    def clock_anchor(self):
        point = self.clock_points
        self.clock_points += 1
        before = perf_counter_ns()
        with self.annotate(CLOCK_POINT + str(point)):
            pass
        after = perf_counter_ns()
        with self.annotate(CLOCK_BRACKET + encode_marker([point, before, after])):
            pass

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
        if self.producer is not None and self.batch % CLOCK_ANCHOR_INTERVAL == 0:
            self.clock_anchor()
        self.batch += 1
        members = [(attempt, self.external.get(attempt), tokens)
                   for attempt, tokens in scheduled.num_scheduled_tokens.items()]
        payload = encode_marker([self.batch, scheduled.total_num_scheduled_tokens, members])
        recording = self.producer.producing(self.batch, scheduled) if self.producer is not None else nullcontext()
        with self.annotate(BATCH + payload), recording:
            return executor.execute_model(scheduled, non_block=True)


def profile_control(port: int, start: bool, *, host: str = "127.0.0.1", prefix: str = "dynolean") -> None:
    connection = http.client.HTTPConnection(host, port, timeout=180)
    action = "start_profile" if start else "stop_profile"
    try:
        connection.request("POST", f"/engine/control/{action}",
                           body=json_bytes({"profile_prefix": prefix} if start else {}),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        body = json.loads(response.read())
        if response.status != 200 or body.get("status") != "ok":
            raise RuntimeError(f"decode worker {action} failed: {response.status} {body}")
    finally:
        connection.close()


def decode_batches(events: list[dict], *, require_model_marker: bool = False,
                   include_kernel_intervals: bool = False) -> tuple[list[dict], dict]:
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
    mark, *_ = marks[0]
    cpu = mark["pid"], mark["tid"]
    thread_forwards = sorted(forwards.get(cpu, ()), key=lambda event: event["ts"])
    thread_launches = sorted(launches.get(cpu, ()), key=lambda event: event["ts"])
    forward_times = [event["ts"] for event in thread_forwards]
    launch_times = [event["ts"] for event in thread_launches]
    scoped = bool(forwards) or require_model_marker
    rows = []
    for mark, batch, tokens, members in marks:
        begin, end = mark["ts"], mark["ts"] + mark["dur"]
        calls = [event for event in thread_forwards[bisect_left(forward_times, begin):bisect_left(forward_times, end)]
                 if event["ts"] + event["dur"] <= end]
        if scoped and len(calls) > 1:
            raise ValueError("multiple model-forward annotations in one decode step")
        mode = None
        low, high = begin, end
        if calls:
            forward, = calls
            low, high = forward["ts"], forward["ts"] + forward["dur"]
            mode = forward["name"][len(MODEL_FORWARD):]
            if mode not in {"graph", "kernel", "mixed"} or low >= high:
                raise ValueError("invalid model-forward annotation")
        batch_launches = ([launch for launch in thread_launches[bisect_left(launch_times, low):bisect_left(launch_times, high)]
                           if mode in {None, "mixed"} or ("graph" in launch["name"].lower()) == (mode == "graph")]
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
            row["modelForwardEndHostUs"] = high
        if pairs:
            launch, first = min(pairs, key=lambda pair: pair[1]["ts"])
            row.update(launchUs=launch["ts"], deviceStartUs=first["ts"],
                       deviceEndUs=max(k["ts"] + k["dur"] for _, k in pairs),
                       launchMode="graph" if "graph" in launch["name"].lower() else "kernel")
            if include_kernel_intervals:
                row["correlatedKernelIntervalsUs"] = [
                    (kernel["ts"], kernel["ts"] + kernel["dur"]) for _, kernel in pairs
                ]
            if calls:
                submitted, _ = min(pairs, key=lambda pair: pair[0]["ts"])
                row["firstModelLaunchUs"] = submitted["ts"]
                row["firstModelLaunchReturnUs"] = submitted["ts"] + submitted["dur"]
        rows.append(row)
    rows.sort(key=lambda row: row["batch"])
    if len({row["batch"] for row in rows}) != len(rows):
        raise ValueError("duplicate decode batch markers")
    return rows, ready


def host_clock_anchors(events: list[dict]) -> list[dict]:
    points, brackets = {}, {}
    for event in events:
        name = event.get("name", "")
        if event.get("ph") != "X" or event.get("cat") != "user_annotation":
            continue
        if name.startswith(CLOCK_POINT):
            point = int(name[len(CLOCK_POINT):])
            if point in points:
                raise ValueError("duplicate CPU profiler clock point")
            points[point] = event
        elif name.startswith(CLOCK_BRACKET):
            point, before, after = decode_marker(name[len(CLOCK_BRACKET):])
            if point in brackets or type(before) is not int or type(after) is not int or not 0 < before < after:
                raise ValueError("invalid CPU profiler clock bracket")
            brackets[point] = before, after, event
    if points.keys() != brackets.keys() or len(points) < 2:
        raise ValueError("incomplete CPU profiler clock anchors")
    threads = {(event["pid"], event["tid"]) for event in points.values()}
    threads.update((event["pid"], event["tid"]) for _, _, event in brackets.values())
    threads.update((event["pid"], event["tid"]) for event in events if event.get("cat") == "user_annotation"
                   and event["name"].startswith(BATCH))
    if len(threads) != 1:
        raise ValueError("CPU profiler clock anchors and decode markers span more than one thread")
    result = []
    for point, event in sorted(points.items()):
        before, after, end = brackets[point]
        if event["ts"] >= end["ts"] or (result and (before <= result[-1]["monotonicAfterNs"]
                                                    or event["ts"] <= result[-1]["profilerUs"])):
            raise ValueError("out-of-order CPU profiler clock anchor")
        result.append({"profilerUs": event["ts"], "monotonicBeforeNs": before, "monotonicAfterNs": after})
    return result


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
            clock = host_clock_anchors(events) if require_model_marker else None
            captures.append((path, rows, ready, clock))
    if len(captures) != 1:
        raise ValueError(f"expected one trace containing decode batch markers, received {len(captures)}")
    path, rows, ready, clock = captures[0]
    with path.open("rb") as source:
        trace_digest = file_digest(source, "sha256").hexdigest()
    target.write_bytes(json_bytes({"schemaVersion": 1, "kind": "vllm-decode-device-trace",
                                  "rawTraceSha256": trace_digest, "rawTraceName": path.name,
                                  "batches": rows, "readyByAttempt": ready,
                                  **({"hostClockAnchors": clock} if clock is not None else {})}))


def summarize(samples: list[dict]) -> dict:
    return {key: round(median(row[key] for row in samples) / 1000, 4)
            for key in ("kvToBatchUs", "batchToCudaApiUs", "cudaApiToDeviceUs", "kvToDeviceUs")}
