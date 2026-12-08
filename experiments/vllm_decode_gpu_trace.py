"""Mark decode work in the pinned EngineCore and reduce a CUDA profiler trace."""

from collections import defaultdict
from base64 import urlsafe_b64decode, urlsafe_b64encode
import gzip
import http.client
import json
from pathlib import Path
from statistics import median

from dynosim.capture import json_bytes, sha256


BATCH = "dynolean.decode:"
READY = "dynolean.kv:"
RECEIPT = "decode-device-trace.json"
PROFILE_ITERATIONS = 96
PROFILE_OFFERS = 96


def encode_marker(value) -> str:
    return urlsafe_b64encode(json_bytes(value)).decode("ascii")


def decode_marker(value: str):
    return json.loads(urlsafe_b64decode(value))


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


def decode_batches(events: list[dict]) -> tuple[list[dict], dict]:
    launches = defaultdict(list)
    kernels = defaultdict(list)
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
        elif type(correlation) is int and correlation > 0:
            if category in {"cuda_runtime", "cuda_driver"} and "launch" in name.lower():
                launches[(event["pid"], event["tid"])].append(event)
            elif category == "kernel":
                kernels[correlation].append(event)
    if not marks:
        return [], ready
    if len({(row["pid"], row["tid"]) for row, *_ in marks}) != 1:
        raise ValueError("decode markers span more than one CPU launching thread")
    rows = []
    for mark, batch, tokens, members in marks:
        begin, end = mark["ts"], mark["ts"] + mark["dur"]
        pairs = [(launch, kernel) for launch in launches[(mark["pid"], mark["tid"])]
                 if begin <= launch["ts"] < end
                 for kernel in kernels[launch["args"]["correlation"]]
                 if kernel["ts"] >= launch["ts"]]
        devices = {kernel.get("args", {}).get("device", kernel.get("pid")) for _, kernel in pairs}
        if len(devices) > 1:
            raise ValueError("one decode step matched more than one CUDA device")
        row = {"batch": batch, "tokens": tokens, "members": members, "schedulerUs": begin,
               "executeHostUs": mark["dur"], "device": next(iter(devices), None)}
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


def export_trace(directory: Path, target: Path) -> None:
    captures = []
    for path in sorted(directory.rglob("*.json*")):
        if not path.name.endswith((".json", ".json.gz")):
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            events = json.load(stream)["traceEvents"]
        rows, ready = decode_batches(events)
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
