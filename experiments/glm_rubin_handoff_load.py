"""Follow the first GLM token through Dynamo with one or four concurrent offers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Barrier
from time import monotonic_ns

from dynosim.capture import json_bytes
from .glm_agentx_first_content_capture import CompletionDigest, metadata_frame
from .glm_rubin_model_token_smoke import FROZEN_BODY, TRACE_FILES, capture, run
from .qualify_glm_c640_frontend_wire import inspect_stream


ORDERS = ("serial", "burst", "burst", "serial", "burst", "serial", "serial", "burst")
PROMPTS = (
    "Name one primary color.",
    "Name a color of a ripe banana.",
    "Reference words: " + "figure " * 960 + "\nName one primary color.",
    "Reference words: " + "square " * 960 + "\nName a color of a ripe banana.",
)


def body(prompt):
    return {**FROZEN_BODY, "messages": [{"role": "user", "content": prompt}],
            "nvext": {"extra_fields": ["completion_token_ids"]}}


def carries_content(frame):
    return any(choice.get("delta", {}).get(key) for choice in frame.get("choices", ())
               for key in ("content", "reasoning_content"))


def output_identity(raw):
    events = inspect_stream(raw)
    digest = CompletionDigest()
    for event in events:
        digest.add(event)
    first = next((i for i, event in enumerate(events) if carries_content(event)), None)
    result = digest.result()
    if result is None or first is None or any("error" in event for event in events):
        raise ValueError("the response needs generated content, exact tokens and a terminal reason")
    ids = (events[first].get("nvext") or {}).get("completion_token_ids")
    if not ids or not all(metadata_frame(event) for event in events[:first]):
        raise ValueError("the first content frame does not bind the first generated token")
    return result, ids[0]


def offer(port, job, directory, block, index, barrier):
    key = f"b{block}-p{index}"
    identifier = f"glm-load-{job}-{key}"
    digest = sha256(identifier.encode()).hexdigest()
    request = json_bytes(body(PROMPTS[index]))
    headers = {"Content-Type": "application/json", "X-Request-ID": identifier,
               "traceparent": f"00-{digest[:32]}-{digest[32:48]}-01"}
    lines, first = [], None
    connection = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        barrier.wait(timeout=10)
        start = monotonic_ns()
        connection.request("POST", "/v1/chat/completions", request, headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"{key} returned HTTP {response.status}")
        while line := response.readline():
            received = monotonic_ns()
            lines.append(line)
            if first is None and line.startswith(b"data: ") and line[6:].strip() not in (b"", b"[DONE]"):
                if carries_content(json.loads(line[6:])):
                    first = received
        end = monotonic_ns()
    finally:
        connection.close()
    raw = b"".join(lines)
    (directory / f"{key}.sse").write_bytes(raw)
    output_identity(raw)
    return {"key": key, "requestId": identifier, "traceId": digest[:32], "bodySha256": sha256(request).hexdigest(),
            "sseSha256": sha256(raw).hexdigest(), "sendNs": start, "firstContentNs": first, "terminalNs": end}


def workload(port, job, directory):
    capture(port, job, "warmup", directory)
    blocks = []
    for block, mode in enumerate(ORDERS):
        workers = 1 if mode == "serial" else len(PROMPTS)
        barrier = Barrier(workers)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            rows = list(executor.map(lambda index: offer(port, job, directory, block, index, barrier), range(len(PROMPTS))))
        blocks.append({"mode": mode, "offers": rows})
    return {"blocks": blocks}


def verify(directory, expected_sidecar, lean):
    from .audit_glm_c640 import serving_spans, traces
    from .check_glm_first_token_tap import percentiles, summarize
    from .check_glm_prefill_trace import read_events

    capture_record = json.loads((directory / "capture.json").read_bytes())
    job = capture_record["slurmJobId"]
    if capture_record["sidecarBinarySha256"] != expected_sidecar or not job.isdecimal():
        raise ValueError("the executed sidecar must match the verified ARM64 candidate")
    for name in TRACE_FILES:
        if sha256((directory / name).read_bytes()).hexdigest() != capture_record["traceArtifacts"][name]:
            raise ValueError("native traces differ from their capture")
    blocks = capture_record["arms"]["blocks"]
    if tuple(block["mode"] for block in blocks) != ORDERS:
        raise ValueError("the diagnostic needs both frozen load orders")
    observed_ids = {row["requestId"]: {} for block in blocks for row in block["offers"]}
    groups, _ = traces(directory / TRACE_FILES[0], observed_ids)
    events = list(read_events((directory / TRACE_FILES[1],)))
    if not events:
        raise ValueError("no native first-token events were captured")
    results, reference = [], {}
    parity = True
    for index, block in enumerate(blocks):
        attempts, tokens, latency, http_intervals = {}, {}, [], []
        if len(block["offers"]) != len(PROMPTS):
            raise ValueError("missing diagnostic offers")
        for prompt, row in enumerate(block["offers"]):
            key = f"b{index}-p{prompt}"
            identifier = f"glm-load-{job}-{key}"
            trace_id = sha256(identifier.encode()).hexdigest()[:32]
            raw = (directory / f"{key}.sse").read_bytes()
            if ((row["key"], row["requestId"], row["traceId"]) != (key, identifier, trace_id)
                    or row["bodySha256"] != sha256(json_bytes(body(PROMPTS[prompt]))).hexdigest()
                    or row["sseSha256"] != sha256(raw).hexdigest()
                    or not row["sendNs"] < row["firstContentNs"] <= row["terminalNs"]):
                raise ValueError("request, capture identity or client timing changed")
            identity, first = output_identity(raw)
            parity = parity and reference.setdefault(prompt, identity) == identity
            latency.append(row["firstContentNs"] - row["sendNs"])
            spans, _ = serving_spans(groups.get(trace_id, {}))
            if spans is not None:
                http, prefill, decode, _ = spans
                if http.identity == (identifier,):
                    attempts[trace_id, http.request] = {"offerId": identifier, "prefillSpanId": prefill.span_id,
                                                       "decodeSpanId": decode.span_id}
                    tokens[identifier] = first
                    http_intervals.append((http.start, http.end))
        native = summarize(events, job, attempts=attempts, bound_tokens=tokens, lean=lean, allow_rejected=True)
        intervals = sorted(http_intervals)
        measured_load = len(intervals) == len(PROMPTS) and (
            max(start for start, _ in intervals) < min(end for _, end in intervals) if block["mode"] == "burst"
            else all(end <= start for (_, end), (start, _) in zip(intervals, intervals[1:])))
        results.append({"mode": block["mode"], "clientFirstContentNs": percentiles(latency),
                        "offeredRequests": len(latency), "httpLoadConfirmed": measured_load,
                        "leanVerdict": native["chainLeanVerdict"]})
    complete = all(result["httpLoadConfirmed"] and result["leanVerdict"]["status"] == "accepted"
                   and result["leanVerdict"]["details"]["joinedOffers"] == len(PROMPTS) for result in results)
    return {"kind": "glm-rubin-handoff-load", "slurmJobId": job, "exactCompletionParity": parity,
            "status": "checked" if parity and complete else "inconclusive", "blocks": results,
            "scope": "GLM-5.3 first-token timing by client concurrency on one four-GPU Rubin tray"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sidecar-sha256")
    parser.add_argument("--lean", type=Path)
    args = parser.parse_args()
    if args.stage:
        run(args.stage, args.output, capture_traces=True, sidecar_binary=args.stage / "sidecars/candidate",
            workload=workload)
    else:
        args.output.write_bytes(json_bytes(verify(args.verify, args.sidecar_sha256, args.lean)))
