"""Follow the first GLM token through Dynamo with one or four concurrent offers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPConnection
from functools import partial
import json
from pathlib import Path
from statistics import median
from threading import Barrier
from time import monotonic_ns

from dynosim.capture import json_bytes
from .glm_agentx_first_content_capture import CompletionDigest, metadata_frame
from .glm_rubin_model_token_smoke import FROZEN_BODY, TRACE_FILES, capture, run
from .qualify_glm_c640_frontend_wire import inspect_stream


ORDERS = ("serial", "burst", "burst", "serial", "burst", "serial", "serial", "burst")
WARMUP_ORDERS = ("serial", "burst", "burst", "serial")
IDLE_BATCH_ARMS = ("stock", "idle4")
EARLY_RECEIVE_ARMS = ("stock", "early")
PADDING_ELISION_ARMS = ("stock", "skip")
FOCAL_OUTPUT = "662ecbbb0b0443e2b0b2d68ca442d819a2a684db437e9d33d53e60763941f880"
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
    key = f"{block}-p{index}"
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


def capture_block(port, job, directory, name, mode):
    workers = 1 if mode == "serial" else len(PROMPTS)
    barrier = Barrier(workers)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(lambda i: offer(port, job, directory, name, i, barrier), range(len(PROMPTS))))
    return {"mode": mode, "offers": rows}


def workload(port, job, directory, *, receive_stages=False):
    capture(port, job, "warmup", directory)
    record = {}
    if receive_stages:
        record["warmupBlocks"] = [capture_block(port, job, directory, f"warm-b{b}", mode)
                                  for b, mode in enumerate(WARMUP_ORDERS)]
    record["blocks"] = [capture_block(port, job, directory, f"b{b}", mode) for b, mode in enumerate(ORDERS)]
    return record


def arm_order(index, arms=IDLE_BATCH_ARMS):
    return arms if index % 2 == 0 else arms[::-1]


def select_arm(flag, arm, block):
    temporary = flag.with_suffix(".tmp")
    temporary.write_text(f"{arm}:{block}\n")
    temporary.replace(flag)


def crossover_workload(port, job, directory, *, arms, flag, group):
    capture(port, job, "warmup", directory)
    recorded = {arm: {"warmupBlocks": [], "blocks": []} for arm in arms}
    for label, prefix, orders in (("warmupBlocks", "warm-b", WARMUP_ORDERS), ("blocks", "b", ORDERS)):
        for ordinal, mode in enumerate(orders):
            for arm in arm_order(ordinal, arms):
                name = f"{arm}-{prefix}{ordinal}"
                select_arm(flag, arm, name)
                recorded[arm][label].append(capture_block(port, job, directory, name, mode))
    return {group: recorded}


def checked_offer(directory, job, row, key, prompt):
    identifier = f"glm-load-{job}-{key}"
    trace_id = sha256(identifier.encode()).hexdigest()[:32]
    raw = (directory / f"{key}.sse").read_bytes()
    if ((row["key"], row["requestId"], row["traceId"]) != (key, identifier, trace_id)
            or row["bodySha256"] != sha256(json_bytes(body(prompt))).hexdigest()
            or row["sseSha256"] != sha256(raw).hexdigest()
            or not row["sendNs"] < row["firstContentNs"] <= row["terminalNs"]):
        raise ValueError("request, capture identity or client timing changed")
    return output_identity(raw)


def confirmed_load(intervals, mode):
    intervals = sorted(intervals)
    if len(intervals) != len(PROMPTS):
        return False
    if mode == "burst":
        return max(start for start, _ in intervals) < min(end for _, end in intervals)
    return all(end <= start for (_, end), (start, _) in zip(intervals, intervals[1:]))


def verify(directory, expected_sidecar, lean, *, receive_stages=False, require_local_ready=False,
           handoff_phases=False, arm=None, arm_group="idleBatchArms"):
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
    capture = capture_record["arms"] if arm is None else capture_record["arms"][arm_group][arm]
    prefix = "" if arm is None else f"{arm}-"
    blocks = capture["blocks"]
    if tuple(block["mode"] for block in blocks) != ORDERS:
        raise ValueError("the diagnostic needs both frozen load orders")
    warmups = []
    if receive_stages:
        warmups = capture.get("warmupBlocks", ())
        if (tuple(block["mode"] for block in warmups) != WARMUP_ORDERS
                or any(len(block["offers"]) != len(PROMPTS) for block in warmups)
                or max(row["terminalNs"] for block in warmups for row in block["offers"])
                >= min(row["sendNs"] for row in blocks[0]["offers"])):
            raise ValueError("measured traffic must follow both completed warmup shapes")
    observed_ids = {row["requestId"]: {} for block in (*warmups, *blocks) for row in block["offers"]}
    groups, _ = traces(directory / TRACE_FILES[0], observed_ids)

    warmup_load_confirmed = True
    for index, block in enumerate(warmups):
        intervals = []
        for prompt, row in enumerate(block["offers"]):
            checked_offer(directory, job, row, f"{prefix}warm-b{index}-p{prompt}", PROMPTS[prompt])
            spans, _ = serving_spans(groups.get(row["traceId"], {}))
            if spans is not None and spans[0].identity == (row["requestId"],):
                intervals.append((spans[0].start, spans[0].end))
        warmup_load_confirmed &= confirmed_load(intervals, block["mode"])
    events = list(read_events((directory / TRACE_FILES[1],)))
    if not events:
        raise ValueError("no native first-token events were captured")
    results, reference = [], {}
    parity, focal_parity, length_and_finish = True, True, True
    for index, block in enumerate(blocks):
        attempts, tokens, latency, http_intervals = {}, {}, [], []
        focal = None
        if len(block["offers"]) != len(PROMPTS):
            raise ValueError("missing diagnostic offers")
        for prompt, row in enumerate(block["offers"]):
            key = f"{prefix}b{index}-p{prompt}"
            identifier, trace_id = row["requestId"], row["traceId"]
            identity, first = checked_offer(directory, job, row, key, PROMPTS[prompt])
            parity = parity and reference.setdefault(prompt, identity) == identity
            if receive_stages:
                length_and_finish &= identity["completionTokenCount"] == 8 and identity["finishReason"] == "length"
                if prompt == 0:
                    focal_parity &= identity["completionTokenSha256"] == FOCAL_OUTPUT
            latency.append(row["firstContentNs"] - row["sendNs"])
            spans, _ = serving_spans(groups.get(trace_id, {}))
            if spans is not None:
                http, prefill, decode, _ = spans
                if http.identity == (identifier,):
                    attempts[trace_id, http.request] = {"offerId": identifier, "prefillSpanId": prefill.span_id,
                                                       "decodeSpanId": decode.span_id}
                    tokens[identifier] = first
                    http_intervals.append((http.start, http.end))
                    if prompt == 0:
                        focal = (trace_id, http.request, identifier)
        native = summarize(events, job, attempts=attempts, bound_tokens=tokens, lean=lean, allow_rejected=True)
        result = {"mode": block["mode"], "clientFirstContentNs": percentiles(latency),
                  "offeredRequests": len(latency), "httpLoadConfirmed": confirmed_load(http_intervals, block["mode"]),
                  "leanVerdict": native["chainLeanVerdict"]}
        if arm is not None:
            result["responseNs"] = percentiles([row["terminalNs"] - row["sendNs"] for row in block["offers"]])
        if receive_stages and focal is not None:
            key, identifier = focal[:2], focal[2]
            focal_native = summarize(events, job, attempts={key: attempts[key]}, bound_tokens={identifier: tokens[identifier]},
                                     lean=lean, allow_rejected=True)
            result["focalClientFirstContentNs"] = latency[0]
            result["focalLeanVerdict"] = focal_native["chainLeanVerdict"]
        results.append(result)
    complete = all(result["httpLoadConfirmed"] and result["leanVerdict"]["status"] == "accepted"
                   and result["leanVerdict"]["details"]["joinedOffers"] == len(PROMPTS) for result in results)
    if receive_stages:
        stage_coverage = all(result["leanVerdict"]["details"].get("receiveStageOffers") == len(PROMPTS)
                             for result in results)
        local_ready_coverage = all(result["leanVerdict"]["details"].get("localReadyStageOffers") == len(PROMPTS)
                                   for result in results)
        before_post_coverage = all(result["leanVerdict"]["details"].get("beforePostOffers") == len(PROMPTS)
                                   for result in results)
        checked = (complete and stage_coverage and focal_parity and length_and_finish and warmup_load_confirmed
                   and (local_ready_coverage or not require_local_ready) and (before_post_coverage or not handoff_phases))
        outcome = {"kind": "glm-rubin-handoff-stages", "slurmJobId": job, "exactCompletionParity": parity,
                   "focalCompletionParity": focal_parity, "allOffersMatchedLengthAndFinish": length_and_finish,
                   "status": "timing_checked" if checked else "inconclusive", "warmupBlocks": len(warmups),
                   "warmupLoadConfirmed": warmup_load_confirmed, "blocks": results,
                   "scope": "Warmed GLM-5.3 receive-stage timing at two client concurrency levels on one Rubin tray"}
        if handoff_phases and checked:
            medians = {}
            for mode in ("serial", "burst"):
                rows = [row for block in results if block["mode"] == mode
                        for row in block["leanVerdict"]["details"]["beforePostIntervalsNs"]]
                medians[mode] = {key: median(row[key] for row in rows) for key in rows[0] if key != "offerId"}
            outcome["beforePostMediansNs"] = medians
        return outcome
    return {"kind": "glm-rubin-handoff-load", "slurmJobId": job, "exactCompletionParity": parity,
            "status": "checked" if parity and complete else "inconclusive", "blocks": results,
            "scope": "GLM-5.3 first-token timing by client concurrency on one four-GPU Rubin tray"}


def verify_idle_batch(directory, sidecar, lean):
    from .audit_glm_c640 import check
    from .check_glm_prefill_trace import read_events

    capture = json.loads((directory / "capture.json").read_bytes())["arms"]["idleBatchArms"]
    results = {arm: verify(directory, sidecar, lean, receive_stages=True, require_local_ready=True, arm=arm)
               for arm in IDLE_BATCH_ARMS}
    events = list(read_events((directory / TRACE_FILES[1],)))
    queue_events = [row for row in events if row["event"] == "idleGenBatch"]
    received = {row["traceparent"].split("-")[1]: row for row in events if row["event"] == "firstTokenHandoffReceive"}
    imported = {(row["scope"], row["clientId"], row["clock"]): row["nativeId"]
                for row in events if row["event"] == "firstTokenImport"}
    pairs = []
    for index, mode in enumerate(ORDERS):
        first, second = (capture[arm]["blocks"][index]["offers"] for arm in arm_order(index))
        if max(row["terminalNs"] for row in first) >= min(row["sendNs"] for row in second):
            raise ValueError("the comparison arms overlapped or ran in the wrong order")
        observed = {}
        for arm, timeout in (("stock", 0), ("idle4", 4)):
            block = results[arm]["blocks"][index]
            batches = [row for row in queue_events if row["arm"] == f"{arm}:{arm}-b{index}" and row["nativeIds"]]
            offers = [received[row["traceId"]] for row in capture[arm]["blocks"][index]["offers"] if row["traceId"] in received]
            ids = {imported.get((row["scope"], row["clientId"], row["clock"])) for row in offers}
            if not batches or any(row["timeoutMs"] != timeout or not set(row["nativeIds"]) <= ids for row in batches):
                raise ValueError("the measured block lacks the intended native queue policy")
            observed[arm] = {"firstTokenP90Ns": block["clientFirstContentNs"]["p90Ns"],
                             "responseP90Ns": block["responseNs"]["p90Ns"],
                             "focalFirstTokenNs": block.get("focalClientFirstContentNs"),
                             "maxIdleFetch": max(len(row["nativeIds"]) for row in batches)}
        pairs.append({"load": mode, "order": list(arm_order(index)), **observed,
                      "firstTokenP90SavedNs": observed["stock"]["firstTokenP90Ns"] - observed["idle4"]["firstTokenP90Ns"]})
    decision = check(lean, {"schemaVersion": 1, "kind": "glm-idle-batch-trial", "pairs": pairs},
                     ("accepted", "rejected"), command="check-glm-idle-batch")
    if decision["reason"] == "invalid_idle_batch_plan":
        raise ValueError("invalid native idle batch plan")
    outcome = "qualified_diagnostic_gain" if decision["status"] == "accepted" else "threshold_missed"
    if any(result["status"] != "timing_checked" for result in results.values()):
        outcome = "inconclusive"
    return {"kind": "glm-rubin-idle-batch", "slurmJobId": results["stock"]["slurmJobId"], "status": outcome,
            "scope": "Order-balanced idle-only four-millisecond batch wait on one warmed four-GPU Rubin tray",
            "criteria": {"minimumBurstP90SavingsNs": 25_000_000, "maximumSerialP90RegressionNs": 10_000_000,
                         "maximumResponseP90RegressionNs": 15_000_000},
            "pairs": pairs, "arms": results, "leanVerdict": decision}


def verify_early_receive(directory, sidecar, lean, *, receive_poll_brackets=False):
    from .audit_glm_c640 import check
    from .check_glm_first_token_tap import percentiles
    from .check_glm_prefill_trace import read_events

    capture = json.loads((directory / "capture.json").read_bytes())["arms"]["earlyReceiveArms"]
    results = {arm: verify(directory, sidecar, lean, handoff_phases=True, receive_stages=True,
                           require_local_ready=True, arm=arm, arm_group="earlyReceiveArms")
               for arm in EARLY_RECEIVE_ARMS}
    kind = "glm-rubin-receive-poll" if receive_poll_brackets else "glm-rubin-early-receive"
    outcome = {"kind": kind, "slurmJobId": results["stock"]["slurmJobId"],
               "scope": "Ready-only receive publication before the next forward on one warmed four-GPU Rubin tray",
               "criteria": {"minimumBurstP90SavingsNs": 25_000_000, "maximumSerialP90RegressionNs": 10_000_000,
                            "maximumResponseP90RegressionNs": 15_000_000},
               "arms": results, "status": "inconclusive", "pairs": []}
    if any(result["status"] != "timing_checked" for result in results.values()):
        return outcome
    events = list(read_events((directory / TRACE_FILES[1],)))
    received = {row["traceparent"].split("-")[1]: row for row in events if row["event"] == "firstTokenHandoffReceive"}
    imports = {(row["scope"], row["clientId"], row["clock"]): row for row in events if row["event"] == "firstTokenImport"}

    def native_key(row, native_id):
        return row["scope"], row["pid"], row["processEpoch"], row["clock"], native_id

    pairs = outcome["pairs"]
    for index, mode in enumerate(ORDERS):
        order = arm_order(index, EARLY_RECEIVE_ARMS)
        first, second = (capture[arm]["blocks"][index]["offers"] for arm in order)
        if max(row["terminalNs"] for row in first) >= min(row["sendNs"] for row in second):
            raise ValueError("the early receive comparison ran in the wrong order or overlapped")
        pair = {"load": mode, "order": list(order)}
        for arm in EARLY_RECEIVE_ARMS:
            block = results[arm]["blocks"][index]
            details = block["leanVerdict"]["details"]
            native_offers = {}
            for offer in capture[arm]["blocks"][index]["offers"]:
                handoff = received[offer["traceId"]]
                imported = imports[handoff["scope"], handoff["clientId"], handoff["clock"]]
                native_offers[native_key(imported, imported["nativeId"])] = offer["requestId"]
            pending = {native_key(row, native_id) for row in events if row["event"] == "genBeforeForward"
                       and row["arm"] == f"{arm}:{arm}-b{index}" for native_id in row["nativeIds"]}
            pre_forward = {native_offers[key] for key in pending if key in native_offers}
            fences = set(details.get("earlyFenceOfferIds", ()))
            if (len(native_offers) != len(PROMPTS) or len(pre_forward) != len(pending)
                    or not fences <= pre_forward or (arm == "stock" and fences)):
                raise ValueError("early receive evidence disagrees with the block's request identities or arm")
            pair[arm] = {"firstTokenP90Ns": block["clientFirstContentNs"]["p90Ns"],
                         "responseP90Ns": block["responseNs"]["p90Ns"],
                         "admissionToReleaseP90Ns": percentiles([row["admissionToRelease"]
                             for row in details["beforePostIntervalsNs"]])["p90Ns"],
                         "pendingBeforeForward": len(pending), "checkedEarlyFences": len(fences)}
        pairs.append(pair)
    decision = check(lean, {"schemaVersion": 1, "kind": "glm-early-receive-trial", "pairs": pairs},
                     ("accepted", "inconclusive", "rejected"), command="check-glm-early-receive")
    if decision["reason"] == "invalid_early_receive_plan":
        raise ValueError("invalid early receive comparison plan")
    verdicts = {"accepted": "qualified_diagnostic_gain", "rejected": "threshold_missed", "inconclusive": "not_engaged"}
    outcome.update(status=verdicts[decision["status"]], leanVerdict=decision)
    if receive_poll_brackets:
        coverage = {arm: sum(block["leanVerdict"]["details"].get("receivePollBracketOffers", 0)
                             for block in result["blocks"]) for arm, result in results.items()}
        expected = len(ORDERS) * len(PROMPTS)
        outcome["pollCoverage"] = {"checkedByArm": coverage, "expectedPerArm": expected}
        if any(count != expected for count in coverage.values()):
            outcome["status"] = "poll_brackets_incomplete"
    return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sidecar-sha256")
    parser.add_argument("--lean", type=Path)
    parser.add_argument("--receive-stages", action="store_true", help="warm both loads and require the receive-stage trace")
    parser.add_argument("--require-local-ready", action="store_true", help="require an observation before rank consensus")
    parser.add_argument("--idle-batch-trial", action="store_true")
    parser.add_argument("--early-receive-trial", action="store_true")
    parser.add_argument("--receive-poll-brackets", action="store_true")
    parser.add_argument("--padding-trace", action="store_true")
    parser.add_argument("--padding-elision-trial", action="store_true")
    parser.add_argument("--handoff-phases", action="store_true", help="trace activation, admission and fetch handoff")
    args = parser.parse_args()
    if args.handoff_phases and (not args.receive_stages or args.idle_batch_trial or args.early_receive_trial):
        parser.error("handoff phases require the warmed single-arm receive-stage profile")
    if args.idle_batch_trial and args.early_receive_trial:
        parser.error("choose one crossover")
    if args.receive_poll_brackets and not args.early_receive_trial:
        parser.error("receive poll brackets require the early receive crossover")
    if args.padding_trace and not args.handoff_phases:
        parser.error("the padding observer needs stock handoff phases")
    if args.padding_elision_trial and (args.padding_trace or args.early_receive_trial or args.idle_batch_trial):
        parser.error("the padding elision crossover needs its own trace and workload")
    if args.stage:
        if args.padding_elision_trial:
            flag = args.output / "padding-elision-mode"
            select_arm(flag, "stock", "primer")
            run(args.stage, args.output, capture_traces=True, sidecar_binary=args.stage / "sidecars/candidate",
                workload=partial(crossover_workload, arms=PADDING_ELISION_ARMS, flag=flag, group="paddingElisionArms"),
                receive_stages=True, handoff_phases=True, padding_trace=True, padding_elision_mode=flag)
        elif args.early_receive_trial:
            flag = args.output / "early-receive-mode"
            select_arm(flag, "stock", "primer")
            run(args.stage, args.output, capture_traces=True, sidecar_binary=args.stage / "sidecars/candidate",
                workload=partial(crossover_workload, arms=EARLY_RECEIVE_ARMS, flag=flag, group="earlyReceiveArms"),
                receive_stages=True, handoff_phases=True, early_receive_mode=flag,
                receive_poll_brackets=args.receive_poll_brackets)
        elif args.idle_batch_trial:
            flag = args.output / "idle-batch-mode"
            select_arm(flag, "stock", "primer")
            run(args.stage, args.output, capture_traces=True, sidecar_binary=args.stage / "sidecars/candidate",
                workload=partial(crossover_workload, arms=IDLE_BATCH_ARMS, flag=flag, group="idleBatchArms"),
                receive_stages=True, idle_batch_mode=flag)
        else:
            run(args.stage, args.output, capture_traces=True, sidecar_binary=args.stage / "sidecars/candidate",
                workload=partial(workload, receive_stages=args.receive_stages), receive_stages=args.receive_stages,
                handoff_phases=args.handoff_phases, padding_trace=args.padding_trace)
    else:
        if args.padding_elision_trial:
            from .glm_rubin_padding_trace import verify_padding_elision

            result = verify_padding_elision(args.verify, args.sidecar_sha256, args.lean)
        elif args.padding_trace:
            from .glm_rubin_padding_trace import verify_padding_trace

            result = verify_padding_trace(args.verify, args.sidecar_sha256, args.lean)
        elif args.early_receive_trial:
            result = verify_early_receive(args.verify, args.sidecar_sha256, args.lean,
                                          receive_poll_brackets=args.receive_poll_brackets)
        elif args.idle_batch_trial:
            result = verify_idle_batch(args.verify, args.sidecar_sha256, args.lean)
        else:
            result = verify(args.verify, args.sidecar_sha256, args.lean, receive_stages=args.receive_stages,
                            require_local_ready=args.require_local_ready, handoff_phases=args.handoff_phases)
        args.output.write_bytes(json_bytes(result))
