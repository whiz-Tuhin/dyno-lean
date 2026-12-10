"""Measure worker-local prefill spans in the two archived Kimi GB300 AgentX runs."""

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256 as sha256_bytes
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import check, sha256, value
from .audit_kimi_agentx_frontend import WINDOWS, nearest_p90, profile_rows
from .check_glm_pair_witness import LEAN
from .kimi_agentx_single_prefill import layout_from_worker_log


REFERENCE = Path(__file__).with_name("results") / "kimi-agentx-archived-frontend-timing.json"
PHASES = {
    "handle_payload": "handler",
    "worker.admission": "admission",
    "worker.operation.prefill": "operation",
    "request.dispatch": "dispatch",
    "response.streaming.prefill": "response",
}
IDENTITY = ("dynamo.instance.id", "dynamo.process.epoch", "dynamo.operation.id")
KIND = "worker-prefill-windows"


@dataclass(frozen=True)
class Span:
    span_id: str
    parent: str | None
    start: int
    end: int
    attrs: dict

    def get(self, key):
        return value(self.attrs, key)


def worker_spans(path, role="prefill"):
    phases = {name.replace(".prefill", f".{role}"): kind for name, kind in PHASES.items()}
    traces = defaultdict(lambda: defaultdict(list))
    with path.open("rb") as stream:
        for line in stream:
            for resource in json.loads(line)["resourceSpans"]:
                service = next(attr["value"]["stringValue"] for attr in resource["resource"]["attributes"]
                               if attr["key"] == "service.name")
                for scope in resource["scopeSpans"]:
                    for span in scope["spans"]:
                        name = span["name"]
                        if service == "dynamo-frontend" and name in ("http-request", "router.route_request"):
                            phase = "http" if name == "http-request" else "route"
                        elif service == f"dynamo-{role}" and name in phases:
                            phase = phases[name]
                        else:
                            continue
                        attrs = {item["key"]: item["value"] for item in span.get("attributes", ())}
                        traces[span["traceId"]][phase].append(Span(
                            span["spanId"], span.get("parentSpanId"), int(span["startTimeUnixNano"]),
                            int(span["endTimeUnixNano"]), attrs))
    return traces


def one(group, phase):
    options = group.get(phase, ())
    if len(options) != 1:
        raise ValueError(f"missing or ambiguous {phase} span")
    return options[0]


def read_trace(group, records, worker, role="prefill"):
    http = one(group, "http")
    request = http.get("x_request_id")
    context = http.get("request_id")
    if (request not in records or not context or http.get("method") != "POST"
            or http.get("uri") != "/v1/chat/completions" or str(http.get(f"{role}_worker_id")) != str(worker)):
        raise ValueError(f"HTTP trace does not identify the profiled request and its {role} worker")
    routes = [span for span in group.get("route", ()) if str(span.get("worker_id")) == str(worker)]
    if len(routes) != 1 or routes[0].get("request.outcome") != "success" or str(routes[0].get("request.attempt")) != "0":
        raise ValueError(f"no unique successful {role} dispatch")
    spans = {phase: one(group, phase) for phase in PHASES.values()}
    handler, admission, operation, dispatch, response = (spans[phase] for phase in PHASES.values())
    component = "backend" if role == "decode" else role
    if (handler.parent != routes[0].span_id or handler.get("request_id") != context
            or handler.get("x_request_id") != request or handler.get("component") != component
            or handler.get("endpoint") != "generate" or str(handler.get("instance_id")) != str(worker)
            or admission.parent != handler.span_id or operation.parent != handler.span_id
            or dispatch.parent != operation.span_id or response.parent != operation.span_id):
        raise ValueError(f"{role} spans do not descend from the selected frontend dispatch")
    identity = tuple(operation.get(key) for key in IDENTITY)
    if not all(identity) or any(
            tuple(span.get(key) for key in IDENTITY) != identity or span.get("dynamo.request.id") != context
            or span.get("dynamo.operation.role") != role for span in (admission, operation, dispatch, response)):
        raise ValueError(f"{role} phases do not share a request, operation and worker process clock")
    phase, arrival, prompt, output, _, cache = records[request]
    if (str(http.get("input_tokens")) != str(prompt) or str(http.get("output_tokens")) != str(output)
            or http.get("ttft_ms") is None):
        raise ValueError("the client and frontend span disagree about token accounting or completion")
    ttft = round(Decimal(str(http.get("ttft_ms"))) * 1_000_000)
    if not 0 < ttft <= http.end - http.start:
        raise ValueError("first token does not fit the frontend HTTP duration")
    return phase, {"offerId": request, "arrivalUs": max(0, arrival // 1000), "frontendTtftNs": ttft,
                   "clientReportedReuse": cache > 0,
                   **{key: {"startNs": span.start, "endNs": span.end} for key, span in spans.items()}}


def window_control(offers, reference, windows):
    def duration(row, key):
        return row[key]["endNs"] - row[key]["startNs"]

    for label, (start, end) in WINDOWS.items():
        selected = [offer for offer in offers if start * 1_000_000 <= offer["arrivalUs"] < end * 1_000_000]
        actual = windows[label]
        if (actual["offers"], actual["frontendTtftP90Ns"]) != (
                reference[label]["offers"], reference[label]["frontendTtftP90Ns"]):
            raise ValueError("OTel and request lifecycle log disagree about the historical cohort or frontend p90")
        baseline = [row["frontendTtftNs"] for row in selected]
        target = nearest_p90(baseline) * 90 // 100
        at_target = sum(ttft <= target for ttft in baseline)
        if (actual["target10PctNs"], actual["crossingsNeeded"]) != (target, (90 * len(baseline) + 99) // 100 - at_target):
            raise ValueError("Lean and the independent TTFT target calculation disagree")
        for key in ("admission", "dispatch", "response"):
            if actual[f"{key}P90Ns"] != nearest_p90(duration(row, key) for row in selected):
                raise ValueError(f"Lean and the independent {key} p90 calculation disagree")
        scenarios = {
            "removeAdmissionAndDispatch": [duration(row, "admission") + duration(row, "dispatch") for row in selected],
            "removeResponseOnReportedReuse": [duration(row, "response") if row["clientReportedReuse"] else 0
                                              for row in selected],
            "removeResponseOnNoReportedReuse": [0 if row["clientReportedReuse"] else duration(row, "response")
                                                for row in selected],
        }
        for scenario, budgets in scenarios.items():
            revised = [ttft - budget for ttft, budget in zip(baseline, budgets, strict=True)]
            if actual[scenario] != {"optimisticP90Ns": nearest_p90(revised),
                                    "additionalCrossings": sum(ttft <= target for ttft in revised) - at_target}:
                raise ValueError(f"Lean and the independent {scenario} ceiling calculation disagree")


def audit(archive, lean):
    source = json.loads(REFERENCE.read_bytes())
    points = []
    for decode, reference in zip((3, 5), source["points"], strict=True):
        client_dir, = archive.glob(f"agentic*_d{decode}x8_conc56_*/conc_56/aiperf_artifacts")
        run, = archive.glob(f"multinode*_d{decode}x8_conc56_*/x")
        profile, summary = (client_dir / file for file in ("profile_export.jsonl", "profile_export_aiperf.json"))
        if (sha256(profile), sha256(summary)) != (reference["sources"]["clientRecordsSha256"],
                                                  reference["sources"]["clientSummarySha256"]):
            raise ValueError("expected the archived client inputs for the exact c56 point")
        records, counts = profile_rows(profile, json.loads(summary.read_bytes()))
        leader, = [path for path in run.glob("*prefill_w0.out")
                   if b"Initializing a V1 LLM engine" in path.read_bytes()]
        (worker, _), = layout_from_worker_log(leader.read_bytes()).values()
        otel = run / "otel/traces.jsonl"
        traces = worker_spans(otel)
        all_requests = {}
        for group in traces.values():
            phase, row = read_trace(group, records, worker)
            if row["offerId"] in all_requests:
                raise ValueError("several trace trees claim the same client request")
            all_requests[row["offerId"]] = (phase, row)
        if all_requests.keys() != records.keys():
            raise ValueError("trace archive does not cover all native profile rows")
        offers = [offer for phase, offer in all_requests.values() if phase == "profiling"]
        artifact = {"schemaVersion": 1, "kind": KIND, "offers": offers}
        verdict = check(lean, artifact, "accepted", command="check-worker-prefill-windows")
        window_control(offers, reference["windows"], verdict["details"])
        altered = deepcopy(offers[0])
        altered["dispatch"]["startNs"] = altered["admission"]["startNs"] - 1
        control = check(lean, {"schemaVersion": 1, "kind": KIND, "offers": [altered]}, "rejected",
                        command="check-worker-prefill-windows")
        if control["reason"] != "invalid_worker_prefill_spans":
            raise ValueError("misordered dispatch was not rejected by the worker interval check")
        points.append({"layout": reference["layout"], "slurmJobId": reference["slurmJobId"], "offers": len(offers),
                       "warmupOffers": counts["warmup"], "otelSha256": sha256(otel),
                       "leanInputSha256": sha256_bytes(json_bytes(artifact)).hexdigest(),
                       "prefillRegistrationSha256": sha256(leader), "leanVerdict": verdict})
    return {"schemaVersion": 1, "kind": "kimi-agentx-worker-prefill-otel", "sourceWorkflowRun": source["sourceWorkflowRun"],
            "measurementScope": "Archived GB300 AgentX stock runs, worker-local OpenTelemetry spans",
            "fixedStageCeilingOnly": True, "outOfOrderSpanRejected": True, "points": points}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(audit(args.archive, args.lean)))
