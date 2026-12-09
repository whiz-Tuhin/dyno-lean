"""Join a fixed Ergo diagnostic from client offer through Dynamo to native prefill."""

import argparse
import http.client
import json
from pathlib import Path
import subprocess
import tempfile
import time

from dynosim.capture import json_bytes, sha256
from .ergo_prefill_trace import DISPATCH_MARKER, MARKER
from .live_http_ab import LOOPBACK, request


DYNAMO_REVISION = "e0c2d9a0f4a47c39638ed2db7953069757df6822"
PREFILL_HANDLER = "components/src/dynamo/sglang/request_handlers/llm/prefill_handler.py"
HANDLER_SHA256 = "f3593febaf173d8a864845887a04a37e6af62ff48cddc3d1c073c3b5e0a4b0f1"
PATCHES = (
    ("from dynamo.sglang.request_utils import request_cache_salt\n",
     "from sglang.srt.managers.dyno_lean_ergo_prefill import TRACE as _DYNO_LEAN_ERGO_TRACE\n"),
    ("        priority_kwargs = self._priority_kwargs(priority)\n",
     "        if _DYNO_LEAN_ERGO_TRACE is not None and self.generate_endpoint is not None:\n"
     "            _DYNO_LEAN_ERGO_TRACE.dispatched(\n"
     "                request_cache_salt(inner_request), context.id(), sglang_request_id,\n"
     "                self.generate_endpoint.connection_id(), dp_rank,\n"
     "            )\n"),
)


def stage_handler(source, output):
    raw = source.read_bytes()
    if sha256(raw) != HANDLER_SHA256 or source.resolve() == output.resolve():
        raise ValueError("use the original Ergo release handler and a separate overlay path")
    content = raw.decode()
    for anchor, injected in PATCHES:
        if content.count(anchor) != 1:
            raise ValueError("ambiguous Ergo handler trace location")
        content = content.replace(anchor, injected + anchor)
    compile(content, str(output), "exec")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content.encode())
    return sha256(content.encode())


def rank(value):
    return type(value) is int and 0 <= value < 2**64


def token_id(value):
    return type(value) is int and 0 <= value < 2**32


def nonempty(value):
    return isinstance(value, str) and bool(value)


def unique(rows, field):
    keyed = {}
    for row in rows:
        value = row[field]
        if not nonempty(value) or value in keyed:
            raise ValueError(f"missing or duplicate {field}")
        keyed[value] = row
    return keyed


def plan(raw):
    data = json.loads(raw)
    if (data.get("schemaVersion"), data.get("kind")) != (1, "ergo-prefill-offers"):
        raise ValueError("expected a sealed Ergo prefill plan")
    scopes = unique(data["scopes"], "scope")
    for spec in scopes.values():
        if (not all(rank(spec[key]) for key in ("workerId", "dpRank", "worldRank", "attentionDpRank"))
                or (spec["replicaRank"] is not None and not rank(spec["replicaRank"]))):
            raise ValueError("invalid registered Ergo worker or scheduler rank")
    workers = {spec["workerId"] for spec in scopes.values()}
    if not scopes or len(workers) != len(scopes):
        raise ValueError("register a distinct prefill worker for each recorder scope")
    offers = unique(data["offers"], "offerId")
    if not offers or not nonempty(data["model"]) or not nonempty(data["cacheSalt"]):
        raise ValueError("an Ergo diagnostic needs a model, dedicated cache namespace and offers")
    for offer in offers.values():
        if (offer["scope"] not in scopes or not offer["prompt"] or not all(map(token_id, offer["prompt"]))
                or not rank(offer["outputTokens"]) or not offer["outputTokens"]):
            raise ValueError("invalid frozen Ergo offer")
    if any(sum(offer["scope"] == scope for offer in offers.values()) > 64 for scope in scopes):
        raise ValueError("too many offers for the bounded per-worker recorder")
    return data, scopes, offers


def capture(plan_bytes, port, timeout):
    data, scopes, offers = plan(plan_bytes)
    outcomes = []
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        for offer_id, offer in offers.items():
            worker = scopes[offer["scope"]]
            body = json_bytes({"model": data["model"], "prompt": offer["prompt"], "stream": True,
                               "temperature": 0, "ignore_eos": True, "max_tokens": offer["outputTokens"],
                               "stream_options": {"include_usage": True}, "nvext": {
                                   "cache_salt": data["cacheSalt"], "annotations": ["request_id"],
                                   "extra_fields": ["completion_token_ids"],
                               }})
            tokens = []
            reply = request(connection, body, request_id=offer_id, capture_server_id=True,
                            on_tokens=lambda _, ids: tokens.extend(ids), extra_headers={
                                "x-dynamo-prefill-instance-id": str(worker["workerId"]),
                                "x-dynamo-prefill-dp-rank": str(worker["dpRank"]),
                            }, deadline_ns=time.perf_counter_ns() + int(timeout * 1e9))
            digest = sha256(json_bytes(tokens))
            if (reply["completionTokens"] != offer["outputTokens"] or len(tokens) != offer["outputTokens"]
                    or not all(map(token_id, tokens)) or reply["finish"] not in {"stop", "length"}
                    or offer.get("outputSha256", digest) != digest):
                raise ValueError(f"{offer_id} failed its exact output contract")
            outcomes.append({"offerId": offer_id, "outputSha256": digest, **reply})
    finally:
        connection.close()
    return {"schemaVersion": 1, "kind": "ergo-prefill-client", "planSha256": sha256(plan_bytes), "outcomes": outcomes}


def records(logs, marker):
    for raw in logs:
        for line in raw.decode().splitlines():
            if marker not in line:
                continue
            if line.lstrip().startswith("{"):
                wrapper = json.loads(line)
                line = wrapper.get("fields", {}).get("message", wrapper.get("message", ""))
            _, sep, body = line.partition(marker)
            if sep:
                row, _ = json.JSONDecoder().raw_decode(body)
                if row.get("schemaVersion") != 1:
                    raise ValueError("unexpected Ergo trace schema")
                yield row


def reduce(plan_bytes, capture_bytes, worker_logs, checker):
    _, scopes, offers = plan(plan_bytes)
    client = json.loads(capture_bytes)
    if (client.get("schemaVersion"), client.get("kind"), client.get("planSha256")) != (
            1, "ergo-prefill-client", sha256(plan_bytes)):
        raise ValueError("client capture belongs to a different plan")
    outcomes = unique(client["outcomes"], "offerId")
    server_ids = unique(client["outcomes"], "serverRequestId")
    dispatched = unique(records(worker_logs, DISPATCH_MARKER), "frontendRequestId")
    native = unique(records(worker_logs, MARKER), "engineRequestId")
    if outcomes.keys() != offers.keys() or dispatched.keys() != server_ids.keys() or (
            native.keys() != unique(dispatched.values(), "engineRequestId").keys()):
        raise ValueError("client, Dynamo dispatch and native prefill do not cover the same frozen offers")

    expected, observation = [], []
    for offer_id, offer in offers.items():
        client_row = outcomes[offer_id]
        dispatch = dispatched[client_row["serverRequestId"]]
        scope = scopes[offer["scope"]]
        if (not rank(client_row["completionTokens"]) or client_row["completionTokens"] != offer["outputTokens"]
                or client_row["finish"] not in {"stop", "length"}
                or offer.get("outputSha256", client_row["outputSha256"]) != client_row["outputSha256"]
                or (dispatch["scope"], dispatch["workerId"], dispatch["dpRank"]) != (
                    scope["scope"], scope["workerId"], scope["dpRank"]) or not rank(dispatch["workerId"])
                or not rank(dispatch["dpRank"])):
            raise ValueError(f"{offer_id} failed output or actual prefill destination validation")
        attempt = dispatch["engineRequestId"]
        expected.append({"offerId": offer_id, "attemptId": attempt, "engineRequestId": attempt,
                         "inputTokens": len(offer["prompt"]), **{
                             key: scope[key] for key in ("scope", "worldRank", "replicaRank", "attentionDpRank")}})
        observation.append(native[attempt])
    with tempfile.TemporaryDirectory(prefix="dyno-ergo-join-") as directory:
        path = Path(directory) / "trace.json"
        path.write_bytes(json_bytes({"schemaVersion": 1, "kind": "ergo-prefill-trace", "expected": expected,
                                     "observed": observation}))
        result = subprocess.run([checker, "check-ergo-prefill-trace", path], capture_output=True, text=True, timeout=30)
    verdict = json.loads(result.stdout)
    if result.returncode or verdict.get("reason") != "ergo_prefill_trace_checked":
        raise ValueError(f"Lean rejected the native prefill join: {verdict}")
    return {"schemaVersion": 1, "kind": "ergo-prefill-serving-join", "leanVerdict": verdict,
            "sources": {"planSha256": sha256(plan_bytes), "clientSha256": sha256(capture_bytes),
                        "workerLogSha256": [sha256(raw) for raw in worker_logs]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    stage = actions.add_parser("stage-handler")
    stage.add_argument("--source", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    live = actions.add_parser("capture")
    live.add_argument("--plan", type=Path, required=True)
    live.add_argument("--port", type=int, required=True)
    live.add_argument("--timeout", type=int, default=60)
    live.add_argument("--output", type=Path, required=True)
    check = actions.add_parser("reduce")
    check.add_argument("--plan", type=Path, required=True)
    check.add_argument("--client", type=Path, required=True)
    check.add_argument("--worker-log", type=Path, action="append", required=True)
    check.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    check.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "stage-handler":
        print(stage_handler(args.source, args.output))
        return
    if args.action == "capture":
        result = capture(args.plan.read_bytes(), args.port, args.timeout)
    else:
        result = reduce(args.plan.read_bytes(), args.client.read_bytes(),
                        [path.read_bytes() for path in args.worker_log], args.checker.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
