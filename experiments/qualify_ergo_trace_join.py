"""Exercise the release-pinned Dynamo dispatch hook and Ergo trace join on loopback."""

import argparse
import ast
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from . import ergo_prefill_trace
from .ergo_trace_join import DYNAMO_REVISION, HANDLER_SHA256, capture, reduce, stage_handler


def wire_json(value):
    return json.dumps(value, separators=(",", ":")).encode()


def staged_call(path):
    tree = ast.parse(path.read_bytes())
    owner, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PrefillWorkerHandler"]
    generate, = [node for node in owner.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "generate"]
    call, = [node for node in generate.body if isinstance(node, ast.If) and "_DYNO_LEAN_ERGO_TRACE" in ast.unparse(node.test)]
    return compile(ast.Module(body=[call], type_ignores=[]), str(path), "exec")


def qualify(source, trace, checker):
    salt = "fixture-ergo-window"
    scopes = [{"scope": "test-home", "workerId": 2**63 + 7, "dpRank": 0, "worldRank": 0,
               "attentionDpRank": 0, "replicaRank": None},
              {"scope": "test-peer", "workerId": 2**63 + 11, "dpRank": 1, "worldRank": 8,
               "attentionDpRank": 0, "replicaRank": 1}]
    tokens = [42, 43]
    offer_ids = ["client-turn-7", "client-turn-11"]
    plan = json_bytes({"schemaVersion": 1, "kind": "ergo-prefill-offers", "model": "fixture-ergo", "cacheSalt": salt,
                       "scopes": scopes, "offers": [
                           {"offerId": label, "scope": scope["scope"], "prompt": [7] * 1025, "outputTokens": len(tokens),
                            "outputSha256": sha256(json_bytes(tokens))}
                           for label, scope in zip(offer_ids, scopes, strict=True)]})
    placements = dict(zip(offer_ids, scopes, strict=True))
    bridge, native, problems = [], [], []

    with tempfile.TemporaryDirectory(prefix="dyno-ergo-http-") as directory:
        overlay = Path(directory) / "prefill_handler.py"
        handler_sha = stage_handler(source, overlay)
        hook = staged_call(overlay)

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                try:
                    self.stream_offer()
                except (AssertionError, KeyError, ValueError) as error:
                    problems.append(str(error))
                    self.send_error(400)

            def stream_offer(self):
                offer_id = self.headers["X-Request-Id"]
                where = placements[offer_id]
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert self.path == "/v1/completions"
                assert self.headers["x-dynamo-prefill-instance-id"] == str(where["workerId"])
                assert self.headers["x-dynamo-prefill-dp-rank"] == str(where["dpRank"])
                assert payload["nvext"]["annotations"] == ["request_id"]
                server_id = "server-context-" + where["scope"]
                engine_id = "sglang-native-" + where["scope"]
                reporter = ergo_prefill_trace.PrefillTrace({"scope": where["scope"], "cacheSalt": salt, "maxRecords": 2})
                namespace = {"_DYNO_LEAN_ERGO_TRACE": reporter, "context": SimpleNamespace(id=lambda: server_id),
                             "inner_request": payload, "request_cache_salt": lambda req: req["nvext"]["cache_salt"],
                             "sglang_request_id": engine_id, "dp_rank": where["dpRank"],
                             "self": SimpleNamespace(generate_endpoint=SimpleNamespace(
                                 connection_id=lambda: where["workerId"]))}
                with patch.object(ergo_prefill_trace.LOGGER, "info", side_effect=lambda _, marker, row: bridge.append(json.loads(row))):
                    exec(hook, namespace)
                native.append({**deepcopy(trace), "engineRequestId": engine_id,
                               **{key: where[key] for key in ("scope", "worldRank", "attentionDpRank", "replicaRank")}})
                data = {"nvext": {"completion_token_ids": tokens}, "choices": [{"finish_reason": "length"}]}
                body = (b"event: request_id\n: " + wire_json(server_id) + b"\n\n" + b"data: " + wire_json(data) +
                        b"\n\ndata: " + wire_json({"usage": {"completion_tokens": len(tokens)}}) + b"\n\ndata: [DONE]\n\n")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as endpoint:
            thread = threading.Thread(target=endpoint.serve_forever, daemon=True)
            thread.start()
            try:
                result = capture(plan, endpoint.server_port, 5)
            finally:
                endpoint.shutdown()
                thread.join()
    if problems:
        raise ValueError(f"invalid fixture calls: {problems!r}")
    # Omit changing stopwatch values from this repeatable fixture receipt.
    for row in result["outcomes"]:
        row.pop("ttftNs")
        row.pop("elapsedNs")
    client = json_bytes(result)

    def logs(dispatch, observations):
        return [b"\n".join(marker.encode() + wire_json(row) for row in rows)
                for marker, rows in ((ergo_prefill_trace.DISPATCH_MARKER, dispatch),
                                     (ergo_prefill_trace.MARKER, observations))]

    joined = reduce(plan, client, logs(bridge, native), checker)
    alterations = {
        "wrongWorker": ([{**bridge[0], "workerId": scopes[1]["workerId"]}, *bridge[1:]], native),
        "wrongNativeRank": (bridge, [{**native[0], "worldRank": scopes[1]["worldRank"]}, *native[1:]]),
        "duplicateDispatch": ([bridge[0], *bridge], native),
        "missingNativeAttempt": (bridge, native[1:]),
    }
    rejected = {}
    for label, (dispatch, observations) in alterations.items():
        try:
            reduce(plan, client, logs(dispatch, observations), checker)
        except ValueError:
            rejected[label] = True
        else:
            raise ValueError(f"the join accepted {label}")
    return {"schemaVersion": 1, "kind": "ergo-prefill-serving-join-qualification",
            "scope": "Release-pinned Python dispatch hook and scripted loopback HTTP. No GPU serving.",
            "dynamoRevision": DYNAMO_REVISION, "handlerSha256": HANDLER_SHA256, "stagedHandlerSha256": handler_sha,
            "rejectedMutations": rejected, **{key: joined[key] for key in ("sources", "leanVerdict")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handler", type=Path, required=True)
    parser.add_argument("--arm64-trace-fixture", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    row = json.loads(args.arm64_trace_fixture.read_bytes())["cpuHook"]["observed"]
    args.output.write_text(json.dumps(qualify(args.handler, row, args.checker.resolve()), indent=2) + "\n")


if __name__ == "__main__":
    main()
