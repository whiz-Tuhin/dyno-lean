from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.check_glm_prefill_trace import MARKER
from experiments.collect_glm_openengine_arm64 import ACCOUNT, IMAGE, TRACKER, collect_locked
from experiments.glm_rubin_model_token_smoke import TRACE_FILES, launch_commands, native_provenance


def attributes(**values):
    return [{"key": key, "value": {"stringValue": str(value)}} for key, value in values.items()]


class ModelProvenanceTest(unittest.TestCase):
    def test_arm64_build_verifies_two_distinct_binary_digests(self):
        manifest = "a" * 64
        job = {"jobId": "7", "cluster": "rhea", "account": ACCOUNT, "partition": "backfill", "image": IMAGE,
               "collection": "pending", "inputManifestSha256": manifest,
               "remoteStage": f"/lustre/fsw/{ACCOUNT}/tkhare/research/dyno-lean-{TRACKER}-{manifest[:12]}"}
        accounting = f"7|COMPLETED|0:0|node|{ACCOUNT}|backfill|1|00:02:20\n"
        receipt = f"{manifest}  inputs.sha256\n{IMAGE}\nrustc 1.96.1 version\nlibprotoc 31.1\ncmake version 3.31.6\n"
        stock, candidate = "1" * 64, "2" * 64
        with TemporaryDirectory() as temporary:
            state = Path(temporary)
            tracker = state / f"{TRACKER}.json"
            tracker.write_text(json.dumps(job))
            raw = receipt + f"{stock}  stock\n{stock}  candidate\n"
            with patch("experiments.collect_glm_openengine_arm64.subprocess.check_output", side_effect=[accounting, raw]):
                with self.assertRaisesRegex(ValueError, "matched binary pair"):
                    collect_locked(state, tracker)
            self.assertEqual(json.loads(tracker.read_bytes())["collection"], "pending")
            raw = receipt + f"{stock}  stock\n{candidate}  candidate\n"
            with patch("experiments.collect_glm_openengine_arm64.subprocess.check_output", side_effect=[accounting, raw]):
                self.assertEqual(collect_locked(state, tracker)["collection"], "checked")
            result = json.loads((state / TRACKER / "7" / "result.json").read_bytes())
            self.assertEqual(result["binariesSha256"], {"stock": stock, "candidate": candidate})

    def test_same_node_roles_use_separate_openengine_metrics_ports(self):
        ports = {"prefill": 9211, "decode": 9212, "prefill-metrics": 9213, "decode-metrics": 9214}
        for role in ("prefill", "decode"):
            engine, sidecar = launch_commands(Path("/input"), ports, role)
            self.assertEqual(engine[engine.index("--openengine-metrics-port") + 1], str(ports[f"{role}-metrics"]))
            self.assertEqual(sidecar[sidecar.index("--grpc-endpoint") + 1], f"127.0.0.1:{ports[role]}")
            staged = Path("/input/dynamo-trtllm-sidecar")
            _, custom = launch_commands(Path("/input"), ports, role, staged)
            self.assertEqual(custom, [str(staged), *sidecar[4:]])

    def test_bind_frontend_and_worker_tapes_with_an_independent_trace(self):
        job = "7"
        offer = f"glm-smoke-{job}-diagnostic"
        trace = sha256(offer.encode()).hexdigest()[:32]
        request = "internal"
        prefill_id, decode_id = "2" * 16, "4" * 16

        def resource(role, entries):
            spans = [{"name": name, "traceId": trace, "spanId": span, "parentSpanId": parent,
                      "startTimeUnixNano": start, "endTimeUnixNano": end, "attributes": values}
                     for name, span, parent, start, end, values in entries]
            return {"resource": {"attributes": attributes(**{"service.name": f"dynamo-{role}"})},
                    "scopeSpans": [{"spans": spans}]}

        def operation(role):
            return attributes(**{"dynamo.request.id": request, "dynamo.operation.role": role,
                                  "dynamo.instance.id": "host", "dynamo.process.epoch": role,
                                  "dynamo.operation.id": "1"})

        doc = {"resourceSpans": [resource("frontend", [("http-request", "0" * 15 + "1", None, 1, 2000,
            attributes(request_id=request, x_request_id=offer, ttft_ms=0.001))]),
            resource("prefill", [("request.dispatch", "1" * 16, None, 10, 20, operation("prefill")),
                                  ("engine.generate", prefill_id, "1" * 16, 11, 19, attributes(disagg_role="prefill"))]),
            resource("decode", [("worker.admission", "5" * 16, None, 29, 30, operation("decode")),
                                ("request.dispatch", "3" * 16, None, 30, 40, operation("decode")),
                                ("engine.generate", decode_id, "3" * 16, 31, 39, attributes(disagg_role="decode")),
                                ("response.streaming.decode", "6" * 16, None, 40, 51, operation("decode"))])]}

        def event(kind, seq, role, client, tick, context):
            span_id = prefill_id if role == "prefill" else decode_id
            return {"schemaVersion": 1, "scope": f"glm-c640/{job}/node", "hostname": "node", "pid": client,
                    "processEpoch": role, "sequence": seq, "event": f"firstToken{kind}", "clock": role,
                    "requestId": request, "traceparent": f"00-{trace}-{span_id}-01", "clientId": client,
                    "contextId": context, "nativeContextId": "native", "tokenId": 8, "timestampNs": tick,
                    "holdbackTokens": 0, "laterEngineUpdates": 0, "carriesText": True}

        events = [event("ContextResult", 1, "prefill", 1, 100, "session"),
                  event("Handoff", 2, "prefill", 1, 105, "session"),
                  event("HandoffReceive", 1, "decode", 2, 5, "session"),
                  event("Import", 2, "decode", 2, 7, "native"),
                  event("EngineResult", 3, "decode", 2, 8, "session"),
                  event("RpcYield", 4, "decode", 2, 10, "session")]
        events[3]["scope"] += f"/{job}/node"
        with TemporaryDirectory() as scratch:
            directory = Path(scratch)
            native_trace, tape = (directory / name for name in TRACE_FILES)
            native_trace.write_text(json.dumps(doc) + "\n")
            tape.write_text("".join(MARKER + json.dumps(row) + "\n" for row in events))
            record = {"slurmJobId": job, "arms": {"diagnostic": {"requestId": offer, "traceIdSent": trace}},
                      "traceArtifacts": {name: sha256((directory / name).read_bytes()).hexdigest()
                                         for name in TRACE_FILES}}
            verdict = native_provenance(directory, record, 8)
            self.assertEqual(verdict["status"], "accepted")
            self.assertEqual(verdict["duplicatedLocalScopeSuffixes"], 1)
            self.assertEqual(verdict["hostTrace"]["chainLeanVerdict"]["details"]["joinedOffers"], 1)
            self.assertEqual(native_provenance(directory, record, 9)["status"], "rejected")

            doc["resourceSpans"][-1]["scopeSpans"][0]["spans"][2]["spanId"] = "9" * 16
            native_trace.write_text(json.dumps(doc) + "\n")
            with self.assertRaisesRegex(ValueError, "trace artifacts changed"):
                native_provenance(directory, record, 8)
            record["traceArtifacts"][TRACE_FILES[0]] = sha256(native_trace.read_bytes()).hexdigest()
            self.assertEqual(native_provenance(directory, record, 8)["status"], "inconclusive")
