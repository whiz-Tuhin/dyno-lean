import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dynosim.capture import json_bytes, sha256
from experiments.live_engine_codesign import ARMS, capture, compare, load_plan, observe


CHECKER = Path(__file__).resolve().parents[1] / ".lake/build/bin/dyno-lean"


class StreamConnection:
    tokens = {
        9100: [11, 12],
        9101: [11],
        9102: [11, 12],
        9103: [11, 13],
    }

    def __init__(self, _host, port, *, timeout):
        self.port = port
        assert timeout > 0

    def request(self, method, path, *, body, headers):
        payload = json.loads(body)
        assert (method, path, payload["prompt"], payload["max_tokens"], headers["Content-Type"]) == (
            "POST", "/v1/completions", [21, 22], 2, "application/json")

    def getresponse(self):
        tokens = self.tokens[self.port]
        events = [{"nvext": {"completion_token_ids": [token]}} for token in tokens]
        if len(tokens) == 2:
            events.append({"choices": [{"finish_reason": "length"}], "usage": {"completion_tokens": 2}})
        response = io.BytesIO(b"".join(b"data: " + json_bytes(event).replace(b"\n", b" ") + b"\n"
                                      for event in events) + (b"data: [DONE]\n" if len(tokens) == 2 else b""))
        response.status = 200
        return response

    def close(self):
        pass


class LiveCodeSignTests(unittest.TestCase):
    def test_four_stream_captures_preserve_failure_and_check_reference_tokens(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = root / "plan.json"
            spec.write_bytes(json_bytes({
                "schemaVersion": 1, "kind": "codesign-http-plan", "model": "test",
                "gpuCount": 2, "allocatedGpuCount": 4, "windowUs": 100_000, "ttftUs": 50_000, "responseUs": 90_000,
                "meanItlUs": 50_000, "concurrency": 1, "routerBaseline": "r0", "routerCandidate": "r1",
                "engineBaseline": "e0", "engineCandidate": "e1",
                "requests": [{"id": "offer", "arrivalUs": 0, "prompt": [21, 22], "outputTokens": 2,
                              "expectedTokenSha256": sha256(json_bytes([11, 12]))}],
            }))
            plan, digest = load_plan(spec)
            paths = []
            for index, (arm, (router, engine)) in enumerate(ARMS.items()):
                args = SimpleNamespace(arm=arm, port=9100 + index, router=plan[router], engine=plan[engine])
                with patch("experiments.live_engine_codesign.http.client.HTTPConnection", StreamConnection):
                    receipt = capture(args, plan, digest)
                path = root / (arm + ".json")
                path.write_bytes(json_bytes(receipt))
                paths.append(path)
            output = root / "comparison"
            summary = compare(SimpleNamespace(output=output, captures=paths, checker=CHECKER), plan, digest)
            self.assertEqual(summary["leanVerdict"]["details"]["interaction"], 1)
            self.assertTrue(summary["leanVerdict"]["details"]["qualityReferenceComplete"])
            self.assertEqual(summary["leanVerdict"]["details"]["arms"]["baseline"]["qualityQualified"], 1)
            self.assertIsNone(summary["leanVerdict"]["details"]["arms"]["joint"]["qualityQualified"])
            self.assertEqual(summary["arms"]["routerOnly"]["failed"], 1)
            self.assertEqual(summary["arms"]["joint"]["qualityMismatches"], 1)
            self.assertEqual(summary["arms"]["baseline"]["qualityValidatedGoodputPerGpuSecond"], 2.5)
            self.assertEqual((summary["usedGpuCount"], summary["allocatedGpuCount"]), (2, 4))
            self.assertIsNone(summary["arms"]["joint"]["qualityValidatedGoodputPerGpuSecond"])
            recorded = json.loads(paths[1].read_text())["outcomes"][0]
            self.assertEqual((recorded["status"], recorded["emittedTokens"]), ("failed", 1))
            self.assertNotIn("tokenIds", recorded)
            self.assertEqual(recorded["firstTokenUs"], recorded["lastTokenUs"])
            with self.assertRaisesRegex(ValueError, "sealed plan"):
                compare(SimpleNamespace(output=root / "rejected", captures=paths, checker=CHECKER), plan, "other")

    def test_diagnostic_request_correlates_header_and_retains_token_ids(self):
        class RecordingConnection(StreamConnection):
            def request(self, method, path, *, body, headers):
                self.headers = headers
                super().request(method, path, body=body, headers=headers)

        row = {"id": "case-1-repeat-1", "arrivalUs": 0, "prompt": [21, 22], "outputTokens": 2}
        connection = RecordingConnection("127.0.0.1", 9100, timeout=1)
        origin = time.perf_counter_ns()
        with patch("experiments.live_engine_codesign.http.client.HTTPConnection", return_value=connection):
            payload = json_bytes({"prompt": row["prompt"], "max_tokens": row["outputTokens"]})
            capture = observe(9100, row, payload, origin, origin + 1_000_000_000, capture_token_ids=True)
        self.assertEqual(connection.headers["X-Request-Id"], row["id"])
        self.assertEqual(capture["tokenIds"], [11, 12])
        self.assertEqual(capture["tokenSha256"], sha256(json_bytes(capture["tokenIds"])))

    def test_dispatch_after_window_retains_offer_without_contacting_worker(self):
        row = {"id": "late", "arrivalUs": 3, "prompt": [21, 22], "outputTokens": 2}
        with (patch("experiments.live_engine_codesign.time.perf_counter_ns", side_effect=[11_000, 12_000]),
              patch("experiments.live_engine_codesign.http.client.HTTPConnection") as connect):
            observed = observe(9100, row, b"", 0, 10_000)
        connect.assert_not_called()
        self.assertEqual((observed["status"], observed["terminalUs"], observed["dispatchDelayUs"]),
                         ("timeout", 10, 7))
        self.assertEqual(observed["emittedTokens"], 0)
        self.assertIsNone(observed["firstTokenUs"])


if __name__ == "__main__":
    unittest.main()
