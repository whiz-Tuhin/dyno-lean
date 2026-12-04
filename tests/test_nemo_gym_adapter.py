import asyncio
import contextlib
import importlib.util
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from reward.fixed_schedule import FixedScheduleVerifier
from reward import nemo_gym_adapter as adapter


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "examples" / "pipeline-reward-manifest.json"
CHECKER = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
WITNESS = (ROOT / "examples" / "pipeline-schedule.json").read_text()


def response_for(text, *, extra_output=None):
    return {
        "status": "completed",
        "output": [
            *(extra_output or []),
            {"id": "msg-1", "type": "message", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "annotations": [], "text": text}]},
        ],
    }


class AdapterContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verifier = FixedScheduleVerifier(MANIFEST, CHECKER)

    def score(self, response):
        return adapter.score_response(self.verifier, response)

    def assert_measured(self, result, status, reward):
        self.assertEqual((result["reward"], result["mask_sample"]), (reward, False))
        self.assertIsNone(result["failure_kind"])
        verdict = result["dyno_lean_verdict"]
        self.assertEqual((verdict["status"], verdict["reward"]), (status, int(reward)))
        self.assertEqual(verdict["challengeSha256"], self.verifier.challenge_sha256)
        self.assertEqual(verdict["manifestSha256"], self.verifier.manifest_sha256)
        self.assertEqual(verdict["checkerSha256"], self.verifier.checker_sha256)

    def test_accepted_witness_with_reasoning_before_final_message(self):
        result = self.score(response_for(WITNESS, extra_output=[{"type": "reasoning", "summary": []}]))
        self.assert_measured(result, "accepted", 1.0)
        self.assertEqual(result["dyno_lean_verdict"]["reason"], "schedule_qualifies")

    def test_text_parts_are_joined_without_scraping(self):
        response = response_for(WITNESS)
        response["output"][-1]["content"] = [
            {"type": "output_text", "text": WITNESS[:60]},
            {"type": "output_text", "text": WITNESS[60:]},
        ]
        self.assert_measured(self.score(response), "accepted", 1.0)

    def test_infeasible_and_below_target_are_measured_zero(self):
        schedule = json.loads(WITNESS)
        schedule["jobs"][1]["decodeWorker"] = 0
        result = self.score(response_for(json.dumps(schedule)))
        self.assert_measured(result, "rejected", 0.0)
        self.assertEqual(result["dyno_lean_verdict"]["reason"], "schedule_infeasible")

        schedule["jobs"] = []
        schedule["minCompletions"] = 0
        # Candidate content and rollout metadata cannot select another manifest.
        schedule["manifest_path"] = "/tmp/model-selected-manifest.json"
        response = response_for(json.dumps(schedule))
        response["manifest_path"] = "/tmp/model-selected-manifest.json"
        result = self.score(response)
        self.assert_measured(result, "rejected", 0.0)
        self.assertEqual(result["dyno_lean_verdict"]["reason"], "below_target")

    def test_only_final_complete_message_is_eligible(self):
        stale = response_for(WITNESS)
        bad_cases = [
            {"output": []},
            {"status": "incomplete", "output": stale["output"]},
            {"status": "completed", "incomplete_details": {"reason": "max_output_tokens"}, "output": stale["output"]},
            {"output": stale["output"] + [{"type": "function_call", "name": "submit", "arguments": WITNESS}]},
            {"output": stale["output"] + [{"type": "message", "role": "user", "content": [{"type": "output_text", "text": WITNESS}]}]},
            {"output": stale["output"] + [{"type": "message", "role": "assistant", "status": "incomplete", "content": [{"type": "output_text", "text": WITNESS}]}]},
            {"output": stale["output"] + [{"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": WITNESS}]}]},
            {"output": [{"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "no"}]}]},
        ]
        for response in bad_cases:
            with self.subTest(response=response):
                result = self.score(response)
                self.assert_measured(result, "rejected", 0.0)
                self.assertEqual(result["dyno_lean_verdict"]["reason"], "invalid_model_output")

    def test_malformed_or_ambiguous_json_is_not_scraped(self):
        bad_text = [
            "```json\n" + WITNESS + "\n```",
            "Answer: " + WITNESS,
            WITNESS + " trailing",
            WITNESS + WITNESS,
            "[]",
            '{"schemaVersion": 1, "schemaVersion": 1}',
            '{"bad": NaN}',
            "\ud800",
        ]
        for text in bad_text:
            with self.subTest(text=repr(text[:50])):
                result = self.score(response_for(text))
                self.assert_measured(result, "rejected", 0.0)
                self.assertEqual(result["dyno_lean_verdict"]["reason"], "invalid_model_output")

    def test_candidate_byte_limit_is_enforced_before_parsing(self):
        limit = self.verifier.max_candidate_bytes
        for text in ("x" * (limit + 1), '"' + "é" * (limit // 2) + '"'):
            with self.subTest(sample=text[:2]):
                result = self.score(response_for(text))
                self.assert_measured(result, "rejected", 0.0)
                self.assertEqual(result["dyno_lean_verdict"]["reason"], "candidate_too_large")

    def test_checker_timeout_is_masked_for_valid_and_invalid_responses(self):
        with patch("reward.fixed_schedule.subprocess.run", side_effect=subprocess.TimeoutExpired("checker", 1)):
            for response in (response_for(WITNESS), {"output": []}):
                with self.subTest(response=response):
                    result = self.score(response)
                    self.assertEqual((result["reward"], result["mask_sample"]), (0.0, True))
                    self.assertEqual((result["failure_kind"], result["failure_reason"]),
                                     ("verifier_error", "checker_timeout"))
                    verdict = result["dyno_lean_verdict"]
                    self.assertEqual((verdict["status"], verdict["reward"]), ("unavailable", None))
                    self.assertEqual(verdict["challengeSha256"], self.verifier.challenge_sha256)

    def test_unexpected_verifier_exception_or_bad_result_is_masked(self):
        for output in (RuntimeError("test failure"), {"status": "accepted", "reward": True}):
            with self.subTest(output=output):
                patcher = patch.object(self.verifier, "score", side_effect=output) if isinstance(output, Exception) else patch.object(self.verifier, "score", return_value=output)
                with patcher:
                    result = self.score(response_for(WITNESS))
                self.assertTrue(result["mask_sample"])
                self.assertEqual(result["failure_kind"], "verifier_error")
                self.assertIsNone(result["dyno_lean_verdict"]["reward"])


@unittest.skipUnless(adapter.GYM_AVAILABLE, "NeMo Gym is not installed")
class NativeGymInProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # This starts an in-process ASGI app only: no network listener or model.
        from nemo_gym.server_utils import ServerClient

        config = adapter.FixedScheduleResourcesServerConfig(
            host="127.0.0.1", port=0, entrypoint="", name="dyno_lean",
            manifest_path=str(MANIFEST), checker_path=str(CHECKER),
        )
        cls.server = adapter.FixedScheduleResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))
        cls.app = cls.server.setup_webserver()

    def request(self, method, path, **kwargs):
        import httpx

        async def send():
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, path, **kwargs)

        async def inline_thread_call(function, *args, **kwargs):
            return function(*args, **kwargs)

        # This restricted sandbox cannot reliably wake an event loop from a
        # worker thread. The opt-in tests the real offload where supported;
        # otherwise exercise the actual verifier inline inside ASGI.
        thread_mode = os.environ.get("DYNO_LEAN_GYM_REAL_THREADS") == "1"
        thread_patch = contextlib.nullcontext() if thread_mode else patch(
            "reward.nemo_gym_adapter.asyncio.to_thread", new=inline_thread_call
        )
        loop = asyncio.new_event_loop()
        try:
            with thread_patch:
                return loop.run_until_complete(send())
        finally:
            loop.close()

    def request_body(self, text):
        response = response_for(text)
        response.update({"id": "resp-1", "object": "response", "created_at": 1.0, "model": "test-model",
                         "parallel_tool_calls": False, "tool_choice": "none", "tools": []})
        return {"responses_create_params": {"input": "Return a schedule as JSON."}, "response": response}

    def test_real_gym_request_response_and_provenance(self):
        body = self.request_body(WITNESS)
        body.update({"reward": 0.0, "mask_sample": True, "manifest_path": "/tmp/untrusted.json",
                     "dyno_lean_verdict": {"status": "forged"}})
        http_response = self.request("POST", "/verify", json=body)
        self.assertEqual(http_response.status_code, 200, http_response.text)
        result = http_response.json()
        self.assertEqual((result["reward"], result["mask_sample"]), (1.0, False))
        self.assertEqual(result["dyno_lean_verdict"]["status"], "accepted")
        self.assertEqual(result["dyno_lean_verdict"]["challengeSha256"], self.server._verifier.challenge_sha256)
        self.assertEqual(result["response"]["output"][-1]["content"][0]["text"], WITNESS)
        # Native v0.7 single_agent_turn validates and preserves the evidence.
        from nemo_gym.single_agent_turn_types import SingleAgentTurnResult
        validated = SingleAgentTurnResult.model_validate(result)
        self.assertEqual(validated.model_dump()["dyno_lean_verdict"]["status"], "accepted")

    def test_real_gym_mask_fields_for_checker_timeout(self):
        with patch("reward.fixed_schedule.subprocess.run", side_effect=subprocess.TimeoutExpired("checker", 1)):
            http_response = self.request("POST", "/verify", json=self.request_body(WITNESS))
        self.assertEqual(http_response.status_code, 200, http_response.text)
        result = http_response.json()
        self.assertEqual((result["reward"], result["mask_sample"]), (0.0, True))
        self.assertEqual((result["failure_kind"], result["failure_reason"]), ("verifier_error", "checker_timeout"))
        self.assertIsNone(result["dyno_lean_verdict"]["reward"])

    def test_seed_and_reverify_mode(self):
        response = self.request("POST", "/seed_session", json={})
        self.assertEqual(response.status_code, 200, response.text)
        response = self.request("GET", "/reverify_mode")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), "unsupported")

    def test_official_gym_resolves_registered_component(self):
        from nemo_gym.cli.env import _resolve_server_dir
        from omegaconf import OmegaConf

        plugin_root = ROOT / "reward" / "gym_plugin"
        server_dir = plugin_root / "resources_servers" / "dyno_lean"
        with patch.dict(os.environ, {"NEMO_GYM_EXTRA_ROOTS": str(plugin_root)}):
            self.assertEqual(_resolve_server_dir(Path("resources_servers/dyno_lean")), server_dir)
        yaml_config = OmegaConf.load(server_dir / "configs" / "dyno_lean.yaml")
        component = yaml_config.dyno_lean_resources.resources_servers.dyno_lean
        self.assertEqual(component.entrypoint, "app.py")
        self.assertTrue(OmegaConf.is_missing(component, "manifest_path"))
        self.assertTrue(OmegaConf.is_missing(component, "checker_path"))
        spec = importlib.util.spec_from_file_location("dyno_lean_gym_entrypoint_test", server_dir / "app.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(module.FixedScheduleResourcesServer, adapter.FixedScheduleResourcesServer)


if __name__ == "__main__":
    unittest.main()
