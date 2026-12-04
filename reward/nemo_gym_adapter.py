"""NeMo Gym v0.7 seed/verify adapter for one operator-selected schedule task.

The stdlib helpers are usable without Gym.  When Gym v0.7 is installed,
``FixedScheduleResourcesServer`` is a native SimpleResourcesServer entrypoint.
The server configuration, never a rollout, selects the manifest and checker.

Gym's BaseVerifyResponse requires a numeric reward.  For an unavailable
verifier, 0.0 is only a wire placeholder: ``mask_sample`` is true and the
embedded ``dyno_lean_verdict`` retains the actual null reward.  Consumers must
honor the mask before using rewards, including in training.

The response shape and masking fields follow the v0.7.0 source:
https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/nemo_gym/base_resources_server.py
https://github.com/NVIDIA-NeMo/Gym/blob/v0.7.0/nemo_gym/openai_utils.py
"""

import asyncio
from typing import ClassVar

try:
    from .fixed_schedule import FixedScheduleVerifier, strict_json_object
except ImportError:
    # Also permit execution as a file by Gym's entrypoint loader.
    if __package__:
        raise
    from fixed_schedule import FixedScheduleVerifier, strict_json_object


class InvalidModelOutput(ValueError):
    """The final response does not satisfy the schedule task's output contract."""


def extract_candidate(response, max_candidate_bytes):
    """Extract exact UTF-8 candidate bytes from the final assistant message.

    Gym responses can contain earlier reasoning, messages, and tool events. We
    never search backwards or scrape a JSON block: the last output must be a
    completed assistant message, and its whole text must be one JSON object.
    Multiple text parts of that one message are concatenated without separators.
    Oversize text returns max+1 bytes so the verifier issues its size rejection.
    """
    if not isinstance(response, dict):
        raise InvalidModelOutput("response must be an object")
    if response.get("status") not in (None, "completed") or response.get("incomplete_details") is not None:
        raise InvalidModelOutput("response did not complete")
    output = response.get("output")
    if not isinstance(output, list) or not output or not isinstance(output[-1], dict):
        raise InvalidModelOutput("missing final assistant message")
    final = output[-1]
    if (
        final.get("type") != "message"
        or final.get("role") != "assistant"
        or final.get("status", "completed") != "completed"
        or final.get("phase") not in (None, "final_answer")
    ):
        raise InvalidModelOutput("final output is not a completed assistant message")
    content = final.get("content")
    if not isinstance(content, list) or not content:
        raise InvalidModelOutput("missing final output text")

    candidate = bytearray()
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "output_text" or not isinstance(part.get("text"), str):
            raise InvalidModelOutput("final message must contain only output text")
        text = part["text"]
        # UTF-8 uses at least one byte per character, so reject large strings
        # before encoding them or joining them into another unbounded string.
        if len(text) > max_candidate_bytes - len(candidate):
            return b" " * (max_candidate_bytes + 1)
        try:
            encoded = text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidModelOutput("final output is not valid UTF-8") from exc
        if len(encoded) > max_candidate_bytes - len(candidate):
            return b" " * (max_candidate_bytes + 1)
        candidate.extend(encoded)

    try:
        strict_json_object(candidate)
    except (ValueError, RecursionError) as exc:
        raise InvalidModelOutput("final output must be a single strict JSON object") from exc
    return bytes(candidate)


def _unavailable(verifier, reason, details=None):
    """Produce null-reward evidence even if the verifier raises unexpectedly."""
    return {
        "schemaVersion": 1,
        "challengeId": getattr(verifier, "challenge_id", None),
        "challengeSha256": getattr(verifier, "challenge_sha256", None),
        "manifestSha256": getattr(verifier, "manifest_sha256", None),
        "checkerSha256": getattr(verifier, "checker_sha256", None),
        "status": "unavailable",
        "reason": reason,
        "reward": None,
        "details": details or {},
    }


def score_response(verifier, response):
    """Return Gym reward/mask fields and the original hash-bound verdict.

    `response` is the serialized NeMoGymResponse, not a user-selected path or
    manifest.  A malformed output is checked with an empty candidate first so
    a verifier outage is still reported as infrastructure, rather than zero.
    """
    invalid = None
    try:
        candidate = extract_candidate(response, verifier.max_candidate_bytes)
    except InvalidModelOutput as exc:
        invalid = str(exc)
        candidate = b""

    try:
        verdict = verifier.score(candidate)
    except Exception as exc:
        verdict = _unavailable(verifier, "verifier_exception", {"exceptionType": type(exc).__name__})

    if not isinstance(verdict, dict):
        verdict = _unavailable(verifier, "invalid_verifier_response")
    else:
        status, reward = verdict.get("status"), verdict.get("reward")
        if not (
            (status == "accepted" and type(reward) is int and reward == 1)
            or (status == "rejected" and type(reward) is int and reward == 0)
            or (status == "unavailable" and reward is None)
        ):
            verdict = _unavailable(verifier, "invalid_verifier_response")

    if invalid is not None and verdict["status"] != "unavailable":
        verdict = {**verdict, "status": "rejected", "reason": "invalid_model_output", "reward": 0,
                   "details": {"message": invalid}}

    if verdict["status"] == "unavailable":
        reason = verdict.get("reason")
        return {
            "reward": 0.0,
            "mask_sample": True,
            "failure_kind": "verifier_error",
            "failure_reason": reason if isinstance(reason, str) and reason else "verifier unavailable",
            "dyno_lean_verdict": verdict,
        }
    return {
        "reward": float(verdict["reward"]),
        "mask_sample": False,
        "failure_kind": None,
        "failure_reason": None,
        "dyno_lean_verdict": verdict,
    }


try:
    from nemo_gym.base_resources_server import (
        BaseResourcesServerConfig,
        BaseVerifyRequest,
        BaseVerifyResponse,
        ReverifyMode,
        SimpleResourcesServer,
    )
except ModuleNotFoundError as exc:
    if exc.name != "nemo_gym":
        raise
    GYM_AVAILABLE = False
else:
    from pydantic import ConfigDict, PrivateAttr
    from nemo_gym.server_utils import is_nemo_gym_fastapi_entrypoint

    GYM_AVAILABLE = True

    class FixedScheduleResourcesServerConfig(BaseResourcesServerConfig):
        # Reverification cannot safely change the operator-selected manifest.
        REVERIFY_MODE: ClassVar[ReverifyMode] = ReverifyMode.UNSUPPORTED
        manifest_path: str
        checker_path: str
        timeout: float = 10.0
        max_candidate_bytes: int = 65536


    class FixedScheduleVerifyRequest(BaseVerifyRequest):
        # Preserve rollout metadata but never use it to configure the checker.
        model_config = ConfigDict(extra="allow")


    class FixedScheduleVerifyResponse(BaseVerifyResponse):
        model_config = ConfigDict(extra="allow")
        dyno_lean_verdict: dict


    class FixedScheduleResourcesServer(SimpleResourcesServer):
        config: FixedScheduleResourcesServerConfig
        ray_enabled = False
        _verifier: FixedScheduleVerifier = PrivateAttr()

        def model_post_init(self, __context):
            super().model_post_init(__context)
            # Calibration and hash checks occur once per server process.
            self._verifier = FixedScheduleVerifier(
                self.config.manifest_path,
                self.config.checker_path,
                timeout=self.config.timeout,
                max_candidate_bytes=self.config.max_candidate_bytes,
            )

        async def verify(self, body: FixedScheduleVerifyRequest) -> FixedScheduleVerifyResponse:
            # Keep the event loop responsive while the bounded CPU checker runs.
            fields = await asyncio.to_thread(score_response, self._verifier, body.response.model_dump())
            # Computed fields override any untrusted extra fields in the request.
            return FixedScheduleVerifyResponse.model_validate(body.model_dump() | fields)


if __name__ == "__main__":
    if not GYM_AVAILABLE:
        raise SystemExit("Install NeMo Gym v0.7.0 and its dependencies to start this resources server")
    FixedScheduleResourcesServer.run_webserver()
elif GYM_AVAILABLE and is_nemo_gym_fastapi_entrypoint(__file__):
    app = FixedScheduleResourcesServer.run_webserver()
