"""Seal, capture, and check isolated TensorRT-LLM output-token references."""

from __future__ import annotations

import argparse
import http.client
import json
from pathlib import Path
import time

from dynosim.capture import json_bytes, rows_bytes, sha256
from experiments.live_http_ab import LOOPBACK, request


SOURCE_PLAN_SHA256 = "c781907e0bbf7d78178216375ef1a60fdbc5a31639d49391e1774a14bcd9181a"
CASES_KIND = "gb300-trtllm-reference-cases"
REFERENCE_KIND = "gb300-trtllm-token-reference"
ENGINE_VERSION = "1.4.0rc2"
IMAGE = "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:46e8aff664e29cb42d302f557188cba25c2adf69db46671c605424c65bcbeb30"
MODEL_CONFIG_SHA256 = "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"
ROLE_CONFIGS = {
    "prefill": "4e370245cd2299f296d4ce0b50048c38e9b70dccab5480698e6c632e7829b875",
    "decode": "888a6f5b66980894328e7eec1412b5814dc058dc3a1c53ed49ec166511df2334",
}
OBSERVATIONS = "reference-observations.jsonl"
RECEIPT = "reference.json"


def valid_tokens(tokens: object, expected: int) -> bool:
    return (isinstance(tokens, list) and len(tokens) == expected
            and all(type(token) is int and 0 <= token < 2**32 for token in tokens))


def build_cases(source: Path) -> dict:
    raw = source.read_bytes()
    if sha256(raw) != SOURCE_PLAN_SHA256:
        raise ValueError("the source plan does not match the checked 4082335 replay")
    offers = json.loads(raw)["requests"]
    unique = {}
    for offer in offers:
        prompt = offer["prompt"]
        cap = offer["outputTokens"]
        key = (tuple(prompt), cap)
        if key not in unique:
            unique[key] = {"id": offer["id"], "prompt": prompt, "outputTokens": cap,
                           "promptSha256": sha256(json_bytes(prompt))}
    cases = {"schemaVersion": 1, "kind": CASES_KIND, "sourcePlanSha256": SOURCE_PLAN_SHA256,
             "sourceOffers": len(offers), "cases": list(unique.values())}
    validate_cases(cases)
    return cases


def validate_cases(cases: dict) -> None:
    if (cases.get("schemaVersion") != 1 or cases.get("kind") != CASES_KIND
            or cases.get("sourcePlanSha256") != SOURCE_PLAN_SHA256 or cases.get("sourceOffers") != 720
            or not isinstance(cases.get("cases"), list) or len(cases["cases"]) != 48):
        raise ValueError("expected 48 unique cases from the checked 720-offer replay")
    seen_ids, seen_keys = set(), set()
    for case in cases["cases"]:
        case_id, prompt, cap = (case[k] for k in ("id", "prompt", "outputTokens"))
        if (not isinstance(case_id, str) or not case_id or case_id in seen_ids or type(cap) is not int or cap < 2
                or not isinstance(prompt, list) or not prompt or not valid_tokens(prompt, len(prompt))
                or case["promptSha256"] != sha256(json_bytes(prompt)) or (tuple(prompt), cap) in seen_keys):
            raise ValueError(f"invalid or duplicate reference case {case_id!r}")
        seen_ids.add(case_id)
        seen_keys.add((tuple(prompt), cap))


def expected_order(cases: dict) -> list[tuple[int, dict]]:
    first = cases["cases"]
    return [(1, case) for case in first] + [(2, case) for case in reversed(first)]


def validate_smoke(smoke: dict) -> None:
    ids = smoke["workerInstanceIds"]
    if (smoke.get("schemaVersion") != 1 or smoke.get("kind") != "qwen3-0.6b-trtllm-pd-smoke"
            or smoke.get("tensorrtLlmVersion") != ENGINE_VERSION or smoke.get("expectedContainerImage") != IMAGE
            or smoke.get("modelConfigSha256") != MODEL_CONFIG_SHA256 or smoke.get("roleConfigsSha256") != ROLE_CONFIGS
            or smoke.get("model") != "Qwen3-0.6B" or smoke.get("machine") != "aarch64"
            or smoke.get("workerGpuOrdinal") != {"prefill": 0, "decode": 1} or smoke.get("completionTokens") != 8
            or set(ids) != set(ROLE_CONFIGS) or not all(ids.values()) or ids["prefill"] == ids["decode"]
            or any(smoke["route"].get(f"{role}_worker_id") != ids[role] for role in ROLE_CONFIGS)):
        raise ValueError("reference capture requires the same qualified TensorRT-LLM stack and distinct split route")


def summarize(cases_path: Path, output: Path) -> dict:
    cases_raw = cases_path.read_bytes()
    cases = json.loads(cases_raw)
    validate_cases(cases)
    smoke_raw = (output / "smoke.json").read_bytes()
    smoke = json.loads(smoke_raw)
    validate_smoke(smoke)

    raw = (output / OBSERVATIONS).read_bytes()
    observed = [json.loads(line) for line in raw.splitlines()]
    expected = expected_order(cases)
    if len(observed) != len(expected):
        raise ValueError(f"expected {len(expected)} completed observations, found {len(observed)}")
    vectors = {}
    for (repeat, case), row in zip(expected, observed, strict=True):
        cap = case["outputTokens"]
        tokens = row.get("tokenIds")
        if (row.get("caseId") != case["id"] or type(row.get("repeat")) is not int or row["repeat"] != repeat
                or row.get("status") != "completed" or row.get("promptSha256") != case["promptSha256"]
                or row.get("completionTokens") != cap or row.get("finishReason") not in ("length", "stop")
                or not valid_tokens(tokens, cap) or row.get("tokenSha256") != sha256(json_bytes(tokens))):
            raise ValueError(f"invalid streamed result for {case['id']} repeat {repeat}")
        if vectors.setdefault(case["id"], tokens) != tokens:
            raise ValueError(f"TensorRT-LLM returned different token sequences for {case['id']}")

    return {
        "schemaVersion": 1, "kind": REFERENCE_KIND, "sourcePlanSha256": SOURCE_PLAN_SHA256,
        "casesSha256": sha256(cases_raw), "observationsSha256": sha256(raw), "smokeSha256": sha256(smoke_raw),
        "modelConfigSha256": MODEL_CONFIG_SHA256, "roleConfigsSha256": ROLE_CONFIGS,
        "tensorrtLlmVersion": ENGINE_VERSION, "containerImage": IMAGE, "model": smoke["model"],
        "observations": len(observed), "passes": 2, "verified": True,
        "references": [{"caseId": case["id"], "promptSha256": case["promptSha256"],
                        "outputTokens": case["outputTokens"], "tokenSha256": sha256(json_bytes(vectors[case["id"]]))}
                       for case in cases["cases"]],
    }


def capture(port: int, model: str, cases_path: Path, output: Path, *, timeout: int = 240) -> dict:
    cases = json.loads(cases_path.read_bytes())
    validate_cases(cases)
    validate_smoke(json.loads((output / "smoke.json").read_bytes()))
    deadline = time.perf_counter_ns() + timeout * 1_000_000_000
    with (output / OBSERVATIONS).open("xb") as log:
        for repeat, case in expected_order(cases):
            remaining = (deadline - time.perf_counter_ns()) / 1e9
            if remaining <= 0:
                raise TimeoutError("reference capture exceeded its time limit")
            cap = case["outputTokens"]
            payload = json_bytes({"model": model, "prompt": case["prompt"], "max_tokens": cap,
                                  "temperature": 0, "ignore_eos": True, "stream": True,
                                  "stream_options": {"include_usage": True},
                                  "nvext": {"extra_fields": ["completion_token_ids"]}})
            row = {"caseId": case["id"], "repeat": repeat, "promptSha256": case["promptSha256"]}
            tokens = []

            def received(_, ids):
                if not isinstance(ids, list) or not valid_tokens(ids, len(ids)) or len(tokens) + len(ids) > cap:
                    raise ValueError("invalid or excess streamed completion token IDs")
                tokens.extend(ids)

            connection = http.client.HTTPConnection(LOOPBACK, port, timeout=min(30, remaining))
            try:
                reply = request(connection, payload, on_tokens=received, deadline_ns=deadline,
                                request_id=f"reference-{repeat}-{case['id']}")
                row.update(status="completed", completionTokens=reply["completionTokens"], finishReason=reply["finish"],
                           tokenIds=tokens, tokenSha256=sha256(json_bytes(tokens)))
            except (OSError, http.client.HTTPException, RuntimeError, ValueError) as error:
                row.update(status="failed", error=str(error))
            finally:
                connection.close()
            log.write(rows_bytes([row]))
    receipt = summarize(cases_path, output)
    with (output / RECEIPT).open("xb") as stream:
        stream.write(json_bytes(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    prepare = commands.add_parser("prepare")
    check = commands.add_parser("check")
    for command in (prepare, check):
        command.add_argument("--source", type=Path, required=True, help="exact 4082335 plan.json")
        command.add_argument("--cases", type=Path, required=True, help="sealed reference-cases.json")
    check.add_argument("--capture-directory", type=Path, required=True, help="job's serve output directory")
    args = parser.parse_args()
    expected = json_bytes(build_cases(args.source))
    if args.command == "prepare":
        with args.cases.open("xb") as stream:
            stream.write(expected)
    else:
        if args.cases.read_bytes() != expected:
            raise ValueError("the staged reference cases differ from the checked source plan")
        receipt = summarize(args.cases, args.capture_directory)
        if (args.capture_directory / RECEIPT).read_bytes() != json_bytes(receipt):
            raise ValueError("the reference receipt differs from the raw capture")
        print(json.dumps({"verified": True, "cases": len(receipt["references"]), "observations": receipt["observations"]}))


if __name__ == "__main__":
    main()
