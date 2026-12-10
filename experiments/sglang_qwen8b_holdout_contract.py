"""Frozen inputs shared by the Qwen3-8B SGLang holdout and runtime readback."""

from collections import Counter
import re

from dynosim.capture import json_bytes, sha256


MODEL = "qwen3-8b-sglang-holdout"
KIND = "gb300-sglang-qwen8b-compact-holdout"
REFERENCE_TRACKER = KIND + "-reference.json"
PANEL_SHA = "8a5fddc06085356dba884e06420d211f2fde68ebd56ddc94f9e1ce19ae1d3bd1"
LENGTHS = [64, 256, 263, 264, 265, 266, 512, 1024]
KV_TOKENS = 131072
WINDOW_US = 25_500_000
CAPTURE_SIZES = [1, 2, 4, 8, 9, 12, 16]
ENGINE = f"sglang-prefill-chunk:512/max-prefill-tokens:512/decode-cuda-graph:disabled/kv-tokens:{KV_TOKENS}"
COMPACT_ENGINE = ENGINE.replace("disabled", "full") + "/capture-bs:" + ",".join(map(str, CAPTURE_SIZES))
DIGEST = re.compile(r"[0-9a-f]{64}")


def arrivals():
    schedule = []
    for epoch in range(24):
        clustered = (16, 18, 20)[epoch % 3]
        schedule.extend((epoch * 1_000_000 + position * 250, "cluster") for position in range(clustered))
        schedule.extend((epoch * 1_000_000 + 120_000 + position * 50_000, "tail") for position in range(30 - clustered))
    return schedule


def offers_envelope(offers):
    return {"schemaVersion": 1, "kind": KIND + "-offers", "model": MODEL,
            "windowUs": WINDOW_US, "sourcePlanSha256": PANEL_SHA, "offers": offers}


def validate(plan):
    from .live_engine_codesign import request_body

    dims = ("schemaVersion", "kind", "model", "gpuCount", "allocatedGpuCount", "windowUs", "concurrency",
            "ttftUs", "meanItlUs", "responseUs", "sglangKvPoolTokens")
    if (tuple(plan[key] for key in dims) != (1, "codesign-http-plan", MODEL, 2, 4, WINDOW_US, 720,
                                              150_000, 30_000, 400_000, KV_TOKENS)
            or plan.get("sglangQwen8bCompactHoldout") is not True or plan.get("sglangDecodeGraph") is not True
            or plan.get("sglangCompactDecodeGraph") is not True or plan.get("captureTokenIds") is not True
            or plan.get("sglangDecodeCaptureSizes") != CAPTURE_SIZES or plan["referenceEngineVersion"] != "0.5.19"
            or plan.get("calibrationOrder") != ["baseline", "routerOnly"]
            or plan.get("armOrder") not in (["baseline", "engineOnly", "joint", "routerOnly"],
                                           ["joint", "routerOnly", "baseline", "engineOnly"])
            or (plan["routerBaseline"], plan["routerCandidate"], plan["engineBaseline"], plan["engineCandidate"])
            != ("prefill-queue:off", "prefill-queue:off", ENGINE, COMPACT_ENGINE)
            or not all(DIGEST.fullmatch(plan.get(key, "")) for key in (
                "referenceReceiptSha256", "frozenOffersSha256", "sglangRunnerSha256", "nativeCoreSha256", "modelConfigSha256"))):
        raise ValueError("expected the qualified mixed Qwen3-8B SGLang comparison")
    offers = plan["requests"]
    if ([(row["arrivalUs"], row["stratum"]) for row in offers] != arrivals()
            or [row["id"] for row in offers] != [f"{i:04d}" for i in range(720)]
            or Counter((len(row["prompt"]), row["outputTokens"]) for row in offers)
            != {(length, tokens): 45 for length in LENGTHS for tokens in (8, 16)}):
        raise ValueError("the SGLang holdout changed its sealed arrival or length schedule")
    for row in offers:
        if (not DIGEST.fullmatch(row.get("expectedTokenSha256", ""))
                or row["inputTokenSha256"] != sha256(json_bytes(row["prompt"]))
                or row["requestBodySha256"] != sha256(request_body(MODEL, row))):
            raise ValueError("the SGLang holdout changed a frozen prompt or body")
    original = [{key: value for key, value in row.items() if key != "expectedTokenSha256"} for row in offers]
    if sha256(json_bytes(offers_envelope(original))) != plan["frozenOffersSha256"]:
        raise ValueError("the SGLang holdout does not match its sealed offers")
