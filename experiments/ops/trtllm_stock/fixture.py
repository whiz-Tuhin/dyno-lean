"""Check stock stability classification with real token vectors and simulated stream evidence."""

from datetime import UTC, datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, rows_bytes, sha256
from experiments.live_engine_codesign import offer_fields, request_body
from stock_check import check
from stock_replay import CACHE_FILE, STOCK_KIND

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
ARCHIVE = ROOT / ".lake/agent-campaign/gb300-trtllm-prefill-overlap/4083469/captures"


def fixture(output, scenario):
    raw = (STAGE / "plan.json").read_bytes()
    plan = json.loads(raw)
    launch = json.loads((ARCHIVE / "launch.json").read_bytes())
    launch.update(planSha256=sha256(raw), modeOrder=plan["modeOrder"], slurmJobId="fixture",
                  stageManifestSha256=sha256((STAGE / "inputs.sha256").read_bytes()), diagnostic=STOCK_KIND, phases={})
    cache = json_bytes({"dynamoVersion": plan["dynamoVersion"], "tensorrtLlmVersion": plan["tensorrtLlmVersion"],
                        "defaults": plan["cacheDefaults"]})
    (output / CACHE_FILE).write_bytes(cache)
    launch["cacheDefaultsSha256"] = sha256(cache)
    maps = {arm: json.loads((ARCHIVE / arm / "capture.json").read_bytes()) for arm in ("A1", "A2")}
    source = {arm: {item["id"]: item["tokenIds"] for item in maps[arm]["outcomes"]} for arm in maps}
    by_id = {row["id"]: row for row in plan["requests"]}

    def outcome(offer, tokens, *, cache_value=63):
        arrived = offer["arrivalUs"]
        first = arrived + 65_000
        chunks = [{"atUs": first + i * 2000, "count": 1} for i in range(len(tokens))]
        return {**offer_fields(offer), "status": "completed", "emittedTokens": len(tokens),
                "tokenIds": tokens, "tokenSha256": sha256(json_bytes(tokens)), "tokenChunks": chunks,
                "firstTokenUs": first, "lastTokenUs": chunks[-1]["atUs"], "terminalUs": first + 20_000, "dispatchDelayUs": 100,
                "requestBodySha256": sha256(request_body(plan["model"], offer)),
                "streamUsage": {"promptTokens": len(offer["prompt"]), "cachedPromptTokens": cache_value}}

    for index, phase in enumerate(plan["modeOrder"]):
        directory = output / phase
        directory.mkdir()
        origin = 30_000_000_000 * (index + 1)
        utc = 1_796_000_000_000_000_000 + origin
        end = origin + plan["windowUs"] * 1000
        token_source = source["A2"] if scenario == "reproduced-stock-token-drift" and index >= 2 else source["A1"]
        if scenario == "stock-token-drift-not-repeated" and index == 3:
            token_source = source["A2"]
        rows = [outcome(offer, token_source[offer["id"]], cache_value=None if index == 1 else 63)
                for offer in plan["requests"]]
        post = []
        for repeat, ids in enumerate((plan["postWindowProbeIds"], reversed(plan["postWindowProbeIds"])), 1):
            for case in ids:
                row = {**by_id[case], "arrivalUs": 0, "id": f"post-window-{repeat}-{case}"}
                post.append({**outcome(row, source["A1"][case]), "sourceCaseId": case, "repeat": repeat,
                             "startedMonotonicNs": end + 100_000_000 * (len(post) + 1)})
        base = maps["A1"]
        capture = {**base, "phase": phase, "planSha256": sha256(raw), "startMonotonicNs": origin - 2_000_000,
                   "offeredUtcNs": utc, "offeredMonotonicNs": origin, "nominalEndMonotonicNs": end,
                   "finishedUtcNs": utc + end - origin + 500_000, "finishedMonotonicNs": end + 500_000,
                   "stopMonotonicNs": end + 1_000_000_000, "outcomes": rows, "postWindowProbes": post}
        iterations = [{"iter": i, "schedulerMode": "non_overlap",
                       "timestamp": datetime.fromtimestamp(utc / 1e9 + .7 + i / 5, UTC).strftime("%m-%d-%Y %H:%M:%S.%f"),
                       "numCtxTokens": 64, "numQueuedContextRequests": int(i < 12)}
                      for i in range(40)]
        files = {"capture.json": json_bytes(capture), "native-prefill-iterations.jsonl": rows_bytes(iterations),
                 "metrics-source.json": (ARCHIVE / "A2/metrics-source.json").read_bytes(),
                 "frontend.log": b"SIMULATED\n", "prefill.log": b"SIMULATED\n", "decode.log": b"SIMULATED\n"}
        for name, contents in files.items():
            (directory / name).write_bytes(contents)
        launch["phases"][phase] = {name: sha256(contents) for name, contents in files.items()}
    (output / "launch.json").write_bytes(json_bytes(launch))


def main():
    for scenario in ("all-loaded-stock-vectors-exact", "reproduced-stock-token-drift", "stock-token-drift-not-repeated"):
        with TemporaryDirectory(prefix="trt-stock-fixture-") as temp:
            output = Path(temp)
            fixture(output, scenario)
            report = check(output, ROOT / ".lake/build/bin/dyno-lean")
            assert report["status"] == scenario and report["isolatedChecksExact"], report["status"]
            assert report["phases"]["A2"]["loadedCacheUsage"] == {"absent": 720}
            assert report["phases"]["A4"]["loadedCacheUsage"] == {"positive": 720}
            assert all(item["leanVerdict"]["status"] == "accepted" for item in report["phases"].values())
            if scenario == "reproduced-stock-token-drift":
                assert len(report["reproducedAlternatives"]) == 2
            print(scenario)


if __name__ == "__main__":
    main()
