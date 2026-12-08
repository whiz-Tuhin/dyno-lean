"""Exercise the staged checker using archived native tokens and simulated clocks."""

from datetime import datetime, UTC
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, rows_bytes, sha256
from experiments.live_engine_codesign import offer_fields

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parents[1]
ARCHIVE = ROOT / ".lake/agent-campaign/gb300-trtllm-reference/4083234/captures/serve"


def fixture(output: Path, outcome: str) -> None:
    raw = (STAGE / "plan.json").read_bytes()
    plan, digest = json.loads(raw), sha256(raw)
    logged = [json.loads(line) for line in (ARCHIVE / "reference-observations.jsonl").read_bytes().splitlines()]
    tokens_by_sha = {row["tokenSha256"]: row["tokenIds"] for row in logged}
    launch = {"schemaVersion": 1, "kind": "gb300-trtllm-prefill-overlap-launch",
              "planSha256": digest, "modeOrder": plan["modeOrder"], "node": "fixture-only", "slurmJobId": "fixture",
              "containerImage": plan["containerImage"], "modelConfigSha256": plan["modelConfigSha256"],
              "stageManifestSha256": sha256((STAGE / "inputs.sha256").read_bytes()),
              "gpuInventory": [f"NVIDIA GB300, fixture-{i}, 620.78" for i in range(4)], "phases": {}}
    for idx, phase in enumerate(plan["modeOrder"]):
        directory = output / phase
        directory.mkdir()
        origin = (idx + 1) * 20_000_000_000
        utc = 1_785_000_000_000_000_000 + origin
        end = origin + plan["windowUs"] * 1000
        mode = plan["modes"][phase[0]]
        cfg = "prefill-off.yaml" if phase[0] == "A" else "prefill-on.yaml"
        observed = []
        for n, offer in enumerate(plan["requests"]):
            tokens = tokens_by_sha[offer["expectedTokenSha256"]].copy()
            ttft = 160_000 if outcome == "candidate" and phase[0] == "A" and n < 48 else 60_000
            arrival = offer["arrivalUs"]
            if outcome == "quality-regression" and phase == "B1" and n == 5:
                tokens[1] += 42
            observed.append({**offer_fields(offer), "status": "completed", "dispatchDelayUs": 100,
                             "emittedTokens": 8, "tokenIds": tokens, "tokenSha256": sha256(json_bytes(tokens)),
                             "firstTokenUs": arrival + ttft, "lastTokenUs": arrival + ttft + 35_000,
                             "terminalUs": arrival + ttft + 36_000})
        receipt = {"schemaVersion": 1, "kind": "gb300-trtllm-prefill-overlap-capture", "phase": phase,
                   "planSha256": digest, "expectedMode": mode, "startMonotonicNs": origin - 2_000_000,
                   "stopMonotonicNs": end + 2_000_000, "offeredUtcNs": utc, "offeredMonotonicNs": origin,
                   "nominalEndMonotonicNs": end, "finishedMonotonicNs": end + 1_000_000,
                   "finishedUtcNs": utc + end - origin + 1_000_000, "outcomes": observed,
                   "prefillConfigSha256": plan["configSha256"][cfg],
                   "decodeConfigSha256": plan["configSha256"]["decode.yaml"],
                   "advertisedBudgets": {"prefill": 1024, "decode": 1024},
                   "workerInstanceIds": {"prefill": 1, "decode": 2},
                   "route": {"prefill_worker_id": 1, "decode_worker_id": 2}}
        iterations = []
        for i in range(40):
            wall = (utc / 1e9) + i / 5 + .7
            stamp = datetime.fromtimestamp(wall, UTC).strftime("%m-%d-%Y %H:%M:%S.%f")
            iterations.append({"iter": i, "timestamp": stamp, "schedulerMode": mode,
                               "numCtxTokens": 64, "numQueuedContextRequests": (i < 12) * 2})
        if outcome == "unengaged-or-missing-native-evidence" and phase == "B2":
            for record in iterations:
                record["schedulerMode"] = "non_overlap"
        files = {"capture.json": json_bytes(receipt), "native-prefill-iterations.jsonl": rows_bytes(iterations),
                 "metrics-source.json": json_bytes({
                     "tensorrtLlmVersion": plan["tensorrtLlmVersion"], "dynamoVersion": "fixture",
                     "sourcesSha256": {name: "0" * 64 for name in ("publisher.py", "py_executor.py", "collector.py")}}),
                 "frontend.log": b"SIMULATED\n", "prefill.log": b"SIMULATED\n", "decode.log": b"SIMULATED\n"}
        for name, data in files.items():
            (directory / name).write_bytes(data)
        launch["phases"][phase] = {name: sha256(data) for name, data in files.items()}
    (output / "launch.json").write_bytes(json_bytes(launch))


def main() -> None:
    for scenario in ("candidate", "engaged-null-at-screening-threshold",
                     "unengaged-or-missing-native-evidence", "quality-regression"):
        with TemporaryDirectory(prefix="trt-overlap-fixture-") as temporary:
            output = Path(temporary)
            fixture(output, scenario)
            verified = subprocess.check_output([sys.executable, "-B", str(STAGE / "check.py"), str(output)],
                                               env={**os.environ, "PYTHONPATH": str(STAGE / "runner")})
            report = json.loads(verified)
            assert report["status"] == scenario, report
            assert all(row["leanVerdict"]["status"] == "accepted" for row in report["phases"].values())
            print(scenario)


if __name__ == "__main__":
    main()
