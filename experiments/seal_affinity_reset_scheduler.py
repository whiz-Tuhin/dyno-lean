"""Join matched scheduler-source runs and verify their native reset evidence."""

from __future__ import annotations

import argparse
from base64 import b64decode
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .qualify_affinity_reset_wire import ORDER


def read_trials(directory: Path) -> tuple[dict, list[dict]]:
    import msgspec

    rows = []
    inputs = []
    identities = []
    shared_fields = ("schemaVersion", "blockSize", "idleNs", "cpus", "engineVersion",
                     "dynamoNativeCoreSha256", "publisherSha256")
    for index, arm in enumerate(ORDER):
        name = f"sealed-{index}.json"
        raw = (directory / name).read_bytes()
        run = json.loads(raw)
        row, = run["rows"]
        if (run["resetMode"] != "scheduler" or run["caseIndex"] != index or row["arm"] != arm
                or run["engineVersion"] != run["engineExpectedVersion"]):
            raise ValueError(f"{name} is not the requested native scheduler run")
        for batch in row["seedWire"] + row["wire"]:
            payload = b64decode(batch["payloadBase64"], validate=True)
            _, events, rank = msgspec.msgpack.decode(payload)
            if (sha256(payload).hexdigest() != batch["payloadSha256"] or rank != batch["rank"]
                    or [event["type"] for event in events] != batch["tags"]
                    or [event["token_ids"] for event in events if event["type"] == "BlockStored"]
                    != batch["storedTokenIds"]):
                raise ValueError(f"{name} disagrees with a retained native event")
        rows.append({**row, "resetSourceSha256": run["resetSourceSha256"],
                     "connectorResetRequested": run["connectorResetRequested"]})
        identities.append({key: run[key] for key in shared_fields})
        inputs.append({"file": name, "sha256": sha256(raw).hexdigest(), "engineSources": run["engineSources"]})
    if any(identity != identities[0] for identity in identities):
        raise ValueError("Native runtime, input geometry or CPU mask changed across arms")

    contracts = []
    for name in ("stock-contract.json", "patched-contract.json"):
        raw = (directory / name).read_bytes()
        contracts.append(json.loads(raw))
        inputs.append({"file": name, "sha256": sha256(raw).hexdigest()})
    return {**identities[0], "kind": "affinity-native-reset-scheduler", "rows": rows,
            "schedulerContracts": contracts}, inputs


def check_trials(receipt: dict, checker: Path) -> tuple[dict, dict]:
    with TemporaryDirectory(prefix="dyno-vllm-reset-check-") as temporary:
        path = Path(temporary) / "input.json"

        def check(candidate):
            path.write_text(json.dumps(candidate))
            run = subprocess.run([str(checker), "check-affinity-reset-wire", str(path)],
                                 capture_output=True, text=True, timeout=15)
            return run.returncode, json.loads(run.stdout)

        code, verdict = check(receipt)
        if code or verdict["status"] != "accepted":
            raise ValueError(f"Lean rejected the scheduler comparison: {verdict}")

        changed_source = deepcopy(receipt)
        changed_source["rows"][1]["resetSourceSha256"] = receipt["rows"][0]["resetSourceSha256"]
        false_clear = deepcopy(receipt)
        false_clear["schedulerContracts"][1]["cases"][0]["publishedBatches"] = [["AllBlocksCleared"]]
        hidden_clear = deepcopy(receipt)
        hidden_clear["schedulerContracts"][1]["cases"][2]["publishedBatches"] = []
        negatives = {}
        for name, control, reason in (
            ("stockSourceLabeledAsPatched", changed_source, "reset_wire_source_or_worker_does_not_match_the_arm"),
            ("refusedLocalResetPublishesClear", false_clear, "scheduler_reset_edge_cases_changed_or_missed_a_local_clear"),
            ("connectorFailureHidesLocalClear", hidden_clear, "scheduler_reset_edge_cases_changed_or_missed_a_local_clear"),
        ):
            code, negative = check(control)
            if not code or negative["status"] != "rejected" or negative["reason"] != reason:
                raise ValueError(f"Lean did not reject the deliberate {name} control: {negative}")
            negatives[name] = reason
    return verdict, negatives


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lean", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt, inputs = read_trials(args.directory)
    verdict, negatives = check_trials(receipt, args.lean)

    report = {"schemaVersion": 1, "kind": "affinity-native-reset-scheduler-qualification",
              "scope": "Four fresh x86 CPU vLLM workers in ABBA order, one at a time, through the native Dynamo event path",
              "inputFiles": inputs, "leanVerdict": verdict, "negativeControls": negatives, "receipt": receipt}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(verdict))


if __name__ == "__main__":
    main()
