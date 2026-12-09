"""Run two fresh native dispatch fixtures and check the matched traces with Lean."""

import argparse
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory


FIXTURE = "routing_host::tests::late_affinity_send::retained_peer_after_home_drains_at_transport_boundary"
PATCH = Path(__file__).parent / "ops/deepseek-v41-routing/affinity-transport-boundary-fixture.patch"
MARKER = "late affinity transport receipt: "


def digest(path: Path) -> str:
    with path.open("rb") as data:
        return file_digest(data, "sha256").hexdigest()


def checked_run(binary: Path, log_path: Path) -> dict:
    run = subprocess.run([str(binary), "--exact", FIXTURE, "--nocapture"], capture_output=True,
                         text=True, timeout=45)
    log_path.write_text(run.stdout + run.stderr)
    rows = [line.split(MARKER, 1)[1] for line in run.stdout.splitlines() if MARKER in line]
    if run.returncode or len(rows) != 1:
        raise ValueError(f"expected one successful native transport fixture in {log_path}")
    return json.loads(rows[0])


def verify(checker: Path, path: Path, receipt: dict) -> dict:
    path.write_text(json.dumps(receipt))
    completed = subprocess.run([str(checker), "check-affinity-transport-boundary", str(path)],
                               capture_output=True, text=True, timeout=25)
    return json.loads(completed.stdout)


def qualify(binary: Path, packet: Path, checker: Path, logs: Path, fixture: Path,
            candidate: Path | None) -> dict:
    logs.mkdir(exist_ok=False, parents=True)
    captures = [logs / f"native-{start}.log" for start in (1, 2)]
    receipt = {
        "kind": "native-affinity-transport-boundary",
        "schemaVersion": 1,
        "scope": "native-router-scheduler-addressed-transport-with-scripted-worker",
        "architecture": platform.machine(),
        "dynamoSourceRevision": (packet / "source-revision.txt").read_text().strip(),
        "baseSourceManifestSha256": digest(packet / "source.sha256"),
        "fixturePatchSha256": digest(fixture),
        "testBinarySha256": digest(binary),
        "runs": [checked_run(binary, log) for log in captures],
        "nativeLogSha256": [digest(log) for log in captures],
    }
    if candidate is not None:
        receipt["candidatePatchSha256"] = digest(candidate)
    with TemporaryDirectory(prefix="affinity-transport-lean-") as temp:
        data = Path(temp) / "receipt.json"
        verdict = verify(checker, data, receipt)
        if verdict["status"] != "accepted":
            raise ValueError(f"Lean rejected native control trace: {verdict['reason']}")
        controls = {
            "missingQueueDrain": ("boundaryLoads", [[1, 1], [1, 1]]),
            "wrongRank": ("sendTarget", [2, 1]),
            "changedWireOffer": ("wireOffer", "replacement"),
            "duplicateSend": ("sendCount", 2),
            "leakedBooking": ("remainingBookings", [0, 1]),
            "tokenDrift": ("tokens", [5, 7]),
        }
        rejected = []
        for label, (key, replacement) in controls.items():
            altered = deepcopy(receipt)
            for run in altered["runs"]:
                run["cases"][1][key] = replacement
            if verify(checker, data, altered)["status"] != "rejected":
                raise ValueError(f"Lean accepted transport fixture control {label}")
            rejected.append(label)
        if candidate is not None:
            altered = deepcopy(receipt)
            for run in altered["runs"]:
                run["recoveryControls"][2]["sendCount"] = 2
            if verify(checker, data, altered)["status"] != "rejected":
                raise ValueError("Lean accepted an extra send after an ambiguous outcome")
            rejected.append("retryAfterAmbiguousSend")
    return {**receipt, "leanVerdict": verdict, "rejectedControls": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    parser.add_argument("--fixture-patch", type=Path, default=PATCH)
    parser.add_argument("--candidate-patch", type=Path)
    args = parser.parse_args()
    receipt = qualify(args.test_binary.resolve(), args.packet, args.checker.resolve(), args.logs,
                      args.fixture_patch, args.candidate_patch)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
