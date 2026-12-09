"""Run two fresh native dispatch fixtures and check the matched traces with Lean."""

import argparse
from copy import deepcopy
from hashlib import file_digest
import json
import os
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


def checked_run(binary: Path, log_path: Path, *, native_tcp=False, mutate_path=False) -> dict:
    environment = os.environ.copy()
    if native_tcp:
        environment["DYN_TCP_RPC_HOST"] = "127.0.0.1"
        environment.pop("DYNO_LEAN_MUTATE_LATE_DRAIN_PATH", None)
        if mutate_path:
            environment["DYNO_LEAN_MUTATE_LATE_DRAIN_PATH"] = "1"
    run = subprocess.run([str(binary), "--exact", FIXTURE, "--nocapture"], capture_output=True,
                         text=True, timeout=45, env=environment)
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
            candidate: Path | None, tcp_fixture: Path | None = None) -> dict:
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
        "runs": [checked_run(binary, log, native_tcp=tcp_fixture is not None) for log in captures],
        "nativeLogSha256": [digest(log) for log in captures],
    }
    if candidate is not None:
        receipt["candidatePatchSha256"] = digest(candidate)
    if tcp_fixture is not None:
        receipt["scope"] = "native-router-scheduler-shared-tcp-with-scripted-workers"
        receipt["tcpDeliveryFixturePatchSha256"] = digest(tcp_fixture)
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
        if tcp_fixture is not None:
            if verdict["reason"] != "late_affinity_home_delivery_checked_on_shared_tcp":
                raise ValueError("native TCP fixture was not checked at delivery scope")
            log = logs / "wrong-endpoint-path.log"
            mutant = checked_run(binary, log, native_tcp=True, mutate_path=True)
            clean = receipt["runs"][0]
            delivery = mutant["nativeDelivery"]
            peer = delivery["bindings"][1]
            label = "late-home-drain"
            if (mutant["cases"] != clean["cases"] or mutant["recoveryControls"] != clean["recoveryControls"]
                    or [row for row in delivery["sends"] if row["offer"] == label] !=
                    [{"offer": label, "address": peer["address"], "rank": 0}]
                    or [row for row in delivery["received"] if row["offer"] == label] !=
                    [{"offer": label, "instanceId": peer["instanceId"], "rank": 0}]):
                raise ValueError("wrong-path control did not reach the peer with unchanged logical results")
            changed = {**receipt, "runs": [clean, mutant]}
            if verify(checker, data, changed)["reason"] != "affinity_tcp_address_or_receiving_handler_mismatch":
                raise ValueError("Lean accepted delivery to the peer with home metadata")
            rejected.append("actualPeerPathWithHomeMetadata")
            altered = deepcopy(receipt)
            for run in altered["runs"]:
                trace = run["nativeDelivery"]
                delivered = next(row for row in trace["received"] if row["offer"] == label)
                delivered["instanceId"] = trace["bindings"][1]["instanceId"]
            if verify(checker, data, altered)["reason"] != "affinity_tcp_address_or_receiving_handler_mismatch":
                raise ValueError("Lean accepted the wrong receiving handler at a valid address")
            rejected.append("wrongReceivingHandler")
            receipt["nativeWrongPathControl"] = {"run": mutant, "logSha256": digest(log)}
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
    parser.add_argument("--tcp-delivery-fixture", type=Path)
    args = parser.parse_args()
    if args.tcp_delivery_fixture is not None and args.candidate_patch is None:
        parser.error("--tcp-delivery-fixture requires --candidate-patch")
    receipt = qualify(args.test_binary.resolve(), args.packet, args.checker.resolve(), args.logs,
                      args.fixture_patch, args.candidate_patch, args.tcp_delivery_fixture)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
