"""Check the four SRT renders and exercise the rubric on synthetic c504 evidence."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import yaml

from dynosim.capture import json_bytes, sha256
from .prepare_glm_c640_overlap import MODES
from .prepare_glm_rubin_overlap import ALLOCATION, PACKET_KIND, SRT_REVISION
from .qualify_glm_c640_overlap import import_fixture, readback_fixture


def score_fixture(lean, directory):
    arms = []
    for index, (mode, latency) in enumerate(zip(MODES.values(), (4000, 3700, 3730, 4050), strict=True), 1):
        arms.append({"jobId": str(index), "overlapMode": int(mode), "overlappedPeerPairs": 0 if mode == "0" else 24,
                     "contractSha256": "a" * 64, "gpuInventorySha256": "b" * 64, "overlayManifestSha256": "c" * 64,
                     "clientExportSha256": str(index) * 64, "concurrency": 504, "gpuCount": 28,
                     "completed": 100, "records": 100, "errors": 0, "warmup": 0, "durationNs": 1_000_000_000,
                     "ttftP90Ns": latency * 1_000_000, "itlP90Ns": 4_000_000, "outputTokens": 10_000,
                     "matchedOffers": {"planSha256": "e" * 64, "sendReceiptSha256": str(index) * 64,
                                       "matchedOffers": 100, "sendToleranceNs": 1_000_000, "maxSendDeviationNs": 100_000},
                     "qualifiedRequests": 90, "evaluation": [{"id": "fixture", "passed": True}]})
    base = {"schemaVersion": 1, "kind": "glm-serving-overlap", "goodputContractSha256": "d" * 64, "arms": arms}
    mixed = deepcopy(base)
    mixed["arms"][1].update(concurrency=640, gpuCount=48)
    disengaged = deepcopy(base)
    disengaged["arms"][1]["overlappedPeerPairs"] = 0
    result = {}
    path = directory / "score-fixture.json"
    for name, payload, expected in (("matched", base, "accepted"), ("mixedTopology", mixed, "rejected"),
                                    ("disengaged", disengaged, "inconclusive")):
        path.write_bytes(json_bytes(payload))
        run = subprocess.run([lean, "check-glm-serving-overlap", path], capture_output=True, text=True, timeout=20)
        verdict = json.loads(run.stdout)
        if verdict["status"] != expected:
            raise ValueError(f"{name} scored {verdict['status']} when expecting {expected}")
        result[name] = verdict["reason"]
    return result


def qualify(packet, rendered, lean):
    manifest = json.loads((packet / "packet.json").read_bytes())
    if (manifest["kind"], manifest["allocation"], manifest["srtRevision"]) != (PACKET_KIND, ALLOCATION, SRT_REVISION):
        raise ValueError("expected the sealed native GLM Rubin c504 packet")
    cluster, partition = manifest["cluster"], manifest["partition"]
    if (cluster, partition) not in (("hecate", "batch-xdr"), ("rhea", "batch")):
        raise ValueError("expected a supported Rubin cluster and partition")
    if cluster == "rhea" and manifest.get("rheaEngineBuild", {}).get("image") != manifest["image"]:
        raise ValueError("the Rhea allocation must use its sealed private engine build")
    for name, checksum in manifest["fileSha256"].items():
        if not (packet / name).resolve().is_relative_to(packet.resolve()) or sha256(
            (packet / name).read_bytes()
        ) != checksum:
            raise ValueError(f"input checksum differs for {name}")
    scripts = {}
    for arm in MODES:
        directory = rendered / arm
        script = directory / "sbatch_script.sh"
        bytes_ = script.read_bytes()
        expected = {"#SBATCH --nodes=7", "#SBATCH --segment=7", f"#SBATCH --partition={partition}", "#SBATCH --time=03:00:00"}
        if not expected <= set(bytes_.decode().splitlines()):
            raise ValueError(f"rendered Slurm allocation differs in {arm}")
        subprocess.run(["bash", "-n", script], check=True)
        if yaml.safe_load((directory / "config.yaml").read_bytes()) != yaml.safe_load((packet / f"{arm}.yaml").read_bytes()):
            raise ValueError(f"SRT changed the sealed settings in {arm}")
        scripts[arm] = sha256(bytes_)
    with TemporaryDirectory(prefix="dyno-glm-rubin-match-") as tmp:
        directory = Path(tmp)
        import_fixture(packet, directory)
        readback = readback_fixture(packet, directory)
        lean_fixture = score_fixture(lean, directory)
    return {"schemaVersion": 1, "kind": "glm-rubin-c504-overlap-qualification",
            "scope": "Pinned SRT local renders, import readback and synthetic comparison checks",
            "orderedArms": manifest["orderedArms"], "allocation": ALLOCATION, "srtRevision": SRT_REVISION,
            "engineRevision": manifest["engineRevision"], "clientRevision": manifest["clientRevision"],
            "cluster": cluster, "partition": partition,
            "image": manifest["image"], "forcedAcceptedTokens": manifest["forcedAcceptedTokens"],
            "packetSha256": sha256((packet / "packet.json").read_bytes()), "renderedScriptSha256": scripts,
            "overlayReadbackFixture": readback, "leanFixture": lean_fixture}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "rendered", "lean", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.packet, args.rendered, args.lean)))


if __name__ == "__main__":
    main()
