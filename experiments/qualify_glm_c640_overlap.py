"""Check a locally rendered GLM serving packet and the native readback contract."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from dynosim.capture import json_bytes
from .check_glm_c640_overlap import MODULES, qualify
from .prepare_glm_c640_overlap import ARM_TIME_LIMIT, MODES, check_recipes
from .prepare_glm_rubin_overlap import PACKET_KIND as RUBIN_KIND, TRACE_SCOPE
from .stage_glm_peer_overlap import ENABLE, WITNESS_MARKER


def import_fixture(packet, root):
    install = root / "site"
    overlay = root / "overlay"
    hashes = {"sourceSha256": {}, "overlaySha256": {}}
    for path in MODULES.values():
        for name, folder, value in (("sourceSha256", install, "original"), ("overlaySha256", overlay, "overlay")):
            file = folder / path
            file.parent.mkdir(parents=True, exist_ok=True)
            data = f"selected = {value!r}\n".encode()
            file.write_bytes(data)
            hashes[name][path] = sha256(data).hexdigest()
    manifest = json_bytes(hashes)
    (overlay / "manifest.json").write_bytes(manifest)
    boot = root / "bootstrap"
    boot.mkdir()
    raw_template = (packet / "bootstrap/sitecustomize.py").read_text()
    digest = sha256((packet / "overlay/manifest.json").read_bytes()).hexdigest()
    (boot / "sitecustomize.py").write_text(raw_template.replace(digest, sha256(manifest).hexdigest()))
    command = [sys.executable, "-B", "-c", "import importlib,sys; print(*(importlib.import_module(n).selected for n in sys.argv[1:]))",
               *MODULES]
    base_env = {**os.environ, "PYTHONPATH": f"{boot}:{install}", "SLURM_JOB_ID": "501"}
    base_env.pop(ENABLE, None)
    base_env.pop("DYNO_LEAN_GLM_PREFILL_TRACE", None)
    for mode in (None, "0", "1"):
        env = base_env if mode is None else {**base_env, ENABLE: mode}
        run = subprocess.run(command, env=env, text=True, capture_output=True, timeout=15, check=True)
        expected = "original original" if mode is None else "overlay overlay"
        if run.stdout.strip() != expected or run.stderr.count("DYNO_LEAN_GLM_IMPORT ") != (0 if mode is None else 2):
            raise ValueError("unexpected startup modules for the serial, overlap, or uninstrumented arm")
    original = install / next(iter(MODULES.values()))
    original.write_text("selected = 'wrong-version'\n")
    drift = subprocess.run(command, env={**base_env, ENABLE: "0"}, text=True, capture_output=True, timeout=15)
    if drift.returncode == 0 or "installed worker file differs" not in drift.stderr:
        raise ValueError("worker startup accepted a different installed source")


def readback_fixture(packet, root):
    manifest = json.loads((packet / "packet.json").read_bytes())
    rubin = manifest["kind"] == RUBIN_KIND
    concurrency, hosts, scope = (504, 3, TRACE_SCOPE) if rubin else (640, 4, "glm-c640-overlap")
    window = root / "window.json"
    start = datetime(2026, 12, 8, 18, tzinfo=timezone.utc).timestamp()
    window.write_bytes(json_bytes({"benchmark_start_time_unix": start, "benchmark_end_time_unix": start + 31,
                                   "max_concurrency": concurrency, "completed": concurrency}))
    overlay = json.loads((packet / "overlay/manifest.json").read_bytes())["overlaySha256"]
    logs = [root / f"prefill-{i}.log" for i in range(hosts)]
    recomputed = "" if rubin else "recomputed=0 (total 0) "
    locations = "" if rubin else "from gpu gib=1.0 s=0.0 host gib=0.0 s=0.0 self gib=0.0 | "
    stride = manifest.get("pairWitnessStride")

    def write_logs(mode, active, *, pending=True):
        for i, log in enumerate(logs):
            rows = []
            for rank in range(4):
                for module, file in MODULES.items():
                    rows.append("DYNO_LEAN_GLM_IMPORT " + json.dumps({
                        "module": module, "sha256": overlay[file], "overlapMode": mode,
                        "pid": 100 + rank, "scope": f"{scope}/501/worker-{i}",
                    }))
                for second in (2, 12, 22):
                    rows.append(f"[12/08/2026-18:00:{second:02d}] [RANK {rank}] KV pool stats: "
                                f"| loads n=5 failed=0 {recomputed}gib=1.0 wait_ms mean=0.0 max=0.0 "
                                f"read_ms mean=2.0 max=3.0 parked=0 | {locations}overlapped_peer_pairs={active}")
                if stride is not None:
                    for index, second in enumerate((5, 15), 1):
                        pairs = [{"peers": ["native-1", "native-2"], "submittedNs": [40, 50],
                                  "firstObservedNs": 60, "firstStillInProgress": pending, "bytes": [4096, 4096]}] if active else []
                        rows.append(WITNESS_MARKER + json.dumps({
                            "schemaVersion": 1, "jobId": "501", "hostname": f"worker-{i}", "pid": 100 + rank,
                            "rank": rank, "nativeId": index * stride, "bytes": 8192, "readReturnedNs": 70,
                            "publishedNs": 80, "exportedUnixNs": int(start + second) * 1_000_000_000, "pairs": pairs,
                        }))
            log.write_text("\n".join(rows) + "\n")

    write_logs(0, 0)
    control = qualify(packet, "serial-before", "501", window, logs)
    write_logs(1, 1)
    candidate = qualify(packet, "overlap-first", "501", window, logs)
    if control["overlappedPeerPairs"] != 0 or candidate["overlappedPeerPairs"] != 2 * hosts * 4:
        raise ValueError("the fixture did not count every complete measured rank window")
    negative = [("wrongTreatment", 0, 1, True), ("unengagedCandidate", 1, 0, True)]
    if stride is not None:
        negative.append(("submittedButAlreadyComplete", 1, 1, False))
    for label, mode, active, pending in negative:
        write_logs(mode, active, pending=pending)
        try:
            qualify(packet, "overlap-first", "501", window, logs)
        except ValueError:
            continue
        raise ValueError(f"the readback gate accepted {label}")
    return {"checkedHosts": hosts, "checkedRanks": hosts * 4, "serialPairs": 0,
            "candidatePairs": candidate["overlappedPeerPairs"],
            "wrongTreatmentRejected": True, "unengagedCandidateRejected": True,
            **({"submittedButAlreadyCompleteRejected": True, "pairWitness": candidate["pairWitness"]}
               if stride is not None else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "baseline", "rendered", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    packet = check_recipes(args.packet, args.baseline)
    rendered = {}
    for arm in MODES:
        directory = args.rendered / arm
        script = directory / "sbatch_script.sh"
        subprocess.run(["bash", "-n", script], check=True)
        raw = script.read_bytes()
        if any(line.encode() not in raw for line in ("#SBATCH --nodes=12", "#SBATCH --gpus-per-node=4",
                                                    f"#SBATCH --time={ARM_TIME_LIMIT}")):
            raise ValueError(f"rendered allocation drift in {arm}")
        if yaml.safe_load((directory / "config.yaml").read_bytes()) != yaml.safe_load(
                (args.packet / f"{arm}.yaml").read_bytes()):
            raise ValueError(f"rendered serving settings differ in {arm}")
        rendered[arm] = sha256(raw).hexdigest()
    with TemporaryDirectory(prefix="dyno-glm-c640-match-") as temp:
        root = Path(temp)
        import_fixture(args.packet, root)
        readback = readback_fixture(args.packet, root)
    result = {"schemaVersion": 1, "kind": "glm-c640-overlap-serving-qualification",
              "measurementScope": "local recipe render and simulated runtime-readback data",
              "orderedArms": packet["orderedArms"], "allocation": packet["allocation"],
              "armTimeLimit": packet["armTimeLimit"], "recipeRuntimeIdentity": packet["identity"],
              "referenceWorkloadStack": packet["referenceWorkloadStack"],
              "packetInputsSha256": sha256((args.packet / "inputs.sha256").read_bytes()).hexdigest(),
              "overlayManifestSha256": sha256((args.packet / "overlay/manifest.json").read_bytes()).hexdigest(),
              "renderedScriptSha256": rendered, "sameOverlayBothModes": True, "changedSourceRejected": True,
              "readbackFixture": readback, "nativeClusterPreflight": "pending", "servingRuns": 0}
    args.output.write_bytes(json_bytes(result))


if __name__ == "__main__":
    main()
