"""Exercise the capture-packet controls and prefill worker import path."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from dynosim.capture import json_bytes
from .glm_c640_profile_window import check_profile_window
from .glm_nsys_prefill import attested_symbols
from .prepare_glm_c640_capture import PHASES, PROFILE_ROOT, profile_settings, read_baseline
from .stage_glm_prefill_trace import GRPC, TRANSFER_ENV


ENV = {"PYTHONPATH", "DYNO_LEAN_GLM_PREFILL_TRACE", "DYNO_LEAN_GLM_TRACE_SCOPE", "DYNO_LEAN_GLM_PREFILL_NVTX"}
MODULE = "tensorrt_llm.grpc.openengine.servicer"


def same_serving(config, baseline, phase, *, observe_transfers=False):
    comparison = deepcopy(config)
    if phase in ("host-trace", "gpu-profile"):
        for name in ENV:
            comparison["roles"]["prefill"]["env"].pop(name)
        transfer_flag = comparison["roles"]["prefill"]["env"].pop(TRANSFER_ENV, None)
        if transfer_flag != ("1" if observe_transfers else None):
            return False
        mounts = comparison.pop("container_mounts")
        if len(mounts) != 1 or set(mounts.values()) != {PROFILE_ROOT}:
            return False
    if phase == "gpu-profile":
        comparison.pop("profiling")
    return comparison == baseline


def source_file(parent, contents):
    path = parent / GRPC
    for directory in path.parents:
        if directory == parent:
            break
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").touch()
    path.write_bytes(contents)
    return path


def loader_fixture(template):
    tag = "__DYNO_LEAN_MANIFEST_SHA256__"
    original, patched = b"selected_value = 'stock'\n", b"selected_value = 'capture'\n"
    with TemporaryDirectory(prefix="dyno-glm-import-") as temp:
        root = Path(temp)
        installed = source_file(root / "site-packages", original)
        replacement = source_file(root / "overlay", patched)
        manifest = json_bytes({"sourceSha256": {GRPC: sha256(original).hexdigest()},
                               "overlaySha256": {GRPC: sha256(patched).hexdigest()}})
        (root / "overlay/manifest.json").write_bytes(manifest)
        boot = root / "bootstrap"
        boot.mkdir()
        (boot / "sitecustomize.py").write_text(template.replace(tag, sha256(manifest).hexdigest()))
        command = [sys.executable, "-B", "-c", f"import {MODULE} as module; print(module.selected_value); print(module.__file__)"]
        path = f"{boot}:{root / 'site-packages'}"

        def run(enabled):
            return subprocess.run(command, env={**os.environ, "PYTHONPATH": path, "DYNO_LEAN_GLM_PREFILL_TRACE": enabled,
                                                "DYNO_LEAN_GLM_TRACE_SCOPE": "glm-c640-fixture", "SLURM_JOB_ID": "48819"},
                                  text=True, capture_output=True, timeout=15)

        stock, capture = run("0"), run("1")
        if (stock.returncode or capture.returncode or stock.stdout.splitlines() != ["stock", str(installed)]
                or capture.stdout.splitlines() != ["capture", str(installed)]
                or "DYNO_LEAN_GLM_IMPORT" not in capture.stderr or installed.read_bytes() != original
                or f"glm-c640-fixture/48819/{socket.gethostname()}" not in capture.stderr):
            raise ValueError("startup import hook did not preserve the installed wheel or its module path")
        installed.write_bytes(b"selected_value = 'wrong-wheel'\n")
        drift = run("1")
        installed.write_bytes(original)
        replacement.write_bytes(b"selected_value = 'wrong-overlay'\n")
        corrupted = run("1")
        if (not drift.returncode or "installed worker file differs" not in drift.stderr or not corrupted.returncode
                or "overlay file differs" not in corrupted.stderr):
            raise ValueError("startup import did not reject changed source and replacement bytes")
    return {"isolatedPatch": True, "installedPathPreserved": True, "allocationAndHostScopeChecked": True,
            "driftedWheelRejected": True,
            "driftedOverlayRejected": True, "fixtureScope": "ordinary Python startup and stand-in wheel files"}


def qualify(packet, baseline_path):
    manifest = json.loads((packet / "packet.json").read_bytes())
    for name, digest in manifest["fileSha256"].items():
        if sha256((packet / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"capture packet checksum mismatch for {name}")
    baseline = read_baseline(baseline_path)
    configs = {phase: yaml.safe_load((packet / f"{phase}.yaml").read_bytes()) for phase in PHASES}
    delay, duration = manifest["profileDelaySecs"], manifest["profileDurationSecs"]
    has_catalog = "kv-reader-symbols.json" in manifest["fileSha256"]
    observe_transfers = manifest.get("nativeTransferObservations", False)
    if ((has_catalog and not observe_transfers) or configs["gpu-profile"].get("profiling") !=
            profile_settings(delay, duration, observe_reader_events=has_catalog)):
        raise ValueError("the GPU profiling recipe differs from the declared window and measured workload duration")
    window_check = {}
    if "profile-window.json" in manifest["fileSha256"]:
        window = json.loads((packet / "profile-window.json").read_bytes())
        window_check["profileWindowBoundsRelativeToMeasuredStartNs"] = check_profile_window(window, delay, duration)
    if has_catalog:
        catalog = json.loads((packet / "kv-reader-symbols.json").read_bytes())
        window_check["attestedKvReaderSymbols"] = len(attested_symbols(
            catalog, manifest["sourceRevision"], baseline["identity"]["container"]["image"]))
    if any(not same_serving(config, baseline, phase, observe_transfers=observe_transfers)
           for phase, config in configs.items()):
        raise ValueError("a capture phase changed the measured serving or workload configuration")
    counterexample = deepcopy(configs["gpu-profile"])
    counterexample["roles"]["decode"]["env"]["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] = "3.7"
    if same_serving(counterexample, baseline, "gpu-profile", observe_transfers=observe_transfers):
        raise ValueError("changed accepted-draft setting was accepted")
    template = Path(__file__).with_name("glm_prefill_bootstrap.py").read_text()
    return {"schemaVersion": 1, "kind": "glm-c640-capture-packet-qualification", "archivedConfigSha256": manifest["archivedConfigSha256"],
            "sourceRevision": manifest["sourceRevision"], "archivedRuntimeIdentity": baseline["identity"],
            "phases": manifest["phases"], "allocation": manifest["allocation"],
            "identicalStockControls": configs["stock-before"] == configs["stock-after"],
            "matchedServingAndWorkload": True, "acceptedDraftSettingDriftRejected": True,
            "profileDurationSecs": duration, "loader": loader_fixture(template), **window_check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.packet, args.baseline)))


if __name__ == "__main__":
    main()
