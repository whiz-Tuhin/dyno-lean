"""Exercise the capture-packet controls and prefill worker import path."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from dynosim.capture import json_bytes
from .glm_agentx_first_content_capture import DIRECTORY as FIRST_CONTENT_DIR
from .glm_agentx_send_capture import SENDS_DIR
from .glm_c640_profile_window import check_profile_window
from .glm_nsys_prefill import attested_symbols
from .glm_phase_profile_control import seconds_ns
from .pin_glm_rubin_dataset import WORKLOAD
from .prepare_glm_c640_capture import (
    ARM_TIME_LIMIT,
    CLIENT_BOOTSTRAP, FIRST_TOKEN_CHAIN_EVENT_LIMIT, FIRST_TOKEN_GATHER_EVENT_LIMIT, JOINT_PREFILL_HOST_EVENT_LIMIT, PHASES,
    PREFILL_HOST_EVENT_LIMIT, checked_sidecar_pair, read_baseline, recipes,
)
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY
from .stage_glm_prefill_trace import FIRST_TOKEN_DEPENDENCIES, FIRST_TOKEN_ENV, GRPC, PROBE, RANK_TIMING_DIRECTORY


MODULE = "tensorrt_llm.grpc.openengine.servicer"


def source_file(parent, contents):
    path = parent / GRPC
    for directory in path.parents:
        if directory == parent:
            break
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").touch()
    path.write_bytes(contents)
    return path


def loader_fixture(template, *, first_token=False):
    tag = "__DYNO_LEAN_MANIFEST_SHA256__"
    original, patched = b"selected_value = 'stock'\n", b"selected_value = 'capture'\n"
    with TemporaryDirectory(prefix="dyno-glm-import-") as temp:
        root = Path(temp)
        installed = source_file(root / "site-packages", original)
        replacement = source_file(root / "overlay", patched)
        manifest = {"sourceSha256": {GRPC: sha256(original).hexdigest()},
                    "overlaySha256": {GRPC: sha256(patched).hexdigest()}}
        if first_token:
            dependencies = {}
            for name in FIRST_TOKEN_DEPENDENCIES:
                content = f"# fixture {name}\n".encode()
                installed.with_name(name).write_bytes(content)
                dependencies[name] = sha256(content).hexdigest()
            manifest["firstTokenDependencySha256"] = dependencies
        manifest = json_bytes(manifest)
        (root / "overlay/manifest.json").write_bytes(manifest)
        boot = root / "bootstrap"
        boot.mkdir()
        (boot / "sitecustomize.py").write_text(template.replace(tag, sha256(manifest).hexdigest()))
        command = [sys.executable, "-B", "-c", f"import {MODULE} as module; print(module.selected_value); print(module.__file__)"]
        path = f"{boot}:{root / 'site-packages'}"

        def run(enabled):
            return subprocess.run(command, env={**os.environ, "PYTHONPATH": path,
                                                "DYNO_LEAN_GLM_PREFILL_TRACE": "0" if first_token else enabled,
                                                FIRST_TOKEN_ENV: enabled if first_token else "0",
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
        if first_token:
            replacement.write_bytes(patched)
            installed.with_name("streaming.py").write_text("# modified formatter\n")
            changed_formatter = run("1")
            if not changed_formatter.returncode or "OpenEngine first-token source dependencies differ" not in changed_formatter.stderr:
                raise ValueError("first-token loader did not reject formatter drift")
    return {"isolatedPatch": True, "installedPathPreserved": True, "allocationAndHostScopeChecked": True,
            "driftedWheelRejected": True,
            "driftedOverlayRejected": True, "fixtureScope": "ordinary Python startup and stand-in wheel files",
            **({"driftedOpenEngineDependencyRejected": True} if first_token else {})}


def check_prefill_host_recorder(packet, configs, *, joint=False):
    readback = {}
    for phase in ("host-trace", "gpu-profile"):
        environment = {name: str(value) for name, value in configs[phase]["roles"]["prefill"]["env"].items()}
        logger = SimpleNamespace(info=lambda _: None)
        with patch.dict(os.environ, environment, clear=True), patch.dict(sys.modules, {
            "tensorrt_llm.logger": SimpleNamespace(logger=logger),
        }):
            probe = runpy.run_path(str(packet / "overlay" / PROBE))
        if (not probe["ENABLED"] or not probe["NATIVE_TRANSFERS"]
                or probe["FIRST_TOKEN"] != (joint and phase == "host-trace")):
            raise ValueError("prefill or token recording is enabled in the wrong role or phase")
        readback[phase] = {"stride": probe["STRIDE"], "eventsPerProcess": probe["EVENT_LIMIT"],
                           "selectedControlIds": sum(probe["selected"](i) for i in range(256)), "nvtx": probe["NVTX"]}
    host_limit = JOINT_PREFILL_HOST_EVENT_LIMIT if joint else PREFILL_HOST_EVENT_LIMIT
    if (readback["host-trace"] != {"stride": 1, "eventsPerProcess": host_limit,
                                  "selectedControlIds": 256, "nvtx": False}
            or readback["gpu-profile"]["stride"] != 8 or not readback["gpu-profile"]["nvtx"]
            or not 0 < readback["gpu-profile"]["selectedControlIds"] < 256):
        raise ValueError("expected unsampled host capture and a separate sampled GPU profile")
    return readback


def qualify(packet, baseline_path, *, source=None):
    manifest = json.loads((packet / "packet.json").read_bytes())
    for name, digest in manifest["fileSha256"].items():
        if sha256((packet / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"capture packet checksum mismatch for {name}")
    baseline = read_baseline(baseline_path)
    configs = {phase: yaml.safe_load((packet / f"{phase}.yaml").read_bytes()) for phase in PHASES}
    delay, duration = manifest["profileDelaySecs"], manifest["profileDurationSecs"]
    arm_time_limit = manifest.get("armTimeLimit")
    if arm_time_limit is not None and arm_time_limit != ARM_TIME_LIMIT:
        raise ValueError("capture arms must retain the reserved benchmark time")
    has_catalog = "kv-reader-symbols.json" in manifest["fileSha256"]
    observe_transfers = manifest.get("nativeTransferObservations", False)
    phase_relative = manifest.get("profileWindowBasis") == "agentx-profiling-phase"
    graph_streams = manifest.get("graphLaunchStreamMarkers", False)
    capture_sends = "httpSendJournal" in manifest
    capture_output_parity = "outputParityJournal" in manifest
    capture_first_token = manifest.get("firstTokenTracePhase") == "host-trace"
    capture_first_content = "firstContentJournal" in manifest
    chain = manifest.get("firstTokenChainCapture")
    sidecar_pair = manifest.get("firstTokenSidecarPair")
    full_prefill = manifest.get("fullPrefillHostCapture")
    joint = full_prefill is not None and capture_first_token
    response_gather = manifest.get("firstTokenResponseGather", False)
    transfer_queue = manifest.get("firstTokenTransferQueue", False)
    selective_flush = manifest.get("firstTokenSelectiveFlush", False)
    gather_ownership = manifest.get("firstTokenGatherOwnership", False)
    rank_timing = manifest.get("firstTokenRankTiming")
    host_limit = JOINT_PREFILL_HOST_EVENT_LIMIT if joint else PREFILL_HOST_EVENT_LIMIT
    if full_prefill is not None and (not observe_transfers or full_prefill != {
            "stride": 1, "eventsPerProcess": host_limit}):
        raise ValueError("full prefill host capture must use the sealed event budget and native transfer observations")
    if joint and (chain is None or sidecar_pair is None or not capture_output_parity):
        raise ValueError("joint host capture needs the complete token chain, matched sidecars and exact-output parity")
    if response_gather and not joint:
        raise ValueError("response gather observation requires the joint host capture")
    if transfer_queue and not response_gather:
        raise ValueError("transfer queue observation requires the pinned response gather")
    if selective_flush and not transfer_queue:
        raise ValueError("selective release observation requires the pinned transfer queue")
    if gather_ownership and not selective_flush:
        raise ValueError("gather ownership observation requires the pinned selective release trace")
    if rank_timing is not None and (rank_timing != RANK_TIMING_DIRECTORY or not gather_ownership):
        raise ValueError("rank timing requires the pinned gather ownership trace and journal directory")
    if chain is not None and (not capture_first_token or not capture_first_content or chain != {
            "httpSendJournal": SENDS_DIR, "completionTokenIds": True, "decodeSamplingStride": 1,
            "eventsPerProcess": FIRST_TOKEN_GATHER_EVENT_LIMIT if response_gather else FIRST_TOKEN_CHAIN_EVENT_LIMIT}):
        raise ValueError("host trace must preserve full token-chain capture and its event budget")
    if sidecar_pair is not None and (chain is None or checked_sidecar_pair(packet / "sidecars") != sidecar_pair):
        raise ValueError("matched sidecars differ from the sealed build")
    if has_catalog and not observe_transfers:
        raise ValueError("the reader catalog requires transfer observations")
    if capture_sends and manifest["httpSendJournal"] != SENDS_DIR:
        raise ValueError("the recorded HTTP journal directory differs from the capture recipe")
    if capture_output_parity and (
            manifest["outputParityJournal"] != OUTPUT_DIRECTORY or not capture_sends or not phase_relative
            or full_prefill is None or manifest.get("workload") != WORKLOAD or not {
                f"{CLIENT_BOOTSTRAP}/glm_agentx_first_content_capture.py", f"{CLIENT_BOOTSTRAP}/pin_glm_rubin_dataset.py",
            } <= manifest["fileSha256"].keys()):
        raise ValueError("the full prefill comparison requires its sealed output recorder and workload pin")
    if capture_first_content and (not capture_first_token or manifest["firstContentJournal"] != FIRST_CONTENT_DIR or
                                  f"{CLIENT_BOOTSTRAP}/glm_agentx_first_content_capture.py" not in manifest["fileSha256"]):
        raise ValueError("the first-content journal requires its sealed observer and the host first-token trace")
    if (phase_relative or capture_sends or chain is not None) and not {
        f"{CLIENT_BOOTSTRAP}/sitecustomize.py", f"{CLIENT_BOOTSTRAP}/glm_agentx_send_capture.py",
    } <= manifest["fileSha256"].keys():
        raise ValueError("the native client recorder is missing from the packet")
    window_check = {}
    if "profile-window.json" in manifest["fileSha256"]:
        window = json.loads((packet / "profile-window.json").read_bytes())
        window_check["profileWindowBoundsRelativeToMeasuredStartNs"] = check_profile_window(window, delay, duration)
    if has_catalog:
        catalog = json.loads((packet / "kv-reader-symbols.json").read_bytes())
        window_check["attestedKvReaderSymbols"] = len(attested_symbols(
            catalog, manifest["sourceRevision"], baseline["identity"]["container"]["image"]))
    tail = configs["host-trace"]["roles"]["prefill"]["env"]["PYTHONPATH"].partition(":")[2]
    expected = recipes(baseline, PurePosixPath(manifest["mountedPacket"]), delay, duration, tail,
                       observe_transfers=observe_transfers, observe_reader_events=has_catalog or graph_streams,
                       phase_relative=phase_relative, graph_launch_streams=graph_streams, capture_sends=capture_sends,
                       capture_first_token=capture_first_token, capture_first_content=capture_first_content,
                       capture_first_token_chain=chain is not None, matched_sidecars=sidecar_pair is not None,
                       full_prefill_host_capture=full_prefill is not None, arm_time_limit=arm_time_limit,
                       capture_output_parity=capture_output_parity, response_gather=response_gather,
                       rank_timing=rank_timing is not None)
    if configs != expected:
        raise ValueError("a capture phase changed the measured serving or workload configuration")
    counterexample = deepcopy(configs["gpu-profile"])
    counterexample["roles"]["decode"]["env"]["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] = "3.7"
    if counterexample == expected["gpu-profile"]:
        raise ValueError("changed accepted-draft setting was accepted")
    first_token_check = {}
    if capture_first_token:
        from .qualify_glm_first_token_tap import response_gather_fixture, tap_fixture

        overlay = json.loads((packet / "overlay/manifest.json").read_bytes())
        if source is None or overlay.get("firstTokenDependencySha256") != FIRST_TOKEN_DEPENDENCIES:
            raise ValueError("first-token qualification requires the pinned streaming source tree")
        first_token_check = {"firstTokenTracePhase": "host-trace", "firstTokenTapFixture": tap_fixture(packet, source),
                             "firstTokenOverlayManifestSha256": manifest["fileSha256"]["overlay/manifest.json"],
                             "firstTokenDependencySha256": FIRST_TOKEN_DEPENDENCIES,
                             **({"firstContentJournal": FIRST_CONTENT_DIR} if capture_first_content else {})}
        if manifest.get("firstTokenFormatterBoundary") and not first_token_check["firstTokenTapFixture"].get("postYieldFormatterRejected"):
            raise ValueError("the sealed first-token formatter boundaries were not exercised")
        if response_gather:
            first_token_check["responseGatherFixture"] = response_gather_fixture(
                packet, source, require_transfer_queue=transfer_queue, require_selective_flush=selective_flush,
                require_gather_owner=gather_ownership, require_rank_timing=rank_timing is not None)
    template = Path(__file__).with_name("glm_prefill_bootstrap.py").read_text()
    return {"schemaVersion": 1, "kind": "glm-c640-capture-packet-qualification", "archivedConfigSha256": manifest["archivedConfigSha256"],
            "sourceRevision": manifest["sourceRevision"], "archivedRuntimeIdentity": baseline["identity"],
            "phases": manifest["phases"], "allocation": manifest["allocation"],
            **({"armTimeLimit": arm_time_limit} if arm_time_limit is not None else {}),
            "identicalStockControls": configs["stock-before"] == configs["stock-after"],
            "matchedServingAndWorkload": True, "acceptedDraftSettingDriftRejected": True,
            **({"phaseOffsetNs": seconds_ns(delay)} if phase_relative else {}),
            **({"httpCaptureArms": list(PHASES)} if capture_sends else {}),
            **({"outputParityArms": list(PHASES), "workload": WORKLOAD} if capture_output_parity else {}),
            **({"firstTokenChainCapture": chain} if chain is not None else {}),
            **({"fullPrefillHostCapture": check_prefill_host_recorder(packet, configs, joint=joint)}
               if full_prefill is not None else {}),
            "profileDurationSecs": duration, "loader": loader_fixture(template, first_token=capture_first_token),
            **window_check, **first_token_check}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--source", type=Path, help="pinned TensorRT-LLM source tree for first-token replay")
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.packet, args.baseline, source=args.source)))


if __name__ == "__main__":
    main()
