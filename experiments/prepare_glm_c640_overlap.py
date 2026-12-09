"""Prepare an order-balanced serving comparison from the pinned GLM AgentX recipe."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

import yaml

from .glm_agentx_send_capture import JOURNAL_DIR
from .glm_fixed_offers import PLAN_FILE, read_plan
from .prepare_glm_c640_capture import BASELINE_SHA, MODEL_REVISION, PROFILE_ROOT, check_mount, read_baseline, seal
from .stage_glm_peer_overlap import ENABLE, WITNESS_EVERY, stage
from .stage_glm_prefill_trace import REVISION


MODES = {"serial-before": "0", "overlap-first": "1", "overlap-repeat": "1", "serial-after": "0"}
REVERSE_ORDER = ("overlap-first", "serial-before", "serial-after", "overlap-repeat")
SNAPSHOT = f"/hf/hub/models--nvidia--GLM-5.3-NVFP4/snapshots/{MODEL_REVISION}"
ARM_TIME_LIMIT = "02:15:00"
WITNESS_STRIDE = 128
CLIENT_BOOTSTRAP = "client-bootstrap"
CLIENT_STARTUP = f"{CLIENT_BOOTSTRAP}/sitecustomize.py"
SENDS_ENV = "DYNO_LEAN_AGENTX_HTTP_SENDS"
SENDS_DIR = f"/logs/agentic/{JOURNAL_DIR}"
PRECONNECT_ENV = "DYNO_LEAN_AGENTX_PRECONNECT_PATH"
PRECONNECT_PATH = "/health"
REFERENCE_STACK = {"inferencex": "32329f7d7f3d72d0f81adc7f9d1b6c8bf0ef26b6",
                   "srtSlurm": "e2b674a7c3b1b0d01cef607fdeff823a06253b58", "agentxHarness": "1.0.14"}


def prepare(args):
    check_mount(args.mounted_packet)
    plan_path = getattr(args, "offer_plan", None)
    plan = plan_path.read_bytes() if plan_path is not None else None
    preconnect = getattr(args, "preconnect_http", False)
    capture_sends = plan is not None or getattr(args, "capture_sends", False) or preconnect
    if plan is not None:
        read_plan(plan)
    archived = read_baseline(args.baseline)
    common = deepcopy(archived)
    common["model"]["hf_snapshot_path"] = SNAPSHOT
    common.setdefault("slurm", {})["time_limit"] = ARM_TIME_LIMIT
    common.setdefault("container_mounts", {})[str(args.mounted_packet)] = PROFILE_ROOT
    env = common["roles"]["prefill"]["env"]
    env["PYTHONPATH"] = f"{PROFILE_ROOT}/bootstrap" + (f":{args.pythonpath_tail}" if args.pythonpath_tail else "")
    env["DYNO_LEAN_GLM_TRACE_SCOPE"] = "glm-c640-overlap"
    env[WITNESS_EVERY] = str(WITNESS_STRIDE)
    if capture_sends:
        client = common["benchmark"]["env"]
        previous = client.get("PYTHONPATH")
        client["PYTHONPATH"] = f"{PROFILE_ROOT}/{CLIENT_BOOTSTRAP}" + (f":{previous}" if previous else "")
        client[SENDS_ENV] = SENDS_DIR
        if preconnect:
            client[PRECONNECT_ENV] = PRECONNECT_PATH
    configs = {}
    for phase, mode in MODES.items():
        config = deepcopy(common)
        config["roles"]["prefill"]["env"][ENABLE] = mode
        configs[phase] = config

    args.output.mkdir(parents=True, exist_ok=False)
    overlay = stage(args.mover, args.adapter, args.output / "overlay")
    if plan is not None:
        (args.output / PLAN_FILE).write_bytes(plan)
    if capture_sends:
        bootstrap = args.output / CLIENT_BOOTSTRAP
        bootstrap.mkdir()
        recorder = Path(__file__).with_name("glm_agentx_send_capture.py")
        (bootstrap / recorder.name).write_bytes(recorder.read_bytes())
        client_startup = f"""import os

if destination := os.environ.get({SENDS_ENV!r}):
    try:
        from glm_agentx_send_capture import install
        install(destination, os.environ['SLURM_JOB_ID'], os.environ.get({PRECONNECT_ENV!r}))
    except Exception as error:
        raise SystemExit(f'Could not initialize sealed AgentX HTTP capture: {{error}}') from error
"""
        (bootstrap / "sitecustomize.py").write_text(client_startup)
    record = {
        "schemaVersion": 1,
        "kind": "glm-c640-overlap-serving-packet",
        "sourceRevision": REVISION,
        "archivedConfigSha256": BASELINE_SHA,
        "identity": archived["identity"],
        "allocation": {"nodes": 12, "gpus": 48, "concurrency": 640},
        "armTimeLimit": ARM_TIME_LIMIT,
        "referenceWorkloadStack": REFERENCE_STACK,
        "orderedArms": list(configs),
        "chronologicalPasses": {"forward": list(configs), "reverse": list(REVERSE_ORDER)},
        "prefillOverlapModeByArm": MODES,
        "mountedPacket": str(args.mounted_packet),
        "overlaySha256": overlay["overlaySha256"],
        "pairWitnessStride": WITNESS_STRIDE,
        **({"preconnectPath": PRECONNECT_PATH} if preconnect else {}),
        "comparison": {
            "primary": "client p90 time to first token",
            "controls": ["same physical nodes and GPU inventory", "same sealed offers and observed HTTP sends",
                         "same loaded serial and overlap code", "both temporal orders on the same allocation"],
            "servingChecks": ["measured-window candidate engagement", "valid AgentX evaluation", "error and output-quality parity",
                              "inter-token latency and goodput relative to serial variation"],
        },
    }
    return seal(args.output, configs, record)


def check_recipes(packet, baseline_path):
    manifest = json.loads((packet / "packet.json").read_bytes())
    if (manifest["kind"] != "glm-c640-overlap-serving-packet" or manifest["orderedArms"] != list(MODES)
            or manifest["prefillOverlapModeByArm"] != MODES):
        raise ValueError("unexpected c640 comparison or run order")
    expected_passes = {"forward": list(MODES), "reverse": list(REVERSE_ORDER)}
    if manifest.get("chronologicalPasses", expected_passes) != expected_passes:
        raise ValueError("unexpected chronological passes in the c640 comparison")
    for name, digest in manifest["fileSha256"].items():
        if not (packet / name).resolve().is_relative_to(packet.resolve()) or sha256(
                (packet / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"sealed serving input differs: {name}")
    archived = read_baseline(baseline_path)
    common = None
    for phase, expected in MODES.items():
        config = yaml.safe_load((packet / f"{phase}.yaml").read_bytes())
        env = config["roles"]["prefill"]["env"]
        if env.pop(ENABLE) != expected:
            raise ValueError(f"wrong overlap treatment in {phase}")
        if common is not None and common != config:
            raise ValueError("only the prefill overlap flag may differ across arms")
        common = config
    if common["container_mounts"].pop(manifest["mountedPacket"]) != PROFILE_ROOT:
        raise ValueError("unexpected mounted overlay location")
    if "container_mounts" not in archived and not common["container_mounts"]:
        common.pop("container_mounts")
    env = common["roles"]["prefill"]["env"]
    pythonpath = env.pop("PYTHONPATH")
    stride = manifest.get("pairWitnessStride")
    if (stride is not None and stride != WITNESS_STRIDE) or env.pop(WITNESS_EVERY, None) != (
            str(stride) if stride is not None else None):
        raise ValueError("unexpected peer witness sampling policy")
    if (pythonpath.split(":", 1)[0] != f"{PROFILE_ROOT}/bootstrap"
            or env.pop("DYNO_LEAN_GLM_TRACE_SCOPE") != "glm-c640-overlap"):
        raise ValueError("unexpected prefill bootstrap settings")
    if "PYTHONPATH" in archived["roles"]["prefill"]["env"]:
        env["PYTHONPATH"] = archived["roles"]["prefill"]["env"]["PYTHONPATH"]
    if (PLAN_FILE in manifest["fileSha256"] or manifest.get("preconnectPath") is not None) and (
            CLIENT_STARTUP not in manifest["fileSha256"]):
        raise ValueError("fixed offers and HTTP preconnect require benchmark-side send capture")
    if CLIENT_STARTUP in manifest["fileSha256"]:
        client = common["benchmark"]["env"]
        archived_client = archived["benchmark"]["env"]
        previous = archived_client.get("PYTHONPATH")
        expected = f"{PROFILE_ROOT}/{CLIENT_BOOTSTRAP}" + (f":{previous}" if previous else "")
        if client.pop(SENDS_ENV) != SENDS_DIR or client.pop("PYTHONPATH") != expected:
            raise ValueError("unexpected AgentX HTTP capture bootstrap")
        path = manifest.get("preconnectPath")
        if path not in (None, PRECONNECT_PATH) or client.pop(PRECONNECT_ENV, None) != path:
            raise ValueError("unexpected AgentX preconnect settings")
        if "PYTHONPATH" in archived_client:
            client["PYTHONPATH"] = archived_client["PYTHONPATH"]
    if common["model"].pop("hf_snapshot_path") != SNAPSHOT:
        raise ValueError("the model snapshot is not pinned to the archived revision")
    if common["slurm"].pop("time_limit") != ARM_TIME_LIMIT:
        raise ValueError("the arm time limit would differ from the sealed allocation plan")
    if "time_limit" in archived.get("slurm", {}):
        common["slurm"]["time_limit"] = archived["slurm"]["time_limit"]
    if "slurm" not in archived and not common["slurm"]:
        common.pop("slurm")
    if common != archived:
        raise ValueError("serving or workload configuration changed from the archived recipe")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "mover", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mounted-packet", type=PurePosixPath, required=True)
    parser.add_argument("--pythonpath-tail", default="")
    parser.add_argument("--offer-plan", type=Path, help="fixed-arrival offer ledger for a matched-workload claim")
    parser.add_argument("--capture-sends", action="store_true", help="record native HTTP sends without a fixed-plan verdict")
    parser.add_argument("--preconnect-http", action="store_true", help="warm each pooled connection with a readiness GET")
    args = parser.parse_args()
    prepare(args)
    print(json.dumps(check_recipes(args.output, args.baseline), sort_keys=True))


if __name__ == "__main__":
    main()
