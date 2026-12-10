"""Check matched archived recipes and prefill overlay activation before cluster submission."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .audit_kimi_agentx_frontend import frontend_rows
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_ENV
from .glm_agentx_send_capture import HARNESS_VERSION, SENDS_DIR, SENDS_ENV
from .kimi_agentx_prefill_import import (
    BLOCK_POOL, CONNECTOR_OUTPUT, DECODE_ORIGINALS, ENGINE_REVISION, KV_CACHE_MANAGER, MODEL_RUNNER, ORIGINALS, STORE_DATA,
    STORE_SCHEDULER,
)
from .kimi_agentx_single_prefill import layout_from_worker_log
from .pin_glm_rubin_dataset import WORKLOAD
from .stage_kimi_agentx_stock_capture import (
    ARCHIVED_RECIPES, ARMS, CONCURRENCY, FRONTEND_TRACE, GPU_INVENTORY_COMMAND, GPU_INVENTORY_MARKER, PACKET_MOUNT, PREFILL_SCOPE,
)


PREFILL_ENV = {
    "PYTHONPATH": str(PACKET_MOUNT / "prefill-bootstrap"),
    "DYNO_LEAN_PREFILL_REUSE_SCOPE": PREFILL_SCOPE,
    "DYNO_LEAN_PREFILL_STAGE_TIMING": "1",
    "DYNO_LEAN_PREFILL_WINDOW": "1",
    "DYNO_LEAN_PREFILL_STORE_LOAD_TIMING": "1",
    "DYNO_LEAN_KIMI_PREFILL_OVERLAY": str(PACKET_MOUNT / "prefill-overlay"),
}
FRONTEND_ENV = {
    "DYN_REQUEST_TRACE_RECORDS": "request_end", "DYN_REQUEST_TRACE_SINKS": "file",
    "DYN_REQUEST_TRACE_FILE_FORMAT": "jsonl", "DYN_REQUEST_TRACE_FILE_PATH": FRONTEND_TRACE,
}
DECODE_ENV = {"DYNO_LEAN_KIMI_DECODE_HANDOFF": "1", "DYNO_LEAN_KIMI_DECODE_OVERLAY": str(PACKET_MOUNT / "decode-overlay")}
SRT_REVISION = "2d9079c678e059c41d9186bbb7b14a16c414b8bc"
RESULTS = Path(__file__).with_name("results")
LOADER_TEST = """
from importlib.util import find_spec
from pathlib import Path
import os
import sys

import vllm.v1.dyno_lean_prefill_reuse_shadow as shadow
assert shadow.SCOPE == "fixture-prefill"
package_root = Path(os.environ["DYNO_LEAN_FIXTURE_PACKAGES"])
overlay = Path(os.environ["DYNO_LEAN_KIMI_PREFILL_OVERLAY"])
assert str(overlay) in shadow.__file__

files = [
    ("vllm/v1/core/sched/scheduler.py", b"prefill_result"),
    ("vllm/v1/request.py", b"dyno_lean_prefill_reuse_shadow"),
    ("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py", b"store_load_returned"),
]
if os.environ.get("DYNO_LEAN_FIXTURE_PREFIX_FORWARD") == "1":
    files.append(("vllm/v1/worker/gpu/model_runner.py", b"prefill_shadow.prefix_forward_region"))
if os.environ.get("DYNO_LEAN_FIXTURE_PREFIX_DESTINATION") == "1":
    files.append(("vllm/v1/core/block_pool.py", b"prefill_shadow.allocation_released"))
if os.environ.get("DYNO_LEAN_FIXTURE_PREFIX_CAUSAL") == "1":
    files.append(("vllm/distributed/kv_transfer/kv_connector/utils.py", b"prefill_shadow.observe_mooncake_report"))
    files.append(("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/data.py", b"dyno_lean_store_acknowledgements"))
if os.environ.get("DYNO_LEAN_FIXTURE_STORE_PRESSURE") == "1":
    files.append(("vllm/v1/core/kv_cache_manager.py", b"prefill_shadow.store_allocation_denied"))
    files.append(("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py", b"prefill_shadow.store_save_retired"))
if os.environ.get("DYNO_LEAN_FIXTURE_LOOKUP_SERVICE") == "1":
    files.append(("vllm/v1/core/sched/scheduler.py", b"dyno_lean_prefill_reuse_shadow.lookup_capacity"))
    files.append(("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py", b"prefill_shadow.lookup_pending"))
    files.append(("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/scheduler.py", b"observer_request=request"))
for file, symbol in files:
    module = ".".join(Path(file).with_suffix("").parts)
    spec = find_spec(module)
    assert Path(spec.origin) == package_root / file
    code = spec.loader.get_code(module)
    assert code.co_filename == str(overlay / file)
    assert symbol in (overlay / file).read_bytes()
    assert symbol not in (package_root / file).read_bytes()
    assert module not in sys.modules
"""


def verify_recipes(packet, manifest, reference):
    import yaml

    if manifest["armOrder"] != list(ARMS) or manifest["engineRevision"] != ENGINE_REVISION:
        raise ValueError("the packet is not the pinned AgentX stock bracket")
    reference_raw = reference.read_bytes()
    digest = sha256(reference_raw)
    if (digest != manifest["referenceRecipeSha256"]
            or ARCHIVED_RECIPES.get(digest) != (manifest["referenceSlurmJobId"], manifest["layout"])):
        raise ValueError("archived recipe differs from the packet reference")
    original = yaml.safe_load(reference_raw)
    recipes = {arm: yaml.safe_load((packet / "recipes" / f"{arm}.yaml").read_text()) for arm in ARMS}
    for name, recipe in recipes.items():
        if (recipe["benchmark"]["concurrencies"] != [CONCURRENCY] or recipe["resources"] != original["resources"]
                or recipe["engine"] != original["engine"] or recipe["identity"] != original["identity"]
                or recipe["dynamo"] != original["dynamo"] or recipe["services"] != original["services"]):
            raise ValueError(f"{name} changed the archived topology, model identity or connectors")
        if (recipe["benchmark"]["env"][SENDS_ENV] != SENDS_DIR or recipe["benchmark"]["env"]["TZ"] != "UTC"
                or "DYNO_LEAN_KIMI_PREFILL_OVERLAY" in recipe["roles"]["decode"]["env"]):
            raise ValueError(f"{name} has invalid benchmark or decode instrumentation")
        if recipe["benchmark"]["env"].get(OUTPUT_ENV) != manifest.get("outputParityJournal"):
            raise ValueError(f"{name} differs from the sealed completion capture setting")
        if manifest.get("outputParityJournal") and (GPU_INVENTORY_COMMAND not in recipe["host_setup"]["commands"]
                or recipe["host_setup"]["nodes"] != "all" or recipe["host_setup"]["ignore_failure"]):
            raise ValueError(f"{name} does not capture a GPU inventory before starting the benchmark")
        benchmark, archived = recipe["benchmark"], original["benchmark"]
        if (any(benchmark[key] != value for key, value in archived.items() if key != "env")
                or any(benchmark["env"].get(key) != value for key, value in archived["env"].items()
                       if key != "ENABLE_AGENTX_POWER")
                or benchmark["env"].get("ENABLE_AGENTX_POWER") != "0"):
            raise ValueError(f"{name} changed an archived benchmark setting beyond power collection")
    aligned = deepcopy(recipes)
    observed = aligned["observed"]
    prefill_env = {**PREFILL_ENV}
    if manifest.get("prefixForward"):
        prefill_env["DYNO_LEAN_PREFILL_PREFIX_FORWARD"] = "1"
    if manifest.get("prefixDestination"):
        prefill_env["DYNO_LEAN_PREFILL_DESTINATION"] = "1"
    if manifest.get("storePressure"):
        prefill_env["DYNO_LEAN_PREFILL_STORE_PRESSURE"] = "1"
    if manifest.get("lookupService"):
        prefill_env["DYNO_LEAN_PREFILL_LOOKUP_SERVICE"] = "1"
    if manifest.get("decodeHandoff"):
        actual = observed["roles"]["decode"]["env"]
        baseline = original["roles"]["decode"]["env"].get("PYTHONPATH")
        bootstrap = str(PACKET_MOUNT / "decode-bootstrap")
        if actual.pop("PYTHONPATH") != (f"{bootstrap}:{baseline}" if baseline else bootstrap):
            raise ValueError("unexpected decode bootstrap")
        if baseline is not None:
            actual["PYTHONPATH"] = baseline
        decode_env = dict(DECODE_ENV)
        if manifest.get("decodeDeviceForward"):
            decode_env["DYNO_LEAN_KIMI_DECODE_DEVICE"] = "1"
        for key, expected in decode_env.items():
            if actual.pop(key) != expected:
                raise ValueError(f"unexpected decode observer setting {key}")
    for actual, expected in ((observed["roles"]["prefill"]["env"], prefill_env),
                             (observed["frontend"]["env"], FRONTEND_ENV)):
        for key, value in expected.items():
            if actual.pop(key) != value:
                raise ValueError(f"unexpected observed-only setting {key}")
    for recipe in aligned.values():
        recipe.pop("name")
        recipe["benchmark"]["env"].pop("RESULT_FILENAME")
        if recipe["roles"] != original["roles"] or recipe["frontend"] != original["frontend"]:
            raise ValueError("a launch arm changed an engine or frontend setting beyond the observer")
    if not aligned[ARMS[0]] == aligned[ARMS[1]] == aligned[ARMS[2]]:
        raise ValueError("stock and observed recipes have a setting that could confound the comparison")
    return {role: {key: value for key, value in item.items() if key in ("nodes", "workers", "gpus")}
            for role, item in original["roles"].items()}


def verify_loader(packet, engine, prefix_forward, prefix_destination, prefix_causal, store_pressure=False, lookup_service=False):
    originals = ORIGINALS | {MODEL_RUNNER} if prefix_forward else ORIGINALS
    if prefix_destination:
        originals = originals | {BLOCK_POOL, KV_CACHE_MANAGER}
    if prefix_causal:
        originals = originals | {CONNECTOR_OUTPUT, STORE_DATA}
    if store_pressure:
        originals |= {KV_CACHE_MANAGER, STORE_SCHEDULER}
    if lookup_service:
        originals |= {STORE_SCHEDULER}
    with TemporaryDirectory(prefix="kimi-agentx-import-") as directory:
        packages = Path(directory)
        for filename in originals:
            path = packages / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            for parent in path.parents:
                if parent == packages:
                    break
                (parent / "__init__.py").touch()
            path.write_bytes((engine / filename).read_bytes())
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(packet / "prefill-bootstrap"), directory)),
               "DYNO_LEAN_KIMI_PREFILL_OVERLAY": str(packet / "prefill-overlay"),
               "DYNO_LEAN_PREFILL_REUSE_SCOPE": "fixture-prefill", "DYNO_LEAN_FIXTURE_PACKAGES": directory,
               "DYNO_LEAN_FIXTURE_PREFIX_FORWARD": str(int(prefix_forward)),
               "DYNO_LEAN_FIXTURE_PREFIX_DESTINATION": str(int(prefix_destination)),
               "DYNO_LEAN_FIXTURE_PREFIX_CAUSAL": str(int(prefix_causal)),
               "DYNO_LEAN_FIXTURE_STORE_PRESSURE": str(int(store_pressure)),
               "DYNO_LEAN_FIXTURE_LOOKUP_SERVICE": str(int(lookup_service))}
        proc = subprocess.run([sys.executable, "-B", "-c", LOADER_TEST], env=env,
                              capture_output=True, text=True, timeout=10)
        if proc.returncode:
            raise ValueError(proc.stderr)
        if any((packages / name).read_bytes() != (engine / name).read_bytes() for name in originals):
            raise ValueError("prefill loader mutated the installed package")
        damaged = packages / (STORE_SCHEDULER if lookup_service else KV_CACHE_MANAGER if store_pressure else "vllm/v1/request.py")
        damaged.write_bytes(damaged.read_bytes() + b"\n")
        failed = subprocess.run([sys.executable, "-B", "-c", "print('unexpected-startup')"], env=env,
                                capture_output=True, text=True, timeout=10)
        if (not failed.returncode or "installed vLLM file differs from the pinned image" not in failed.stderr
                or failed.stdout):
            raise ValueError("a different vLLM build did not stop before executing the prefill process")


def verify_decode_loader(packet, source, device_forward=False):
    command = """
from importlib.util import find_spec
from pathlib import Path
import os
probe = find_spec('vllm.v1.dyno_lean_kimi_decode_handoff')
assert probe.origin.startswith(os.environ['DYNO_LEAN_KIMI_DECODE_OVERLAY'])
worker = 'vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker'
assert 'decode-overlay' in find_spec(worker).loader.get_code(worker).co_filename
if os.environ.get('DYNO_LEAN_KIMI_DECODE_DEVICE') == '1':
    runner = 'vllm.v1.worker.gpu.model_runner'
    assert 'decode-overlay' in find_spec(runner).loader.get_code(runner).co_filename
    assert 'decode-overlay' in find_spec('vllm.v1.vllm_ranked_forward_events').origin
"""
    originals = DECODE_ORIGINALS | {MODEL_RUNNER} if device_forward else DECODE_ORIGINALS
    with TemporaryDirectory(prefix="kimi-decode-import-") as directory:
        packages = Path(directory)
        for name in originals:
            path = packages / name
            path.parent.mkdir(parents=True, exist_ok=True)
            for parent in path.relative_to(packages).parents:
                if parent != Path("."):
                    (packages / parent / "__init__.py").touch()
            path.write_bytes((source / name).read_bytes())
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(packet / "decode-bootstrap"), directory)),
               "DYNO_LEAN_KIMI_DECODE_OVERLAY": str(packet / "decode-overlay"),
               "DYNO_LEAN_KIMI_DECODE_DEVICE": "1" if device_forward else "0"}
        result = subprocess.run([sys.executable, "-B", "-c", command], env=env, capture_output=True, text=True, timeout=10)
        if result.returncode:
            raise ValueError(result.stderr)
        if any((packages / name).read_bytes() != (source / name).read_bytes() for name in originals):
            raise ValueError("decode observer mutated the installed package")
        drift = packages / (MODEL_RUNNER if device_forward else "vllm/v1/request.py")
        drift.write_bytes(drift.read_bytes() + b"\n")
        result = subprocess.run([sys.executable, "-B", "-c", "print('unexpected-startup')"], env=env,
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0 or "installed vLLM file differs from the pinned image" not in result.stderr or result.stdout:
            raise ValueError("a different vLLM build did not stop before starting decode observation")


def verify_dry_run(packet, directory, nodes, prefix_forward, prefix_destination, decode_handoff, output_parity,
                   store_pressure=False, lookup_service=False, decode_device=False):
    for arm in ARMS:
        output = (directory / f"pinned-{arm}.txt").read_text()
        recipe = (packet / "recipes" / f"{arm}.yaml").read_text()
        name_line = next(line for line in recipe.splitlines() if line.startswith("name: "))
        flags = {line.split("#SBATCH ", 1)[1].split("│", 1)[0].strip()
                 for line in output.splitlines() if "#SBATCH " in line}
        expected = {f"--nodes={nodes}", f"--segment={nodes}", "--partition=gb300", "--exclusive"}
        if (name_line.removeprefix("name: ") not in output or "DRY-RUN (orchestrator mode)" not in output
                or not expected.issubset(flags)
                or "#SBATCH --gpus-per-node" in output or str(PACKET_MOUNT) not in output
                or ("DYNO_LEAN_PREFILL_PREFIX_FORWARD" in output) != (prefix_forward and arm == "observed")
                or ("DYNO_LEAN_PREFILL_DESTINATION" in output) != (prefix_destination and arm == "observed")
                or ("DYNO_LEAN_PREFILL_STORE_PRESSURE" in output) != (store_pressure and arm == "observed")
                or ("DYNO_LEAN_PREFILL_LOOKUP_SERVICE" in output) != (lookup_service and arm == "observed")
                or ("DYNO_LEAN_KIMI_DECODE_" in output) != (decode_handoff and arm == "observed")
                or ("DYNO_LEAN_KIMI_DECODE_DEVICE" in output) != (decode_device and arm == "observed")
                or (OUTPUT_ENV in output) != output_parity
                or (GPU_INVENTORY_MARKER in output) != output_parity
                or ("DYNO_LEAN_KIMI_PREFILL_" in output) != (arm == "observed")):
            raise ValueError(f"offline rendered Slurm request differs from the qualified {arm} recipe")


def qualify(packet, engine, reference, worker_log, frontend_log, dry_run_dir):
    raw_manifest = (packet / "capture-manifest.json").read_bytes()
    manifest = json.loads(raw_manifest)
    for name, digest in manifest["filesSha256"].items():
        if sha256((packet / name).read_bytes()) != digest:
            raise ValueError(f"sealed packet file has changed: {name}")
    roles = verify_recipes(packet, manifest, reference)
    nodes = sum(role["nodes"] for role in roles.values())
    if manifest["gpuCount"] != 4 * nodes:
        raise ValueError("manifest GPU count differs from the four-GPU GB300 nodes")
    scheduler = packet / "prefill-overlay/vllm/v1/core/sched/scheduler.py"
    has_prefix_replay = scheduler.read_bytes().count(b"dyno_lean_prefill_reuse_shadow.prefix_replay_decision(") == 2
    if bool(manifest.get("prefixReplayDecision")) != has_prefix_replay:
        raise ValueError("staged scheduler does not match the manifest's prefix replay setting")
    prefix_forward = bool(manifest.get("prefixForward"))
    prefix_destination = bool(manifest.get("prefixDestination"))
    prefix_causal = bool(manifest.get("prefixCausalReports"))
    prompt_end = bool(manifest.get("promptEndForward"))
    plan = json.loads((packet / "window-plan.json").read_bytes())
    output_parity = manifest.get("outputParityJournal") == OUTPUT_DIRECTORY
    if output_parity != bool(plan.get("outputParity")) or (output_parity and (
            manifest.get("workload") != WORKLOAD or manifest.get("nodeCount") != nodes or manifest.get("gpusPerNode") != 4)):
        raise ValueError("the output parity observer or corpus differs from the sealed plan")
    probe = packet / "prefill-overlay/vllm/v1/dyno_lean_prefill_reuse_shadow.py"
    if prompt_end != bool(plan.get("promptEndForward")) or (prompt_end and (
            not prefix_forward or b"DYNO_LEAN_PREFILL_PROMPT_END_FORWARD " not in probe.read_bytes())):
        raise ValueError("the staged observer does not match the plan's prompt-end evidence setting")
    fixed_drafts = bool(manifest.get("promptEndFixedDrafts"))
    if fixed_drafts != bool(plan.get("promptEndFixedDrafts")) or (fixed_drafts and (
            not prompt_end or b"def placeholder_count(" not in probe.read_bytes())):
        raise ValueError("the staged observer does not match the plan's placeholder evidence setting")
    decode_handoff = bool(manifest.get("decodeHandoff"))
    if decode_handoff != bool(plan.get("decodeHandoff")):
        raise ValueError("decode observer differs from the sealed plan")
    decode_capacity = bool(manifest.get("decodeCapacity"))
    if decode_capacity != bool(plan.get("decodeCapacity")) or (decode_capacity and not decode_handoff):
        raise ValueError("decode capacity observer differs from the sealed plan")
    if decode_capacity:
        decode_scheduler = packet / "decode-overlay/vllm/v1/core/sched/scheduler.py"
        source_bytes = decode_scheduler.read_bytes()
        if not all(hook in source_bytes for hook in (b"handoff.open_turn(self)", b"handoff.close_turn(self,")):
            raise ValueError("the staged decode scheduler lacks its stock capacity hooks")
    capacity_coverage = bool(manifest.get("decodeCapacityCoverage"))
    if capacity_coverage != bool(plan.get("decodeCapacityCoverage")) or (capacity_coverage and not decode_capacity):
        raise ValueError("decode readiness coverage differs from the sealed plan")
    if capacity_coverage:
        observer = packet / "decode-overlay/vllm/v1/dyno_lean_kimi_decode_handoff.py"
        if b'"firstObservedTurnSeq"' not in observer.read_bytes():
            raise ValueError("the staged decode observer cannot check the first turn after readiness")
    before_report = bool(manifest.get("decodeBeforeReport"))
    if before_report != bool(plan.get("decodeBeforeReport")) or (before_report and not capacity_coverage):
        raise ValueError("decode capture before the report differs from the sealed plan")
    if before_report and b'"firstPendingTurnSeq"' not in observer.read_bytes():
        raise ValueError("the staged decode observer cannot check turns before the report")
    rank_anchors = bool(manifest.get("decodeRankClockAnchors"))
    if rank_anchors != bool(plan.get("decodeRankClockAnchors")) or (rank_anchors and not before_report):
        raise ValueError("decode rank-clock evidence differs from the sealed plan")
    if rank_anchors and b'"reportExpectedRanks"' not in observer.read_bytes():
        raise ValueError("the staged observer cannot verify the aggregation behind rank-clock references")
    decode_device = bool(manifest.get("decodeDeviceForward"))
    if decode_device != bool(plan.get("decodeDeviceForward")) or (decode_device and not decode_handoff):
        raise ValueError("decode device observation differs from the sealed plan")
    store_pressure = bool(manifest.get("storePressure"))
    lookup_service = bool(manifest.get("lookupService"))
    lookup_capacity = bool(manifest.get("lookupCapacity"))
    if (store_pressure != bool(plan.get("storePressure")) or lookup_service != bool(plan.get("lookupService"))
            or lookup_capacity != bool(plan.get("lookupCapacity")) or lookup_capacity != lookup_service
            or (store_pressure or lookup_service) and (decode_handoff or prefix_forward)):
        raise ValueError("prefill diagnostics must use the isolated observer sealed in the plan")
    verify_loader(packet, engine, prefix_forward, prefix_destination, prefix_causal, store_pressure, lookup_service)
    if decode_handoff:
        verify_decode_loader(packet, engine, decode_device)
    verify_dry_run(packet, dry_run_dir, nodes, prefix_forward, prefix_destination, decode_handoff, output_parity,
                   store_pressure, lookup_service, decode_device)
    raw_worker = worker_log.read_bytes()
    archive_rows = json.loads((RESULTS / "kimi-agentx-archived-frontend-timing.json").read_bytes())["points"]
    worker_rows = json.loads((RESULTS / "kimi-agentx-worker-prefill-otel.json").read_bytes())["points"]
    job_id = manifest["referenceSlurmJobId"]
    archive, = (row for row in archive_rows if row["slurmJobId"] == job_id)
    worker_point, = (row for row in worker_rows if row["slurmJobId"] == job_id)
    if ((sha256(frontend_log.read_bytes()), sha256(raw_worker)) !=
            (archive["sources"]["frontendLogSha256"], worker_point["prefillRegistrationSha256"])):
        raise ValueError("worker or frontend log is from a different archived serving point")
    (worker, rank), = layout_from_worker_log(raw_worker).values()
    completions = [event for events in frontend_rows(frontend_log).values() for event in events if event.kind == "completed"]
    if (len(completions) != archive["matchedFrontendOffers"]
            or any(event.fields.get("prefill_worker_id") != str(worker) for event in completions) or rank != 0):
        raise ValueError("the archived frontend prefill worker disagrees with independent discovery evidence")
    try:
        layout_from_worker_log(raw_worker.replace(b"data_parallel_size=1", b"data_parallel_size=2"))
    except ValueError:
        pass
    else:
        raise ValueError("a multi-DP log qualified for a single implied rank")
    return {
        "schemaVersion": 1, "kind": "kimi-agentx-lyris-stock-launch-fixture",
        "scope": f"Archived {manifest['layout']} recipe validation and CPU import against pinned engine source files",
        "referenceSlurmJobId": job_id, "layout": manifest["layout"], "engineRevision": ENGINE_REVISION,
        "clientVersion": HARNESS_VERSION, "windowPlanSha256": manifest["windowPlanSha256"],
        "captureManifestSha256": sha256(raw_manifest),
        "armOrder": list(ARMS), "roles": roles, "slurmNodes": nodes,
        "allocatedGpus": 4 * nodes,
        "localSlurmDryRunPassed": True, "localSlurmRendererRevision": SRT_REVISION,
        "archiveSettingsPreserved": True, "onlyTracedArmInstrumentsPrefill": True,
        "powerCollectionEnabled": False,
        "prefixReplayDecision": has_prefix_replay,
        "prefixForward": prefix_forward,
        "prefixDestination": prefix_destination,
        "prefixCausalReports": prefix_causal,
        "storePressure": store_pressure,
        "lookupService": lookup_service,
        "lookupCapacity": lookup_capacity,
        "promptEndForward": prompt_end,
        "promptEndFixedDrafts": fixed_drafts,
        "decodeHandoff": decode_handoff,
        "decodeCapacity": decode_capacity,
        "decodeCapacityCoverage": capacity_coverage,
        "decodeBeforeReport": before_report,
        "decodeRankClockAnchors": rank_anchors,
        **({"decodeDeviceForward": True} if decode_device else {}),
        "outputParityEnabledInAllArms": output_parity,
        "installedFilesUnchanged": True, "installedSourceDriftRejected": True,
        "archivedFrontendCompletionsJoinedToOneWorker": len(completions), "multiDpLogRejected": True,
        "workerRegistrationLogSha256": sha256(raw_worker),
        "recipesSha256": {arm: manifest["filesSha256"][f"recipes/{arm}.yaml"] for arm in ARMS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "engine", "reference", "worker_log", "frontend_log", "dry_run_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = qualify(args.packet.resolve(), args.engine, args.reference, args.worker_log, args.frontend_log,
                     args.dry_run_dir)
    args.output.write_bytes(json_bytes(result))
