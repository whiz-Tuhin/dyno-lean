"""Check matched 1P3D recipes and prefill overlay activation before cluster submission."""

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
from .glm_agentx_send_capture import HARNESS_VERSION, SENDS_DIR, SENDS_ENV
from .kimi_agentx_prefill_import import ENGINE_REVISION, ORIGINALS
from .kimi_agentx_single_prefill import layout_from_worker_log
from .stage_kimi_agentx_stock_capture import ARMS, CONCURRENCY, FRONTEND_TRACE, PACKET_MOUNT, PREFILL_SCOPE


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
SRT_REVISION = "2d9079c678e059c41d9186bbb7b14a16c414b8bc"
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

for file, symbol in (
    ("vllm/v1/core/sched/scheduler.py", b"prefill_result"),
    ("vllm/v1/request.py", b"dyno_lean_prefill_reuse_shadow"),
    ("vllm/distributed/kv_transfer/kv_connector/v1/mooncake_store/worker.py", b"store_load_returned"),
):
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
    if sha256(reference_raw) != manifest["referenceRecipeSha256"]:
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
    aligned = deepcopy(recipes)
    observed = aligned["observed"]
    for actual, expected in ((observed["roles"]["prefill"]["env"], PREFILL_ENV),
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


def verify_loader(packet, engine):
    with TemporaryDirectory(prefix="kimi-agentx-import-") as directory:
        packages = Path(directory)
        for filename in ORIGINALS:
            path = packages / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            for parent in path.parents:
                if parent == packages:
                    break
                (parent / "__init__.py").touch()
            path.write_bytes((engine / filename).read_bytes())
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(packet / "prefill-bootstrap"), directory)),
               "DYNO_LEAN_KIMI_PREFILL_OVERLAY": str(packet / "prefill-overlay"),
               "DYNO_LEAN_PREFILL_REUSE_SCOPE": "fixture-prefill", "DYNO_LEAN_FIXTURE_PACKAGES": directory}
        proc = subprocess.run([sys.executable, "-B", "-c", LOADER_TEST], env=env,
                              capture_output=True, text=True, timeout=10)
        if proc.returncode:
            raise ValueError(proc.stderr)
        if any((packages / name).read_bytes() != (engine / name).read_bytes() for name in ORIGINALS):
            raise ValueError("prefill loader mutated the installed package")
        damaged = packages / "vllm/v1/request.py"
        damaged.write_bytes(damaged.read_bytes() + b"\n")
        failed = subprocess.run([sys.executable, "-B", "-c", "print('unexpected-startup')"], env=env,
                                capture_output=True, text=True, timeout=10)
        if (not failed.returncode or "installed vLLM file differs from the pinned image" not in failed.stderr
                or failed.stdout):
            raise ValueError("a different vLLM build did not stop before executing the prefill process")


def verify_dry_run(packet, directory):
    for arm in ARMS:
        output = (directory / f"pinned-{arm}.txt").read_text()
        recipe = (packet / "recipes" / f"{arm}.yaml").read_text()
        name_line = next(line for line in recipe.splitlines() if line.startswith("name: "))
        if (name_line.removeprefix("name: ") not in output or "DRY-RUN (orchestrator mode)" not in output
                or not all(flag in output for flag in ("#SBATCH --nodes=8", "#SBATCH --segment=8", "#SBATCH --partition=gb300"))
                or "#SBATCH --gpus-per-node" in output or str(PACKET_MOUNT) not in output
                or ("DYNO_LEAN_KIMI_PREFILL_" in output) != (arm == "observed")):
            raise ValueError(f"offline rendered Slurm request differs from the qualified {arm} recipe")


def qualify(packet, engine, reference, worker_log, frontend_log, dry_run_dir):
    manifest = json.loads((packet / "capture-manifest.json").read_bytes())
    for name, digest in manifest["filesSha256"].items():
        if sha256((packet / name).read_bytes()) != digest:
            raise ValueError(f"sealed packet file has changed: {name}")
    roles = verify_recipes(packet, manifest, reference)
    verify_loader(packet, engine)
    verify_dry_run(packet, dry_run_dir)
    raw_worker = worker_log.read_bytes()
    (worker, rank), = layout_from_worker_log(raw_worker).values()
    completions = [event for events in frontend_rows(frontend_log).values() for event in events if event.kind == "completed"]
    if not completions or any(event.fields.get("prefill_worker_id") != str(worker) for event in completions) or rank != 0:
        raise ValueError("the archived frontend prefill worker disagrees with independent discovery evidence")
    try:
        layout_from_worker_log(raw_worker.replace(b"data_parallel_size=1", b"data_parallel_size=2"))
    except ValueError:
        pass
    else:
        raise ValueError("a multi-DP log qualified for a single implied rank")
    return {
        "schemaVersion": 1, "kind": "kimi-agentx-lyris-stock-launch-fixture",
        "scope": "Archived 1P3D recipe validation and CPU import against pinned engine source files",
        "referenceSlurmJobId": manifest["referenceSlurmJobId"], "engineRevision": ENGINE_REVISION,
        "clientVersion": HARNESS_VERSION, "windowPlanSha256": manifest["windowPlanSha256"],
        "armOrder": list(ARMS), "roles": roles, "slurmNodes": sum(role["nodes"] for role in roles.values()),
        "allocatedGpus": 4 * sum(role["nodes"] for role in roles.values()),
        "localSlurmDryRunPassed": True, "localSlurmRendererRevision": SRT_REVISION,
        "archiveSettingsPreserved": True, "onlyTracedArmInstrumentsPrefill": True,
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
