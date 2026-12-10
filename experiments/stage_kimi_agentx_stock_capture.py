"""Prepare the pinned Kimi AgentX observer, client bootstrap and sealed profiling window."""

import argparse
from copy import deepcopy
from pathlib import Path, PurePosixPath
import re

from dynosim.capture import json_bytes, sha256
from .check_kimi_agentx_stock_prefill import KIND
from .glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_ENV
from .glm_agentx_send_capture import HARNESS_VERSION, SENDS_DIR, SENDS_ENV
from .kimi_agentx_single_prefill import SCOPE as PREFILL_SCOPE
from .pin_glm_rubin_dataset import WORKLOAD
from .stage_kimi_decode_handoff import stage as stage_decode
from .stage_kimi_prefill_reuse import stage


MODEL = "moonshotai/Kimi-K3.1-Pro"
CONCURRENCY = 56
ARCHIVED_RECIPES = {
    "9fa9f022dd34d1788d0b66f704da18396973c23c1c3199a83acd1df18b593451": ("45687", "1P3D"),
    "847bcf225d561cd2818eff5d4be780b032df4e0b83e51610d5c6444a43e3c896": ("45722", "1P5D"),
}
LYRIS_TEMPLATE_SHA256 = "60cf68f4472649f37c5929120eed5a61866fbd5462d0fb0450180bb918b0c6d9"
PACKET_MOUNT = PurePosixPath("/dyno-lean-kimi-stock")
FRONTEND_TRACE = "/logs/dyno-lean-frontend.jsonl"
ARMS = ("stock-before", "observed", "stock-after")
GPU_INVENTORY_MARKER = "DYNO_LEAN_KIMI_GPU_INVENTORY"
GPU_INVENTORY_COMMAND = (
    f"printf '%s|%s|%s\\n' {GPU_INVENTORY_MARKER} "
    '"${SLURM_JOB_ID:?}" "${SLURMD_NODENAME:-$(hostname -s)}" && '
    "nvidia-smi --query-gpu=name,uuid --format=csv,noheader"
)


def load_recipes(reference, platform, mounted_packet, account, duration_seconds, nodelist, *, store_pressure=False,
                 lookup_service=False, decode_device=False):
    import yaml

    reference_raw, platform_raw = reference.read_bytes(), platform.read_bytes()
    reference_digest = sha256(reference_raw)
    if reference_digest not in ARCHIVED_RECIPES or sha256(platform_raw) != LYRIS_TEMPLATE_SHA256:
        raise ValueError("expected archived job 45687 or 45722 and the reviewed Lyris AgentX template")
    job_id, layout = ARCHIVED_RECIPES[reference_digest]
    mount = PurePosixPath(mounted_packet)
    if not mount.is_absolute() or ":" in mounted_packet or ".." in mount.parts:
        raise ValueError("use the absolute shared path where the launch packet will be mounted")
    if not re.fullmatch(r"[a-z][a-z0-9_]+", account):
        raise ValueError("use an explicit Lyris Slurm account")
    if nodelist and not re.fullmatch(r"[A-Za-z0-9_,\[\]-]+", nodelist):
        raise ValueError("invalid Slurm nodelist")
    stock, template = (yaml.safe_load(raw) for raw in (reference_raw, platform_raw))
    node_count = sum(role["nodes"] for role in stock["roles"].values())
    gpu_count = stock["resources"]["gpus_per_node"] * node_count
    for key in ("path", "container"):
        stock["model"][key] = template["model"][key]
    stock["slurm"].update(account=account, partition="gb300")
    stock["sbatch_directives"].pop("comment")
    stock["sbatch_directives"]["exclude"] = template["sbatch_directives"]["exclude"]
    if nodelist:
        stock["sbatch_directives"]["nodelist"] = nodelist
    stock["telemetry"] = deepcopy(template["telemetry"])
    setup = stock.setdefault("host_setup", {})
    setup.setdefault("commands", []).append(GPU_INVENTORY_COMMAND)
    setup.update(nodes="all", ignore_failure=False)
    stock.pop("post_eval")
    stock["extra_mount"] = [*template["extra_mount"], f"{mount}:{PACKET_MOUNT}"]
    common = stock["benchmark"]["env"]
    common.update(template["benchmark"]["env"])
    client_path = str(PACKET_MOUNT / "client-bootstrap")
    prior = common.get("PYTHONPATH")
    common.update({"DURATION": str(duration_seconds), "TZ": "UTC", SENDS_ENV: SENDS_DIR, OUTPUT_ENV: OUTPUT_DIRECTORY,
                   "PYTHONPATH": f"{client_path}:{prior}" if prior else client_path})
    recipes = {}
    for name in ARMS:
        config = deepcopy(stock)
        config["name"] = f"{account}-dyno-lean.kimi-agentx-{layout.lower()}-c56-{name}"
        config["benchmark"]["env"]["RESULT_FILENAME"] = f"dyno_lean_kimi_{layout.lower()}_{name.replace('-', '_')}"
        if name == "observed":
            config["frontend"]["env"].update({
                "DYN_REQUEST_TRACE_RECORDS": "request_end", "DYN_REQUEST_TRACE_SINKS": "file",
                "DYN_REQUEST_TRACE_FILE_FORMAT": "jsonl", "DYN_REQUEST_TRACE_FILE_PATH": FRONTEND_TRACE,
            })
            env = config["roles"]["prefill"]["env"]
            prefill_path = str(PACKET_MOUNT / "prefill-bootstrap")
            prior = env.get("PYTHONPATH")
            env.update({
                "PYTHONPATH": f"{prefill_path}:{prior}" if prior else prefill_path,
                "DYNO_LEAN_PREFILL_REUSE_SCOPE": PREFILL_SCOPE, "DYNO_LEAN_PREFILL_STAGE_TIMING": "1",
                "DYNO_LEAN_PREFILL_WINDOW": "1", "DYNO_LEAN_PREFILL_STORE_LOAD_TIMING": "1",
                "DYNO_LEAN_KIMI_PREFILL_OVERLAY": str(PACKET_MOUNT / "prefill-overlay"),
            })
            if store_pressure:
                env["DYNO_LEAN_PREFILL_STORE_PRESSURE"] = "1"
            if lookup_service:
                env["DYNO_LEAN_PREFILL_LOOKUP_SERVICE"] = "1"
            if not (store_pressure or lookup_service):
                env.update(DYNO_LEAN_PREFILL_PREFIX_FORWARD="1", DYNO_LEAN_PREFILL_DESTINATION="1")
                decode = config["roles"]["decode"]["env"]
                decode_bootstrap = str(PACKET_MOUNT / "decode-bootstrap")
                prior = decode.get("PYTHONPATH")
                decode.update({"PYTHONPATH": f"{decode_bootstrap}:{prior}" if prior else decode_bootstrap,
                               "DYNO_LEAN_KIMI_DECODE_HANDOFF": "1",
                               "DYNO_LEAN_KIMI_DECODE_OVERLAY": str(PACKET_MOUNT / "decode-overlay")})
                if decode_device:
                    decode["DYNO_LEAN_KIMI_DECODE_DEVICE"] = "1"
        recipes[name] = yaml.safe_dump(config, sort_keys=False, width=200)
    return recipes, {"referenceSlurmJobId": job_id, "layout": layout, "gpuCount": gpu_count, "nodeCount": node_count,
                     "gpusPerNode": stock["resources"]["gpus_per_node"],
                     "armOrder": list(recipes), "referenceRecipeSha256": reference_digest,
                     "platformTemplateSha256": LYRIS_TEMPLATE_SHA256}


def write_bootstrap(path, source_name, startup):
    compile(startup, "sitecustomize.py", "exec")
    path.mkdir()
    script = Path(__file__).with_name(source_name)
    (path / script.name).write_bytes(script.read_bytes())
    (path / "sitecustomize.py").write_text(startup)


def prepare(source, output, duration_seconds, burst_offset_us, launch=None, *, store_pressure=False, lookup_service=False,
            decode_device=False):
    if duration_seconds < 120 or not 0 <= burst_offset_us <= (duration_seconds - 120) * 1_000_000:
        raise ValueError("the profiling phase must contain the full predeclared 120-second burst window")
    standard = not (store_pressure or lookup_service)
    if decode_device and not standard:
        raise ValueError("decode device capture requires the stock handoff observer")
    overlay = stage(source, output / "prefill-overlay", store_load_timing=True, agentx_stock=True,
                    prefix_forward=standard, store_pressure=store_pressure, lookup_service=lookup_service)
    client_startup = f"""import os

if destination := os.environ.get({SENDS_ENV!r}):
    try:
        from glm_agentx_send_capture import install
        install(destination, os.environ["SLURM_JOB_ID"], capture_http=True, capture_attempts=True)
    except Exception as error:
        raise SystemExit(f"Could not initialize the pinned AgentX HTTP observer: {{error}}") from error
if outputs := os.environ.get({OUTPUT_ENV!r}):
    try:
        from pathlib import Path
        from glm_agentx_send_capture import append_journals
        from glm_agentx_first_content_capture import OUTPUT_KIND, install_output_parity
        from pin_glm_rubin_dataset import install_native
        install_native()
        directory = Path(outputs)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        emit, _ = append_journals(os.environ['SLURM_JOB_ID'], directory, kind=OUTPUT_KIND)
        install_output_parity(emit)
    except Exception as error:
        raise SystemExit(f"Could not initialize the pinned AgentX output observer: {{error}}") from error
"""
    write_bootstrap(output / "client-bootstrap", "glm_agentx_send_capture.py", client_startup)
    for script in ("glm_agentx_first_content_capture.py", "pin_glm_rubin_dataset.py"):
        source_script = Path(__file__).with_name(script)
        (output / "client-bootstrap" / script).write_bytes(source_script.read_bytes())
    prefill_startup = """import os

if overlay := os.environ.get("DYNO_LEAN_KIMI_PREFILL_OVERLAY"):
    try:
        from kimi_agentx_prefill_import import install
        install(overlay)
    except Exception as error:
        raise SystemExit(f"Could not initialize the pinned Kimi prefill observer: {error}") from error
"""
    write_bootstrap(output / "prefill-bootstrap", "kimi_agentx_prefill_import.py", prefill_startup)
    decode_startup = """import os

if overlay := os.environ.get("DYNO_LEAN_KIMI_DECODE_OVERLAY"):
    try:
        from kimi_agentx_prefill_import import install_decode
        install_decode(overlay)
    except Exception as error:
        raise SystemExit(f"Could not initialize the pinned Kimi decode observer: {error}") from error
"""
    if standard:
        stage_decode(source, output / "decode-overlay", device_forward=decode_device)
        write_bootstrap(output / "decode-bootstrap", "kimi_agentx_prefill_import.py", decode_startup)
    if launch:
        recipes, reference = launch
        folder = output / "recipes"
        folder.mkdir()
        for name, recipe in recipes.items():
            (folder / f"{name}.yaml").write_text(recipe)
    diagnostics = {key: bool(overlay.get(key)) for key in ("promptEndForward", "promptEndFixedDrafts")}
    diagnostics.update(decodeHandoff=standard, decodeCapacity=standard, decodeCapacityCoverage=standard)
    if standard:
        diagnostics["decodeBeforeReport"] = True
        diagnostics["decodeRankClockAnchors"] = True
    if decode_device:
        diagnostics["decodeDeviceForward"] = True
    if store_pressure:
        diagnostics["storePressure"] = True
    if lookup_service:
        diagnostics["lookupService"] = True
        diagnostics["lookupCapacity"] = True
    plan = json_bytes({"schemaVersion": 1, "kind": KIND, "model": MODEL, "concurrency": CONCURRENCY,
                       "durationSeconds": duration_seconds, "burstOffsetNs": burst_offset_us * 1000,
                       **diagnostics, "outputParity": True})
    (output / "window-plan.json").write_bytes(plan)
    files = {path.relative_to(output).as_posix(): sha256(path.read_bytes())
             for path in sorted(output.rglob("*")) if path.is_file()}
    manifest = {"schemaVersion": 1, "kind": KIND + "-capture-packet", "engineRevision": overlay["engineRevision"],
                "clientVersion": HARNESS_VERSION, "prefixReplayDecision": overlay["prefixReplayDecision"],
                **{key: bool(overlay.get(key)) for key in ("prefixForward", "prefixDestination", "prefixCausalReports")},
                **diagnostics,
                "outputParityJournal": OUTPUT_DIRECTORY, "workload": WORKLOAD,
                "windowPlanSha256": sha256(plan), "filesSha256": files}
    if launch:
        manifest.update(reference)
    (output / "capture-manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration-seconds", type=int, default=3600)
    parser.add_argument("--burst-offset-us", type=int, default=0)
    parser.add_argument("--reference-config", type=Path, help="the submitted 1P3D job 45687 or 1P5D job 45722 config.yaml")
    parser.add_argument("--lyris-template", type=Path, help="the validated AX-K31-TOKFIX armA.yaml")
    parser.add_argument("--mounted-packet", help="the absolute Lyris path that will hold the prepared packet")
    parser.add_argument("--account", help="the selected Lyris Slurm account")
    parser.add_argument("--nodelist", help="optional common Slurm nodelist for all three arms")
    parser.add_argument("--store-pressure", action="store_true", help="use prefill store pressure in the observed arm")
    parser.add_argument("--lookup-service", action="store_true", help="use Mooncake lookup timing in the observed arm")
    parser.add_argument("--decode-device", action="store_true", help="record CUDA stream bounds in the observed decode arm")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output directory")
    platform = (args.reference_config, args.lyris_template, args.mounted_packet, args.account)
    if (any(platform) or args.nodelist) and not all(platform):
        parser.error("recipe generation requires --reference-config, --lyris-template, --mounted-packet, and --account")
    launch = (load_recipes(*platform, args.duration_seconds, args.nodelist, store_pressure=args.store_pressure,
                           lookup_service=args.lookup_service, decode_device=args.decode_device)
              if all(platform) else None)
    result = prepare(args.source, args.output, args.duration_seconds, args.burst_offset_us, launch,
                     store_pressure=args.store_pressure, lookup_service=args.lookup_service, decode_device=args.decode_device)
    print(result["windowPlanSha256"])


if __name__ == "__main__":
    main()
