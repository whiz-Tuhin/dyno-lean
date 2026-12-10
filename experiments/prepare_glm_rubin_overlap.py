"""Seal the native TRT-LLM GLM-5.3 Rubin AgentX c504 overlap comparison."""

import argparse
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

import yaml

from .glm_agentx_send_capture import JOURNAL_DIR, SENDS_ENV
from .pin_glm_rubin_dataset import WORKLOAD
from .prepare_glm_c640_capture import PROFILE_ROOT, check_mount, seal
from .prepare_glm_c640_overlap import MODES, REVERSE_ORDER, WITNESS_STRIDE
from .stage_glm_peer_overlap import ENABLE, WITNESS_EVERY, stage


CAMPAIGN_REVISION = "08591b61a59d3ffc4bd8fcd19da9bfe95c8ab737"
SRT_REVISION = "d02c43a305981443ec612fe968b1693bb831d05d"
ENGINE_REVISION = "e3962ebb5f04581625570c6ded90dace3485919a"
CLIENT_REVISION = "b7b16cf851885567988a643282266bce74e34437"
PACKET_KIND = "glm-rubin-c504-overlap-serving-packet"
TRACE_SCOPE = "glm-rubin-c504-overlap"
RECIPE_SHA = "063986304ff5cc8d9aeadc95e50d6cc48b27352132f1745b273e58e9c3049510"
MODEL_CONFIG_SHA = "a9ea8532f20859903a67a6584871208b09c085158f37df9549d1af7f5886ab07"
ACCEPTANCE_SHA = "17fa7185b4e683595804b17538928c0caf69867e2cd9f0b2bdfde5ffdf14c569"
CLIENT_SHA = "cd1aa65f472c05d7771668503cdc1c8a2d435cf0d7a7c428e70321564581cb20"
SITE_SHA = "ab1dbbeaca69cca6ae2c27cc45f9bcc8fab83e98f1b9bbfac56176ce09b51875"
UNRESOLVED = re.compile(r"__[A-Z0-9_]+__")
ALLOCATION = {"nodes": 7, "gpus": 28, "prefillWorkers": 3, "ranksPerPrefillWorker": 4, "concurrency": 504}
CLIENT_BOOTSTRAP = "rubin-client-bootstrap"
RUBIN_SENDS_DIR = f"/logs/agentx/{JOURNAL_DIR}"


def read_input(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path.name} does not match the pinned GLM Rubin reference")
    return raw


def substitute(value, replacements):
    if isinstance(value, str):
        return UNRESOLVED.sub(lambda match: replacements[match[0]], value)
    if isinstance(value, dict):
        return {substitute(key, replacements): substitute(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [substitute(item, replacements) for item in value]
    return value


def rhea_engine_receipt(path):
    from .prepare_glm_rubin_release_build import (
        ADAPTER, MOVER, PACKAGE_NAME, PRIVATE_ROOT, RUBIN_ADAPTER_SHA256, RUBIN_MOVER_SHA256,
    )

    raw = path.read_bytes()
    engine = json.loads(raw)
    job, image = engine["slurmJobId"], PurePosixPath(engine["imagePath"])
    prefix = str(PRIVATE_ROOT / "dyno-lean-glm-rubin-engine-")
    if (not re.fullmatch(r"\d+", job) or not re.fullmatch(
            re.escape(prefix) + r"[a-f0-9]{12}/job-" + re.escape(job) + "/" + re.escape(PACKAGE_NAME), str(image))
            or engine["sourceRevision"] != ENGINE_REVISION or engine["clientRevision"] != CLIENT_REVISION
            or engine["cudaCapability"] != [10, 7]
            or type(engine["imageBytes"]) is not int or engine["imageBytes"] <= 0
            or engine["sourceSha256"] != {ADAPTER: RUBIN_ADAPTER_SHA256, MOVER: RUBIN_MOVER_SHA256}
            or not re.fullmatch(r"[a-f0-9]{64}", engine["outputSha256"][PACKAGE_NAME])):
        raise ValueError("the Rhea recipe requires a checked private Rubin engine build")
    return {"image": str(image), "imageSha256": engine["outputSha256"][PACKAGE_NAME],
            "jobId": job, "readbackSha256": sha256(raw).hexdigest()}


def stock_recipe(args, rhea_engine=None):
    capture_sends = getattr(args, "capture_sends", False)
    if capture_sends and not rhea_engine:
        raise ValueError("Rubin HTTP capture requires the checked private release image")
    recipe = yaml.safe_load(read_input(args.recipe, RECIPE_SHA))
    model = yaml.safe_load(read_input(args.model_config, MODEL_CONFIG_SHA))
    acceptance = json.loads(read_input(args.acceptance, ACCEPTANCE_SHA), parse_float=Decimal)
    instructions = model["srt_slurm"]["slurm"]
    subs = yaml.safe_load(read_input(args.site, SITE_SHA))["config_substitutions"]
    if instructions["cluster"] != "hecate":
        raise ValueError("the pinned Rubin recipe was rendered for Hecate")
    if (recipe["frontend"]["type"] != "trtllm_serve"
            or model["tensorrt_llm"]["commit"] != ENGINE_REVISION
            or model["agentx_aiperf"]["commit"] != CLIENT_REVISION
            or model["srt_slurm"]["commit"] != SRT_REVISION
            or not instructions["use_segment"]):
        raise ValueError("GLM Rubin reference frontend or execution pins changed")
    specs = [role["args"]["speculative_config"] for role in recipe["roles"].values()]
    depth, = {spec[key] for spec in specs for key in ("num_nextn_predict_layers", "max_draft_len") if key in spec}
    accepted = format(acceptance["thinking_on"][str(depth)] - 1, ".2f")
    replacements = {f"__{key}__": str(value) for key, value in subs.items()}
    image = rhea_engine["image"] if rhea_engine else args.image
    replacements.update(__TRTLLM_IMAGE__=image, __SRT_SCRIPTS__=str(args.mounted_packet / "client"),
                        __DATE__="local-crossover", __PIPELINE__="dyno-lean", __FORCED_ACCEPTED_TOKENS__=accepted)
    if rhea_engine:
        hf_cache = str(args.mounted_packet.with_name(args.mounted_packet.name + "-hf-cache"))
        replacements.update(__HF_CACHE__=hf_cache, __FLASHINFER_CACHE__=hf_cache + "/flashinfer_cache",
                            __RESULTS_ROOT__=str(args.mounted_packet), __PIPELINE__="dyno-lean-rhea-release")
    stock = substitute(recipe, replacements)
    stock["slurm"].update(account=instructions["account"], partition=instructions["partition"],
                          time_limit=instructions["walltime"])
    if rhea_engine:
        if not re.fullmatch(r"[a-z0-9_-]{1,64}", args.rhea_account):
            raise ValueError("Rhea requires a valid Slurm account")
        stock["slurm"].update(account=args.rhea_account, partition="batch")
        stock["roles"]["prefill"]["env"][WITNESS_EVERY] = str(WITNESS_STRIDE)
        benchmark_env = stock["benchmark"]["env"]
        previous_path = benchmark_env.get("PYTHONPATH")
        benchmark_env["PYTHONPATH"] = f"{PROFILE_ROOT}/{CLIENT_BOOTSTRAP}" + (f":{previous_path}" if previous_path else "")
        if capture_sends:
            benchmark_env[SENDS_ENV] = RUBIN_SENDS_DIR
    return stock, accepted


def arm_recipe(common, mounted_packet, phase):
    config = deepcopy(common)
    config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
    config["roles"]["prefill"]["env"].update(
        PYTHONPATH=f"{PROFILE_ROOT}/bootstrap",
        DYNO_LEAN_GLM_TRACE_SCOPE=TRACE_SCOPE,
        **{ENABLE: MODES[phase]},
    )
    # Separate logs and named containers so one arm cannot reuse another's output.
    config["name"] += "-" + phase
    config["srun_options"]["container-name"] += "-" + phase
    config["output"]["log_dir"] = str(mounted_packet / "runs" / phase / "{job_id}" / "logs")
    return config


def stage_client(args, rhea_engine, *, record_placement=False):
    client = read_input(args.client, CLIENT_SHA)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "client").mkdir()
    (args.output / "client/srt_agentx.py").write_bytes(client)
    if rhea_engine:
        bootstrap = args.output / CLIENT_BOOTSTRAP
        bootstrap.mkdir()
        module = Path(__file__).with_name("pin_glm_rubin_dataset.py")
        (bootstrap / module.name).write_bytes(module.read_bytes())
        startup = "from pin_glm_rubin_dataset import install_native\n\ninstall_native()\n"
        if getattr(args, "capture_sends", False):
            recorder = Path(__file__).with_name("glm_agentx_send_capture.py")
            (bootstrap / recorder.name).write_bytes(recorder.read_bytes())
            placement_hook = """        from glm_rubin_dep16_observer import placement
        import json
        print('DYNO_LEAN_RUBIN_CLIENT ' + json.dumps(placement()), file=sys.stderr, flush=True)
""" if record_placement else ""
            startup = f"""import os
import sys

# SRT runs its wrapper separately from the pinned benchmark client and workers.
if sys.prefix == '/opt/agentx_aiperf_venv':
    try:
        from pin_glm_rubin_dataset import install_native
        from glm_agentx_send_capture import install
        install_native()
        install(os.environ[{SENDS_ENV!r}], os.environ['SLURM_JOB_ID'], rubin=True)
{placement_hook}    except Exception as error:
        raise SystemExit(f'Could not initialize sealed Rubin AgentX capture: {{error}}') from error
"""
        if record_placement:
            observer = Path(__file__).with_name("glm_rubin_dep16_observer.py")
            (bootstrap / observer.name).write_bytes(observer.read_bytes())
        compile(startup, "sitecustomize.py", "exec")
        (bootstrap / "sitecustomize.py").write_text(startup)


def prepare(args):
    check_mount(args.mounted_packet)
    receipt = getattr(args, "rhea_engine_receipt", None)
    rhea_engine = rhea_engine_receipt(receipt) if receipt is not None else None
    stock, accepted = stock_recipe(args, rhea_engine)
    stage_client(args, rhea_engine)
    overlay = stage(args.mover, args.adapter, args.output / "overlay", rubin=True, rubin_witness=bool(rhea_engine))
    phases = {phase: arm_recipe(stock, args.mounted_packet, phase) for phase in MODES}
    result = seal(args.output, phases, {
        "schemaVersion": 1, "kind": PACKET_KIND, "repoRevision": CAMPAIGN_REVISION,
        "engineRevision": ENGINE_REVISION, "srtRevision": SRT_REVISION, "clientRevision": CLIENT_REVISION,
        "referenceRecipeSha256": RECIPE_SHA, "acceptanceTableSha256": ACCEPTANCE_SHA, "siteConfigSha256": SITE_SHA,
        "frontend": "trtllm_serve", "allocation": ALLOCATION, "cluster": "rhea" if rhea_engine else "hecate",
        "partition": stock["slurm"]["partition"], "requireSameAllocation": True, "useSegment": True,
        "image": stock["model"]["container"],
        **({"rheaEngineBuild": rhea_engine, "workload": WORKLOAD, "pairWitnessStride": WITNESS_STRIDE,
            "chronologicalPasses": {"forward": list(MODES), "reverse": list(REVERSE_ORDER)}} if rhea_engine else {}),
        **({"sendJournalDir": RUBIN_SENDS_DIR} if getattr(args, "capture_sends", False) else {}),
        "forcedAcceptedTokens": accepted, "orderedArms": list(MODES), "prefillOverlapModeByArm": MODES,
        "traceScope": TRACE_SCOPE, "mountedPacket": str(args.mounted_packet), "overlaySha256": overlay["overlaySha256"],
    })
    return check(args, result, rhea_engine)


def check(args, manifest, rhea_engine=None):
    if rhea_engine is None and (receipt := getattr(args, "rhea_engine_receipt", None)) is not None:
        rhea_engine = rhea_engine_receipt(receipt)
    stock, _ = stock_recipe(args, rhea_engine)
    if (manifest["image"] != stock["model"]["container"] or manifest.get("rheaEngineBuild") != rhea_engine
            or manifest["cluster"] != ("rhea" if rhea_engine else "hecate")
            or manifest["partition"] != stock["slurm"]["partition"]):
        raise ValueError("the sealed Rubin runtime identity differs from the selected build")
    if rhea_engine and (manifest["workload"] != WORKLOAD or manifest["pairWitnessStride"] != WITNESS_STRIDE):
        raise ValueError("the sealed Rhea workload or pair sampling differs")
    if manifest.get("sendJournalDir") != (RUBIN_SENDS_DIR if getattr(args, "capture_sends", False) else None):
        raise ValueError("the sealed Rubin client capture settings differ")
    for name, digest in manifest["fileSha256"].items():
        if not (args.output / name).resolve().is_relative_to(args.output.resolve()) or sha256(
            (args.output / name).read_bytes()
        ).hexdigest() != digest:
            raise ValueError(f"sealed Rubin input differs: {name}")
    for phase in MODES:
        measured = yaml.safe_load((args.output / f"{phase}.yaml").read_bytes())
        if measured != arm_recipe(stock, args.mounted_packet, phase):
            raise ValueError(f"runtime settings differ from the pinned recipe in {phase}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("recipe", "model_config", "acceptance", "site", "client", "mover", "adapter", "output"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--mounted-packet", type=PurePosixPath, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--rhea-engine-receipt", type=Path, help="checked private alternate engine build")
    parser.add_argument("--rhea-account", default="coreai_comparch_inferencex")
    parser.add_argument("--capture-sends", action="store_true", help="record actual HTTP sends for the Rhea release client")
    args = parser.parse_args()
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
