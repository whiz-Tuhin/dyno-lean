"""Seal the native TRT-LLM GLM-5.3 Rubin AgentX c504 overlap comparison."""

import argparse
from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

import yaml

from .prepare_glm_c640_capture import PROFILE_ROOT, check_mount, seal
from .prepare_glm_c640_overlap import MODES
from .stage_glm_peer_overlap import ENABLE, stage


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


def stock_recipe(args):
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
    replacements.update(__TRTLLM_IMAGE__=args.image, __SRT_SCRIPTS__=str(args.mounted_packet / "client"),
                        __DATE__="local-crossover", __PIPELINE__="dyno-lean", __FORCED_ACCEPTED_TOKENS__=accepted)
    stock = substitute(recipe, replacements)
    stock["slurm"].update(account=instructions["account"], partition=instructions["partition"],
                          time_limit=instructions["walltime"])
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


def prepare(args):
    check_mount(args.mounted_packet)
    stock, accepted = stock_recipe(args)
    client = read_input(args.client, CLIENT_SHA)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "client").mkdir()
    (args.output / "client/srt_agentx.py").write_bytes(client)
    overlay = stage(args.mover, args.adapter, args.output / "overlay", rubin=True)
    phases = {phase: arm_recipe(stock, args.mounted_packet, phase) for phase in MODES}
    result = seal(args.output, phases, {
        "schemaVersion": 1, "kind": PACKET_KIND, "repoRevision": CAMPAIGN_REVISION,
        "engineRevision": ENGINE_REVISION, "srtRevision": SRT_REVISION, "clientRevision": CLIENT_REVISION,
        "referenceRecipeSha256": RECIPE_SHA, "acceptanceTableSha256": ACCEPTANCE_SHA, "siteConfigSha256": SITE_SHA,
        "frontend": "trtllm_serve", "allocation": ALLOCATION, "cluster": "hecate", "partition": "batch-xdr",
        "requireSameAllocation": True, "useSegment": True, "image": args.image,
        "forcedAcceptedTokens": accepted, "orderedArms": list(MODES), "prefillOverlapModeByArm": MODES,
        "traceScope": TRACE_SCOPE, "mountedPacket": str(args.mounted_packet), "overlaySha256": overlay["overlaySha256"],
    })
    return check(args, result)


def check(args, manifest):
    stock, _ = stock_recipe(args)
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
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args), indent=2))


if __name__ == "__main__":
    main()
