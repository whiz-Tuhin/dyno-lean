"""Seal an observer-only stock / observe / stock Rubin GLM AgentX packet."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath

from dynosim.capture import json_bytes
from .glm_rubin_dep16_observer import BLOCK, JOURNAL, RECEIVE_SAMPLE_STRIDE
from .pin_glm_rubin_dataset import WORKLOAD
from .prepare_glm_c640_capture import PROFILE_ROOT, check_mount, seal
from .prepare_glm_rubin_overlap import (ALLOCATION, CLIENT_REVISION, ENGINE_REVISION, RUBIN_SENDS_DIR, SRT_REVISION,
                                       WITNESS_EVERY, rhea_engine_receipt, stage_client, stock_recipe)
from .qualify_glm_rubin_dep16_padding import ENABLE, EXECUTOR, EXECUTOR_SHA, QUEUE_GATHER, VOTE, WORLD
from .vllm_nixl_receive_probe import patch_source


PHASES = ("stock-before", "observe", "stock-after")
KIND = "glm-rubin-dep16-observer-packet"
OBSERVER_ENV = "DYNO_LEAN_GLM_DEP16_OBSERVER"
HELPER = "tensorrt_llm/dyno_lean_glm_dep16.py"
SCOPE = "glm-rubin-c504-dep16"
ARM_TIME = "03:00:00"
COORDINATOR = "tensorrt_llm/_torch/disaggregation/orchestration/coordinator.py"
COORDINATOR_SHA = "a244bc208ba2832e3db198a00a63df282cf5f97727dfb4227e69dc0c9c2e83d6"


def observed_source(stock):
    if sha256(stock).hexdigest() != EXECUTOR_SHA:
        raise ValueError("the DEP16 observer requires the pinned Rubin PyExecutor")
    vote = VOTE.replace(f"-2 if self.dist.tp_rank == 0 and os.environ.get({ENABLE!r}) == '1' else -1", "-1")
    vote = vote.replace("                    # Preserve the stock collective width. Only TP rank zero enables the veto.\n", "")
    vote = vote.replace("                if batch_votes[0] == -2 and (batch_votes < 0).all():\n"
                        "                    return False, False\n", "                dyno_dep16.vote(self, batch_votes)\n")
    if ENABLE in vote or vote.count("dyno_dep16.vote") != 1:
        raise ValueError("observer overlay must leave the padding skip disabled in all ranks")
    pre_forward, post_forward = "                        self._stage_mark('pre_forward')", "                    self._stage_mark('forward')"
    tail = "                self._stage_mark('tail')\n                self._stage_end(can_queue)"
    return patch_source(stock.decode(), (
        ("import os\n", "import os\nfrom tensorrt_llm import dyno_lean_glm_dep16 as dyno_dep16\n"),
        (QUEUE_GATHER, vote + QUEUE_GATHER),
        (pre_forward, pre_forward + "\n                        dyno_dep16.forward_begin(self, scheduled_batch, disagg_diagnostics)"),
        (post_forward, "                    dyno_dep16.forward_end(self, batch_outputs is not None, disagg_diagnostics)\n"
                       + post_forward),
        (tail, "                dyno_dep16.iteration_end(self)\n" + tail),
    ), EXECUTOR)


def observed_coordinator(stock):
    if sha256(stock).hexdigest() != COORDINATOR_SHA:
        raise ValueError("the DEP16 observer requires the pinned Rubin receive coordinator")
    guard = "            if ready is not None and not ready.query():\n                continue\n"
    return patch_source(stock.decode(), (
        ("import time\n", "import time\nfrom tensorrt_llm import dyno_lean_glm_dep16 as dyno_dep16\n"),
        (guard, "            started = dyno_dep16.capture_fence(self, req, disagg_diagnostics)\n"
                "            fence_ready = ready is None or ready.query()\n"
                "            dyno_dep16.fence_result(self, req, disagg_diagnostics, started, ready is not None, fence_ready)\n"
                "            if not fence_ready:\n                continue\n"),
    ), COORDINATOR)


def phase_recipe(stock, mounted_packet, phase):
    config = deepcopy(stock)
    config["roles"]["prefill"]["env"].pop(WITNESS_EVERY, None)
    config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
    if phase == "observe":
        env = config["roles"]["decode"]["env"]
        previous_path = env.get("PYTHONPATH")
        env.update({OBSERVER_ENV: "1", "DYNO_LEAN_GLM_TRACE_SCOPE": SCOPE,
                    "TRTLLM_DISAGG_TRANSFER_DIAGNOSTICS": "1",
                    "PYTHONPATH": f"{PROFILE_ROOT}/bootstrap" + (f":{previous_path}" if previous_path else "")})
    config["name"] += "-dep16-" + phase
    config["srun_options"]["container-name"] += "-dep16-" + phase
    config["output"]["log_dir"] = str(mounted_packet / "runs" / phase / "{job_id}" / "logs")
    return config


def check_topology(stock):
    role = stock["roles"]["decode"]
    args = role["args"]
    if ((role["nodes"], role["workers"], role["gpus"], args["tensor_parallel_size"]) != (4, 1, WORLD, WORLD)
            or stock["slurm"]["time_limit"] != ARM_TIME
            or stock["benchmark"]["placement"]["node"] != "first_decode"
            or not args["enable_attention_dp"] or args.get("disable_overlap_scheduler")
            or args.get("attention_dp_config", {}).get("enable_packed_sync")
            or args["speculative_config"]["decoding_type"] != "MTP"
            or any(ENABLE in role["env"] or OBSERVER_ENV in role["env"] for role in stock["roles"].values())):
        raise ValueError("the observer needs the pinned 16-rank decode role, stock policy and colocated client")


def prepare(args):
    check_mount(args.mounted_packet)
    image = rhea_engine_receipt(args.rhea_engine_receipt)
    args.capture_sends = True
    stock, accepted = stock_recipe(args, image)
    check_topology(stock)
    helper = Path(__file__).with_name("glm_rubin_dep16_observer.py").read_bytes()
    files = {EXECUTOR: observed_source(args.stock_executor.read_bytes()),
             COORDINATOR: observed_coordinator(args.stock_coordinator.read_bytes()), HELPER: helper}
    stage_client(args, image, record_placement=True)
    for name, raw in files.items():
        target = args.output / "overlay" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    manifest = {"sourceRevision": ENGINE_REVISION, "sourceSha256": {EXECUTOR: EXECUTOR_SHA, COORDINATOR: COORDINATOR_SHA},
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    (args.output / "overlay/manifest.json").write_bytes(json_bytes(manifest))
    configs = {phase: phase_recipe(stock, args.mounted_packet, phase) for phase in PHASES}
    return seal(args.output, configs, {"schemaVersion": 1, "kind": KIND, "orderedArms": list(PHASES),
        "rheaEngineBuild": image, "engineRevision": ENGINE_REVISION, "srtRevision": SRT_REVISION,
        "clientRevision": CLIENT_REVISION, "forcedAcceptedTokens": accepted, "allocation": ALLOCATION,
        "workload": WORKLOAD, "sendJournalDir": RUBIN_SENDS_DIR, "decodeJournalDir": JOURNAL,
        "decodeRanks": WORLD, "votesPerBlock": BLOCK, "receiveFenceSampleStride": RECEIVE_SAMPLE_STRIDE,
        "mountedPacket": str(args.mounted_packet),
        "requireSameHosts": True, "armTimeLimit": ARM_TIME, "paddingSkipEnabled": False, "scope": SCOPE})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("recipe", "model_config", "acceptance", "site", "client", "stock_executor", "stock_coordinator",
                "output", "rhea_engine_receipt"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--mounted-packet", type=PurePosixPath, required=True)
    parser.add_argument("--rhea-account", default="coreai_comparch_inferencex")
    print(json.dumps(prepare(parser.parse_args()), indent=2))
