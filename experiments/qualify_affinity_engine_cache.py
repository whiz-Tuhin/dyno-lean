"""Check actual prefix reuse on the worker selected by the native TCP fixture."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout, suppress
from copy import deepcopy
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns

from .qualify_affinity_engine import (BRIDGE_PATCH, PRESSURE_PATCH, check_engine, engine_for_fixture, run_router)
from .qualify_deepseek_affinity_transport import digest


ROUTER_BLOCK_SIZE = 16
ENGINE_BLOCK_SIZE = 32
PREFIX = [11] * ENGINE_BLOCK_SIZE
PROMPT = PREFIX + [11]
KINDS = ("stable-peer", "late-peer-busy", "stale-peer-cache")
CHECK = "affinity-engine-prefix-equivalence"
PATCH = BRIDGE_PATCH.with_name("affinity-engine-cache-roles-fixture.patch")


def engine_process(role, channel, model_dir, log):
    with channel, log.open("w", buffering=1) as output, redirect_stdout(output), redirect_stderr(output):
        model = engine_for_fixture(model_dir, prefix_block_size=ENGINE_BLOCK_SIZE)
        cache = model.engine.engine_core.engine_core.scheduler.kv_cache_manager
        try:
            channel.send({"role": role, "pid": os.getpid(), "rank": model.rank,
                          "blockSize": model.block_size, "sourceSha256": model.sources})
            while (command := channel.recv()) is not None:
                phase, *arguments = command
                if phase == "reset":
                    cleared = model.engine.reset_prefix_cache()
                    if cleared is not True:
                        raise RuntimeError(f"vLLM failed to clear the {role} prefix cache")
                    events = [type(event).__name__ for event in cache.take_events()]
                    if events != ["AllBlocksCleared"]:
                        raise RuntimeError(f"Unexpected native reset events on {role}: {events}")
                    channel.send({"pid": os.getpid(), "atNs": monotonic_ns(), "cleared": cleared, "events": events})
                elif phase == "generate":
                    channel.send(model.generate(*arguments))
                else:
                    raise ValueError(f"Unexpected worker command {phase}")
        finally:
            model.engine.engine_core.shutdown()


def receive(channel, log: Path):
    if not channel.poll(40):
        raise TimeoutError(f"Native prefix worker timed out. See {log}")
    try:
        return channel.recv()
    except EOFError as error:
        raise RuntimeError(f"Native prefix worker exited. See {log}") from error


@contextmanager
def worker(role: str, directory: Path, log: Path):
    context = multiprocessing.get_context("spawn")
    controller, engine = context.Pipe()
    process = context.Process(target=engine_process, args=(role, engine, directory, log))
    process.start()
    engine.close()
    with controller:
        try:
            identity = receive(controller, log)

            def call(phase, *arguments):
                controller.send((phase, *arguments))
                return receive(controller, log)

            yield identity, call
        finally:
            if process.is_alive():
                with suppress(BrokenPipeError):
                    controller.send(None)
            process.join(8)
            if process.is_alive():
                process.terminate()
                process.join(5)


def run_case(args, workers, case, index):
    probes = {}
    for role, (_, call) in workers.items():
        call("reset")
        call("generate", f"fill-{index}-{role}", PREFIX + [12], None)
        prompt = PREFIX + [13]
        probes[role] = {"prompt": prompt, **call("generate", f"probe-{index}-{role}", prompt, "prefix-probe")}

    cleared = workers["peer"][1]("reset") if case == "stale-peer-cache" else None

    def serve(handoff):
        if handoff["prompt"] != PROMPT or handoff["routerBlockSize"] != ROUTER_BLOCK_SIZE:
            raise RuntimeError(f"Fixture sent a different prompt or block size: {handoff}")
        identity, call = workers[handoff["role"]]
        request = handoff["worker"]
        return {"selectedEngine": identity, **call("generate", request["offer"], PROMPT, request["parentAttempt"])}

    router_case = "stable-peer" if case == "stale-peer-cache" else case
    run = run_router(args.router, serve, args.logs / f"router-{index}.log", case=router_case)
    return {"case": case, "workerEngines": {role: identity for role, (identity, _) in workers.items()},
            "probes": probes, "peerReset": cleared, **run}


def qualify(args):
    template = json.loads(args.transport_receipt.read_text())
    scratch = args.logs / "checker-input.json"
    rows = []
    for sweep, order in enumerate((KINDS, KINDS[::-1]), start=1):
        with TemporaryDirectory(prefix="dyno-lean-prefix-engine-") as directory, ExitStack() as stack:
            root = Path(directory)
            workers = {role: stack.enter_context(worker(role, root / role, args.logs / f"{role}-{sweep}.log"))
                       for role in ("home", "peer")}
            for case in order:
                row = run_case(args, workers, case, len(rows) + 1)
                ancestry = check_engine(args.lean, scratch, row, kind="affinity-engine-peer-pressure")
                if ancestry["status"] != "accepted":
                    raise ValueError(f"Existing ancestry check failed for {case}: {ancestry}")
                row["leanVerdict"] = check_engine(args.lean, scratch, row, kind=CHECK)
                expected = (("rejected", "affinity_engine_peer_cache_cleared_while_router_still_matched")
                            if case == "stale-peer-cache" else
                            ("accepted", "affinity_engine_equivalent_prefix_reaches_selected_worker"))
                if (row["leanVerdict"]["status"], row["leanVerdict"]["reason"]) != expected:
                    raise ValueError(f"Incorrect equivalence verdict for {case}: {row['leanVerdict']}")
                rows.append(row)
    if any(row["outputTokens"] != rows[0]["outputTokens"] for row in rows):
        raise ValueError("Routing or prefix state changed the native output")

    stable = rows[0]
    false_worker, false_cache, false_probe = (deepcopy(stable) for _ in range(3))
    false_worker["selectedEngine"] = false_worker["workerEngines"]["home"]
    false_cache["cachedOutputTokens"] = 16
    false_probe["probes"]["home"]["prompt"][0] = 10
    rejected = {}
    for label, changed in (("wrongWorkerProcess", false_worker), ("wrongReuseCount", false_cache),
                           ("differentWarmPrefix", false_probe)):
        verdict = check_engine(args.lean, scratch, changed, kind=CHECK)
        if verdict["status"] != "rejected":
            raise ValueError(f"Lean accepted the {label} corruption")
        rejected[label] = verdict["reason"]
    return {"schemaVersion": 1, "kind": "affinity-engine-prefix-qualification",
            "scope": "Test-only Dynamo TCP fixture bridged by registered role to two independent vLLM CPU processes",
            "dynamoSourceRevision": template["dynamoSourceRevision"], "routerBinarySha256": digest(args.router),
            "bridgePatchSha256": digest(BRIDGE_PATCH), "pressurePatchSha256": digest(PRESSURE_PATCH),
            "cachePatchSha256": digest(PATCH), "vllmVersion": version("vllm"), "torchVersion": version("torch"),
            "runs": rows, "negativeControls": rejected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--transport-receipt", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--lean", type=Path, required=True)
    args = parser.parse_args()
    args.logs.mkdir(parents=True, exist_ok=False)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    (args.logs / "result.json").write_text(json.dumps(qualify(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
