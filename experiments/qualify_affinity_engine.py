"""Bridge the native Dynamo TCP fixture to a real single-rank vLLM CPU engine."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import socket
import subprocess
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from uuid import uuid4

from .qualify_deepseek_affinity_transport import FIXTURE, MARKER, digest, verify

OFFER = "x-dyno-lean-offer"
PARENT = "x-dyno-lean-parent-attempt"
ENGINE_VERSION = "0.30.1rc1.dev493+gac9126e58.cpu"
BRIDGE_PATCH = Path(__file__).parent / "ops/deepseek-v41-routing/affinity-engine-bridge-fixture.patch"
PRESSURE_PATCH = BRIDGE_PATCH.with_name("affinity-peer-pressure-engine-fixture.patch")


class ObserveEngine:
    def __init__(self, engine, *, observe_prefix: bool = False) -> None:
        from vllm.v1.engine import EngineCoreEventType

        self.engine = engine
        self.clock_domain = uuid4().hex
        core = engine.engine_core.engine_core
        self.rank = core.vllm_config.parallel_config.data_parallel_rank
        scheduler = core.scheduler
        executor = core.model_executor
        add_request = scheduler.add_request
        execute_model = executor.execute_model
        self.pending = {}
        self.events = []
        self.prefix_lookups = [] if observe_prefix else None
        self.block_size = core.vllm_config.cache_config.block_size

        def add_and_observe(request):
            add_request(request)
            headers = request.trace_headers or {}
            if OFFER not in headers:
                return
            queued, = (event for event in request.events if event.type == EngineCoreEventType.QUEUED)
            if scheduler.requests[request.request_id] is not request:
                raise RuntimeError("request object was replaced on scheduler entry")
            self.pending[request.request_id] = request
            self.events.append(self.event(request, "enqueue", round(queued.timestamp * 1e9)))

        def issue_and_observe(batch, *args, **kwargs):
            for request_id, tokens in batch.num_scheduled_tokens.items():
                if tokens > 0 and request_id in self.pending:
                    request = scheduler.requests[request_id]
                    if request is not self.pending.pop(request_id):
                        raise RuntimeError("first model issue used a different scheduler request")
                    self.events.append(self.event(request, "issue", monotonic_ns(), tokens))
            return execute_model(batch, *args, **kwargs)

        scheduler.add_request = add_and_observe
        executor.execute_model = issue_and_observe
        self.sources = {name: digest(Path(inspect.getsourcefile(cls))) for name, cls in (
            ("engine", type(core)), ("scheduler", type(scheduler)), ("executor", type(executor)),
        )}
        if observe_prefix:
            manager = scheduler.kv_cache_manager
            lookup = manager.get_computed_blocks

            def record_lookup(request):
                blocks, cached, boundary = lookup(request)
                headers = request.trace_headers or {}
                if OFFER in headers:
                    self.prefix_lookups.append({
                        "engineRequestId": request.request_id, "offer": headers[OFFER], "pid": os.getpid(),
                        "parentAttempt": headers[PARENT], "rank": self.rank,
                        "clockDomain": self.clock_domain, "atNs": monotonic_ns(),
                        "cachedTokens": cached, "blocks": blocks.get_block_ids(),
                    })
                return blocks, cached, boundary

            manager.get_computed_blocks = record_lookup
            self.sources["cacheManager"] = digest(Path(inspect.getsourcefile(type(manager))))

    def event(self, request, stage: str, stamp: int, scheduled: int = 0) -> dict:
        headers = request.trace_headers
        return {"stage": stage, "atNs": stamp, "pid": os.getpid(), "rank": self.rank,
                "clockDomain": self.clock_domain,
                "offer": headers[OFFER], "parentAttempt": headers[PARENT],
                "engineRequestId": request.request_id, "scheduledTokens": scheduled}

    def generate(self, offer: str, prompt: list[int], parent: str | None) -> dict:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        self.events.clear()
        if self.prefix_lookups is not None:
            self.prefix_lookups.clear()
        headers = None if parent is None else {OFFER: offer, PARENT: parent}
        params = SamplingParams(temperature=0, max_tokens=2, ignore_eos=True, detokenize=False,
                                output_kind=RequestOutputKind.FINAL_ONLY)
        self.engine.add_request(offer, {"prompt_token_ids": prompt}, params, trace_headers=headers)
        outputs = []
        for _ in range(10):
            if not self.engine.has_unfinished_requests():
                break
            outputs.extend(self.engine.step())
        output, = outputs
        if not output.finished or list(output.prompt_token_ids) != prompt:
            raise RuntimeError("engine did not complete the original prompt")
        result = {"engineEvents": self.events.copy(), "completedOffer": output.request_id,
                  "outputTokens": list(output.outputs[0].token_ids)}
        if self.prefix_lookups is not None:
            result.update(prefixLookups=self.prefix_lookups.copy(), cachedOutputTokens=output.num_cached_tokens)
        return result

    def serve_handoff(self, handoff: dict) -> dict:
        worker = handoff["worker"]
        return self.generate(worker["offer"], handoff["prompt"], worker["parentAttempt"])


def engine_for_fixture(model_dir: Path, *, prefix_block_size: int | None = None,
                       kv_events_config=None) -> ObserveEngine:
    from transformers import LlamaConfig
    from vllm.config import KVEventsConfig
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    if version("vllm") != ENGINE_VERSION:
        raise ValueError(f"Use the pinned CPU wheel {ENGINE_VERSION}")
    LlamaConfig(architectures=["LlamaForCausalLM"], hidden_size=128, intermediate_size=256,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                vocab_size=128, max_position_embeddings=128).save_pretrained(model_dir)
    if kv_events_config is None and prefix_block_size is not None:
        kv_events_config = KVEventsConfig(enable_kv_cache_events=True, publisher="null")
    arguments = EngineArgs(model=str(model_dir), load_format="dummy", dtype="float32", enforce_eager=True,
                           skip_tokenizer_init=True, max_model_len=128, max_num_seqs=2, disable_log_stats=False,
                           enable_prefix_caching=prefix_block_size is not None, block_size=prefix_block_size,
                           kv_events_config=kv_events_config)
    return ObserveEngine(LLMEngine.from_engine_args(arguments), observe_prefix=prefix_block_size is not None)


def run_router(binary: Path, serve, log: Path, stale: bool = False, *, case: str | None = None,
               before_send=None) -> dict:
    with socket.socket() as listener, log.open("wb") as output:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(12)
        env = {**os.environ, "DYN_TCP_RPC_HOST": "127.0.0.1", "DYN_TCP_WORKER_POOL_SIZE": "1",
               "DYNO_LEAN_REQUIRE_BOOKING_QUEUE": "1", "DYNO_LEAN_TEST_ENGINE_PORT": str(listener.getsockname()[1])}
        env.pop("DYNO_LEAN_MUTATE_LATE_DRAIN_PATH", None)
        env.pop("DYNO_LEAN_MUTATE_LATE_DRAIN_PARENT", None)
        env.pop("DYNO_LEAN_TEST_ENGINE_CASE", None)
        if case is not None:
            env["DYNO_LEAN_TEST_ENGINE_CASE"] = case
        if stale:
            env["DYNO_LEAN_MUTATE_LATE_DRAIN_PARENT"] = "1"
        with subprocess.Popen([binary, "--exact", FIXTURE, "--nocapture"], stdout=output,
                              stderr=subprocess.STDOUT, env=env) as child:
            try:
                if before_send is not None:
                    control, _ = listener.accept()
                    with control, control.makefile("rb") as wire:
                        control.settimeout(6)
                        event = before_send(json.loads(wire.readline(65536)))
                        control.sendall(json.dumps(event).encode() + b"\n")
                peer, _ = listener.accept()
                with peer, peer.makefile("rb") as wire:
                    peer.settimeout(6)
                    handoff = json.loads(wire.readline(65536))
                    result = serve(handoff)
                    peer.sendall(b"1")
                if child.wait(timeout=12):
                    raise RuntimeError(f"Dynamo bridge fixture failed; see {log}")
            finally:
                if child.poll() is None:
                    child.kill()
    receipt, = (json.loads(line.split(MARKER, 1)[1]) for line in log.read_text().splitlines() if MARKER in line)
    if receipt["bookingAncestry"]["atWorker"] != handoff["worker"]:
        raise ValueError("the serving call differed from the TCP handler receipt")
    return {"router": receipt, "handoff": handoff, **result, "routerLogSha256": digest(log)}


def check_engine(checker: Path, scratch: Path, row: dict, *, kind: str = "affinity-engine-ancestry") -> dict:
    scratch.write_text(json.dumps({"schemaVersion": 1, "kind": kind, "run": row}))
    result = subprocess.run([checker, "check-affinity-engine-ancestry", scratch], capture_output=True,
                            text=True, timeout=20, check=False)
    report = json.loads(result.stdout)
    if (result.returncode, report["status"]) not in ((0, "accepted"), (1, "rejected")):
        raise ValueError(f"Unexpected Lean result for native engine bridge: {report}")
    return report


def qualify(args, model: ObserveEngine) -> dict:
    template = json.loads(args.transport_receipt.read_text())
    runs = []
    for number, stale in enumerate((False, True, True, False), 1):
        row = run_router(args.router, model.serve_handoff, args.logs / f"router-{number}.log", stale)
        runs.append({"case": "staleParent" if stale else "replacementParent", **row})
    first, stale_first, stale_second, last = runs
    if any(row["handoff"]["prompt"] != first["handoff"]["prompt"] or row["outputTokens"] != first["outputTokens"]
           for row in runs):
        raise RuntimeError("the parent-only control changed the engine prompt or output")
    scratch = args.logs / "checker-input.json"
    binary_hash = digest(args.router)
    transport = {**template, "runs": [first["router"], last["router"]], "testBinarySha256": binary_hash}
    transport_report = verify(args.lean, scratch, transport)
    if transport_report["reason"] != "late_affinity_replacement_booking_checked_on_shared_tcp":
        raise ValueError(f"native router did not pass its existing Lean checker: {transport_report}")
    for row in (stale_first, stale_second):
        challenged = {**transport, "runs": [first["router"], row["router"]]}
        row["routerLeanVerdict"] = verify(args.lean, scratch, challenged)
        if row["routerLeanVerdict"]["reason"] != "affinity_replacement_booking_ancestry_mismatch":
            raise ValueError("the existing router checker did not reject the live stale parent")
    for row in runs:
        row["leanVerdict"] = check_engine(args.lean, scratch, row)
    if any(row["leanVerdict"]["status"] != "accepted" for row in (first, last)) or any(
        row["leanVerdict"]["reason"] != "affinity_engine_received_declined_or_wrong_parent"
        for row in (stale_first, stale_second)
    ):
        raise ValueError("Lean did not distinguish native replacement and stale-parent paths")
    mutations = {"issueParent": ("parentAttempt", stale_first["engineEvents"][1]["parentAttempt"]),
                 "issueRank": ("rank", 1), "issueRequest": ("engineRequestId", "different-engine-request"),
                 "issueClock": ("pid", first["engineEvents"][0]["pid"] + 1)}
    rejected = {}
    for label, (key, value) in mutations.items():
        altered = deepcopy(first)
        altered["engineEvents"][1][key] = value
        rejection = check_engine(args.lean, scratch, altered)
        if rejection["status"] != "rejected":
            raise ValueError(f"Lean accepted {label} negative control")
        rejected[label] = rejection["reason"]
    return {"schemaVersion": 1, "kind": "affinity-engine-bridge-qualification",
            "scope": "Live Dynamo TCP test handler bridged to single-rank vLLM CPU scheduler and model executor",
            "vllmVersion": version("vllm"), "torchVersion": version("torch"), "vllmSources": model.sources,
            "dynamoSourceRevision": template["dynamoSourceRevision"], "routerBinarySha256": binary_hash,
            "bridgePatchSha256": digest(BRIDGE_PATCH),
            "transportReceiptSha256": digest(args.transport_receipt), "transportVerdict": transport_report,
            "runs": runs, "negativeControls": rejected}


def qualify_pressure(args, model: ObserveEngine) -> dict:
    template = json.loads(args.transport_receipt.read_text())
    runs = []
    scratch = args.logs / "checker-input.json"
    order = ("stable-peer", "late-peer-busy", "late-peer-busy", "stable-peer")
    kind = "affinity-engine-peer-pressure"
    for number, case in enumerate(order, 1):
        row = run_router(args.router, model.serve_handoff, args.logs / f"router-{number}.log", case=case)
        verdict = check_engine(args.lean, scratch, row, kind=kind)
        expected = ("peer", 1) if case == "stable-peer" else ("home", 2)
        if (verdict["status"], verdict["details"].get("selectedRole"), verdict["details"].get("attemptCount")) != (
                "accepted", *expected):
            raise ValueError(f"Lean did not verify the expected route in {case}: {verdict}")
        runs.append({"case": case, **row, "leanVerdict": verdict})
    first, busy, *_ = runs
    if any(row["handoff"]["prompt"] != first["handoff"]["prompt"] or row["outputTokens"] != first["outputTokens"]
           for row in runs):
        raise ValueError("the pressure-only control changed the engine prompt or output")

    extra_send, missing_pressure, leaked_booking, lost_home = (deepcopy(busy) for _ in range(4))
    delivery = extra_send["router"]["nativeDelivery"]
    matching_send, = (send for send in delivery["sends"] if send["offer"] == "late-peer-busy")
    delivery["sends"].append({**matching_send, "address": delivery["bindings"][1]["address"]})
    busy_case, = (case for case in missing_pressure["router"]["cases"] if case["offer"] == "late-peer-busy")
    busy_case["boundaryLoads"][1] = [1, 1]
    leaked_booking["router"]["bookingAncestry"]["releasedAfterResponse"] = False
    following, = (case for case in lost_home["router"]["cases"] if case["offer"] == "next-turn")
    following["sendTarget"] = [2, 0]
    rejected = {}
    for label, changed in (("extraPeerSend", extra_send), ("missingPeerLoad", missing_pressure),
                           ("leakedBooking", leaked_booking), ("lostHomeBinding", lost_home)):
        verdict = check_engine(args.lean, scratch, changed, kind=kind)
        if verdict["status"] != "rejected":
            raise ValueError(f"Lean accepted {label} negative control")
        rejected[label] = verdict["reason"]
    return {"schemaVersion": 1, "kind": "affinity-engine-peer-pressure-qualification",
            "scope": "Live Dynamo TCP routing and request issue in a single-rank CPU vLLM fixture",
            "vllmVersion": version("vllm"), "torchVersion": version("torch"), "vllmSources": model.sources,
            "dynamoSourceRevision": template["dynamoSourceRevision"], "routerBinarySha256": digest(args.router),
            "bridgePatchSha256": digest(BRIDGE_PATCH), "pressurePatchSha256": digest(PRESSURE_PATCH),
            "runs": runs, "negativeControls": rejected}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router", type=Path, required=True)
    parser.add_argument("--transport-receipt", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--lean", type=Path, required=True)
    parser.add_argument("--peer-pressure", action="store_true")
    args = parser.parse_args()
    args.logs.mkdir(parents=True, exist_ok=False)
    os.environ.update(VLLM_ENABLE_V1_MULTIPROCESSING="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with TemporaryDirectory(prefix="dyno-lean-engine-") as tmp:
        model = engine_for_fixture(Path(tmp))
        try:
            model.generate("warmup", list(range(12, 45)), None)
            result = qualify_pressure(args, model) if args.peer_pressure else qualify(args, model)
            (args.logs / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        finally:
            model.engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
