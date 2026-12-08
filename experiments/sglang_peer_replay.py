"""Run exact peer cohorts on the pinned SGLang scheduler."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from threading import Barrier
import time

from dynosim.capture import json_bytes, sha256
from .live_engine_codesign import observe, request_body


REPLAY_ENV = "DYNO_LEAN_SGLANG_PEER_REPLAY_PLAN"
REPLAY_PATH = "/runner/peer-replay.json"
GROUPS = ((0, 3), (3, 5), (5, 7), (7, 9))
TARGET_SLOT = 3
SWAPPED_SLOT = 5
_controller = None


def fingerprint(tokens) -> str:
    return sha256(json_bytes(list(tokens)))


def load_plan(path: Path, digest: str | None = None) -> dict:
    raw = path.read_bytes()
    if digest is not None and sha256(raw) != digest:
        raise ValueError("peer replay stage is not the sealed program")
    plan = json.loads(raw)
    if plan["schemaVersion"] != 1 or plan["kind"] != "sglang-peer-replay-plan":
        raise ValueError("invalid SGLang peer replay plan")
    return plan


class PeerAdmission:
    """Queue only the nine diagnostic requests and admit their four groups in order."""

    def __init__(self, plan: dict):
        self.waves = plan["waves"]
        self.prompt_hashes = {row["promptSha256"]: ordinal for ordinal, row in plan["vectors"].items()}
        if len(self.prompt_hashes) != len(plan["vectors"]):
            raise ValueError("controlled peers do not have unique prompt fingerprints")
        self.wave = 0
        self.group = 0
        self.buffer = {}
        self.leaders = {}
        self.leader_positions = {}

    def receive(self, raw: list, generate_type: type, batch_type: type, is_health) -> list:
        dispatched = []
        for item in raw:
            entries = tuple(item) if isinstance(item, batch_type) else (item,)
            for req in entries:
                if not isinstance(req, generate_type) or is_health(req):
                    dispatched.append(req)
                    continue
                peer = self.prompt_hashes.get(fingerprint(req.input_ids))
                if peer is None:
                    raise RuntimeError("unexpected prompt entered the controlled SGLang wave")
                if (self.wave >= len(self.waves) or peer not in self.waves[self.wave]["ordinals"]
                        or peer in self.buffer):
                    raise RuntimeError("peer replay received an extra or out-of-order request")
                self.buffer[peer] = req
        if self.wave >= len(self.waves) or len(self.buffer) < 9:
            return dispatched
        wave = self.waves[self.wave]
        order = wave["ordinals"]
        if self.group == 0:
            # Track actual executed decode ordinals rather than time on the client.
            self.leaders = {self.buffer[order[0]].rid: 0, self.buffer[order[TARGET_SLOT]].rid: TARGET_SLOT}
        else:
            leader, threshold = ((0, wave["oldestPosition"] - 4), (TARGET_SLOT, 3),
                                 (TARGET_SLOT, 4))[self.group - 1]
            actual = self.leader_positions.get(leader, 0)
            if actual < threshold:
                return dispatched
            if actual != threshold:
                raise RuntimeError("SGLang peer admission missed a sealed decode position")
        start, stop = GROUPS[self.group]
        dispatched.extend(self.buffer[ordinal] for ordinal in order[start:stop])
        self.group += 1
        if self.group == len(GROUPS):
            self.wave += 1
            self.group = 0
            self.buffer.clear()
            self.leaders.clear()
            self.leader_positions.clear()
        return dispatched

    def observe(self, batch, forward_batch) -> None:
        if not self.leaders or not forward_batch.forward_mode.is_decode():
            return
        lengths = batch.seq_lens_cpu
        if lengths is None or lengths.device.type != "cpu" or len(lengths) != len(batch.reqs):
            raise RuntimeError("controlled decode does not expose ordered CPU lengths")
        for req, length in zip(batch.reqs, lengths.tolist(), strict=True):
            slot = self.leaders.get(req.rid)
            if slot is not None:
                self.leader_positions[slot] = length - len(req.origin_input_ids) + 1


def schedule(raw: list, generate_type: type, batch_type: type, is_health, *, measuring: bool) -> list:
    global _controller
    config = os.environ.get(REPLAY_ENV)
    if not config or not measuring:
        return raw
    if _controller is None:
        _controller = PeerAdmission(load_plan(Path(config)))
    return _controller.receive(raw, generate_type, batch_type, is_health)


def observe_forward(batch, forward_batch) -> None:
    if _controller is not None:
        _controller.observe(batch, forward_batch)


def run_client(plan: dict, port: int, arm: str) -> list[dict]:
    outcomes = []
    for wave in plan["waves"]:
        ready = Barrier(9)
        origin = time.perf_counter_ns()
        stop = origin + 12_000_000_000

        def send(slot: int, ordinal: str) -> dict:
            frozen = plan["vectors"][ordinal]
            body = request_body(plan["model"], frozen)
            if sha256(body) != frozen["requestBodySha256"]:
                raise ValueError("peer request differs from its frozen HTTP body")
            offer = {**frozen, "id": f"drift-{arm}-{wave['index']:03d}-{slot:02d}", "arrivalUs": 0}
            ready.wait(timeout=5)
            return {**observe(port, offer, body, origin, stop, True), "ordinal": ordinal, "wave": wave["index"],
                    "slot": slot, "requestBodySha256": frozen["requestBodySha256"]}

        with ThreadPoolExecutor(max_workers=9) as pool:
            futures = [pool.submit(send, slot, ordinal) for slot, ordinal in enumerate(wave["ordinals"])]
            rows = [future.result() for future in futures]
        outcomes.extend(rows)
        if any(row["status"] != "completed" for row in rows):
            raise RuntimeError(f"controlled peer wave {wave['index']} did not drain before the next arrival group")
    return outcomes
