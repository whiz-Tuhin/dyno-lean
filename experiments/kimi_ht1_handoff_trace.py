"""Record original SOLIS/NIXL handoff identity without changing request IDs."""

from hashlib import sha256
import json
import os


MARKER = "DYNO_LEAN_HT1_HANDOFF "
SCOPE = os.environ.get("DYNO_LEAN_HT1_HANDOFF_SCOPE", "")


def digest(value):
    return sha256(value.encode()).hexdigest()


def emit(role, engine, remote_attempt, generation, *, offer=None, local_attempt=None):
    if not SCOPE or not isinstance(engine, str) or not engine or not isinstance(remote_attempt, str) or not remote_attempt:
        return
    if type(generation) is not int or generation < 0:
        return
    identity = offer if role == "router" else local_attempt
    if not isinstance(identity, str) or not identity:
        return
    key = json.dumps([engine, remote_attempt, generation], separators=(",", ":"))
    row = {"scope": SCOPE, "role": role, "handoff": digest(key), "identity": digest(identity)}
    try:
        print(MARKER + json.dumps(row, separators=(",", ":")), flush=True)
    except OSError:
        # The independent offer census makes lost observation visible.
        pass


def route(offer, params):
    if isinstance(params, dict) and params.get("do_remote_prefill") is True:
        emit("router", params.get("remote_engine_id"), params.get("remote_request_id"),
             params.get("remote_registration_generation"), offer=offer)


def prefill(engine, attempt, generation):
    emit("prefill", engine, attempt, generation, local_attempt=attempt)


def decode(attempt, params):
    emit("decode", params.get("remote_engine_id"), params.get("remote_request_id"),
         params.get("remote_registration_generation"), local_attempt=attempt)
