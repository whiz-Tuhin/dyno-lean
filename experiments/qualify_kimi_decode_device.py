"""Qualify the pinned Kimi AgentX decode call sites with scripted CUDA events."""

import argparse
import ast
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from . import vllm_kimi_decode_handoff as handoff
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import join
from .kimi_agentx_decode_join import decode_handoffs
from .qualify_kimi_agentx_prefix_forward import call_sites
from .qualify_kimi_decode_handoff import PREFILL_MARKER, hooks, nixl_result_method, scheduler_output, worker_output
from .stage_kimi_decode_handoff import MODEL_RUNNER, NIXL_BASE, REQUEST, SCHEDULER, stage
from .vllm_ranked_forward_events import ForwardCompletionBounds


def staged_runner(path):
    tree = ast.parse(path.read_bytes())
    execute, = (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "execute_model")
    prepare, = (node for node in execute.body if isinstance(node, ast.If)
                and ast.unparse(node.test) == "handoff.CAPTURE_DEVICE and (not dummy_run)")
    calls = {node.items[0].context_expr.args[-1].value: node for node in ast.walk(execute)
             if isinstance(node, ast.With) and ast.unparse(node.items[0].context_expr.func) == "handoff.forward_region"}
    return calls, compile(ast.Module(body=[prepare], type_ignores=[]), str(path), "exec")


def capture(mode, runner_path, calls, prepare, baseline, native, request, scheduler):
    logs = []

    def save(_, mark, body):
        logs.append(mark + body)

    with (patch.object(handoff, "clock_domain", return_value="a" * 64), patch.object(handoff, "ENABLED", True),
          patch.object(handoff, "CAPTURE_DEVICE", True), patch.object(handoff.LOGGER, "info", side_effect=save)):
        scheduler_output(request, scheduler, expected_ranks=8)
        for rank in range(8):
            rank_return = 130 if rank < 4 else 3_500
            with (patch.object(handoff, "clock_domain", return_value=("a" if rank < 4 else "b") * 64),
                  patch.object(handoff.os, "getpid", return_value=rank + 1),
                  patch.object(handoff, "monotonic_ns", return_value=rank_return),
                  patch.object(handoff, "_rank_returns", {})):
                worker_output(native, rank)
                exercise_forward(mode, runner_path, calls[mode], prepare, baseline[mode], rank_return)
    return logs


def exercise_forward(mode, path, call, prepare, baseline, returned):
    stream, complete = object(), False

    def event():
        return Record(record=lambda _: None, query=lambda: complete)

    torch_cuda = Record(Event=event, current_stream=lambda _: stream)
    clock = iter((returned + 50, returned + 85, returned + 90)).__next__
    calls = []

    def run(*args, **kwargs):
        calls.append(mode)
        return "stock-output"

    runner = Record(device=0, model=run, cudagraph_manager=Record(run_pw_graph=run, run_fullgraph=run),
                    dyno_lean_decode_cuda=torch_cuda,
                    dyno_lean_decode_capture=ForwardCompletionBounds(torch_cuda, stream, 1, clock=clock))
    output = Record(scheduled_new_reqs=[Record(req_id="decode-attempt")], num_scheduled_tokens={"decode-attempt": 1})
    env = {"self": runner, "model_inputs": {}, "batch_desc": object(), "scheduler_output": output,
           "handoff": handoff, "input_batch": Record(req_ids=("decode-attempt",)), "dyno_lean_members": []}
    exec(baseline, env)
    expected = env.pop("model_output")
    exec(prepare, {**env, "dummy_run": True})
    if "decode-attempt" not in handoff._rank_returns:
        raise ValueError("a dummy forward consumed real KV readiness")
    env["dummy_run"] = False
    exec(prepare, env)
    exec(compile(ast.Module(body=[call], type_ignores=[]), str(path), "exec"), env)
    handoff.poll_device_forward(runner)
    if (env["model_output"], calls) != (expected, [mode, mode]) or not runner.dyno_lean_decode_capture.pending:
        raise ValueError("the observer replaced the forward or reported an incomplete CUDA event")
    complete = True
    handoff.poll_device_forward(runner)
    exec(prepare, env)
    if env["dyno_lean_members"]:
        raise ValueError("a second forward was credited to an already consumed admission")


def evidence(logs):
    frontend = {"offer": {"request_id": "context", "input_tokens": 64,
                          "worker": {"prefill_worker_id": 5, "prefill_dp_rank": 0, "decode_worker_id": 12}}}
    prefill = {"schemaVersion": 1, "requestId": "context", "attemptId": "prefill-attempt", "scope": "prefill",
               "engineDpRank": 0, "promptTokens": 64, "localCachedTokens": 32, "externalCachedTokens": 0}
    decoded, _ = decode_handoffs(["\n".join(logs).encode()], frontend, device_forward=True)
    rows, _ = join(frontend, b"", [(PREFILL_MARKER + json.dumps(prefill)).encode()], {("prefill", 0): (5, 0)},
                   decode_handoffs=decoded)
    rows[0]["frontendTtftNs"] = 250
    return {"kind": "prefill-reuse-shadow", "schemaVersion": 1, "offers": rows}


def qualify(source, lean):
    def verify(artifact, status="inconclusive"):
        return check(lean, artifact, status, command="check-prefill-reuse-shadow")

    modes = {}
    with TemporaryDirectory(prefix="kimi-agentx-device-") as directory:
        overlay = Path(directory) / "overlay"
        manifest = stage(source, overlay, device_forward=True)
        path = overlay / MODEL_RUNNER
        calls, prepare = staged_runner(path)
        baseline = call_sites(source / MODEL_RUNNER, False)
        receive = nixl_result_method(overlay / NIXL_BASE)
        receive.__globals__["logger"] = Record(debug=lambda *args: None, warning=lambda *args: None)
        for mode in baseline:
            logs = capture(mode, path, calls, prepare, baseline, receive, hooks(overlay / REQUEST), hooks(overlay / SCHEDULER))
            artifact = evidence(logs)
            modes[mode] = verify(artifact)["details"]["decodeHandoff"]
            if modes[mode]["allEightDeviceForwards"] != 1 or modes[mode]["maxRankReturnToStreamEnqueueP90Ns"] != 50:
                raise ValueError("a genuine first forward did not join all eight rank-local checkpoints")

    partial = verify(evidence(logs[:-1]))["details"]["decodeHandoff"]
    if partial["missingCompleteDeviceEvidence"] != 1 or partial["maxRankReturnToStreamEnqueueP90Ns"] is not None:
        raise ValueError("a missing CUDA checkpoint supplied complete timing")
    controls = {}
    for name, field, value in (("differentWorkerProcess", "pid", 19), ("differentClock", "clock", "c" * 64),
                               ("differentPrefillAttempt", "prefillAttempt", "c" * 64), ("differentBatch", "batch", "c" * 64),
                               ("beforeSchedulerAdmission", "streamStartEnqueuedNs", 170),
                               ("reversedStreamBounds", "streamEndSeenNs", 200)):
        changed = deepcopy(artifact)
        changed["offers"][0]["native"]["decodeHandoff"]["deviceForwards"][0][field] = value
        controls[name] = verify(changed, "rejected")["reason"]
    controls["duplicateRank"] = verify(evidence([*logs, logs[-1]]), "rejected")["reason"]
    return {"kind": "kimi-agentx-decode-device-fixture", "schemaVersion": 1, "engineRevision": manifest["engineRevision"],
            "measurementScope": "Pinned Kimi C56 scheduler, NIXL worker and GPU runner with scripted CUDA events",
            "sourceSha256": manifest["sourceSha256"], "modes": modes, "missingRank": partial, "negativeControls": controls}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))
