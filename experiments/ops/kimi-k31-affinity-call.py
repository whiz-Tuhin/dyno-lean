"""Record the exact Kimi wheel's GenerateAsync arguments using stand-in engine types."""

import argparse
import ast
import hashlib
import json
import logging
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, Optional
from zipfile import ZipFile


WHEEL_SHA = "df9da1592595b50677df8eafc0578afbe5e86c2c9c9aa44f792eeab22268f820"
HANDLER = "dynamo/trtllm/request_handlers/handler_base.py"
CONTEXT = "dynamo/common/backend/agent_context.py"
AFFINITY = "dynamo/trtllm/conversation_affinity.py"


def compile_statements(statements, source):
    return compile(ast.Module(body=statements, type_ignores=[]), source, "exec")


def assignment(statement, name):
    return isinstance(statement, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name for target in statement.targets)


def generation_call(source):
    handler, = (node for node in ast.walk(ast.parse(source))
                if isinstance(node, ast.AsyncFunctionDef) and node.name == "_generate_locally_impl")
    start, = (i for i, statement in enumerate(handler.body) if assignment(statement, "routing"))
    affinity, = (i for i, statement in enumerate(handler.body) if assignment(statement, "conv_affinity"))
    preamble = handler.body[affinity:affinity + 1]
    if affinity > 0 and assignment(handler.body[affinity - 1], "session_id"):
        preamble = handler.body[affinity - 1:affinity + 1]
    end, = (i for i, statement in enumerate(handler.body)
            if isinstance(statement, ast.Try) and any(assignment(row, "generate_kwargs") for row in statement.body))
    protected = handler.body[end].body
    call, = (i for i, statement in enumerate(protected)
             if isinstance(statement, ast.Try) and any(assignment(row, "generation_result") for row in statement.body))
    return compile_statements(preamble + handler.body[start:end] + protected[:call] + protected[call].body, HANDLER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.wheel.read_bytes()).hexdigest() != WHEEL_SHA:
        raise ValueError("input is not the sealed Kimi launcher wheel")
    with ZipFile(args.wheel) as wheel:
        sources = {name: wheel.read(name) for name in (HANDLER, CONTEXT, AFFINITY)}
    call = generation_call(sources[HANDLER])
    patch = Path(__file__).with_name("kimi-k31-session-scoped-affinity.patch").resolve()
    with TemporaryDirectory() as directory:
        handler = Path(directory) / HANDLER
        handler.parent.mkdir(parents=True)
        handler.write_bytes(sources[HANDLER])
        subprocess.run(["git", "apply", str(patch)], cwd=directory, check=True)
        scoped_source = handler.read_bytes()
    scoped_call = generation_call(scoped_source)
    conversation_fn, = (node for node in ast.parse(sources[AFFINITY]).body
                        if isinstance(node, ast.FunctionDef) and node.name == "conversation_params_for")
    symbols = {"Optional": Optional, "Any": Any, "ConversationParams": SimpleNamespace}
    exec(compile(sources[CONTEXT], CONTEXT, "exec"), symbols)
    exec(compile_statements([conversation_fn], AFFINITY), symbols)
    calls = []

    def record(**kwargs):
        calls.append(kwargs)

    samples = (("first-turn", "sample", 3), ("return-turn", "sample", 6),
               ("no-session-with-rank", None, 4), ("no-session-unhinted", None, None))
    fixture = {}
    for label, session, rank in samples:
        request = {"routing": {"dp_rank": rank}}
        if session is not None:
            request["agent_context"] = {"session_id": session}
        arms = {}
        for arm, enabled, build in (("baseline", False, call), ("candidate", True, call),
                                    ("sessionScoped", True, scoped_call)):
            engine = SimpleNamespace(llm=SimpleNamespace(generate_async=record))
            captured = {**symbols, "self": SimpleNamespace(
                engine=engine, _engine_orders_by_priority=False, _conversation_affinity=enabled,
                _conversation_affinity_dp_rank_source="engine"),
                "request": request, "SchedulingParams": SimpleNamespace,
                "logging": logging, "processed_input": [7, 18], "np": SimpleNamespace(ndarray=bytes),
                "PreprocessedInputs": None, "sampling_params": {}, "disaggregated_params": None,
                "streaming": True, "trace_headers": {}, "request_trtllm_priority": lambda *_: 0,
                "DEFAULT_REQUEST_PRIORITY": 0, "request_cache_salt": lambda _: None,
                "HEALTH_CHECK_KEY": "health_check", "HEALTH_CHECK_CACHE_SALT": "probe"}
            exec(build, captured)
            kwargs = calls.pop()
            arms[arm] = {"inputs": kwargs["inputs"], "forcedRank": getattr(kwargs["scheduling_params"], "attention_dp_rank", None),
                         "conversationArgumentPassed": "conversation_params" in kwargs,
                         "conversation": getattr(kwargs.get("conversation_params"), "conversation_id", None)}
        fixture[label] = arms
    for label, session, rank in samples:
        assert fixture[label]["baseline"] == {"inputs": [7, 18], "forcedRank": rank,
                                               "conversationArgumentPassed": False, "conversation": None}
        assert fixture[label]["candidate"] == {"inputs": [7, 18], "forcedRank": None,
                                                "conversationArgumentPassed": True, "conversation": session}
        assert fixture[label]["sessionScoped"] == fixture[label]["candidate" if session else "baseline"]
    print(json.dumps({"kind": "kimi-k31-pinned-wheel-executor-call-fixture", "wheelSha256": WHEEL_SHA,
                      "sourceSha256": {name: hashlib.sha256(source).hexdigest() for name, source in sources.items()},
                      "scopedHandlerSha256": hashlib.sha256(scoped_source).hexdigest(),
                      "executorRun": False, "cases": fixture}, indent=2))


if __name__ == "__main__":
    main()
