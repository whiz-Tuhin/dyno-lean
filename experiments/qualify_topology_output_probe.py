"""Exercise the exact staged AsyncLLM.generate method with synthetic P and D queues."""

import argparse
import ast
import asyncio
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
from types import SimpleNamespace

from .vllm_topology_output_probe import digest, observe, prepare


class SyntheticRequestOutput(SimpleNamespace):
    pass


def exercise_role(patched: str, path: str, role: str, device: str):
    """Use the production generator body and queue protocol with fixture outputs only."""
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    module = ast.parse(patched)
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AsyncLLM")
    method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "generate")
    func = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), method], type_ignores=[])
    ns = {"RequestOutput": SyntheticRequestOutput, "STREAM_FINISHED": object(),
          "_dyno_output_trace": path, "_dyno_observe": observe}
    exec(compile(ast.fix_missing_locations(func), "pinned-async-llm.py", "exec"), ns)
    local = role == "decode"
    response = [198, 220, 197, 1, 197, 197, 1, 197] if local else [271]

    async def drive(name, tokens, width):
        opts = SimpleNamespace(logprobs=width, output_kind=SimpleNamespace(name="DELTA"),
                               max_tokens=8 if local else 1)
        def sample(rank):
            return SimpleNamespace(logprob=-0.05 * rank, rank=rank)
        outputs = [SyntheticRequestOutput(request_id=name, finished=False, outputs=[])]
        for idx, token in enumerate(tokens):
            distribution = None if width is None else [{key: sample(rank) for rank, key in
                                                         enumerate([token, 7, 8, 9, 10], start=1)}]
            choice = SimpleNamespace(index=0, token_ids=[token], logprobs=distribution)
            outputs.append(SyntheticRequestOutput(request_id=name, finished=idx + 1 == len(tokens), outputs=[choice]))
        pending = deque(outputs)
        q = SimpleNamespace(get_nowait=pending.popleft, close=lambda: None)

        async def add(*args, **kwargs):
            return q

        seen = [out async for out in ns["generate"](SimpleNamespace(add_request=add), [1, 2], opts, name)]
        if len(seen) != len(outputs) or any(a is not b for a, b in zip(seen, outputs, strict=True)):
            raise ValueError("probe changed yielded engine objects")

    for width in (None, 5):
        name = f"remote-{width}"
        asyncio.run(drive(name, response, width))
        if local:
            asyncio.run(drive(f"local-{width}", [198] * 8, width))
    return os.getpid()


def validate_fixture(files, registered):
    by_offer = {}
    for role, path in files.items():
        pid, device = registered[role]
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["pid"] != pid or row["cudaVisibleDevices"] != device:
                raise ValueError("worker identity mismatch")
            key = row["requestId"], role
            chunks = by_offer.setdefault(key, [])
            if (chunks and chunks[-1]["finished"] or row["requestedLogprobs"] != (5 if key[0].endswith("-5") else None)
                    or row["outputKind"] != "DELTA" or row["maxTokens"] != (8 if role == "decode" else 1)):
                raise ValueError("unmatched generation shape")
            chunks.append(row)
    expected = {(f"{route}-{width}", role) for width in (None, 5)
                for route, roles in (("local", ["decode"]), ("remote", ["prefill", "decode"])) for role in roles}
    if set(by_offer) != expected:
        raise ValueError("a fixture offer or physical dispatch is missing")
    for (offer, role), chunks in by_offer.items():
        truth = [271] if role == "prefill" else [198, 220, 197, 1, 197, 197, 1, 197] if offer.startswith("remote") else [198] * 8
        choices = [choice for chunk in chunks for choice in chunk["choices"]]
        if chunks[0]["choices"] or not chunks[-1]["finished"] or [c["tokenIds"][0] for c in choices] != truth:
            raise ValueError("stream lost an empty chunk or disagreed with the role-specific sentinel IDs")
        for choice in choices:
            if offer.endswith("-5"):
                data = choice["logprobs"][0]
                if len(data) != 5 or data[str(choice["tokenIds"][0])] != {"rank": 1, "logprob": -0.05}:
                    raise ValueError("raw selected or alternative score changed")
            elif choice["logprobs"] is not None:
                raise ValueError("off-control fabricated scores")
    return len(by_offer)


def qualify(source: Path, output: Path) -> dict:
    receipt = prepare(source, output)
    patched = (output / "async_llm.py").read_text()
    files = {role: output / f"{role}.jsonl" for role in ("prefill", "decode")}
    devices = {"prefill": "0", "decode": "1"}
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as pool:
        children = {role: pool.submit(exercise_role, patched, str(path), role, devices[role]) for role, path in files.items()}
        identities = {role: (child.result(), devices[role]) for role, child in children.items()}
    if len({pid for pid, _ in identities.values()}) != 2:
        raise ValueError("fixture requires distinct worker processes")
    streams = validate_fixture(files, identities)
    try:
        validate_fixture(files, {"prefill": identities["decode"], "decode": identities["prefill"]})
    except ValueError as error:
        if str(error) != "worker identity mismatch":
            raise
    else:
        raise ValueError("swapped roles accepted")
    return {"scope": "local pinned method with synthetic queues and synthetic device identifiers",
            "sourceReceipt": receipt, "completeOfferRoleStreams": streams,
            "unchangedEngineOutputObjects": True, "swappedWorkerIdentityRejected": True,
            "fixtureSha256": digest(Path(__file__).read_bytes())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(qualify(args.source, args.output), indent=2, sort_keys=True))
