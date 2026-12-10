"""Recover the sole AgentX prefill placement from the engine and discovery log."""

import re

from .audit_glm_c640 import ANSI


SCOPE = "prefill-0"
ENGINE_START = "Initializing a V1 LLM engine (v0.1.dev25356+gdbbc9e310) with config:"
GENERATE = "Registered endpoint 'dynamo.prefill.generate'"
DEREGISTER = re.compile(r"Successfully unregistered endpoint instance from discovery .*?instance_id=(\d+)\b")
PARALLEL_SIZE = re.compile(r"\b(tensor|pipeline|data|decode_context)_parallel_size=(\d+)\b")


def layout_from_worker_log(raw):
    starts, registrations, stops = [], [], []
    for index, line in enumerate(raw.decode().splitlines()):
        line = ANSI.sub("", line)
        if ENGINE_START in line:
            starts.append((index, {name: int(size) for name, size in PARALLEL_SIZE.findall(line)}))
        if GENERATE in line:
            registrations.append(index)
        if match := DEREGISTER.search(line):
            stops.append((index, int(match[1])))
    if len(starts) != 1 or len(registrations) != 1 or not stops:
        raise ValueError("expected one pinned engine start and one prefill endpoint registration and retirement")
    (start, sizes), = starts
    registered, = registrations
    workers = {worker for _, worker in stops}
    if (sizes != {"tensor": 8, "pipeline": 1, "data": 1, "decode_context": 8} or len(workers) != 1
            or not start < registered < stops[0][0] or 0 in workers):
        raise ValueError("the worker log does not identify the sole TP8/DCP8 prefill with data parallel size 1")
    worker, = workers
    return {(SCOPE, 0): (worker, 0)}
