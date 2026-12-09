"""Identify an explicit CUDA stream in Nsight's CUPTI stream namespace."""

import ctypes
from contextlib import contextmanager
from functools import lru_cache
from threading import get_ident


GRAPH_STREAM_PREFIX = "dyno_lean.glm_graph_launch_stream/v1/"
ORDERING_WAIT_PREFIX = "dyno_lean.glm_executor_ordering_wait/v1/"
TORCH_CANARY_VERSION = "2.14.0a0+b2c75dd062.nv26.09"


@lru_cache(maxsize=1)
def bindings():
    driver = ctypes.CDLL("libcuda.so.1")
    for candidate in ("libcupti.so", "libcupti.so.13", "/usr/local/cuda/extras/CUPTI/lib64/libcupti.so",
                      "/usr/local/cuda/targets/sbsa-linux/lib/libcupti.so"):
        try:
            cupti = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("CUPTI is unavailable in the active CUDA image")
    get_context = driver.cuCtxGetCurrent
    get_context.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    get_context.restype = ctypes.c_int
    get_context_id = cupti.cuptiGetContextId
    get_context_id.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    get_context_id.restype = ctypes.c_int
    get_stream_id = cupti.cuptiGetStreamIdEx
    get_stream_id.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.POINTER(ctypes.c_uint32)]
    get_stream_id.restype = ctypes.c_int
    return get_context, get_context_id, get_stream_id


def stream_identity(handle: int) -> tuple[int, int]:
    if handle <= 2:
        raise ValueError("the graph marker requires an explicit nondefault CUDA stream")
    get_context, get_context_id, get_stream_id = bindings()
    context, context_id, stream_id = ctypes.c_void_p(), ctypes.c_uint32(), ctypes.c_uint32()
    if get_context(ctypes.byref(context)) or not context.value:
        raise RuntimeError("the host graph launcher has no current CUDA context")
    if get_context_id(context, ctypes.byref(context_id)):
        raise RuntimeError("CUPTI could not identify the graph launch context")
    if get_stream_id(context, ctypes.c_void_p(handle), 0, ctypes.byref(stream_id)) or not stream_id.value:
        raise RuntimeError("CUPTI could not identify the graph launch stream")
    return context_id.value, stream_id.value


@contextmanager
def mark_graph_replays(torch):
    """Bracket the actual Python graph replay on the sampled forward's thread."""
    if torch.__version__ != TORCH_CANARY_VERSION:
        raise RuntimeError("graph-launch stream tracing requires the qualified PyTorch build")
    bindings()
    owner = get_ident()
    opened = []

    def start(_graph):
        if get_ident() == owner:
            opened.append(False)
            context, stream = stream_identity(torch.cuda.current_stream().cuda_stream)
            torch.cuda.nvtx.range_push(f"{GRAPH_STREAM_PREFIX}{context}/{stream}")
            opened[-1] = True

    def end(_graph):
        if get_ident() == owner and opened and opened.pop():
            torch.cuda.nvtx.range_pop()

    start_handle = torch.cuda.graphs.register_graph_replay_start_hook(start)
    try:
        end_handle = torch.cuda.graphs.register_graph_replay_end_hook(end)
        try:
            yield
        finally:
            end_handle.remove()
    finally:
        start_handle.remove()
        while opened:
            end(None)
