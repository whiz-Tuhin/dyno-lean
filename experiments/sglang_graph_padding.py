"""Explicit full-decode graph capture sizes for the nine-versus-twelve control."""

from .sglang_decode_graph import CAPTURE_SIZES, check_arguments, decode_arguments


COMPACT_ARMS = {"engineOnly", "joint"}
DECODE_SIZES_FLAG = "--cuda-graph-bs-decode"
NATIVE_CAPTURE_FIELD = "nativeDecodeCaptureSizes"


def sizes_for(arm: str) -> tuple[int, ...]:
    return tuple(sorted((*CAPTURE_SIZES, 9))) if arm in COMPACT_ARMS else CAPTURE_SIZES


def replay_bucket_for(arm: str) -> int:
    return 9 if arm in COMPACT_ARMS else 12


def full_worker_arguments(worker: list[str], arm: str, kv_pool_tokens: int) -> list[str]:
    arguments = decode_arguments(worker, True, kv_pool_tokens=kv_pool_tokens)
    offset = arguments.index(DECODE_SIZES_FLAG) + 1
    arguments[offset:] = list(map(str, sizes_for(arm)))
    assert_worker_arguments(arguments, arm, kv_pool_tokens)
    return arguments


def assert_worker_arguments(worker: list[str], arm: str, kv_pool_tokens: int) -> None:
    if worker.count(DECODE_SIZES_FLAG) != 1:
        raise ValueError("expected exactly one explicit SGLang decode capture-size list")
    offset = worker.index(DECODE_SIZES_FLAG) + 1
    actual = list(map(str, sizes_for(arm)))
    end = offset + len(actual)
    if worker[offset:end] != actual:
        raise ValueError("SGLang capture-size arguments differ from the sealed padding arm")
    # Reuse the existing validator for every other worker argument and the flag boundary.
    check_arguments(worker[:offset] + list(map(str, CAPTURE_SIZES)) + worker[end:], True,
                    kv_pool_tokens=kv_pool_tokens)
