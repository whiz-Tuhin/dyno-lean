"""Time KVCR POSIX staging policies to real CUDA buffers."""

from collections import deque
from contextlib import closing, contextmanager
import ctypes
import fcntl
import hashlib
from importlib.metadata import version
import inspect
import json
import mmap
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

KEYS = 8
LAYERS = 16
WINDOW = 4
PAIRS = 6
PAGE = os.sysconf("SC_PAGE_SIZE")
LAYER_BYTES = KEYS * PAGE
OWNER = "dynolean-rubin-staged"
EXPECTED_CORE = "7bf41fc3f6a97e6d2a4fa9854885190c061f6ec571c63dc8c3d7663ff5d9663f"


def payloads():
    return [b"".join(bytes([1 + (layer * KEYS + key) % 251]) * PAGE for key in range(KEYS))
            for layer in range(LAYERS)]


def initialize(api, keys, labels, payload):
    from kvcr.backends.local_disk import _G3Residency
    from kvcr.runtime.core import _BlockRecord
    from kvcr.service.recovery_journal import install_recovery_records
    from kvcr.types import CacheTier, QueryStatus

    g3 = api._core._g3
    if not all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in g3._direct_fds):
        raise ValueError("The candidate did not open native O_DIRECT files")
    store = g3._owner_fds[0]
    # Keep the same interleaved key/layer layout on disk in every arm.
    for layer, data in enumerate(payload):
        for idx in range(KEYS):
            if os.pwrite(store, data[idx * PAGE:(idx + 1) * PAGE], (idx * LAYERS + layer) * PAGE) != PAGE:
                raise OSError("Short native fixture write")
    os.fsync(store)
    records = {key: _BlockRecord(g3=_G3Residency(labels, tuple(range(i * LAYERS, (i + 1) * LAYERS))))
               for i, key in enumerate(keys)}
    install_recovery_records(api._core, records)
    if api.query(keys) != [(QueryStatus.FETCHABLE, CacheTier.G3)] * KEYS:
        raise ValueError("The fixture is not solely disk-resident")
    return records


def transfer(api, torch, keys, labels, host, gpu, plan, requested):
    from kvcr.types import MemoryRef

    if plan == "whole":
        groups, free = deque([tuple(range(LAYERS))]), deque([0])
    elif plan == "layered":
        groups, free = deque((layer,) for layer in range(requested)), deque(range(WINDOW))
    elif plan == "batched-tail" and requested == LAYERS:
        # The two groups own disjoint spans: slot 0 covers layer zero, and slot
        # 1 covers the remaining 15. Keep both native reads in flight together.
        groups, free = deque([(0,), tuple(range(1, LAYERS))]), deque([0, 1])
    else:
        raise ValueError(f"Unsupported staging test policy {plan!r} for {requested} layers")
    pending, uploading, reads, layers = {}, [], [], []
    stream = torch.cuda.Stream(device=0)
    cuda_events = [torch.cuda.Event() for _ in range(requested)]
    begin = time.monotonic_ns()
    while groups or pending or uploading:
        if time.monotonic_ns() - begin >= 12_000_000_000:
            raise TimeoutError("Native disk-to-GPU wave exceeded twelve seconds")
        while groups and free:
            chosen, slot = groups.popleft(), free.popleft()
            refs = {key: [MemoryRef(end_point_name=OWNER, label=labels[layer], element_index=(slot + pos) * KEYS + index)
                          for pos, layer in enumerate(chosen)] for index, key in enumerate(keys)}
            issued = time.monotonic_ns() - begin
            handle = api.deliver(refs)
            op = api._core._g3._active[("g3_deliver", handle)]
            if op.kind != "deliver" or len(op.file_descriptors) != len(chosen) * KEYS:
                raise ValueError("Unexpected native G3 delivery descriptor count")
            pending[handle] = {"slot": slot, "layers": list(chosen), "issuedNs": issued,
                               "fileBytes": sum(desc.size for desc in op.file_descriptors)}
        completed = list(api.poll_completed())
        for handle, status in completed:
            read = pending.pop(handle)
            if set(status) != set(keys) or not all(item.success for item in status.values()):
                raise RuntimeError("Native POSIX delivery returned a failed or unmatched key")
            read["readReadyNs"] = time.monotonic_ns() - begin
            uploads = []
            for pos, layer in enumerate(read["layers"]):
                if layer >= requested:
                    continue
                src, dst = (read["slot"] + pos) * LAYER_BYTES, layer * LAYER_BYTES
                posted = time.monotonic_ns() - begin
                with torch.cuda.stream(stream):
                    gpu[dst:dst + LAYER_BYTES].copy_(host[src:src + LAYER_BYTES], non_blocking=True)
                    cuda_events[layer].record(stream)
                row = {"layer": layer, "copyIssuedNs": posted}
                uploads.append(row)
                layers.append(row)
            uploading.append((read, uploads))
            reads.append(read)
        for read, uploads in uploading[:]:
            for row in uploads:
                if "gpuReadyNs" not in row and cuda_events[row["layer"]].query():
                    row["gpuReadyNs"] = time.monotonic_ns() - begin
            if all("gpuReadyNs" in row for row in uploads):
                read["releasedNs"] = time.monotonic_ns() - begin
                free.append(read["slot"])
                uploading.remove((read, uploads))
        if (pending or uploading) and not completed:
            time.sleep(.00004)
    return {"plan": plan, "reads": sorted(reads, key=lambda read: read["issuedNs"]),
            "layers": sorted(layers, key=lambda layer: layer["layer"])}


@contextmanager
def disk_fixture(host, source_file, payload):
    from kvcr import KVCR, KVCRBindings
    from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.types import BlockKey, RegionDescriptor

    keys = tuple(BlockKey((key + 1).to_bytes(2, "big")) for key in range(KEYS))
    labels = tuple(f"p:l{layer}" for layer in range(LAYERS))
    with mmap.mmap(-1, PAGE) as local:
        with closing(KVCR(
            KVCRConfig(nixl_agent_name=OWNER, pool_layouts=[("p", PAGE)], nixl_listen_port=0),
            KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda key: int.from_bytes(key, "big"))),
            KVCRBackendConfigs(framework_regions=[RegionDescriptor(addr=host.data_ptr(), size=PAGE, count=KEYS * LAYERS,
                                                                  label="p:*")],
                               local_dram=LocalDramOptions([("p", ctypes.addressof(ctypes.c_char.from_buffer(local)), PAGE)]),
                               g3=G3Options(paths=(source_file,), capacity_bytes_per_file=KEYS * LAYERS * PAGE, backend="POSIX")),
        )) as api:
            records = initialize(api, keys, labels, payload)
            yield api, keys, labels
            if any(row.g3.claim_count or row.local_dram is not None for row in records.values()):
                raise ValueError("The timed path leaked a G3 claim or silently filled G2")


def trial(torch, host, gpu, source_file, payload, plan, requested):
    host.fill_(255)
    gpu.fill_(255)
    torch.cuda.synchronize()
    with disk_fixture(host, source_file, payload) as (api, keys, labels):
        try:
            observed = transfer(api, torch, keys, labels, host, gpu, plan, requested)
        finally:
            torch.cuda.synchronize()
    actual = gpu.cpu().numpy().tobytes()
    expected = b"".join(payload[:requested]) + b"\xff" * ((LAYERS - requested) * LAYER_BYTES)
    if actual != expected:
        raise ValueError("Incorrect CUDA payload or an unrelated GPU write")
    observed.update(payloadSha256=hashlib.sha256(actual).hexdigest(), claimsDrained=True, bytesExact=True)
    return observed


def run(result):
    import torch
    from kvcr.runtime.core import _KVCRCore

    core = hashlib.sha256(Path(inspect.getfile(_KVCRCore)).read_bytes()).hexdigest()
    result.update(coreSha256=core, nixlVersion=version("nixl"), kvcrVersion=version("kvcr"),
                  capability=list(torch.cuda.get_device_capability(0)), device=torch.cuda.get_device_name(0),
                  ucxTls=os.environ.get("UCX_TLS"))
    if result["architecture"] != "aarch64" or core != EXPECTED_CORE or result["capability"] != [10, 7] or result["nixlVersion"] != "1.5.2":
        raise ValueError("Unexpected KVCR, NIXL or Rubin runtime")
    total = LAYER_BYTES * LAYERS
    pinned = torch.empty(total + PAGE, dtype=torch.uint8, pin_memory=True)
    offset = -pinned.data_ptr() % PAGE
    host = pinned[offset:offset + total]
    if not host.is_pinned() or host.data_ptr() % PAGE:
        raise ValueError("POSIX staging must have page-aligned registered host memory")
    gpu = torch.empty(total, dtype=torch.uint8, device="cuda:0")
    payload = payloads()
    result.update(phase="native-timing", pairs=[])
    with TemporaryDirectory(dir="/scratch", prefix="dynolean-staged-") as directory:
        # Reuse one path and identical file contents across all arms. A fresh KVCR core
        # and destination poison make the test independent of previous G2 or GPU state.
        source_file = Path(directory) / "g3.data"
        batched = result["kind"] == "kvcr-rubin-g3-batched"
        trial(torch, host, gpu, source_file, payload, "whole", LAYERS if batched else 1)
        trial(torch, host, gpu, source_file, payload, "layered", LAYERS)
        if batched:
            trial(torch, host, gpu, source_file, payload, "batched-tail", LAYERS)
        for index in range(PAIRS):
            cases = (1, LAYERS) if index % 2 == 0 else (LAYERS, 1)
            comparisons = ("AA", "AB") if index % 4 in (0, 3) else ("AB", "AA")
            if batched:
                cases = (LAYERS,)
                sequence = ("AA", "AB", "AC")
                rotation = index % len(sequence)
                comparisons = sequence[rotation:] + sequence[:rotation]
            order = ("stock", "other") if index % 2 == 0 else ("other", "stock")
            for requested in cases:
                for comparison in comparisons:
                    other_plan = {"AA": "whole", "AB": "layered", "AC": "batched-tail"}[comparison]
                    arms = {name: trial(torch, host, gpu, source_file, payload,
                                        other_plan if name == "other" else "whole", requested)
                            for name in order}
                    result["pairs"].append({"pair": index, "requestedLayers": requested,
                                            "comparison": comparison, "order": order, "arms": arms})


if __name__ == "__main__":
    target = Path("/output/staged-result.json")
    batched = os.environ.get("DYNOLEAN_STAGING_POLICIES") == "batched"
    result = {"schemaVersion": 2 if batched else 1, "kind": "kvcr-rubin-g3-batched" if batched else "kvcr-rubin-g3-staged",
              "jobId": os.environ["SLURM_JOB_ID"],
              "architecture": platform.machine(), "backend": "POSIX", "destination": "pinned-host-to-VRAM",
              "keys": KEYS, "layers": LAYERS, "window": WINDOW, "pairCount": PAIRS, "pageBytes": PAGE,
              "phase": "runtime"}
    try:
        run(result)
        result.update(status="timed", phase="complete")
    except Exception as exc:
        result.update(status="unqualified", errorType=type(exc).__name__, error=str(exc))
        raise
    finally:
        temporary = target.with_suffix(".part")
        temporary.write_text(json.dumps(result) + "\n")
        temporary.replace(target)
