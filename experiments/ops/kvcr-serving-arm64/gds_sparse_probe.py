"""Probe one exact KVCR G3 read into GPU memory with cuFile compatibility disabled."""

from contextlib import closing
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
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def probe(receipt):
    import torch
    from kvcr import KVCR, KVCRBindings
    from kvcr.backends.local_disk import _G3Residency
    from kvcr.config import G3Options, KVCRBackendConfigs, KVCRConfig, LocalDramOptions
    from kvcr.runtime.core import _BlockRecord, _KVCRCore
    from kvcr.service.recovery_journal import install_recovery_records
    from kvcr.types import BlockKey, CacheTier, MemoryRef, QueryStatus, RegionDescriptor

    receipt.update(nixlVersion=version("nixl"), kvcrVersion=version("kvcr"), gpuName=torch.cuda.get_device_name(0),
                   cudaCapability=list(torch.cuda.get_device_capability(0)),
                   coreSha256=hashlib.sha256(Path(inspect.getfile(_KVCRCore)).read_bytes()).hexdigest())
    if (receipt["architecture"] != "aarch64" or receipt["cudaCapability"] != [10, 7]
            or receipt["coreSha256"] != "7bf41fc3f6a97e6d2a4fa9854885190c061f6ec571c63dc8c3d7663ff5d9663f"
            or receipt["nixlVersion"] != "1.5.2"):
        raise ValueError("Runtime differs from the pinned Vera Rubin KVCR preflight")
    conf = json.loads(Path(os.environ["CUFILE_ENV_PATH_JSON"]).read_bytes())
    if conf["properties"]["allow_compat_mode"] is not False or os.environ["CUFILE_ALLOW_COMPAT_MODE"] != "false":
        raise ValueError("cuFile compatibility fallback must be disabled")
    receipt["cuFileCompatMode"] = False
    page = os.sysconf("SC_PAGE_SIZE")
    allocation = torch.empty(3 * page, dtype=torch.uint8, device="cuda:0")
    offset = -allocation.data_ptr() % page
    device = allocation[offset:offset + 2 * page]
    device.fill_(255)
    torch.cuda.synchronize()
    agent, key = "dynolean-rubin-gds", BlockKey(b"two-layer-disk-key")
    labels = ("p:l0", "p:l1")
    expected = (bytes([19]) * page, bytes([61]) * page)
    receipt.update(phase="init-gds", pageBytes=page)
    with (TemporaryDirectory(dir="/scratch", prefix="dynolean-gds-") as directory,
          mmap.mmap(-1, page) as local):
        address = ctypes.addressof(ctypes.c_char.from_buffer(local))
        with closing(KVCR(
            KVCRConfig(nixl_agent_name=agent, pool_layouts=[("p", page)], nixl_listen_port=0),
            KVCRBindings(key_adapter=SimpleNamespace(encode_to_router=lambda _: 1)),
            KVCRBackendConfigs(framework_regions=[RegionDescriptor(addr=device.data_ptr(), size=page, count=2,
                                                                  mem_type="VRAM", label="p:*")],
                               local_dram=LocalDramOptions([("p", address, page)]),
                               g3=G3Options(paths=(Path(directory) / "kv-cache.data",), capacity_bytes_per_file=4 * page,
                                            backend="GDS_MT")),
        )) as api:
            g3 = api._core._g3
            if not all(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT for fd in g3._direct_fds):
                raise ValueError("G3 native descriptors lack O_DIRECT")
            file = g3._owner_fds[0]
            for index, payload in enumerate(expected):
                if os.pwrite(file, payload, index * page) != page:
                    raise OSError("G3 fixture seed was short")
            os.fsync(file)
            record = _BlockRecord(g3=_G3Residency(labels, (0, 1)))
            install_recovery_records(api._core, {key: record})
            receipt.update(phase="gds-sparse-read", oDirect=True, layers=[])
            for layer, destination in ((1, 0), (0, 1)):
                if api.query((key,)) != [(QueryStatus.FETCHABLE, CacheTier.G3)]:
                    raise ValueError("Expected a solely disk-resident source")
                begin = time.monotonic_ns()
                handle = api.deliver({key: [MemoryRef(end_point_name=agent, label=labels[layer], element_index=destination)]})
                while True:
                    results = dict(api.poll_completed())
                    if handle in results:
                        if set(results) != {handle} or set(results[handle]) != {key} or not results[handle][key].success:
                            raise ValueError("KVCR GDS delivery reported failure")
                        break
                    if time.monotonic_ns() - begin > 8_000_000_000:
                        raise TimeoutError("KVCR GDS delivery did not complete")
                    time.sleep(.0001)
                torch.cuda.synchronize()
                payload = device[destination * page:(destination + 1) * page].cpu().numpy().tobytes()
                if payload != expected[layer] or record.g3.claim_count or record.local_dram is not None:
                    raise ValueError("Wrong GPU bytes, a leaked claim, or unintended G2 fill")
                if len(receipt["layers"]) == 0 and not bool((device[page:] == 255).all()):
                    raise ValueError("Delivery modified an unrelated GPU destination")
                receipt["layers"].append({"label": labels[layer], "destinationSlot": destination, "bytes": page,
                                          "sha256": hashlib.sha256(payload).hexdigest()})
            if device.cpu().numpy().tobytes() != expected[1] + expected[0]:
                raise ValueError("A later read modified the earlier destination")


if __name__ == "__main__":
    target = Path("/output/gds-result.json")
    result = {"schemaVersion": 1, "kind": "kvcr-rubin-gds-sparse-probe", "jobId": os.environ["SLURM_JOB_ID"],
              "architecture": platform.machine(), "backend": "GDS_MT", "destination": "VRAM", "phase": "runtime"}
    try:
        probe(result)
        result.update(status="exact-gds-backend-read", phase="complete")
    except Exception as error:
        result.update(status="unqualified", errorType=type(error).__name__, error=str(error))
        raise
    finally:
        partial = target.with_suffix(".part")
        partial.write_text(json.dumps(result, indent=2) + "\n")
        partial.replace(target)
