"""Time native KVCR Guard promotion and a post-promotion NIXL UCX read."""

from __future__ import annotations

import argparse
import ctypes
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import platform
import signal
from statistics import median
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, monotonic_ns, sleep

from experiments.kvcr_journal_bench import JOURNAL_FILE, STOCK_REVISION, provenance


TIMEOUT = 30
BATCH_SIZE = 128
JOURNAL_BYTES = 2 * 1024 * 1024
ADOPTION_FILE = "src/kvcr/backends/local_dram_pools.py"
RESULT_PREFIX = "DYNO_KVCR_RESULT="
MODULE = "experiments.kvcr_guard_failover"
STAGES = ("death_observed", "records_recovered", "records_adopted", "serving")


def load_kvcr(checkout: Path, unique_router_hashes: bool):
    sys.path[:0] = [str(checkout / "src"), str(checkout / "tests/unit")]
    import test_guard_integration as native

    native.kvcr_progress._STARTUP_TIMEOUT_SECONDS = TIMEOUT
    if unique_router_hashes:
        # Multiplication by an odd integer permutes the 63-bit hash space.
        native._KEY_ADAPTER.encode_to_router = (
            lambda key: (int.from_bytes(key, "big") * 0x4f1bbcdc676f2d59) & ((1 << 63) - 1)
        )
    return native


def key(native, index: int):
    return native.BlockKey(index.to_bytes(8, "big"))


def payload(index: int, size: int) -> bytes:
    return struct.pack("<Q", index + 1) * (size // 8)


def primary(native, socket_path: str, port: int, blocks: int) -> None:
    layout = native._real_nixl_layout(False)
    size = layout[0][1]
    framework = ctypes.create_string_buffer(size * BATCH_SIZE)
    client = native._make_kvcr(socket_path, None, port, "guard-benchmark-primary",
                               framework=framework, pool_layouts=layout)
    for start in range(0, blocks, BATCH_SIZE):
        deposits = {}
        for slot, index in enumerate(range(start, min(start + BATCH_SIZE, blocks))):
            ctypes.memmove(ctypes.addressof(framework) + slot * size, payload(index, size), size)
            deposits[key(native, index)] = native._real_nixl_refs(client.config.nixl_agent_name, layout, slot)
        operation = client.deposit(deposits)
        results = dict(native._poll_until(client, bool, timeout=TIMEOUT))[operation]
        if set(results) != set(deposits) or not all(result.success for result in results.values()):
            raise RuntimeError(f"Primary did not deposit every block in batch {start}")
    print("ready", flush=True)
    signal.pause()
    raise RuntimeError("Benchmark primary was expected to die by SIGKILL")


class PromotionStages(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.stages = {}
        self.serving = Event()

    def emit(self, record: logging.LogRecord) -> None:
        if record.msg.startswith("KVCR_EVENT guard_promotion_stage"):
            stage, _, _, _, stamp, cpu = record.args
            self.stages[stage] = {"ns": stamp, "threadCpuNs": cpu}
            if stage == "serving":
                self.serving.set()


def peer(native, destination, layout):
    pinning = native.FakePrimaryPinning()
    return native.KVCR(
        native.KVCRConfig(nixl_agent_name="guard-benchmark-peer", pool_layouts=layout, nixl_listen_port=0),
        native.KVCRBindings(pinning.request_pin, pinning.poll_pin_results, pinning.release_pin,
                            key_adapter=native._KEY_ADAPTER,
                            framework_control=native.ZmqPeerControlChannel("127.0.0.1", native.free_port(), "127.0.0.1")),
        native.KVCRBackendConfigs(framework_regions=native._real_nixl_regions(ctypes.addressof(destination), layout),
                                  remote_fw_dram=native.RemoteFWDramOptions(eager_ctrl_connect=False)),
    )


def read_after_promotion(native, target, address, layout, probe: int) -> int:
    served = key(native, probe)
    block_hash = native._KEY_ADAPTER.encode_to_router(served)
    target.submit_hint(native._router_hint(address, (block_hash,)), "post-promotion-probe")
    operation = target.deliver({served: native._real_nixl_refs(target.config.nixl_agent_name, layout)},
                               request_id="post-promotion-probe")
    deadline = monotonic() + TIMEOUT
    while monotonic() < deadline:
        result = dict(target.poll_completed()).get(operation)
        if result is not None:
            if not result[served].success:
                raise RuntimeError(f"Peer read failed for block {probe}: {result[served]}")
            return monotonic_ns()
        sleep(0.0001)
    raise TimeoutError("Peer failed to receive a completion after promotion")


def exercise(native, checkout: Path, service, profile: str, blocks: int, cpus: list[int], stages,
             unique_router_hashes: bool) -> dict:
    guard = service._registry._guards[0]
    if profile == "full-backlog":
        # Hold just the background mirror. Promotion still uses the production drain.
        guard._recovery.poll = lambda: False
    port = native.free_port()
    layout = native._real_nixl_layout(False)
    size = layout[0][1]
    destination = ctypes.create_string_buffer(b"\xff" * size, size)
    target = peer(native, destination, layout)
    try:
        command = ["taskset", "-c", str(cpus[-1]), sys.executable, "-B", "-m", MODULE,
                   str(checkout), "--primary", str(service.socket_path), str(port), "--blocks", str(blocks)]
        if unique_router_hashes:
            command.append("--unique-router-hashes")
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            try:
                native._await_marker(child, "ready", TIMEOUT)
                journal = guard._recovery._journal
                if profile == "caught-up":
                    native._wait_until(lambda: journal._published.load_acquire() == journal._consumed.load_acquire(),
                                       timeout=TIMEOUT)
                published = journal._published.load_acquire()
                consumed = journal._consumed.load_acquire()
                if not (0 < published and consumed == (published if profile == "caught-up" else 0)):
                    raise RuntimeError("Unexpected recovery journal backlog at kill")
                kill_ns = monotonic_ns()
                child.kill()
                if not stages.serving.wait(TIMEOUT):
                    raise TimeoutError(f"Guard did not promote: {stages.stages}")
                probe = blocks - 1
                read_ns = read_after_promotion(native, target, f"tcp://127.0.0.1:{port}", layout, probe)
                if child.wait(timeout=TIMEOUT) != -signal.SIGKILL:
                    raise RuntimeError("Primary did not die by SIGKILL")
                if destination.raw != payload(probe, size):
                    raise RuntimeError("Guard served incorrect KV bytes")
                keys = tuple(key(native, index) for index in range(blocks + 1))
                query = guard._core.query(keys)
                if query != [(native.QueryStatus.HIT, native.CacheTier.LOCAL_G2)] * blocks + [(native.QueryStatus.MISS, None)]:
                    raise RuntimeError("Guard recovery has missing keys or exposes an uncommitted key")
                if set(guard._core._block_record_map) != set(keys[:-1]):
                    raise RuntimeError("Guard index differs from the committed set")
                hash_buckets = len(guard._core._block_hash_map)
                if unique_router_hashes and (hash_buckets != blocks or any(
                    guard._core._block_hash_map.get(native._KEY_ADAPTER.encode_to_router(key)) != key
                    for key in keys[:-1]
                )):
                    raise RuntimeError("Guard router hash index differs from the committed set")
                return {"killedNs": kill_ns, "readNs": read_ns, "stages": stages.stages,
                        "publishedBytes": published, "consumedBytes": consumed,
                        "mapping": type(guard._recovery.attachment._require_mapping()).__name__,
                        "recoveredBlocks": len(guard._core._block_record_map),
                        "routerHashBuckets": hash_buckets,
                        "absentBlockMissing": query[-1][0] == native.QueryStatus.MISS,
                        "probeBlock": probe, "probeBytes": size,
                        "probeWords": [word for (word,) in struct.iter_unpack("<Q", destination.raw)]}
            finally:
                if child.poll() is None:
                    child.kill()
    finally:
        target.close()


def sample(checkout: Path, profile: str, blocks: int, cpus: list[int], unique_router_hashes: bool) -> dict:
    os.sched_setaffinity(0, set(cpus[:-1]))
    native = load_kvcr(checkout, unique_router_hashes)
    logger = logging.getLogger("kvcr.service.guard")
    stages = PromotionStages()
    logger.addHandler(stages)
    logger.setLevel(logging.DEBUG)
    with TemporaryDirectory(prefix="dyno-kvcr-") as directory:
        path = Path(directory)
        service = native._KVCRService(path / "guard.sock", path, 1,
                                      (blocks * os.sysconf("SC_PAGE_SIZE"),), native._DIGEST,
                                      journal_bytes=JOURNAL_BYTES)
        server = Thread(target=service.serve_forever)
        server.start()
        try:
            return exercise(native, checkout, service, profile, blocks, cpus, stages, unique_router_hashes)
        finally:
            service.shutdown()
            server.join(timeout=TIMEOUT)
            service.close()
            if server.is_alive():
                raise RuntimeError("KVCR Service did not shut down")


def validate_sources(stock: Path, candidate: Path) -> dict:
    checkouts = {"stock": stock, "candidate": candidate}
    sources = {arm: provenance(path) for arm, path in checkouts.items()}
    if sources["stock"]["revision"] != STOCK_REVISION:
        raise ValueError(f"Stock must be KVCR {STOCK_REVISION}")
    for path in checkouts.values():
        def git(*args):
            return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

        if git("status", "--porcelain", "--", "src", "tests/unit", "uv.lock", "pyproject.toml"):
            raise ValueError(f"Use a clean KVCR source and test tree at {path}")
        changed = git("diff", "--name-only", STOCK_REVISION, "HEAD").splitlines()
        if len(changed) > 1 or set(changed) - {JOURNAL_FILE, ADOPTION_FILE}:
            raise ValueError("Change only the journal reader or the recovery slot adopter per trial")
    return sources


def metrics(row: dict) -> dict:
    stage = row["stages"]
    death, recovered, adopted, serving = (stage[name]["ns"] for name in STAGES)
    return {"killToServingMs": (serving - row["killedNs"]) / 1e6,
            "killToWarmReadMs": (row["readNs"] - row["killedNs"]) / 1e6,
            "deathDetectionMs": (death - row["killedNs"]) / 1e6,
            "fenceAndDrainMs": (recovered - death) / 1e6,
            "adoptionMs": (adopted - recovered) / 1e6,
            "backupStartMs": (serving - adopted) / 1e6,
            "peerReadAfterServingMs": (row["readNs"] - serving) / 1e6}


def summarize(rows) -> dict:
    return {metric: {"stockMedianMs": round(median(stock[metric] for stock, _ in rows), 3),
                     "candidateMedianMs": round(median(candidate[metric] for _, candidate in rows), 3),
                     "medianPairedPercent": round(median((candidate[metric] / stock[metric] - 1) * 100
                                                         for stock, candidate in rows), 2)}
            for metric in rows[0][0]}


def compare(args) -> dict:
    arms = {"stock": args.stock, "candidate": args.candidate}
    sources = validate_sources(**arms)
    runs = {}
    for profile in ("caught-up", "full-backlog"):
        pairs = []
        trials = []
        for pair in range(-1, args.pairs):
            order = tuple(arms) if pair % 2 == 0 else tuple(reversed(arms))
            observations = {}
            for arm in order:
                print(f"{profile} pair {pair + 1}/{args.pairs} {arm}", file=sys.stderr, flush=True)
                command = [sys.executable, "-B", "-m", MODULE, str(arms[arm]), "--sample", profile,
                           "--blocks", str(args.blocks), "--cpus", *map(str, args.cpus)]
                if args.unique_router_hashes:
                    command.append("--unique-router-hashes")
                output = subprocess.check_output(command, text=True, timeout=4 * TIMEOUT)
                receipt, = (line.removeprefix(RESULT_PREFIX) for line in output.splitlines()
                            if line.startswith(RESULT_PREFIX))
                observations[arm] = json.loads(receipt)
            if pair < 0:
                continue
            stock, candidate = (observations[arm] for arm in arms)
            if any(stock[field] != candidate[field] for field in (
                "mapping", "publishedBytes", "consumedBytes", "routerHashBuckets"
            )):
                raise ValueError("The matched arms changed journal workload or mapping")
            trials.extend({"arm": arm, **observations[arm]} for arm in order)
            pairs.append((metrics(stock), metrics(candidate)))
        runs[profile] = {"metrics": summarize(pairs), "trials": trials}
    if sources != validate_sources(**arms):
        raise ValueError("KVCR sources changed during the run")
    return {"schemaVersion": 1, "kind": "kvcr-guard-failover", "architecture": platform.machine(),
            "pythonVersion": platform.python_version(), "nixlVersion": version("nixl"), "sources": sources,
            "blocks": args.blocks, "blockBytes": os.sysconf("SC_PAGE_SIZE"), "journalBytes": JOURNAL_BYTES,
            "routerHashMode": "unique" if args.unique_router_hashes else "low-byte",
            "ucxTransports": os.environ.get("UCX_TLS"), "cpus": args.cpus, "pairCount": args.pairs, "runs": runs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=lambda path: Path(path).resolve())
    parser.add_argument("candidate", type=lambda path: Path(path).resolve(), nargs="?")
    parser.add_argument("--blocks", type=int, default=8192)
    parser.add_argument("--cpus", type=int, nargs=3)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--unique-router-hashes", action="store_true",
                        help="use distinct router hashes instead of the upstream test's low-byte collisions")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample", choices=("caught-up", "full-backlog"), help=argparse.SUPPRESS)
    parser.add_argument("--primary", nargs=2, metavar=("SOCKET", "PORT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.primary:
        path, port = args.primary
        primary(load_kvcr(args.stock, args.unique_router_hashes), path, int(port), args.blocks)
    if not args.cpus or len(set(args.cpus)) != 3 or not set(args.cpus) <= os.sched_getaffinity(0):
        parser.error("select three distinct allowed CPUs")
    if args.blocks < 2 or args.pairs < 2:
        parser.error("use at least two blocks and pairs")
    if args.sample:
        result = sample(args.stock, args.sample, args.blocks, args.cpus, args.unique_router_hashes)
        print(RESULT_PREFIX + json.dumps(result))
        return
    if not args.candidate or not args.output:
        parser.error("provide a candidate checkout and an output path")
    args.output.write_text(json.dumps(compare(args), indent=2) + "\n")


if __name__ == "__main__":
    main()
