"""Stage matched KVCR wheels and a pinned ARM64 vLLM runtime probe."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VERSION = "1.8.0.dev20261203"
OCI_INDEX = "sha256:d1fdd7c61c747b95f00d537e5209733025e207e32b6af81ab3028ccf424cbef0"
OCI_ARM64 = "sha256:d23cd898706aaf511fe2bf57cd248c3685dbd8436c4a99b647e7ae287efe2152"
PACKAGE = {
    f"ai_dynamo-{VERSION}-py3-none-any.whl": "3b56eacb8c62457433a75463831a3d6b6f7b052bea29ac2a44a527f455a0bc7b",
    f"ai_dynamo_runtime-{VERSION}-cp311-abi3-manylinux_2_28_aarch64.whl":
        "a6e81c24d412683fda4de40a1a711c704b67e93b54f9cef4a2cba3762edca50e",
}
ALLOCATOR = "kvcr/backends/local_dram_pools.py"
CORE = "kvcr/runtime/core.py"
EXPECTED_CHANGES = {"parent": {ALLOCATOR, CORE}, "candidate": {ALLOCATOR, CORE}}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(checkout, *args):
    return subprocess.check_output(["git", "-C", str(checkout), *args], text=True, timeout=15).strip()


def build_wheel(checkout, output, cache, source):
    if git(checkout, "status", "--porcelain") or git(checkout, "rev-parse", "HEAD") != source["revision"]:
        raise ValueError("KVCR checkout differs from the benchmark source")
    for file, key in ((ALLOCATOR, "allocatorSha256"), (CORE, "coreSha256")):
        if sha256(checkout / "src" / file) != source[key]:
            raise ValueError(f"KVCR {file} differs from the benchmark source")
    subprocess.run(["uv", "build", "--offline", "--cache-dir", str(cache), "--wheel", "--out-dir", str(output),
                    str(checkout)], env=dict(os.environ, SOURCE_DATE_EPOCH="1796774400"), timeout=90, check=True)
    [wheel] = output.glob("kvcr-*-py3-none-any.whl")
    with ZipFile(wheel) as package:
        members = {name: hashlib.sha256(package.read(name)).hexdigest() for name in package.namelist()
                   if not name.endswith(".dist-info/RECORD")}
    if members[ALLOCATOR] != source["allocatorSha256"] or members[CORE] != source["coreSha256"]:
        raise ValueError("KVCR wheel lost the pinned source files")
    return {"revision": source["revision"], "file": str(wheel.relative_to(output.parent)), "sha256": sha256(wheel),
            "allocatorSha256": members[ALLOCATOR], "coreSha256": members[CORE]}, members


def manifest(stock, other):
    return {file for file in stock.keys() | other.keys() if stock.get(file) != other.get(file)}


def prepare(args):
    output = args.output.resolve()
    output.mkdir()
    source = json.loads((ROOT / "experiments/results/kvcr-g2-single-pool-demand.json").read_bytes())["sources"]
    wheels = {}
    members = {}
    for name in ("stock", "parent", "candidate"):
        wheels[name], members[name] = build_wheel(getattr(args, name).resolve(), output / name,
                                                  args.cache.resolve(), source[name])
    for name, changes in EXPECTED_CHANGES.items():
        if manifest(members["stock"], members[name]) != changes:
            raise ValueError(f"{name} does not isolate the expected KVCR changes from upstream")
    if manifest(members["parent"], members["candidate"]) != {ALLOCATOR}:
        raise ValueError("The isolated candidate must only alter KVCR's pool allocator")

    common = output / "common"
    common.mkdir()
    native_core = None
    for file, digest in PACKAGE.items():
        path = args.downloads / file
        if sha256(path) != digest:
            raise ValueError(f"Unexpected Dynamo wheel {file}")
        if "aarch64" in file:
            with ZipFile(path) as wheel:
                raw = wheel.read("dynamo/_core.abi3.so")
            if raw[:6] != b"\x7fELF\x02\x01" or int.from_bytes(raw[18:20], "little") != 183:
                raise ValueError("Dynamo native wheel does not contain a little-endian ARM64 ELF")
            native_core = hashlib.sha256(raw).hexdigest()
        shutil.copyfile(path, common / file)
    for file in ("preflight.sbatch", "probe.py"):
        shutil.copyfile(HERE / file, output / file)
    result = {"schemaVersion": 1, "kind": "kvcr-serving-arm64-packet", "vllmVersion": "0.35.0", "nixlVersion": "1.5.2",
              "image": {"repository": "vllm/vllm-openai", "indexDigest": OCI_INDEX, "arm64Digest": OCI_ARM64},
              "dynamoVersion": VERSION, "dynamoWheels": PACKAGE, "dynamoCoreSha256": native_core, "kvcrWheels": wheels}
    (output / "packet.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"{sha256(path)}  {path.relative_to(output)}\n" for path in sorted(output.rglob("*")) if path.is_file()]
    checksums = output / "inputs.sha256"
    checksums.write_text("".join(lines))
    print(json.dumps({**result, "inputsSha256": sha256(checksums)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stock", "parent", "candidate", "downloads", "cache", "output"):
        parser.add_argument(name, type=Path)
    prepare(parser.parse_args())
