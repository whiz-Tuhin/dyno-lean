"""Seal the private GLM c504 engine build on the accessible Rubin release image."""

import argparse
from hashlib import file_digest
import importlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

from .prepare_glm_rubin_overlap import CLIENT_REVISION, ENGINE_REVISION
from .qualify_glm_nixl_descriptor_drain import RUBIN_ADAPTER_SHA256, RUBIN_MOVER_SHA256
from .stage_glm_peer_overlap import ADAPTER, MOVER


PRIVATE_ROOT = PurePosixPath("/lustre/fsw/coreai_comparch_aarwlt/tkhare")
SOURCE_STAGE = PRIVATE_ROOT / "dyno-lean-glm-rubin-rebuild-e3962ebb5f"
SOURCE_MANIFEST = "9960d73356fb2b30211d3e96468ec1e27b80912952c0f57d719db0412abfca97"
BUILD_DRIVER = "97436301776adc34a72756d7a6425cd3884226413460f71705d28beed02a917d"
CLUSTER_DRIVER = "a39b5c643ddf88f045563b828fc70052a9c587aa36a32f42a0222938268579c4"
BTK_REVISION = "539ef38a1313571fee59fe53859691913a1b72a8"
RELEASE_IMAGE = ("nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@"
                 "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4")
PACKAGE_NAME = "trtllm-e3962ebb5f-release-fb77e228e154-sm107.sqsh"
DEPENDENCY_FILES = ("dependencies.sha256", "mooncake/lib/libtransfer_engine.so", "tools/git-lfs")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dependency_stage(job):
    manifest = job["inputManifestSha256"]
    if ((job["cluster"], job["state"], job["collection"], job["exitCode"]) != ("rhea", "COMPLETED", "checked", "0:0")
            or not re.fullmatch(r"\d+", job["jobId"]) or not re.fullmatch(r"[a-f0-9]{64}", manifest)
            or set(job["outputSha256"]) != set(DEPENDENCY_FILES)
            or not all(re.fullmatch(r"[a-f0-9]{64}", value) for value in job["outputSha256"].values())):
        raise ValueError("a checked native Rubin dependency build is required")
    return PRIVATE_ROOT / f"dyno-lean-glm-rubin-dependencies-{manifest[:12]}" / f"job-{job['jobId']}"


def engine_commands(runtime):
    if digest(runtime / "build_image.py") != BUILD_DRIVER or digest(runtime / "clusterlib.py") != CLUSTER_DRIVER:
        raise ValueError("the engine build must use the pinned CI scripts")
    sys.path.insert(0, str(runtime.resolve()))
    try:
        driver = importlib.import_module("build_image")
    finally:
        sys.path.pop(0)
    sources = Path("/dyno-source/sources")
    engine, toolkit, client = (sources / entry for entry in ("tekit.git", "benchmarking_toolkit.git", "agentx-aiperf.git"))
    return driver.build_container_shell_command(
        engine.as_uri(), ENGINE_REVISION, engine, "107-real", "aarch64",
        build_wheel_extra_args=("--nvrtc_dynamic_linking", "--extra-cmake-vars", "NIXL_ROOT=/opt/nvidia/nvda_nixl",
                                "--extra-cmake-vars", "MOONCAKE_ROOT=/usr/local/Mooncake"),
        btk_repo=toolkit, btk_repo_url=toolkit.as_uri(), btk_commit=BTK_REVISION,
        agentx_aiperf_repo=client, agentx_aiperf_repo_url=client.as_uri(), agentx_aiperf_commit=CLIENT_REVISION,
    )


def prepare(runtime, job, output):
    dependencies = dependency_stage(job)
    commands = engine_commands(runtime)
    output.mkdir(parents=True, exist_ok=False)
    bootstrap = """#!/usr/bin/env bash
set -euo pipefail
test "$(uname -m)" = aarch64
# Match the dependencies that the native Mooncake build added to this base.
apt-get -o Acquire::Retries=1 -o Acquire::http::Timeout=15 update
DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=1 -o Acquire::http::Timeout=15 \\
    install -y --no-install-recommends libcurl4-openssl-dev libgtest-dev libhiredis-dev \\
    libjsoncpp-dev liblzma-dev libssl-dev libunwind-dev libyaml-cpp-dev
install -m 755 /dyno-deps/tools/git-lfs /usr/local/bin/git-lfs
git lfs version
mkdir -p /usr/local/Mooncake
cp -a /dyno-deps/mooncake/. /usr/local/Mooncake/
printf '%s\\n' /usr/local/Mooncake/lib > /etc/ld.so.conf.d/dyno-lean-mooncake.conf
ldconfig
ldd /usr/local/Mooncake/lib/libtransfer_engine.so | tee /dyno-output/mooncake.ldd
if grep -Fq 'not found' /dyno-output/mooncake.ldd; then exit 1; fi
"""
    (output / "engine.sh").write_text(bootstrap + commands + "\npython3 -B /dyno-plan/readback.py\n")
    readback = f"""from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path

import tensorrt_llm
import torch

expected = {{"{ADAPTER}": "{RUBIN_ADAPTER_SHA256}", "{MOVER}": "{RUBIN_MOVER_SHA256}"}}
paths = {{"{ADAPTER}": Path(tensorrt_llm.__file__).parent.parent / "{ADAPTER}",
         "{MOVER}": Path(find_spec('kv_pool').origin).parent.parent / "{MOVER}"}}
actual = {{key: sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}}
if actual != expected or torch.cuda.get_device_capability() != (10, 7):
    raise ValueError(f"The installed GLM engine disagrees with its source pins or Rubin target: {{actual}}")
if Path('/opt/agentx_aiperf_commit').read_text().strip() != '{CLIENT_REVISION}':
    raise ValueError('The installed AgentX client revision differs')
print(torch.cuda.get_device_name(), torch.version.cuda)
Path('/dyno-output/engine-readback.json').write_text(json.dumps({{
    'sourceRevision': '{ENGINE_REVISION}', 'clientRevision': '{CLIENT_REVISION}', 'cudaCapability': [10, 7],
    'sourceSha256': actual, 'torchVersion': torch.__version__, 'cudaVersion': torch.version.cuda,
}}, sort_keys=True) + '\\n')
"""
    (output / "readback.py").write_text(readback)
    dependency_digests = "".join(f"{job['outputSha256'][name]}  {name}\n" for name in DEPENDENCY_FILES)
    (output / "dependencies.expected.sha256").write_text(dependency_digests)
    launch = f"""#!/usr/bin/env bash
set -euo pipefail
umask 077
plan=${{1:?}}
manifest=${{2:?}}
output="$plan/job-${{SLURM_JOB_ID:?}}"
mkdir "$output"
source_stage={SOURCE_STAGE}
dependencies={dependencies}
(cd "$plan" && printf '%s  inputs.sha256\\n' "$manifest" | sha256sum --strict -c - && sha256sum --strict --quiet -c inputs.sha256)
(cd "$source_stage" && printf '%s  build-inputs.sha256\\n' {SOURCE_MANIFEST} | sha256sum --strict -c - && sha256sum --strict --quiet -c build-inputs.sha256)
(cd "$dependencies" && sha256sum --strict -c "$plan/dependencies.expected.sha256" && sed 's@  /output/@  @' dependencies.sha256 | sha256sum --strict --quiet -c -)
image="$output/{PACKAGE_NAME}"
partial="$output/partial.sqsh"
trap 'rm -f -- "$partial"' EXIT
srun --mpi=none --nodes=1 --ntasks=1 --container-image={RELEASE_IMAGE} --container-save="$partial" \\
    --no-container-mount-home --container-remap-root \\
    --container-mounts="$source_stage:/dyno-source:ro,$dependencies:/dyno-deps:ro,$plan:/dyno-plan:ro,$output:/dyno-output:rw" \\
    /bin/bash /dyno-plan/engine.sh
test -s "$output/engine-readback.json"
test -s "$partial"
mv "$partial" "$image"
(cd "$output" && sha256sum {PACKAGE_NAME} engine-readback.json mooncake.ldd > completed.sha256)
"""
    (output / "launch.sbatch").write_text(launch)
    plan = {"schemaVersion": 1, "kind": "glm-rubin-alternate-engine-build", "sourceRevision": ENGINE_REVISION,
            "sourceManifestSha256": SOURCE_MANIFEST, "dependencyJobId": job["jobId"],
            "dependenciesSha256": job["outputSha256"], "releaseImage": RELEASE_IMAGE,
            "outputImageName": PACKAGE_NAME}
    (output / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    files = sorted(output.iterdir())
    (output / "inputs.sha256").write_text("".join(f"{digest(path)}  {path.name}\n" for path in files))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "dependency-receipt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.runtime, json.loads(args.dependency_receipt.read_bytes()), args.output), sort_keys=True))
