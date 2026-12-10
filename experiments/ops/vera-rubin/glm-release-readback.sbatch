#!/usr/bin/env bash
set -euo pipefail
umask 077

plan=${1:?sealed release readback directory}
digest=${2:?release readback manifest digest}
source_stage=/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-glm-rubin-rebuild-e3962ebb5f
dependency_stage=${3:?checked dependency build directory}
image=nvcr.io/nvidia/tensorrt-llm/release:glm5.3-1.4.0rc5.dev202612011737@sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4

test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
(cd "$plan" && printf '%s  inputs.sha256\n' "$digest" | sha256sum --strict -c - && sha256sum --strict -c inputs.sha256)
(cd "$source_stage" && printf '%s  build-inputs.sha256\n' 9960d73356fb2b30211d3e96468ec1e27b80912952c0f57d719db0412abfca97 |
  sha256sum --strict -c - && sha256sum --strict --quiet -c build-inputs.sha256)
(cd "$dependency_stage" && sha256sum --strict -c "$plan/dependencies.expected.sha256")
output="$plan/job-${SLURM_JOB_ID:?}"
mkdir "$output"

srun --mpi=none --nodes=1 --ntasks=1 --no-container-mount-home --container-remap-root \
  --container-image="$image" \
  --container-mounts="$plan:/input:ro,$output:/output:rw,$source_stage:/dyno-source:ro,$dependency_stage:/dyno-deps:ro" \
  /bin/bash -se <<'BASH'
set -euo pipefail
python3 -B /input/release_readback.py /output/installed.json
install -m 755 /dyno-deps/tools/git-lfs /usr/local/bin/git-lfs
build=$(mktemp -d /tmp/dyno-lean-glm-source.XXXXXXXX)
trap 'rm -rf -- "$build"' EXIT
source=/dyno-source/sources/tekit.git
git -c safe.directory="$source" -c protocol.file.allow=always clone --no-hardlinks --no-checkout --local "$source" "$build/engine"
cd "$build/engine"
export GIT_LFS_SKIP_SMUDGE=1
revision=e3962ebb5f04581625570c6ded90dace3485919a
git checkout --detach "$revision"
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$source" \
  git lfs pull origin --include='*.a,*.so,*.lib,*.dll,*.xz,*.txz,*cubin.cpp,*.cubin.tar.zst,*KernelMetaInfo.h,*kernelMetaInfo.h'
git submodule update --init --recursive
git rev-parse HEAD > /output/source-revision.txt
test "$(cat /output/source-revision.txt)" = "$revision"
sha256sum tensorrt_llm/_torch/pyexecutor/py_executor.py scripts/build_wheel.py > /output/checkout.sha256
BASH
(cd "$output" && sha256sum installed.json source-revision.txt checkout.sha256 > completed.sha256)
