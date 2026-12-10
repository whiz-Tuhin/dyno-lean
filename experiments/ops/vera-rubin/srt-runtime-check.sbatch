#!/usr/bin/env bash
set -euo pipefail
umask 077

runtime=${1:?private staged runtime}
lock_sha=${2:?Python dependency lock digest}
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
cd "$runtime"
sha256sum --strict -c runtime.sha256
cd srt
test "$(git rev-parse HEAD)" = d02c43a305981443ec612fe968b1693bb831d05d
printf '%s  uv.lock\n' "$lock_sha" | sha256sum --strict -c -
export UV_PROJECT_ENVIRONMENT="$runtime/srt/.venv-compute"
export UV_PYTHON_INSTALL_DIR="$runtime/srt/.python-arm64"
export UV_CACHE_DIR="$runtime/srt/.uv-cache-arm64"
export UV_NO_PROGRESS=1 UV_HTTP_TIMEOUT=15
bin/uv --version
flock -x "$runtime/srt/.venv-compute.lock" bin/uv sync --locked --no-dev --python 3.12
.venv-compute/bin/srtctl --version
.venv-compute/bin/python -c 'import platform; print(platform.python_version(), platform.machine())'
configs/nats-server --version
configs/etcd --version
configs/etcdctl version
