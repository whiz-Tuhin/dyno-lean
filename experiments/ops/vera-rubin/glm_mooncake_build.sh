#!/usr/bin/env bash
set -euo pipefail
umask 077

# Run inside the pinned ARM64 release container with private /input and /output mounts.
test "$(uname -m)" = aarch64
work=$(mktemp -d /tmp/dyno-lean-mooncake.XXXXXX)
jobs=${SLURM_CPUS_PER_TASK:-16}
mkdir -p /output/tools
tar -xOzf /input/git-lfs-linux-arm64-v3.7.1.tar.gz git-lfs-3.7.1/git-lfs > /output/tools/git-lfs
chmod 755 /output/tools/git-lfs
/output/tools/git-lfs version

deps=(build-essential libibverbs-dev libgoogle-glog-dev libgtest-dev libjsoncpp-dev
      libnuma-dev libunwind-dev libssl-dev libyaml-cpp-dev libcurl4-openssl-dev
      libhiredis-dev pkg-config patchelf)
missing=()
for package in "${deps[@]}"; do
    if ! dpkg-query -W -f='${db:Status-Abbrev}' "$package" 2>/dev/null | grep -q '^ii'; then
        missing+=("$package")
    fi
done
if (( ${#missing[@]} )); then
    apt-get -o Acquire::Retries=1 -o Acquire::http::Timeout=15 update
    DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=1 -o Acquire::http::Timeout=15 \
        install -y --no-install-recommends "${missing[@]}"
fi

git clone --quiet --no-hardlinks /input/yalantinglibs.git "$work/yalantinglibs"
git -C "$work/yalantinglibs" checkout --quiet --detach 9c3475251281142e3b11a102e5cfdcc3896d9fa7
cmake -S "$work/yalantinglibs" -B "$work/ylt-build" -DBUILD_EXAMPLES=OFF \
    -DBUILD_BENCHMARK=OFF -DBUILD_UNIT_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$work/ylt-install"
cmake --build "$work/ylt-build" --parallel "$jobs"
cmake --install "$work/ylt-build"

git clone --quiet --no-hardlinks /input/Mooncake.git "$work/Mooncake"
git -C "$work/Mooncake" checkout --quiet --detach b6a841dc78c707ec655a563453277d969fb8f38d
git -C "$work/Mooncake" -c protocol.file.allow=always \
    -c url.file:///input/pybind11.git.insteadOf=https://github.com/pybind/pybind11.git \
    submodule update --init --depth=1
test "$(git -C "$work/Mooncake/extern/pybind11" rev-parse HEAD)" = 58c382a8e3d7081364d2f5c62e7f429f0412743b
cmake -S "$work/Mooncake" -B "$work/mooncake-build" -DUSE_CUDA=ON -DBUILD_SHARED_LIBS=ON \
    -DBUILD_UNIT_TESTS=OFF -DBUILD_EXAMPLES=OFF -DCMAKE_CUDA_ARCHITECTURES=107 \
    -DCMAKE_PREFIX_PATH="$work/ylt-install" -DCMAKE_INSTALL_PREFIX=/output/mooncake
cmake --build "$work/mooncake-build" --parallel "$jobs"
cmake --install "$work/mooncake-build"
test -e /output/mooncake/lib/libtransfer_engine.so
test -d /output/mooncake/include
find /output/mooncake /output/tools -type f -print0 | sort -z | xargs -0 sha256sum > /output/dependencies.sha256
