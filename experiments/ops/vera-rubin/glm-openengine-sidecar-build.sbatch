#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed build stage}
manifest=${2:?sealed manifest digest}
image='docker.io/library/rust:1.96.1-bookworm@sha256:809725748b728a8e1f8621a3c76e49fba8780c16d99ceda20abdb44d32665c30'
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
output="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$output"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$output/input-check.log"
printf '%s\n' "$image" > "$output/image.txt"

srun --mpi=none --nodes=1 --ntasks=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$output:/output:rw" --container-workdir=/output \
  bash -se <<'BUILD' > "$output/build.log" 2>&1
set -euo pipefail
umask 077
test "$(uname -m)" = aarch64
mkdir source cargo protoc cmake target artifacts
tar -xzf /input/source.tar.gz -C source
tar -xzf /input/cargo-registry.tar.gz -C cargo
tar -xzf /input/protoc.crate -C protoc --strip-components=1
unzip -q /input/cmake.whl -d cmake
chmod 700 protoc/bin/protoc cmake/cmake/data/bin/cmake
rust_tools=/usr/local/rustup/toolchains/1.96.1-aarch64-unknown-linux-gnu/bin
test -x "$rust_tools/rustc"
test -x "$rust_tools/cargo"
export CARGO_HOME=/output/cargo CARGO_TARGET_DIR=/output/target CARGO_NET_OFFLINE=true
export PROTOC=/output/protoc/bin/protoc PROTOC_INCLUDE=/output/protoc/include
export CMAKE=/output/cmake/cmake/data/bin/cmake
export CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:?}" CARGO_PROFILE_RELEASE_LTO=false
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8 CARGO_PROFILE_RELEASE_STRIP=symbols
export RUSTC="$rust_tools/rustc"
export PATH="$rust_tools:/output/cmake/cmake/data/bin:$PATH"
"$RUSTC" --version > artifacts/toolchain.txt
grep -E '^rustc 1\.96\.1 ' artifacts/toolchain.txt
"$PROTOC" --version >> artifacts/toolchain.txt
"$CMAKE" --version | head -1 >> artifacts/toolchain.txt
cd source
printf '%s  lib/backends/trtllm/src/client.rs\n' "$(cat /input/stock-client.sha256)" | sha256sum --strict -c -
"$rust_tools/cargo" build --release --locked --offline --no-default-features -p dynamo-trtllm-sidecar --bin dynamo-trtllm-sidecar
cp /output/target/release/dynamo-trtllm-sidecar /output/artifacts/stock
patch --batch --forward -p1 < /input/candidate.patch
printf '%s  lib/backends/trtllm/src/client.rs\n' "$(cat /input/candidate-client.sha256)" | sha256sum --strict -c -
"$rust_tools/cargo" build --release --locked --offline --no-default-features -p dynamo-trtllm-sidecar --bin dynamo-trtllm-sidecar
cp /output/target/release/dynamo-trtllm-sidecar /output/artifacts/candidate
cd /output/artifacts
for arm in stock candidate; do
  readelf -h "$arm" | grep -q 'Machine:.*AArch64'
  "./$arm" --help > "$arm.help.txt"
  grep -Fq -- '--disaggregation-mode' "$arm.help.txt"
done
if cmp -s stock candidate; then
  echo 'The stock and candidate ARM64 sidecars are byte-identical' >&2
  exit 1
fi
sha256sum stock candidate > binaries.sha256
BUILD
