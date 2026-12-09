#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
runtime=${1:?private Lyris build runtime}
packet=${2:?sealed source packet}
job_id=${SLURM_JOB_ID:?requires a Slurm allocation}
output="$runtime/work/build-$job_id"
image=/lustre/fsw/coreai_comparch_aarwlt/tkhare/np-sidecar-1127/images/vllm-openai_cu134-nightly-f5d93296_linux-arm64_4d0678c5b0f8.sqsh
image_sha=24778905db058b63958711d4ebb4263ef8f413e7f2f93d56a8da6e1fca26134a

(cd "$packet" && sha256sum --strict -c inputs.sha256)
printf '%s  %s\n' "$image_sha" "$image" | sha256sum --strict -c -
mkdir "$output"
mkdir "$output/source" "$output/artifacts"
tar -xzf "$packet/source.tar.gz" -C "$output/source"
cp "$packet"/wheels/ai_dynamo-1.8.0-py3-none-any.whl "$output/artifacts/"
(cd "$output/source" && sha256sum --strict -c "$packet/source.sha256") > "$output/artifacts/source-check.log"

srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-mounts="$runtime/work:/work:rw,$output/source:/work/build-4078975/source:ro,$packet:/packet:ro" bash -se <<'BUILD'
set -euo pipefail
test "$(uname -m)" = aarch64
work=/work/build-4078975
out="/work/build-$SLURM_JOB_ID/artifacts"
exec 9>"$work/kvcr-candidate-build.lock"
flock -w 60 9
export CARGO_TARGET_DIR="$work/target" RUSTUP_HOME="$work/rustup" CARGO_HOME="$work/cargo" TMPDIR="$work/tmp"
export RUSTUP_TOOLCHAIN=1.96.1 CARGO_BUILD_JOBS="$SLURM_CPUS_PER_TASK" CARGO_NET_OFFLINE=true
export PATH="$work/venv/bin:$CARGO_HOME/bin:$work/protobuf/bin:$PATH"
PROTOC=$(command -v protoc)
LIBCLANG_PATH=$(python3 -B -c 'from importlib.metadata import distribution; print(distribution("libclang").locate_file("clang/native/libclang.so").resolve().parent)')
export PROTOC LIBCLANG_PATH BINDGEN_EXTRA_CLANG_ARGS="-resource-dir=$work/clang-resource"
test -r "$LIBCLANG_PATH/libclang.so"

cd "$work/source"
sha256sum --strict -c /packet/source.sha256 > "$out/mounted-source-check.log"
manifest=lib/bindings/python/Cargo.toml
fresh_crates=(dynamo-runtime dynamo-session-affinity dynamo-kv-indexer dynamo-scheduler dynamo-router-host
              dynamo-discovery dynamo-frontend-protocols dynamo-telemetry dynamo-kv-hints dynamo-worker-selection)
clean() {
    for crate in "${fresh_crates[@]}"; do cargo clean --manifest-path "$manifest" --release -p "$crate"; done
}
trap clean EXIT
clean
maturin build --manifest-path "$manifest" --locked --release --interpreter python3 \
    --compatibility linux --features kv-indexer,slot-tracker,select-service,mm-routing --out "$out" \
    2>&1 | tee "$out/build.log"
for crate in "${fresh_crates[@]}"; do grep -Fq "Compiling $crate " "$out/build.log"; done
BUILD

srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-mounts="$packet:/packet:ro,$output/artifacts:/wheels:rw" bash -se <<'CHECK'
set -euo pipefail
umask 077
test "$(uname -m)" = aarch64
overlay=$(mktemp -d)
trap 'rm -rf -- "$overlay"' EXIT
for wheel in /wheels/*.whl; do python3 -m zipfile -e "$wheel" "$overlay"; done
PYTHONPATH="$overlay" python3 -B /packet/check_affinity_wheels.py --architecture aarch64 \
    --package-dir "$overlay" --wheel-dir /wheels --model-path /packet/mocker-model \
    --output /wheels/frontend-readback.json
CHECK
