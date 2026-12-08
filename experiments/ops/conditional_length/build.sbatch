#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
umask 077
r=${1:?private runtime}
packet=${2:?sealed packet}
job="$r/work/build-${SLURM_JOB_ID:?}"
old="$r/work/build-4079104/artifacts/ai_dynamo-1.8.0-py3-none-any.whl"
base="$r/work/build-4082306/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl"
image=/lustre/fsw/coreai_comparch_aarwlt/tkhare/np-sidecar-1127/images/vllm-openai_cu134-nightly-f5d93296_linux-arm64_4d0678c5b0f8.sqsh
serve="$r/kvcr-runtime/vllm-v0.34.0-arm64-e40eb982.sqsh"
(cd "$packet" && sha256sum --strict -c inputs.sha256)
printf '%s  %s\n' 24778905db058b63958711d4ebb4263ef8f413e7f2f93d56a8da6e1fca26134a "$image" \
  95fbd8d2e10688fc0c0bf528aec8d4d3dd4555f08b21d850c35ab3c301931d89 "$serve" \
  b70d96337e650977aa365c191d5c95067e980bcb422b4508ffb1a359926a535f "$old" \
  bcb98fb17c0a1f138e36175a919018f27bd1186e07e5b665cd20e359bd2e7972 "$base" | sha256sum --strict -c -
mkdir "$job" "$job/source" "$job/artifacts"
tar -xzf "$packet/source.tar.gz" -C "$job/source"
(cd "$job/source" && sha256sum --strict -c "$packet/source.sha256")
# Mount the private source at the original compiler path for cache reuse. The original checkout is never written.
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-mounts="$r/work:/work:rw,$job/source:/work/build-4078975/source:ro,$packet:/packet:ro" bash -se <<'BUILD'
set -euo pipefail
test "$(uname -m)" = aarch64
w=/work/build-4078975
o="/work/build-$SLURM_JOB_ID/artifacts"
exec 9>"$w/kvcr-candidate-build.lock"
flock -n 9
export CARGO_TARGET_DIR="$w/target" RUSTUP_HOME="$w/rustup" CARGO_HOME="$w/cargo" TMPDIR="$w/tmp"
export RUSTUP_TOOLCHAIN=1.96.1 CARGO_BUILD_JOBS="$SLURM_CPUS_PER_TASK"
export PATH="$w/venv/bin:$CARGO_HOME/bin:$w/protobuf/bin:$PATH"
export PROTOC=$(command -v protoc)
export LIBCLANG_PATH=$(python3 -c 'from importlib.metadata import distribution; print(distribution("libclang").locate_file("clang/native/libclang.so").resolve().parent)')
export BINDGEN_EXTRA_CLANG_ARGS="-resource-dir=$w/clang-resource"
test -r "$LIBCLANG_PATH/libclang.so"
cd "$w/source"
sha256sum --strict -c /packet/source.sha256
m=lib/bindings/python/Cargo.toml
# Drop changed crates before and after to prevent stale patched artifacts in the shared target.
clean() { cargo clean --manifest-path "$m" -p dynamo-worker-selection -p dynamo-frontend-protocols -p dynamo-telemetry -p dynamo-kv-hints --release; }
trap clean EXIT
clean
CARGO_NET_OFFLINE=true maturin build --manifest-path "$m" --locked --release --interpreter python3 \
    --compatibility linux --features kv-indexer,slot-tracker,select-service,mm-routing --out "$o" 2>&1 | tee "$o/build.log"
for crate in dynamo-worker-selection dynamo-frontend-protocols dynamo-telemetry dynamo-kv-hints; do grep -F "Compiling $crate " "$o/build.log"; done
BUILD
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$serve" --no-container-mount-home \
    --container-mounts="$packet:/packet:ro,$old:/stock.whl:ro,$job/artifacts:/work/build-$SLURM_JOB_ID/artifacts:rw" bash -se <<'CHECK'
set -euo pipefail
test "$(uname -m)" = aarch64
out="/work/build-$SLURM_JOB_ID/artifacts"
overlay=$(mktemp -d)
python3 -B /packet/wheels.py package /stock.whl /packet/kv_router_args.py "$out/ai_dynamo-1.8.0-py3-none-any.whl"
for wheel in "$out"/*.whl; do python3 -m zipfile -e "$wheel" "$overlay"; done
PYTHONPATH="$overlay" python3 -B /packet/wheels.py readback "$overlay" "$out" /packet
CHECK
