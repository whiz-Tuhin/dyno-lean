#!/usr/bin/env bash
set -euo pipefail
umask 077

root=${1:?Lyris campaign runtime root}
inputs=${2:?directory containing the sealed source overlay}
image=/lustre/fsw/coreai_comparch_aarwlt/tkhare/np-sidecar-1127/images/vllm-openai_cu134-nightly-f5d93296_linux-arm64_4d0678c5b0f8.sqsh
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-mounts="$inputs:/campaign:ro,$root/work:/work:rw" bash -se <<'BUILD'
set -euo pipefail
umask 077
test "$(uname -m)" = aarch64
(cd /campaign && sha256sum -c inputs.sha256)
work=/work/build-4078975
output="/work/build-${SLURM_JOB_ID:?}/artifacts"
mkdir -p "$(dirname "$output")"
mkdir "$output"
exec 9>"$work/kvcr-candidate-build.lock"
flock -n 9
export RUSTUP_HOME="$work/rustup" CARGO_HOME="$work/cargo" TMPDIR="$work/tmp"
export RUSTUP_TOOLCHAIN=1.96.1 CARGO_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-24}"
export PATH="$work/venv/bin:$CARGO_HOME/bin:$work/protobuf/bin:$PATH"
export PROTOC="$(command -v protoc)"
export LIBCLANG_PATH="$(python3 -B - <<'PY'
from importlib.metadata import distribution
from pathlib import Path

print(Path(distribution('libclang').locate_file('clang/native/libclang.so')).resolve().parent)
PY
)"
test -r "$LIBCLANG_PATH/libclang.so"
export BINDGEN_EXTRA_CLANG_ARGS="-resource-dir=$work/clang-resource"
export CARGO_TARGET_DIR="$work/target"

cd "$work/source"
tracker=lib/frontend/protocols/src/request_state/tracker.rs
transfer=lib/router/kv-hints/src/transfer.rs
trace=lib/telemetry/src/request_trace/record.rs
manifest=lib/bindings/python/Cargo.toml
printf '%s  %s\n' \
    2fba976c2ca9b0bfbf45cbb67d10dd59fd2797b992981ff7cdccee3858eea6f0 "$tracker" \
    d3baecdedc619148c11b8e1daee4441542a1b395e38591dbbf819408c1ce2d18 "$trace" | sha256sum -c
test "$(tar -tf /campaign/overlay.tar)" = "$(printf '%s\n%s\n%s' "$tracker" "$trace" "$transfer")"
backup=$(mktemp -d "$work/timing-source-backup.XXXXXX")
files=("$tracker" "$trace" "$transfer")
cp --parents "${files[@]}" "$backup"
restore() {
    for path in "${files[@]}"; do
        cp -- "$backup/$path" "$path"
    done
}
trap restore EXIT
tar --touch -xf /campaign/overlay.tar
printf '%s  %s\n' 7ee87e94d042508c7550c73e9958364dafe30dbdb2abf5e413e424fb62ac70a3 "$transfer" | sha256sum -c
sha256sum "${files[@]}" > "$output/source-sha256.txt"
cargo clean --manifest-path "$manifest" -p dynamo-frontend-protocols -p dynamo-telemetry -p dynamo-kv-hints --release
maturin build --manifest-path "$manifest" --locked --release --interpreter python3 \
    --compatibility linux --features kv-indexer,slot-tracker,select-service,mm-routing \
    --out "$output" 2>&1 | tee "$output/build-candidate.log"
for crate in dynamo-frontend-protocols dynamo-telemetry; do
    grep -F "Compiling $crate " "$output/build-candidate.log"
done
python3 - "$output" "$output"/*.whl <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

destination, candidate = map(Path, sys.argv[1:])
baseline = Path('/work/build-4081903/artifacts/ai_dynamo_runtime-1.8.0-cp311-abi3-linux_aarch64.whl')
digests = {}
for arm, wheel_path in (('baseline', baseline), ('candidate', candidate)):
    with ZipFile(wheel_path) as wheel, wheel.open('dynamo/_core.abi3.so') as native:
        digests[arm] = hashlib.file_digest(native, 'sha256').hexdigest()
if digests['baseline'] != 'e90c95a39b97cc7614ce7efd0fc189b6fc9b75deb9b8b6ee5bed63458557f93d':
    raise SystemExit('baseline differs from the sealed TTFT-only build')
if digests['baseline'] == digests['candidate']:
    raise SystemExit('candidate native digest is identical to the baseline')
with (destination / 'native-core-sha256.json').open('x') as outfile:
    json.dump(digests, outfile, indent=2)
    outfile.write('\n')
PY
BUILD
