#!/usr/bin/env bash
set -euo pipefail
umask 077

work=${1:?scratch directory containing the prepared source and Cargo cache}
output=${2:?fresh output directory for the candidate wheel}
overlay=${3:?sealed one-file candidate overlay tar}
baseline=${4:?baseline ARM64 wheel}
test "$(uname -m)" = aarch64

source="$work/source"
module=lib/router/kv-hints/src/transfer.rs
manifest=lib/bindings/python/Cargo.toml
export CARGO_TARGET_DIR="$work/target"
export TMPDIR="$work/tmp"
mkdir "$output"
exec 9>"$work/kvcr-candidate-build.lock"
flock -n 9

cd "$source"
test "$(tar -tf "$overlay")" = "$module"
# The original overlay retained a timestamp older than Cargo's baseline inputs.
tar --touch -xf "$overlay"
sha256sum "$module" > "$output/source-sha256.txt"
cargo clean --manifest-path "$manifest" -p dynamo-kv-hints --release
maturin build --manifest-path "$manifest" --locked --release --interpreter python3 \
    --compatibility linux --features kv-indexer,slot-tracker,select-service,mm-routing \
    --out "$output" 2>&1 | tee "$output/build-candidate.log"

grep -F 'Compiling dynamo-kv-hints ' "$output/build-candidate.log"
python3 - "$baseline" "$output"/*.whl <<'PY'
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

baseline, candidate = map(Path, sys.argv[1:])
result = {}
for arm, path in (("baseline", baseline), ("candidate", candidate)):
    with ZipFile(path) as wheel:
        with wheel.open("dynamo/_core.abi3.so") as native:
            result[arm] = hashlib.file_digest(native, "sha256").hexdigest()
if result["baseline"] == result["candidate"]:
    raise SystemExit("baseline and candidate contain identical native libraries")
receipt = candidate.parent / "native-core-sha256.json"
with receipt.open("x") as out:
    json.dump(result, out, indent=2)
    out.write("\n")
print(f"Verified distinct native libraries in {receipt.name}")
PY
