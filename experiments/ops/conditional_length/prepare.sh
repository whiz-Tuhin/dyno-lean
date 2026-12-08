#!/usr/bin/env bash
# Assemble one locally reproducible source tree from the pinned upstream commit and the checked timing overlay.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "$0")/../../.." && pwd)
out=$(realpath -m "${1:?fresh stage directory}")
timing=$(realpath "${2:?overlay.tar used in verified ARM64 build 4082306}")
pin=e78fed08a42ecde86725f316bb15991086b98f75
printf '%s  %s\n' 1907d8ce3f8babdcfb434339307ecdb44f660247d51472f168bca1b704b8a573 "$timing" | sha256sum --strict -c -
mkdir "$out"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git -C "$repo/vendor/dynamo" archive "$pin" | tar -xf - -C "$scratch"
(cd "$scratch" && patch -p1 < "$repo/experiments/patches/conditional-static-short-holdout.patch")
tar -xf "$timing" -C "$scratch"
cd "$scratch"
printf '%s  %s\n' 9f1b3d60b4c206f387b3d79d77b3f5bb4ddb17f4adf86e165decdc18c1cac868 lib/frontend/protocols/src/request_state/tracker.rs \
  4b604b4005fa10484119585adf9aaa468fede9ad2dc4e874aa6ad3ceab79ee52 lib/telemetry/src/request_trace/record.rs \
  7ee87e94d042508c7550c73e9958364dafe30dbdb2abf5e413e424fb62ac70a3 lib/router/kv-hints/src/transfer.rs \
  59294ea421829f13d427ffbcc1a5b4bc0d84f2cf0d13fa2ab079ec7c2a0bf3fe Cargo.lock | sha256sum --strict -c -
files=(Cargo.lock lib/router/worker-selection/src/conditional_disagg.rs components/src/dynamo/common/configuration/groups/kv_router_args.py
       lib/frontend/protocols/src/request_state/tracker.rs lib/telemetry/src/request_trace/record.rs lib/router/kv-hints/src/transfer.rs)
sha256sum "${files[@]}" > "$out/source.sha256"
cp components/src/dynamo/common/configuration/groups/kv_router_args.py "$out/kv_router_args.py"
# Remove local umask differences from the package headers while retaining executable files.
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u+rwX,go+rX,go-w' -cf - . | gzip -n -1 > "$out/source.tar.gz"
cp "$repo/experiments/ops/conditional_length/build.sbatch" "$out/launch.sbatch"
cp "$repo/experiments/ops/conditional_length/wheels.py" "$out/wheels.py"
cp "$repo/experiments/results/conditional-length-holdout-design.json" "$out/design.json"
cp "$repo/experiments/results/conditional-length-load-router-replay.json" "$out/cpu-replay.json"
python3 - "$repo" "$out" <<'PY'
from pathlib import Path
import hashlib, json, sys
repo, out = map(Path, sys.argv[1:])
receipt = json.loads((out/'cpu-replay.json').read_bytes())
design = json.loads((out/'design.json').read_bytes())
patch = repo/'experiments/patches/conditional-static-short-holdout.patch'
if (receipt['dynamoCommit'] != 'e78fed08a42ecde86725f316bb15991086b98f75' or len(receipt['observations']) != 24
        or not receipt['sha256'][patch.name] == design['patchSha256'] == hashlib.sha256(patch.read_bytes()).hexdigest()):
    raise ValueError('the experimental ARM64 source differs from the checked CPU replay')
PY
(cd "$out" && sha256sum source.sha256 source.tar.gz kv_router_args.py launch.sbatch wheels.py design.json cpu-replay.json > inputs.sha256 && sha256sum --strict -c inputs.sha256)
