#!/usr/bin/env bash
# Run the pinned host's process-local conditional-disaggregation replay in a scratch checkout.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
output=$(realpath -m "${1:?provide an output JSON path}")
pin=e78fed08a42ecde86725f316bb15991086b98f75
vendor="$repo/vendor/dynamo"
[[ "$(git -C "$vendor" rev-parse HEAD)" == "$pin" ]]
mkdir -p "$repo/.lake" "$(dirname "$output")"
stage=$(mktemp -d "$repo/.lake/conditional-guard.XXXXXX")
git -C "$vendor" archive "$pin" | tar -x -C "$stage"
testdir="$stage/lib/router/host/src/prefill_router/tests"
fixture="$repo/experiments/conditional_guard_replay.rs"
cp "$fixture" "$testdir/conditional_guard_replay.rs"
printf '\ninclude!("conditional_guard_replay.rs");\n' >> "$testdir/epd.rs"

export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$repo/.lake/conditional-guard-target}"
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
export DYN_TCP_RPC_HOST=127.0.0.1 DYN_TCP_RESPONSE_STREAM_HOST=127.0.0.1 DYN_SELF_HOST_METADATA=0
export DYNO_GUARD_RECEIPT="$stage/raw-result.json"
(cd "$stage" && cargo test --offline --locked -p dynamo-router-host --lib busy_prefill_decode_guard_physical_routes -- --nocapture)
python3 -B - "$DYNO_GUARD_RECEIPT" "$fixture" "$stage/Cargo.lock" "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

raw, fixture, lock, destination = map(Path, sys.argv[1:])
result = json.loads(raw.read_bytes())
result["fixtureSha256"] = hashlib.sha256(fixture.read_bytes()).hexdigest()
result["cargoLockSha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()
destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(destination)
PY
