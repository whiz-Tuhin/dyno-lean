#!/usr/bin/env bash
# Run a patched, process-local experiment against the pinned Dynamo router.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
stage=${1:?new scratch directory}
output=${2:?output receipt}
stage=$(realpath -m "$stage")
output=$(realpath -m "$output")
pin=e78fed08a42ecde86725f316bb15991086b98f75
mkdir "$stage"
git -C "$repo/vendor/dynamo" archive "$pin" | tar -x -C "$stage"
patchfile="$repo/experiments/patches/conditional-static-short-holdout.patch"
(cd "$stage" && patch -p1 < "$patchfile")
fixture="$repo/experiments/conditional_length_replay.rs"
base="$repo/experiments/conditional_guard_replay.rs"
testdir="$stage/lib/router/host/src/prefill_router/tests"
test=static_length_against_prefill_load
extra=()
case "${3:-length-holdout}" in
    length-holdout) ;;
    short-load)
        load_patch="$repo/experiments/patches/conditional-short-prefill-load.patch"
        load_fixture="$repo/experiments/conditional_short_load_replay.rs"
        oracle="$repo/experiments/conditional_short_load_oracle.lean"
        (cd "$stage" && patch -p1 < "$load_patch")
        extra=("$load_patch" "$load_fixture" "$oracle")
        test=short_prompt_load_against_static_length
        ;;
    *) printf 'Expected length-holdout or short-load\n' >&2; exit 2 ;;
esac
cp "$fixture" "$testdir/conditional_length_replay.rs"
if [[ $test == short_prompt_load_against_static_length ]]; then
    cp "$load_fixture" "$testdir/conditional_short_load_replay.rs"
    (cd "$repo" && lake env lean --run "$oracle") > "$stage/lean.json"
fi
python3 - "$base" "$testdir/conditional_guard_replay.rs" <<'PY'
import sys
from pathlib import Path
src, target = map(Path, sys.argv[1:])
text = src.read_text().rstrip()
assert text.endswith("}")
files = ["conditional_length_replay.rs", "conditional_short_load_replay.rs"]
includes = [f'include!("{name}");\n' for name in files if (target.parent / name).is_file()]
target.write_text(text[:-1] + "".join(includes) + "}\n")
PY
printf '\ninclude!("conditional_guard_replay.rs");\n' >> "$testdir/epd.rs"
export PATH="$HOME/.cargo/bin:$PATH"
export DYN_TCP_RPC_HOST=127.0.0.1 DYN_TCP_RESPONSE_STREAM_HOST=127.0.0.1 DYN_SELF_HOST_METADATA=0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$stage/target}" CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
export DYNO_GUARD_RECEIPT="$stage/physical.json"
(cd "$stage" && cargo test --offline --locked -p dynamo-router-host --lib "$test" -- --nocapture)
python3 - "$stage" "$output" "$base" "$fixture" "$patchfile" "$pin" "${extra[@]}" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
stage, target, helper, fixture, patch = map(Path, sys.argv[1:6])
data = json.loads((stage / "physical.json").read_bytes())
oracle_output = stage / "lean.json"
if oracle_output.is_file():
    raw = oracle_output.read_bytes()
    fields = ("policy", "tokens", "prefillBusy", "guardBusy", "local")
    def comparable(rows):
        return sorted(tuple(row[field] for field in fields) for row in rows)
    expected = comparable(json.loads(raw))
    if any(comparable(arm["observations"]) != expected for arm in data["orders"]):
        raise ValueError("The native route decisions differ from the independent Lean model.")
    data["lean"] = {"casesPerOrder": len(expected), "outputSha256": sha256(raw).hexdigest()}
inputs = (stage / "Cargo.lock", helper, fixture, patch, *map(Path, sys.argv[7:]))
data.update(dynamoCommit=sys.argv[6], sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in inputs})
target.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
PY
