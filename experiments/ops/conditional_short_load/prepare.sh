#!/usr/bin/env bash
# Derive the short-load experiment from the immutable checked 4083444 packet.
set -euo pipefail
umask 077
export PATH="$HOME/.elan/bin:$PATH"
dir=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$dir/../../.." && pwd)
base=$(realpath "${1:?checked 4083444 build packet}")
checked=$(realpath "${2:?checked native and Lean short-load receipt}")
out=$(realpath -m "${3:?fresh output directory}")
printf '%s  %s\n' 53bede61fc54831200e2af38113651b889b0c8a1cf1effca738e5280ac1318e4 "$base/inputs.sha256" | sha256sum --strict -c -
(cd "$base" && sha256sum --strict -c inputs.sha256)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
tar -xzf "$base/source.tar.gz" -C "$scratch"
patches="$repo/experiments/patches"
(cd "$scratch" && sha256sum --strict -c "$base/source.sha256" && patch --fuzz=0 -p1 < "$patches/conditional-short-prefill-load.patch")
mkdir "$out"
cp "$base"/{launch.sbatch,wheels.py,design.json} "$out"
(cd "$out" && patch --fuzz=0 -p1 < "$dir/readback-and-build.patch")
cp "$checked" "$out/short-load-replay.json"
cp "$repo/experiments/results/gb300-conditional-length-build-4083444.json" "$out/prior-build.json"
(cd "$repo" && lake env lean --run experiments/conditional_short_load_oracle.lean) > "$out/lean.json"
python3 -B - "$repo" "$scratch" "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
repo, tree, out = map(Path, sys.argv[1:])

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

receipt = json.loads((out / "short-load-replay.json").read_bytes())
prior = json.loads((out / "prior-build.json").read_bytes())
if (receipt["kind"] != "conditional-short-prefill-load-physical-replay"
        or receipt["dynamoCommit"] != "e78fed08a42ecde86725f316bb15991086b98f75"
        or prior["slurmJobId"] != "4083444"
        or prior["sourcePatchSha256"] != receipt["sha256"]["conditional-static-short-holdout.patch"]
        or receipt["lean"] != {"casesPerOrder": 32, "outputSha256": digest(out / "lean.json")}):
    raise ValueError("CPU/Lean or historical build evidence differs")
for filename, expected in receipt["sha256"].items():
    if filename == "Cargo.lock":
        path = tree / filename
    elif filename.endswith(".patch"):
        path = repo / "experiments/patches" / filename
    else:
        path = repo / "experiments" / filename
    if digest(path) != expected:
        raise ValueError(f"changed replay evidence component {filename}")
fields = ("policy", "tokens", "prefillBusy", "guardBusy", "local")
def cases(rows):
    return sorted(tuple(row[k] for k in fields) for row in rows)
oracle = cases(json.loads((out / "lean.json").read_bytes()))
orders = receipt["orders"]
if (len(set(oracle)) != 32 or [o["orderIndex"] for o in orders] != [0, 1]
        or any(cases(o["observations"]) != oracle for o in orders)):
    raise ValueError("incomplete opposed routing decisions")
PY
cd "$scratch"
python_source=components/src/dynamo/common/configuration/groups/kv_router_args.py
mapfile -t files < <(awk '{print $2}' "$base/source.sha256")
sha256sum "${files[@]}" lib/router/kv-router/src/scheduling/config.rs > "$out/source.sha256"
cp "$python_source" "$out/kv_router_args.py"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --mode='u+rwX,go+rX,go-w' -cf - . | gzip -n -1 > "$out/source.tar.gz"
cd "$out"
sha256sum source.sha256 source.tar.gz kv_router_args.py launch.sbatch wheels.py design.json short-load-replay.json lean.json prior-build.json > inputs.sha256
sha256sum --strict -c inputs.sha256
