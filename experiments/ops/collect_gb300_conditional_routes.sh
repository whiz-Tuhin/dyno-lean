#!/usr/bin/env bash
# Retrieve a completed single-allocation trial and check full serving ledgers and route engagement.
set -euo pipefail
umask 077
job=${1:?Slurm job ID}
stage=${2:?local sealed stage used for this allocation}
[[ $job =~ ^[1-9][0-9]*$ ]]
repo=$(cd "$(dirname "$0")/../.." && pwd)
stage=$(realpath "$stage")
state=${3:-"$repo/.lake/agent-campaign"}
root="$state/gb300-conditional-routes/$job"
runtime=/lustre/fsw/coreai_comparch_aarwlt/tkhare/dyno-lean-transfer-e78fed08-6019ef
mkdir -p "$root"
exec 9>"$root/collect.lock"
flock -x 9
if [[ ! -d $root/captures ]]; then
    incoming=$(mktemp -d "$root/incoming.XXXXXXXX")
    ssh -o BatchMode=yes -o ProxyCommand=/usr/bin/false lyris-campaign "set -e; cd '$runtime/codesign-$job'; sha256sum --strict -c trial.sha256 >/dev/null; tar -czf - trial.sha256 plan.json inputs.sha256 input-sha256.txt gpus.csv arms" | tar -xzf - --no-same-permissions -C "$incoming"
    mv "$incoming" "$root/captures"
fi
if [[ ! -f $root/checked/results.json ]]; then
    result_dir=$(mktemp -d "$root/verification.XXXXXXXX")
    if ! (cd "$repo" && python3 -m experiments.check_conditional_trial "$root/captures" "$stage" "$result_dir/checked"); then
        exit 65
    fi
    mv "$result_dir/checked" "$root/checked"
    rmdir "$result_dir"
fi
printf '%s\n' "$root/checked/results.json"
