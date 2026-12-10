#!/usr/bin/env bash
set -euo pipefail
umask 077

repo=$(cd "$(dirname "$0")/../../.." && pwd)
bundle=${1:?directory with the verified common model stage}
state=${2:-$repo/.lake/agent-campaign}
build_tracker="$state/glm-openengine-arm64.json"
tracker="$state/glm-rubin-model-token-pair.json"
root=/lustre/fsw/coreai_mlperf_inference/tkhare/research
exec 9>"$state/glm-rubin-model-token-pair-submit.lock"
flock -n 9
test ! -e "$tracker"
test "$(jq -r .collection "$build_tracker")" = checked
test "$(jq -r .state "$build_tracker")" = COMPLETED
build_id=$(jq -r .jobId "$build_tracker")
build_hash=$(jq -r .inputManifestSha256 "$build_tracker")
[[ "$build_id" =~ ^[0-9]+$ && "$build_hash" =~ ^[0-9a-f]{64}$ ]]
build_remote="$root/dyno-lean-glm-openengine-arm64-${build_hash:0:12}"
test "$(jq -r .remoteStage "$build_tracker")" = "$build_remote"
build_result="$state/glm-openengine-arm64/$build_id/result.json"
result_digest=$(sha256sum "$build_result" | cut -d' ' -f1)
test "$result_digest" = "$(jq -r .resultSha256 "$build_tracker")"
test "$(jq -r .status "$build_result")" = arm64_build_checked
test "$(jq -r .slurmJobId "$build_result")" = "$build_id"
test "$(jq -r .inputManifestSha256 "$build_result")" = "$build_hash"
stock=$(jq -r .binariesSha256.stock "$build_result")
candidate=$(jq -r .binariesSha256.candidate "$build_result")
[[ "$stock" =~ ^[0-9a-f]{64}$ && "$candidate" =~ ^[0-9a-f]{64}$ && "$stock" != "$candidate" ]]

common_manifest=$(sha256sum "$bundle/common.sha256" | cut -d' ' -f1)
common_remote="$root/dyno-lean-glm-model-token-pair-common-${common_manifest:0:12}"
test "$(jq -r .remoteCommonStage "$bundle/stage.json")" = "$common_remote"
archive=$(jq -r .commonArchiveSha256 "$bundle/stage.json")
[[ "$archive" =~ ^[0-9a-f]{64}$ ]]
verifier=$(jq -r .verifierPython "$state/glm-rubin-model-token-smoke.json")
verifier_path=$(jq -r .verifierPythonPath "$state/glm-rubin-model-token-smoke.json")
test -x "$verifier"
image=$(cd "$repo" && python3 -B -c 'from experiments.collect_glm_frontend_arm64 import IMAGE; print(IMAGE)')
jq -n --arg id "$build_id" --arg result "$result_digest" --arg stock "$stock" --arg candidate "$candidate" \
  '{buildJobId:$id,buildReceiptSha256:$result,binariesSha256:{stock:$stock,candidate:$candidate}}' > "$bundle/sidecar-pair.json"
{
  cat "$bundle/common.sha256"
  printf '%s  ./sidecar-pair.json\n' "$(sha256sum "$bundle/sidecar-pair.json" | cut -d' ' -f1)"
  printf '%s  ./sidecars/stock\n%s  ./sidecars/candidate\n' "$stock" "$candidate"
} > "$bundle/inputs.sha256"
manifest=$(sha256sum "$bundle/inputs.sha256" | cut -d' ' -f1)
remote="$root/dyno-lean-glm-model-token-pair-${manifest:0:12}"
peer=tkhare-mfa@login-rhea.nvidia.com
socket="$HOME/.ssh/sockets/tkhare-mfa@login-rhea.nvidia.com-22"
options=(-F /dev/null -o BatchMode=yes -o ControlMaster=no -o ProxyCommand=/usr/bin/false -o "ControlPath=$socket")
job_name="coreai_mlperf_inference-research.dyno-lean-glm-token-pair-${manifest:0:8}"
flags=(-J "$job_name" -A coreai_mlperf_inference -p backfill -N 1 --exclusive -t 00:30:00
       "--output=$remote/slurm-%j.log" "$remote/launch.sbatch" "$remote" "$image" "$manifest")
printf -v submit_args ' %q' "${flags[@]}"
id=$(ssh "${options[@]}" "$peer" "if test -f '$remote/submission.id'; then cat '$remote/submission.id'; fi")
if [[ -z "$id" ]]; then
  ssh "${options[@]}" "$peer" "set -eu; umask 077; mkdir -m 700 -p '$remote'; cd '$remote';
    printf '%s  %s\n' '$archive' '$common_remote/common.tar.gz' | sha256sum --strict -c -;
    tar --no-same-owner --no-same-permissions -xzf '$common_remote/common.tar.gz'; mkdir -p sidecars;
    cp --reflink=auto '$build_remote/job-$build_id/artifacts/stock' sidecars/;
    cp --reflink=auto '$build_remote/job-$build_id/artifacts/candidate' sidecars/;
    test -x sidecars/stock && test -x sidecars/candidate"
  scp -q "${options[@]}" "$bundle/sidecar-pair.json" "$bundle/inputs.sha256" "$peer:$remote/"
  ssh "${options[@]}" "$peer" "set -eu; cd '$remote'; printf '%s  inputs.sha256\n' '$manifest' | sha256sum --strict -c -;
    sha256sum --strict -c --quiet inputs.sha256; sbatch --test-only$submit_args"
  id=$(ssh "${options[@]}" "$peer" "set -eu; umask 077; cd '$remote'; exec 9>submission.lock; flock 9;
    if ! test -f submission.id; then
      accepted=\$(sbatch --parsable --no-requeue$submit_args);
      printf '%s\n' \"\$accepted\" > submission.id;
    fi; cat submission.id")
fi
printf '%s\n' "$id" > "$bundle/job-id.txt"
[[ "$id" =~ ^[0-9]+$ ]]
pending=$(mktemp "$tracker.XXXXXXXX")
jq -n --arg id "$id" --arg remote "$remote" --arg manifest "$manifest" --arg image "$image" \
  --arg python "$verifier" --arg paths "$verifier_path" --arg now "$(date -u +%FT%TZ)" \
  --slurpfile pair "$bundle/sidecar-pair.json" \
  '{cluster:"rhea",account:"coreai_mlperf_inference",partition:"backfill",jobId:$id,state:"PENDING",
    collection:"pending",updatedAt:$now,remoteStage:$remote,inputManifestSha256:$manifest,image:$image,
    verifierPython:$python,verifierPythonPath:$paths,sidecarPair:$pair[0],captureTraces:true}' > "$pending"
mv "$pending" "$tracker"
printf 'Accepted Rhea model pair %s\n' "$id"
ssh "${options[@]}" "$peer" "squeue --start -h -j '$id' -o '%i|%T|%S|%R'"
