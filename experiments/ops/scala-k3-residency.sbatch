#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed stage}
digest=${2:?manifest SHA-256}
order=${3:?stock-first or resident-first}
image=/lustre/fsw/coreai_mlperf_inference/tkhare/research/scala-rubin/images/sglang-nightly-cu134-20261122-3117f58-arm64.sqsh
model_root=/lustre/share/coreai_dlalgo_ci/artifacts/model
model="$model_root/moonshotai_kimi-k3/hf/hf-9f62e4e_orig"
[[ $stage == /* && $digest =~ ^[0-9a-f]{64}$ && ${SLURM_JOB_NUM_NODES:?} == 2 && $(uname -m) == aarch64 ]]
case "$order" in
    stock-first) arms=(stock resident4) ;;
    resident-first) arms=(resident4 stock) ;;
    *) exit 2 ;;
esac
job_dir="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$job_dir" "$job_dir/source"
(
    cd "$stage"
    printf '%s  inputs.sha256\n' "$digest" | sha256sum --check --strict -
    sha256sum --check --strict inputs.sha256
    printf '%s  %s\n' "$(cat image.sha256)" "$image" | sha256sum --check --strict -
    printf '%s  %s\n' "$(cat model-config.sha256)" "$model/config.json" | sha256sum --check --strict -
) > "$job_dir/input-check.txt"
tar -xzf "$stage/sglang-source.tar.gz" -C "$job_dir/source"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
[[ ${#hosts[@]} == 2 ]]
printf '%s\n' "${hosts[@]}" > "$job_dir/hosts.txt"
printf '%s\n' "${arms[@]}" > "$job_dir/arm-order.txt"
for arm in "${arms[@]}"; do
    mkdir "$job_dir/$arm"
    srun --ntasks-per-node=1 --kill-on-bad-exit=1 --wait=60 --container-image="$image" \
         --container-mounts="$stage:$stage,$model_root:$model_root:ro" --no-container-mount-home \
         bash "$stage/scala-k3-residency-node.sh" "$stage" "$job_dir" "$arm" "${hosts[0]}" "$model"
done
(cd "$job_dir" && sha256sum input-check.txt hosts.txt arm-order.txt */topology-*.json */gpus-*.csv \
    */server-*.log */measure-*.json */warm.json > results.sha256)
