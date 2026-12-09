#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed storage probe packet}
expected=${2:?packet manifest SHA256}
runtime=${3:?checked Rhea preflight output directory}
image_sha=${4:?checked squashfs SHA256}
mode=${5:-gds}
case "$mode" in gds|staged|batched|graph) ;; *) exit 2 ;; esac
image="$runtime/vllm-v035-arm64.sqsh"
test "$(uname -m)" = aarch64
test "$(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1)" = "$expected"
(cd "$stage" && sha256sum --strict -c inputs.sha256)
test "$(sha256sum "$image" | cut -d' ' -f1)" = "$image_sha"

output="$stage/$mode-${SLURM_JOB_ID:?requires a Slurm allocation}"
mkdir "$output"
cp "$stage/inputs.sha256" "$output/inputs.sha256"
printf '%s\n' "$image_sha" > "$output/image.sha256"
scratch_base=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}
if [[ ! -d "$scratch_base" ]] || [[ ! $(findmnt -n -o FSTYPE -T "$scratch_base") =~ ^(ext4|xfs)$ ]]; then
    scratch_base="$output"
fi
scratch=$(mktemp -d "$scratch_base/dynolean-gds-${SLURM_JOB_ID}.XXXXXXXX")
trap 'rmdir "$scratch" 2>/dev/null || true' EXIT
findmnt -J -T "$scratch" -o SOURCE,TARGET,FSTYPE > "$output/storage.json"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader > "$output/gpus.csv"
if [[ "$mode" == gds && -r /proc/driver/nvidia-fs/stats ]]; then cat /proc/driver/nvidia-fs/stats > "$output/nvfs-before.txt"; fi
status=0
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home --container-workdir=/tmp \
    --container-mounts="$stage:/stage:ro,$runtime:/runtime:ro,$scratch:/scratch:rw,$output:/output:rw" bash -se -- "$mode" <<'RUN' || status=$?
set -euo pipefail
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/runtime/overlay/stock:/runtime/overlay/common
if [[ "$1" == graph ]]; then
    export UCX_TLS=self,tcp,cuda_copy UCX_NET_DEVICES=lo
    exec python3 -B /stage/sglang_graph_g3.py --gpu --sources /stage --output /output/graph-result.json
fi
if [[ "$1" == staged || "$1" == batched ]]; then
    export UCX_TLS=self,tcp,cuda_copy UCX_NET_DEVICES=lo DYNOLEAN_STAGING_POLICIES="$1"
    exec python3 -B /stage/g3_staged_crossover.py
fi
export CUFILE_ALLOW_COMPAT_MODE=false CUFILE_ENV_PATH_JSON=/output/cufile.json
printf '%s\n' '{"properties":{"allow_compat_mode":false}}' > "$CUFILE_ENV_PATH_JSON"
for exe in /usr/local/cuda/gds/tools/gdscheck /usr/local/cuda/gds/tools/gdscheck.py; do
    if [[ -x "$exe" ]]; then
        timeout 20 "$exe" -p > /output/gdscheck.log 2>&1 || true
        break
    fi
done
python3 -B /stage/gds_sparse_probe.py
RUN
if [[ "$mode" == gds && -r /proc/driver/nvidia-fs/stats ]]; then cat /proc/driver/nvidia-fs/stats > "$output/nvfs-after.txt"; fi
exit "$status"
