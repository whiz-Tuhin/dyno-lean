#!/usr/bin/env bash
#SBATCH --partition=gb300
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
umask 077

runtime_root=${1:?Lyris runtime work directory}
stage=${2:?sealed smoke bundle}
model=${3:?shared Qwen3-0.6B checkpoint}
image='nvcr.io#nvidia/ai-dynamo/tensorrtllm-runtime@sha256:46e8aff664e29cb42d302f557188cba25c2adf69db46671c605424c65bcbeb30'
prefix=trtllm-smoke
serve_args=(--model-dir /model --stage-dir /stage --output /output --startup-timeout 360)
case "${4:-}" in
    '') ;;
    --reference)
        prefix=trtllm-reference
        serve_args+=(--reference-cases /stage/reference-cases.json)
        ;;
    *) printf 'Unexpected argument: %s\n' "$4" >&2; exit 2 ;;
esac
[[ $# -le 4 ]] || { printf 'Unexpected extra launcher arguments\n' >&2; exit 2; }
output="$runtime_root/$prefix-${SLURM_JOB_ID:?expected a Slurm allocation}"

(cd "$stage" && sha256sum --strict -c inputs.sha256)
printf '%s  %s\n' 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd "$model/config.json" | sha256sum --strict -c -
mkdir "$output"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$output/gpus.csv"
printf '%s\n' "$image" > "$output/image.txt"
cp "$stage/inputs.sha256" "$output/"
mkdir "$output/serve"
srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/runner \
    --container-mounts="$stage/runner:/runner:ro,$stage:/stage:ro,$model:/model:ro,$output/serve:/output:rw" \
    python3 -B /stage/serve.py "${serve_args[@]}"
