#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed private stage}
image=${2:?pinned GLM TensorRT-LLM image}
manifest=${3:?input manifest digest}
profile=${4:-smoke}
model=/lustre/share/coreai_dlalgo_ci/artifacts/model/nvidia_glm-5.3-nvfp4/hf/hf-e3b8f9f_orig
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$out/input-check.log"
(cd "$model" && sha256sum --strict -c "$stage/model.sha256") > "$out/model-check.log"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv > "$out/gpus.csv"
test "$(tail -n +2 "$out/gpus.csv" | wc -l)" = 4
printf '%s\n' "$image" > "$out/image.txt"

srun --mpi=none --nodes=1 --ntasks=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$model:/model:ro,$out:/output:rw" --container-workdir=/input \
  bash -se -- "$profile" <<'BASH' > "$out/launch.log" 2>&1
set -euo pipefail
mkdir /output/site /output/cache
python3 -B - <<'PY'
from pathlib import Path
from zipfile import ZipFile
for wheel in sorted(Path('/input/wheels').glob('*.whl')):
    with ZipFile(wheel) as archive:
        archive.extractall('/output/site')
PY
export XDG_CACHE_HOME=/output/cache
export PYTHONPATH="/output/site:/input${PYTHONPATH:+:$PYTHONPATH}"
if [[ $1 == handoff-load ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output
fi
if [[ $1 == handoff-stages ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --receive-stages
fi
if [[ $1 == handoff-phases ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --receive-stages --handoff-phases
fi
if [[ $1 == padding-trace ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --receive-stages --handoff-phases --padding-trace
fi
if [[ $1 == padding-elision ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --padding-elision-trial
fi
if [[ $1 == early-receive ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --early-receive-trial
fi
if [[ $1 == receive-poll ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --early-receive-trial --receive-poll-brackets
fi
if [[ $1 == idle-batch ]]; then
  exec python3 -B -m experiments.glm_rubin_handoff_load --stage /input --output /output --idle-batch-trial
fi
test "$1" = smoke
trace_args=()
if [[ -x /input/otelcol-contrib ]]; then
  trace_args+=(--capture-traces)
fi
python3 -B -m experiments.glm_rubin_model_token_smoke --stage /input --output /output "${trace_args[@]}"
BASH
