#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed private stage}
image=${2:?pinned GLM TensorRT-LLM image}
manifest=${3:?input manifest digest}
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$out/input-check.log"
cp "$stage/inputs.sha256" "$out/"
printf '%s\n' "$image" > "$out/image.txt"

srun --mpi=none --nodes=1 --ntasks=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$out:/output:rw" --container-workdir=/input \
  bash -se <<'BASH' > "$out/capture.log" 2>&1
set -euo pipefail
test "$(uname -m)" = aarch64
mkdir /output/site /output/cache
python3 -B - <<'PY'
from pathlib import Path
from zipfile import ZipFile

wheels = sorted(Path('/input/wheels').glob('*.whl'))
if len(wheels) != 2:
    raise SystemExit('Expected the sealed Python and ARM64 runtime wheels')
for wheel in wheels:
    with ZipFile(wheel) as archive:
        archive.extractall('/output/site')
PY
export PYTHONPATH="/output/site:/input${PYTHONPATH:+:$PYTHONPATH}"
export XDG_CACHE_HOME=/output/cache
python3 -B -m experiments.qualify_glm_c640_frontend_wire --capture-only /output/wire
BASH
