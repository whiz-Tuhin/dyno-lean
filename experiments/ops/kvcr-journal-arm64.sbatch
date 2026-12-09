#!/usr/bin/env bash
set -euo pipefail
umask 077

stock=4efd043359cfa6971125f105cb4a8604c7a28479
candidate=50a18597b5254e511ba8d222076178990882c089
branch=campaign/dyno-lean-kvcr

if [[ ${1:-} == inside ]]; then
  test "$(uname -m)" = aarch64
  python3 -B -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version'
  python3 -m pip -q install --no-index --no-deps --no-cache-dir \
    --target /output/dependencies /input/wheels/*.whl
  export PYTHONPATH=/output/dependencies PYTHONDONTWRITEBYTECODE=1
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
  git clone -q --branch "$branch" /input/kvcr.bundle /output/stock
  git clone -q --branch "$branch" /input/kvcr.bundle /output/candidate
  git -C /output/stock checkout -q --detach "$stock"
  test "$(git -C /output/candidate rev-parse HEAD)" = "$candidate"
  python3 -B - <<'PY' > /output/environment.json
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

import nixl

allowed = sorted(os.sched_getaffinity(0))
cores = {}
for cpu in allowed:
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    siblings = (topology / "thread_siblings_list").read_text().strip()
    cores.setdefault(siblings, cpu)
cpus = list(cores.values())
assert len(cpus) >= 4, f"Need four physical cores. Received {allowed}."
bindings = Path(nixl._bindings.__file__)
dependencies = {p: importlib.metadata.version(p) for p in ("msgspec", "nixl", "nixl-cu13", "pyzmq")}
assert dependencies == {"msgspec": "0.21.1", "nixl": "1.5.0", "nixl-cu13": "1.5.0", "pyzmq": "27.2.0"}
with bindings.open("rb") as file:
    binding_digest = hashlib.file_digest(file, "sha256").hexdigest()
print(json.dumps({"architecture": platform.machine(), "kernel": platform.release(), "python": platform.python_version(),
                  "dependencies": dependencies, "bindingSha256": binding_digest, "physicalCpus": cpus,
                  "pageBytes": os.sysconf("SC_PAGE_SIZE")}, indent=2))
PY
  read -r cpu0 cpu1 cpu2 cpu3 < <(python3 -B -c \
    'import json; print(*json.load(open("/output/environment.json"))["physicalCpus"][:4])')
  bench=/input/kvcr_journal_bench.py
  python3 -B /input/kvcr_journal_edge_replay.py --checkout /output/stock --out /output/stock-edge.json
  python3 -B /input/kvcr_journal_edge_replay.py --checkout /output/candidate --out /output/candidate-edge.json
  python3 -B "$bench" /output/stock /output/stock --cpus "$cpu0" "$cpu1" > /output/aligned-stock-control.json
  python3 -B "$bench" /output/stock /output/candidate --cpus "$cpu0" "$cpu1" > /output/aligned.json
  python3 -B "$bench" /output/stock /output/candidate --cpus "$cpu2" "$cpu3" > /output/aligned-repeat.json
  python3 -B "$bench" /output/stock /output/candidate --cpus "$cpu0" "$cpu1" --base-pages > /output/plain.json
  exit
fi

stage=${1:?sealed private stage}
image=${2:?sealed ARM64 squashfs}
manifest=${3:?input manifest SHA-256}
test -f "$image"
test "$(uname -m)" = aarch64
test "${SLURM_JOB_NUM_NODES:?}" = 1
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$manifest" | sha256sum --strict -c - &&
  sha256sum --strict -c inputs.sha256) > "$out/input-check.txt"
cp "$stage/inputs.sha256" "$out/"
image_digest=$(cat "$stage/image.sha256")
printf '%s  %s\n' "$image_digest" "$image" | sha256sum --strict -c - >> "$out/input-check.txt"
printf '%s\n' "$image_digest" > "$out/image.txt"
srun --mpi=none --nodes=1 --ntasks=1 --container-image="$image" --no-container-mount-home \
  --container-mounts="$stage:/input:ro,$out:/output:rw" --container-workdir=/input \
  bash /input/launch.sbatch inside > "$out/qualification.log" 2>&1
(cd "$out" && sha256sum *-edge.json *-control.json aligned.json aligned-repeat.json plain.json environment.json \
  inputs.sha256 image.txt > results.sha256)
