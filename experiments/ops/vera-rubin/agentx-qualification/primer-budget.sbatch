#!/usr/bin/env bash
set -euo pipefail
umask 077
stage=${1:?sealed crossover stage}
reference=${2:?sealed AgentX v2 qualification stage}
digest=${3:?crossover input SHA-256}
test "${SLURM_JOB_NUM_NODES:?}" = 1
test "$(uname -m)" = aarch64
out="$stage/job-${SLURM_JOB_ID:?}"
mkdir "$out"
(cd "$stage" && printf '%s  inputs.sha256\n' "$digest" | sha256sum -c - && sha256sum -c inputs.sha256) > "$out/input-check.txt"
python3 -B "$stage/primer_budget.py" prepare "$reference" "$out"
for name in control-before candidate control-after; do
  arm="$out/$name"
  read -r sha _ < <(sha256sum "$arm/inputs.sha256")
  printf '%s\n' "$name" > "$out/phase.txt"
  exit_code=0
  bash "$arm/launch.sbatch" "$arm" "$sha" > "$arm/launch.log" 2>&1 || exit_code=$?
  printf '%d\n' "$exit_code" > "$arm/exit-code.txt"
done
python3 -B "$stage/primer_budget.py" capture "$out" "$SLURM_JOB_ID"
(cd "$out" && sha256sum comparison.json > results.sha256)
printf '%s\n' captured > "$out/phase.txt"
