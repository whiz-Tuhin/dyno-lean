#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=${1:?sealed inputs directory}
expected=${2:?stage manifest SHA256}
test "$(uname -m)" = aarch64
test "$(sha256sum "$stage/inputs.sha256" | cut -d' ' -f1)" = "$expected"
(cd "$stage" && sha256sum --strict -c inputs.sha256)
out="$stage/preflight-${SLURM_JOB_ID:?requires a Slurm allocation}"
mkdir "$out"
cp "$stage/packet.json" "$out/packet.json"
image="$out/vllm-v035-arm64.sqsh"
uri='docker://registry-1.docker.io#vllm/vllm-openai:sha256:d23cd898706aaf511fe2bf57cd248c3685dbd8436c4a99b647e7ae287efe2152'
export ENROOT_MAX_PROCESSORS=4 ENROOT_MAX_CONNECTIONS=4 ENROOT_TRANSFER_TIMEOUT=1200
# Squashfs otherwise sizes its cache from host RAM, which exceeds the job's limit.
export ENROOT_SQUASH_OPTIONS='-comp lzo -noD -exit-on-error -mem 16G'
enroot import --output "$image.part" -- "$uri" 2>&1 | tee "$out/enroot.log"
mv "$image.part" "$image"
sha256sum "$image" > "$out/image.sha256"
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader > "$out/gpus.csv"

srun --nodes=1 --ntasks=1 --mpi=none --container-image="$image" --no-container-mount-home \
    --container-workdir=/tmp --container-mounts="$stage:/inputs:ro,$out:/output:rw" bash -se <<'RUN'
set -euo pipefail
set +x
export PIP_NO_INPUT=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
mkdir /output/overlay
python3 - <<'PY' > /output/constraints.txt
from importlib.metadata import version
for name in ('vllm', 'torch', 'numpy', 'protobuf', 'nixl', 'grpcio', 'nvidia-nccl-cu13'):
    print(f'{name}=={version(name)}')
PY
python3 -m pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com/ \
    --constraint /output/constraints.txt --target /output/overlay/common /inputs/common/*.whl \
    'msgspec>=0.21.0,<1' 'pyzmq>=26.0.0,<28' > /output/dependencies.log 2>&1
for arm in stock parent candidate; do
    python3 -m pip install --no-deps --no-index --target "/output/overlay/$arm" "/inputs/$arm/"*.whl \
        > "/output/pip-$arm.log" 2>&1
    PYTHONPATH="/output/overlay/$arm:/output/overlay/common" python3 -B /inputs/probe.py \
        /inputs/packet.json "$arm" /output/overlay > "/output/$arm.json.part"
    mv "/output/$arm.json.part" "/output/$arm.json"
done
RUN
