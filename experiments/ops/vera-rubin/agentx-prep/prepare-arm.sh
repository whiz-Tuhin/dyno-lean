#!/usr/bin/env bash
set -euo pipefail

test "$(uname -m)" = aarch64
test -n "${SLURM_JOB_ID:?must run in the short preparation allocation}"
umask 077
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
export XDG_CACHE_HOME=/output/cache TMPDIR=/output/tmp
export CC=/usr/bin/gcc CFLAGS=-march=armv8-a PYTHONHASHSEED=0 SOURCE_DATE_EPOCH=1768896000
unset PYTHONPATH
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
test -f /usr/include/python3.12/Python.h
test -x "$CC"
printf 'host=%s arch=%s libc=%s\n' "$(hostname)" "$(uname -m)" "$(getconf GNU_LIBC_VERSION)"
"$CC" --version
python=/usr/bin/python3.12
"$python" --version
"$python" -m venv --without-pip /output/build
"$python" -m venv --without-pip /output/runtime
bootstrap=/packet/build-wheelhouse/pip-26.3-py3-none-any.whl
build=/output/build/bin/python
runtime=/output/runtime/bin/python
pip() {
  interpreter=$1
  shift
  PYTHONPATH="$bootstrap" "$interpreter" -m pip --isolated --disable-pip-version-check "$@"
}
pip "$build" install --no-index --find-links /packet/build-wheelhouse --require-hashes -r /packet/requirements-build-cp312-aarch64.txt
pip "$build" check
pip "$build" wheel --no-index --no-deps --no-build-isolation --wheel-dir /output/wheels /packet/sources/crick-0.0.8.tar.gz
crick=(/output/wheels/crick-0.0.8-cp312-cp312-linux_aarch64.whl)
test -s "${crick[0]}"
(cd /output/wheels && sha256sum -- "$(basename "${crick[0]}")") > /output/crick-wheel.sha256
cat /packet/requirements-cp312-linux-aarch64.txt > /output/requirements-runtime.txt
printf 'crick==0.0.8 --hash=sha256:%s\n' "$(cut -d ' ' -f1 /output/crick-wheel.sha256)" >> /output/requirements-runtime.txt
pip "$runtime" install --no-index --find-links /packet/arm-wheelhouse --find-links /output/wheels --require-hashes -r /output/requirements-runtime.txt
pip "$runtime" check
/output/runtime/bin/agentx --version
"$runtime" - <<'PY'
from crick import TDigest

digest = TDigest()
digest.update([1, 2, 3, 4, 5])
assert digest.quantile(0.5) == 3.0
print("crick_0.0.8_native_tdigest_median=3.0")
PY
"$runtime" /packet/profile.py validate --hf-root /hf --dataset-cache /output/datasets \
  --tokenizer /model --parse-tokenizer --validate-traces --artifacts /output/validate-artifacts > /output/preflight.tmp
"$runtime" -m json.tool /output/preflight.tmp /output/preflight.json
printf 'status=PASS\n' > /output/status.txt
