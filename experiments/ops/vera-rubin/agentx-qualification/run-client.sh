#!/usr/bin/env bash
set -euo pipefail
umask 077
export HF_HOME=/hf HF_HUB_CACHE=/hf/hub HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_DATASETS_CACHE=/output/datasets
export XDG_CACHE_HOME=/output/client-cache TMPDIR=/output/tmp NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset PYTHONPATH
if compgen -e | awk '/^AIPERF_/{found=1} END{exit !found}'; then
  echo "Unexpected inherited AgentX override" >&2
  exit 2
fi
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR"
printf 'client-install\n' > /output/phase.txt

python=/usr/bin/python3.12
"$python" -m venv --without-pip /output/client
client=/output/client/bin/python
bootstrap=/prep/build-wheelhouse/pip-26.3-py3-none-any.whl
PYTHONPATH="$bootstrap" "$client" -m pip --isolated --disable-pip-version-check install --no-index --require-hashes \
  --find-links /prep/arm-wheelhouse --find-links /prep-job/wheels -r /prep-job/requirements-runtime.txt > /output/client-install.log 2>&1
PYTHONPATH="$bootstrap" "$client" -m pip --isolated --disable-pip-version-check check >> /output/client-install.log
test "$(/output/client/bin/agentx --version)" = 1.0.14
"$client" - <<'PY'
from pathlib import Path
import runpy

preflight = runpy.run_path('/prep/profile.py')
lock = preflight['configure_cache'](Path('/hf'), Path('/output/datasets'))
assert lock['revision'] == '23f152f6f0f9399a85901b89a6458def0ef16729'
preflight['check_model'](Path('/model'))
PY

gsm="$HF_HUB_CACHE/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
printf 'quality\n' > /output/phase.txt
timeout --kill-after=10 420 "$client" /qualify/quality.py /qualify/protocol.json "$gsm" /output/quality-private.json > /output/quality.log 2>&1

printf 'native-replay\n' > /output/phase.txt
timeout --kill-after=10 600 /output/client/bin/agentx profile \
  --scenario agentx --unsafe-override --url http://127.0.0.1:8000 --endpoint /v1/chat/completions \
  --model deepseek-ai/DeepSeek-V4.1-Flash --tokenizer /model --tokenizer-trust-remote-code \
  --concurrency 2 --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42 \
  --benchmark-duration 60 --benchmark-grace-period 120 --request-count 4 --num-dataset-entries 2 \
  --warmup-requests-per-lane 1 --agentic-warmup-grace-period 90 --request-timeout-seconds 180 \
  --export-level records --ui none --output-artifact-dir /output/native > /output/agentx.log 2>&1
