#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == launch && ${DYNO_LEAN_GLM_PREFILL_NVTX:-} == 1 ]]; then
    if [[ ${2:-} != --session-new=* || ${3:-} != --trace=nvtx ]]; then
        echo 'The interactive Nsight launch differs from the pinned SRT interface.' >&2
        exit 1
    fi
    shift
    session=$1
    shift 2
    options=(--trace=cuda,nvtx --cuda-graph-trace=node)
    if [[ ${DYNO_LEAN_GLM_PHASE_EVENT_TRACE:-0} == 1 ]]; then
        options+=(--cuda-event-trace=true)
    fi
    printf 'DYNO_LEAN_GLM_CUDA_PROFILE %s %s %s\n' "${SLURM_JOB_ID:?}" "$(hostname)" "$session" >&2
    exec nsys launch "$session" "${options[@]}" "$@"
fi

exec nsys "$@"
