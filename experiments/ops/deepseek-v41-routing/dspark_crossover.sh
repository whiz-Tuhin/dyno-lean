#!/usr/bin/env bash
set -euo pipefail
umask 077

for off_slot in 1 0; do
    output="/output/off-$off_slot"
    mkdir "$output"
    DYN_LEAN_OUTPUT_DIR="$output" DYN_LEAN_DSPARK_OFF_INDEX="$off_slot" bash /bench/serve.sh
done
python3 /bench/dspark_crossover.py /output
