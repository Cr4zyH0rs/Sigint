#!/bin/bash
# Extra fldigi training takes (round 2 of the 99% push): 4 more seeds x 160 s per class.
set -euo pipefail
cd "$(dirname "$0")/.."
. stress/runtime_env.sh
for seed in 21 22 23 24; do
  [ -f "$SIGINT_STATE_DIR"/rec_done_$seed ] && continue
  python3 stress/record_fldigi.py data/fldigi_tx/train 160 $seed
  touch "$SIGINT_STATE_DIR"/rec_done_$seed
done
