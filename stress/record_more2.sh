#!/bin/bash
# Round 3: more MFSK/THOR (and Olivia/Contestia) training audio, 4 seeds x 160 s each.
set -euo pipefail
cd "$(dirname "$0")/.."
. stress/runtime_env.sh
for seed in 41 42 43 44; do
  [ -f "$SIGINT_STATE_DIR"/rec3_done_$seed ] && continue
  python3 stress/record_fldigi.py data/fldigi_tx/train 160 $seed mfsk,thor,olivia,contestia
  touch "$SIGINT_STATE_DIR"/rec3_done_$seed
done
