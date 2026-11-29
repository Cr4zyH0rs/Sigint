#!/bin/bash
# Batch 6: fldigi 8PSK (FSQ: fldigi transmitted only ~5 s per take via XML-RPC, so FSQ moves to the spec-built group), 8 training seeds x 160 s per class, 1 test seed.
set -euo pipefail
cd "$(dirname "$0")/.."
. stress/runtime_env.sh
for seed in 59; do
  [ -f "$SIGINT_STATE_DIR"/rec6_done_$seed ] && continue
  python3 stress/record_fldigi.py data/fldigi_tx/test 160 $seed psk8
  touch "$SIGINT_STATE_DIR"/rec6_done_$seed
done
for seed in 51 52 53 54 55 56 57 58; do
  [ -f "$SIGINT_STATE_DIR"/rec6_done_$seed ] && continue
  python3 stress/record_fldigi.py data/fldigi_tx/train 160 $seed psk8
  touch "$SIGINT_STATE_DIR"/rec6_done_$seed
done
