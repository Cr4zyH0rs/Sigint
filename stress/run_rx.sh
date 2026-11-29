#!/bin/bash
# Issue #2: rebuild all 76 classes with the shared receiver filter (sigint/synth.py receiver_filter),
# build outlier windows (sigint/synth_ood.py), then fine-tune the shipped 76-class model on them
# with outlier exposure. Output: data/resnet18_modes_rx_10.pt, results/train_history_rx_10.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export SIGINT_FEATS=mc SIGINT_INIT=data/resnet18_modes_b15_10.pt SIGINT_MAXLR=1e-3 SIGINT_MMAP=1
export SIGINT_OE=data/ood_train.npz SIGINT_OE_W=0.5
[ -f data/val_full_09.npz ] || python3 stress/make_dataset.py 400 full
[ -f data/ood_train.npz ] || python3 stress/make_dataset.py 1000 ood
python3 -u stress/train.py 10 full rx_10
rm -f data/mmap_rx_10_*.npy
