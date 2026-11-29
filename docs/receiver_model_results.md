# One receiver model for every class (issue #2)

> All figures in this document are synthetic, in-domain accuracy (test audio from the training
> generators).

Run 2026-11-29. New model: `data/resnet18_modes_rx_10.pt` (76 classes, SHA-256 in
`data/SHA256SUMS`), fine-tuned for 10 epochs from `resnet18_modes_b15_10.pt` by
`stress/run_rx.sh`. Training log: `results/train_history_rx_10.json`.

## What changed in the data

- Every generated window, signal or noise, now goes through one random receiver passband
  (`sigint/synth.py: receiver_filter`): low edge 50–400 Hz, high edge 2.4–3.8 kHz, Butterworth
  order 2, 4, 6 or 8 per edge, causal (`scipy.signal.butter` / `sosfilt`); 10 % of windows stay
  unfiltered. Before, only the noise class had a passband, so "band-limited" meant "noise".
- Outlier windows (`sigint/synth_ood.py`: carrier, mains hum, sweep, AM with noise audio) are
  shown in training with a flat target (outlier exposure, Hendrycks et al., "Deep Anomaly
  Detection with Outlier Exposure", ICLR 2019, https://arxiv.org/abs/1812.04606), so loud
  non-signals get low confidence and the confidence gate (issue #4) can reject them. Two-tone
  and buzz outliers are held out of training.

## Results

### The issue's own test: the same windows, raw and through two receiver filters
`stress/rx_filter_check.py 8 MODEL TAG`: 8 windows per class (600), plus 12 signal-free noise
windows per condition. `results/rx_filter_check_b15.json`, `results/rx_filter_check_rx.json`.

| Condition | b15 model correct | rx model correct | b15 called "noise" | rx called "noise" |
|---|---|---|---|---|
| Raw generator output | 593 / 600 | 591 / 600 | 0 | 0 |
| Butterworth 4, 200–3000 Hz | 453 / 600 | **593 / 600** | 109 | 0 |
| Butterworth 8, 300–2700 Hz | 163 / 600 | **589 / 600** | 300 | 0 |

### Full classifier test with signature checks (7,600 windows, seed 5, receiver filter on)
`stress/run_all.py classifier --seed 5` with `SIGINT_SIGCHECK=1`.

| Model | All windows | SNR ≥ −10 dB | SNR ≥ 0 dB | Results file |
|---|---|---|---|---|
| b15 (old) | 49.5 % | 62.6 % | 72.5 % | `results/classifier_b15_10_rxtest_seed5.json` |
| **rx (new)** | **85.0 %** (95 % CI 84.1–85.7 %) | **97.1 %** | **98.4 %** | `results/classifier_rx_10_seed5.json` |
| b15 on its old, unfiltered test | 86.4 % | 97.8 % | 98.8 % | `results/classifier_b15_10_seed5.json` |

So on band-limited audio, which is what a receiver delivers, the new model holds roughly the
accuracy the old one had only on unfiltered audio.

### Outliers and the confidence gate
`stress/tune_reject.py 50 MODEL TAG` (`results/reject_tune_b15.json`, `results/reject_tune_rx.json`).

- Outlier probes (carrier, hum, sweep, AM noise, white noise, zeros, near silence) below the
  0.7 gate: b15 **38 / 96**, rx **82 / 96**. Carrier, hum, sweep and AM noise now get at most
  0.02 confidence. Near-silence probes at −120 to −140 dBFS still score high, but the −90 dBFS
  silence gate catches them first.
- At the 0.7 gate, at SNR ≥ −10 dB: 35 correct windows lost, 42 wrong ones removed, and 99.21 %
  of the kept windows are right (b15: 99.22 %). `MIN_CONF` stays 0.7.

## What got worse

- **Noise class:** recall 100 % → 74 %, and precision 35.6 % (208 calls). The old 100 % came from
  the passband shortcut (issue #2). Of the 134 signal windows now called "noise", 125 are
  below −10 dB SNR, where the signal is hard to see at all (`errors_snr_ge_m10` in the results
  file has only 9 "->noise" errors). Signal-free white noise through a filter
  often gets a low-confidence class name instead of "noise", which the gate turns into
  "unknown". For ID-only use both mean "nothing identified", but the "noise" label is now
  less reliable. A possible follow-up: leave AM-with-noise-audio out of the outlier set, or
  exclude the noise class from the outlier loss, then retrain.
- Per class, the largest recall drops besides noise are D-STAR (−9 points), STANAG 4539 (−8),
  and MIL-110 39-tone, PSKR, 3G ALE, Link-11 and P25 (−6 each). Compared with the b15 model's
  own unfiltered test, so the test conditions differ.
- Signature-check thresholds (`data/signature_thresholds.json`) were tuned on unfiltered
  windows and were not re-tuned here.
