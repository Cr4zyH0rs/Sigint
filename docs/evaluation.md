# What the accuracy figures measure (issue #3)

Every accuracy figure in this repository, up to and including v0.13.15, is **synthetic, in-domain accuracy**:
test windows come from the same generators (and, for fldigi modes, the same fldigi program and
recording setup) that made the training data. No over-the-air or independently recorded audio
has been scored yet. Treat these figures as an upper bound on what the rig will see.

## Headline, shipped model (`data/resnet18_modes_rx_10.pt`, 76 classes)

From [`results/classifier_rx_10_seed5.json`](../results/classifier_rx_10_seed5.json)
(stress/run_all.py `t_classifier` with signature checks, every window through a random receiver
passband, issue #2), summarized by [`stress/eval_report.py`](../stress/eval_report.py) into
[`results/eval_report_rx.json`](../results/eval_report_rx.json). 95 % intervals are Wilson score
intervals ([Wikipedia](https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval)).

| Measure | Value |
|---|---|
| **All windows, SNR −20 to +15 dB** (7,600) | **85.0 %** (95 % CI 84.1–85.7 %) |
| SNR −10 dB and up (5,438, 72 % of windows) | 97.1 % |
| SNR 0 dB and up | 98.4 % |
| Windows answered "unknown" | 266 (counted as wrong) |
| Classes with precision under 90 % over all SNRs | 28 of 76 |

The previous model, `resnet18_modes_b15_10.pt`, scored 86.4 % (95 % CI 85.6–87.2 %) of all
windows on the old unfiltered test (`results/eval_report_b15.json`), but only 49.5 % once the
same test goes through a receiver passband (`docs/receiver_model_results.md`).

The −10 dB cut drops 28 % of the windows. It was introduced for the accuracy push
(`docs/accuracy_push_results.md`) after overall accuracy had dropped to 82.4 % in batch 4
(`docs/batch4_results.md`), so it is a reporting choice, not a property of the receiver.
**All-window accuracy is the figure to quote.** The full live path (band plan, signature
checks, confidence gate) scores lower again; see `docs/production_path_results.md`.

### Lowest precision over all SNRs (how often a label is right when the model says it)

| Label | Precision | 95 % CI | Times called |
|---|---|---|---|
| noise | 35.6 % | 29.4–42.3 % | 208 |
| mil110_serial | 52.7 % | 44.1–61.1 % | 129 |
| ssb | 61.2 % | 52.7–69.0 % | 134 |
| contestia | 64.1 % | 54.5–72.7 % | 103 |
| ale | 68.2 % | 58.9–76.3 % | 107 |
| pactor3 | 68.9 % | 60.1–76.5 % | 119 |
| link11_slew | 70.7 % | 61.1–78.8 % | 99 |
| mt63 | 71.4 % | 62.7–78.8 % | 119 |
| dstar | 72.8 % | 63.0–80.9 % | 92 |
| mil110_39tone | 73.1 % | 64.1–80.6 % | 108 |

"noise" is low because weak signals (below −10 dB) are called noise: 125 of its 134 false calls.
On b15 the weakest labels were YSF 47 %, DMR 59 % and P25 63 %. Per-class recall and precision
for all 76 classes are in the results JSON. At SNR −10 dB and up few false positives remain, so
that cut hides most of these.

## Known limits of the test set

1. **One test seed reused.** The classifier tests use rng seed 5,000,005 (`--seed 5`) across about
   14 model iterations (count from issue #3), and model choices were made while watching that number: the stopping
   point at 98.7 % (`docs/accuracy_push_results.md`, "Stopped here") and signature thresholds.
   That makes the test set partly a validation set. Fresh seeds give somewhat lower numbers
   (e.g. b15 model, `docs/production_path_results.md`, seed 5,000,013: 96.5 % vs 97.8 % at −10 dB and up for
   the classifier alone).
2. **A test take was replaced after errors.** The NAVTEX (SITOR-B) test recording was swapped
   for a clean one after it caused all SITOR-B errors (`data/fldigi_tx/rejected/README.txt`).
   The reason was sound (12 s of bare carrier), but the decision was made on test results.
3. **fldigi classes have few independent test windows.** Their test windows are cut from a
   handful of recordings: 85–89 s of audio for Olivia, Contestia, MFSK, THOR, DominoEX, MT63,
   Hell, Throb and SITOR-B, and 162–169 s for IFKP, PSKR, MCPSK, 8PSK and OFDM (measured on
   the takes in `data/fldigi_tx/test/`, 2026-11-29). That is only 5–11 disjoint 15 s windows per
   class, so 100 test windows per class overlap heavily, and their confidence intervals above are
   too narrow. The takes are not in the repo (WAVs are git-ignored).
4. **The noise class was easy for the wrong reason.** Before v0.13.12 only "noise" had a
   receiver passband, so the b15 model could spot it from the spectrum edges (100 % recall,
   issue #2). The rx model sees a passband on every class; its noise recall is 74 %.
5. **Validation accuracy in older training logs is optimistic.** Before v0.13.10 (issue #10) the
   validation windows of fldigi classes were cut from the same takes as training, so `val_acc`
   in `results/train_history_*.json` from before then overstates generalization.
6. **No off-air data.** The planned off-air batch 12 was skipped because the cloud container cannot reach
   KiwiSDR, PSK Reporter or Zenodo (`docs/batch_plan.md`, batch 12; skipped 2026-11-24).

## Off-air benchmark (frozen, never tuned on)

`stress/offair_eval.py` scores a frozen set of real recordings listed in
`data/offair/manifest.csv` (format in `data/offair/README.md`). The first run writes
`data/offair/FROZEN` with SHA-256 hashes of the manifest and every recording, and later runs refuse
to score a changed set. Rules:

- Labels come from something other than this classifier: the mode's own decoder (WSJT-X,
  fldigi), a published schedule (WWV/WWVH, CHU, NAVTEX), or the sender's log.
- It is scored once per released model, and the number is reported as it comes. No threshold,
  model, or check is ever chosen on it. A new release of the set needs `--refreeze` and a
  CHANGELOG entry.
- Recordings are classified only. Nothing is decoded and no content is stored (ID-only).

The set is still empty: recordings have to come from the IC-7300 itself (see
`docs/setup_ic7300.md`, section 8, for how to record a window). Until it has data, every figure
here stays synthetic.
