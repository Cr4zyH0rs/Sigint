# The live path, step by step (issue #8)

Run 2026-11-29 on the shipped model `data/resnet18_modes_b15_10.pt` (76 classes).
Raw numbers: [`results/production_check_b15.json`](../results/production_check_b15.json), made by
[`stress/production_check.py`](../stress/production_check.py) `50 data/resnet18_modes_b15_10.pt b15`
with `SIGINT_RXFILTER=0` (the receiver model the b15 model was trained with).

All published accuracy figures before this were for the classifier, or the classifier plus
signature checks (`t_classifier` in `stress/run_all.py`). `sigint/pipeline.py` does more after the
classifier, so this run applies each step alone and all of them together, in pipeline order, on
the same windows:

1. band plan: a soft RF prior for FT8/FT4/JS8/WSPR/JT65/JT9/Q65/FST4 (`sigint/bandplan.py`)
2. ACF: periodicity second opinion for look-alike military modems (`sigint/acf.py`)
3. signature checks: WWV, DTMF, HamDRM, STANAG 4539, digital-voice frame sync (`sigint/signature.py`)
4. confidence gate: below 0.7 the label is "unknown" (`pipeline.MIN_CONF`, issue #4)

## Test set

- 50 windows per class, 3,800 in all, SNR uniform −20 to +15 dB, seed 5,000,013 (not the seed of
  the run_all tests, so the classifier's own score differs a little from `docs/batch15_results.md`).
- fldigi-based classes use the test takes (`SIGINT_FLDIGI_SPLIT=test`, issue #10).
- Dial frequency model, because there is no real dial data yet: a mode with a frequency list sits
  on one of its listed dials 70% of the time and anywhere from 1.8 to 30 MHz otherwise (legitimate
  off-plan use, such as DXpeditions or 60 m); other modes sit next to some listed dial 30% of the
  time. This is still synthetic.
- "Accuracy" counts "unknown" as wrong. "Wrong" is a wrong class name, the error that misleads.

## Results at SNR −10 dB and up (2,731 windows)

| Path | Accuracy | Fixed | Broken | Unknown | Wrong class |
|---|---|---|---|---|---|
| Classifier alone | 96.48% | – | – | 0 | 96 |
| + band plan only | 96.48% | 0 | 0 | 0 | 96 |
| + ACF only | 96.41% | 0 | 2 | 0 | 98 |
| + signature checks only | 96.81% | 11 | 2 | 27 | 60 |
| + confidence gate only | 95.86% | 0 | 17 | 65 | 48 |
| All four, gate on the final confidence (v0.13.13) | 95.72% | 0 | 21 | 75 | 42 |
| **Live path from v0.13.14**: no ACF, gate on the classifier's confidence | **95.90%** | 3 | 19 | 72 | 40 |

All windows (3,800): classifier 84.68% (582 wrong); v0.13.13 path 82.87% (480 unknown, 171 wrong);
v0.13.14 path 83.02% (476 unknown, 169 wrong). SNR 0 dB and up (1,627): 97.85% → 97.36%, wrong
class 35 → 15.

The "live path" row was derived from the stored per-step labels (`--resummarize`): the signature
step's output on the classifier's label, gated on the classifier's confidence. That is exact
whenever the band plan left the label alone, which is every window but one (that one is left out
of the "all windows" count, so it is 3,799 there). Later runs compute it directly.

## Decisions

- **ACF is off in the live path** (`pipeline.USE_ACF = False`). It fixed 0 windows and broke 2
  here, and fixed 5 / broke 4 on the 33-class model (`results/acf_check_seed5.json`). It also
  rewrote confidence to at least 0.9 × group mass. The code stays for the `acf_check` test.
- **The band plan stays.** It fixed 1 window and broke none. Of the 112 legitimate off-plan
  windows the classifier had right, it lost **0** (false-negative rate 0%, 95% Wilson interval
  0–3.3%); on-plan, 0 of 264 lost. It is a soft prior (×0.1 weight off-plan, `OFF_PLAN_WEIGHT`),
  so it only flips a window when the classifier's top two are close. On this model it barely
  matters; it is kept because it costs nothing measurable and resolves FT8/JS8 on real dials.
  `OFF_PLAN_WEIGHT` was not changed: nothing here argues for a different value.
- **The confidence gate now reads the classifier's own probability** (`WindowResult.clf_confidence`).
  Before, a signature check that passed but redistributed probability could push a correct
  label under 0.7 and make it "unknown". Gating on the classifier's confidence keeps 3 more
  windows right at −10 dB and up and gives 2 fewer wrong class names.
- **Classifier and check confidence are stored separately**: `windows.clf_label` and
  `clf_confidence` are the classifier's pick; `label` and `confidence` are the final ones;
  `steps` lists every step that changed the label.
- **The dial frequency is live**: `--rigctld HOST:PORT` reads frequency and mode from Hamlib
  rigctld per window (`sigint/cat.py`). `dial_source` says where the stored dial came from.
  LSB modes use RF = dial − offset; AM/FM skip the band plan. `--dial-hz` alone still assumes USB.
- **FT8 on 5.357 MHz** is now in the band plan (WSJT-X default frequency list).
- **Not in the live path:** the Olivia/Contestia and MFSK/THOR fldigi trial decodes
  (`sigint/oc_check.py`, `sigint/mt_check.py`) that the 98.7% figure in
  `docs/accuracy_push_results.md` used. They take 34–147 s per window, longer than the 15 s
  period, so they are test-only.

## The same check on the receiver-filter model (v0.13.12, `resnet18_modes_rx_10.pt`)

`stress/production_check.py 50 data/resnet18_modes_rx_10.pt rx`, receiver filter on (the
default), same seed: [`results/production_check_rx.json`](../results/production_check_rx.json).
The "live" row is computed directly in this run.

| Path, SNR −10 dB and up (2,731 windows) | Accuracy | Fixed | Broken | Unknown | Wrong class |
|---|---|---|---|---|---|
| Classifier alone | 96.41 % | – | – | 0 | 98 |
| + band plan only | 96.41 % | 0 | 0 | 0 | 98 |
| + ACF only | 96.48 % | 4 | 2 | 0 | 96 |
| + signature checks only | 96.48 % | 6 | 4 | 17 | 79 |
| + confidence gate only | 94.69 % | 0 | 47 | 108 | 37 |
| All four, gate on the final confidence | 94.62 % | 2 | 51 | 114 | 33 |
| **Live path** (no ACF, gate on the classifier's confidence) | **94.65 %** | 1 | 49 | 113 | 33 |

All windows: classifier 84.37 % (594 wrong), live path 80.63 % (649 unknown, 87 wrong). SNR 0 dB
and up: 98.28 % → 97.54 %, wrong class 28 → 17. Band plan: 0 of 110 legitimate off-plan windows
lost, 0 of 268 on-plan.

On this model ACF alone nets +2 windows, but inside the full path it changes nothing (94.62 %
with and without it), so it stays off. The gate removes more here than on b15 (47 correct
windows lost, 61 wrong removed) because outlier exposure lowers confidence on hard windows; the
kept windows are 99.21 % right at the 0.7 threshold (`results/reject_tune_rx.json`), the same as
with b15, so `MIN_CONF` stays 0.7.

## What this does not show

Real dial data and over-the-air audio. Both need recordings from the rig; see issue #3 and the
off-air benchmark.
