# Changelog

Version numbers: MINOR = signal batch (new classes and model), PATCH = fixes, tooling and
sigidwiki-monitor updates within a batch. Each entry links to its results document.
Format based on https://keepachangelog.com/en/1.1.0/ .

## [0.13.16] - 2026-11-29
### Changed
- A DMR, P25, D-STAR, YSF or NXDN pick that fails its frame-sync check now takes another of
  DMR / P25 / YSF / NXDN whose sync clearly passes (score >= 1.35 x its threshold) instead of
  "unknown" (sigint/signature.py reweight; docs/batch15_results.md 4b). 98.03% at SNR >= -10 dB,
  99.0% (98.98%) at >= 0 dB; wrong labels unchanged at 636; YSF 78.1 -> 93.8%, DMR 85.9 -> 93.0%
  at >= -10 dB. (0.13.5-0.13.15 are reserved for the open GitHub issue fixes.)

## [0.13.15] - 2026-11-29
### Changed
- Accuracy is reported as synthetic, in-domain accuracy and leads with all windows (issue #3):
  85.0 % of 7,600 test windows (95 % CI 84.1-85.7 %) for the shipped rx model (b15: 86.4 % on
  its unfiltered test), then -10 dB and 0 dB cuts. README, docs/setup_ic7300.md and every results document say so
  (docs/evaluation.md).
### Added
- stress/eval_report.py: all-window accuracy and per-class recall/precision with 95 % Wilson
  intervals from any classifier results file (results/eval_report_rx.json, eval_report_b15.json).
  Lowest precision (rx): noise 36 %, MIL-110 serial 53 %, SSB 61 %, Contestia 64 %.
- docs/evaluation.md lists the test set's limits: one reused test seed, a test take replaced after
  errors, 5-11 disjoint windows per fldigi class, the noise shortcut, optimistic val_acc before
  v0.13.10, no off-air data.
- Frozen off-air benchmark: stress/offair_eval.py and data/offair/README.md. SHA-256 freeze of the
  manifest and recordings, scored through the live path, never tuned on. The set is empty until
  recordings come from the rig. tests/test_issue3_evaluation.py.

## [0.13.14] - 2026-11-29
### Added
- Live dial frequency and mode over CAT (issue #8): `--rigctld HOST:PORT` reads Hamlib rigctld's
  `f` and `m` per window (sigint/cat.py). A failed read logs that window without a dial. LSB
  modes use RF = dial - offset; AM/FM skip the band plan. New columns `dial_source` and
  `rig_mode`; older databases are migrated in place (sigint/db.py).
- Per-step provenance: `windows.clf_label`, `clf_confidence` (the classifier's own pick) and
  `steps` (e.g. `["bandplan:ft8->js8"]`) next to the final label and confidence.
- stress/production_check.py: every post-classifier step alone and together on the same windows,
  with off-plan false negatives for the band plan (docs/production_path_results.md,
  results/production_check_b15.json).
- FT8 5.357 MHz in the band plan (WSJT-X default frequency list).
### Changed
- ACF second opinion off in the live path (`pipeline.USE_ACF = False`): 0 fixed, 2 broken on the
  76-class model.
- The confidence gate reads the classifier's own confidence, so a passed signature check is not
  turned into "unknown": 95.72 % -> 95.90 % at SNR >= -10 dB counting "unknown" as wrong, wrong
  class names 42 -> 40. The band plan stays (1 fixed, 0 broken, 0 of 112 legitimate off-plan
  windows lost).
  On the receiver-filter model (results/production_check_rx.json) the live path scores 94.65 %
  at >= -10 dB with 33 wrong class names (classifier alone: 96.41 %, 98 wrong).
- docs: the Olivia/Contestia and MFSK/THOR trial decodes behind 98.7 % are marked test-only.
  tests/test_issue8_production_path.py.

## [0.13.13] - 2026-11-29
### Fixed
- Wide-mode occupancy no longer reports the receiver passband as a signal (issue #9). The global
  low-percentile floor is now never below a smooth baseline: a grey opening of the dB spectrum
  with a per-label width (data/occupancy_open_hz.json, stress/tune_occupancy.py: 1.15 x the
  label's 95th-percentile bandwidth + 100 Hz, measured on unfiltered tuning windows). Noise
  through Butterworth 8 300-2700 Hz: false bands 77 % -> 32 % of label settings (the rest are
  modes as wide as that passband); random receiver filters 7.7 % -> 3.2 %; signal windows with no
  band found 0.7 % -> 1.6 % (results/occupancy_check.json, stress/occupancy_check.py).
- Occupancy is not measured on inputs shorter than 3 s (the 6 dB threshold gave false bands on
  1 s and 0.68 s of white noise).
- The stored centre, bandwidth and SNR are re-measured for the final label when the band-plan,
  ACF, signature or confidence step changed it ("unknown" uses the default settings).
  tests/test_issue9_occupancy.py.

## [0.13.12] - 2026-11-29
### Fixed
- One receiver model for every class (issue #2): sigint/synth.py `receiver_filter` band-limits
  every generated window (low edge 50-400 Hz, high edge 2.4-3.8 kHz, Butterworth order 2-8 per
  edge, causal; 10 % unfiltered), after the generator and its noise, so signal and noise share
  the passband. Before, only the noise class had a passband, and the shipped model called
  band-limited audio "noise" (stress/rx_filter_check.py, results/rx_filter_check_b15.json: 593/600
  correct as generated, 453/600 through Butterworth 4 200-3000 Hz, 163/600 through order 8
  300-2700 Hz with 300 windows called noise). The filter draws come from a side generator, so
  the rest of every window is unchanged.
- Outlier windows (sigint/synth_ood.py: carrier, mains hum, sweep, AM with noise audio; two-tone
  and buzz held out) and outlier exposure in stress/train.py (SIGINT_OE), so loud non-signals get
  a flat output and the issue #4 confidence gate rejects them.
- stress/make_dataset.py `full` mode writes 8-class shards (one 76-class file was OOM-killed);
  `ood` mode; stress/run_rx.sh runs the rebuild and fine-tune.
- New model data/resnet18_modes_rx_10.pt (10 epochs from b15 with the filter and outlier
  exposure; docs/receiver_model_results.md). Same windows through Butterworth 8 300-2700 Hz:
  163/600 -> 589/600 correct; full filtered test with signature checks: 49.5 % -> 85.0 % of all
  windows, 62.6 % -> 97.1 % at SNR >= -10 dB. Outlier probes under the 0.7 gate: 38/96 -> 82/96.
  The noise class drops from 100 % (the old shortcut) to 74 % recall. The setup guide and README
  now use the new model; b15 stays in data/ for the issue #7 legacy-checkpoint test and as the
  fine-tuning start.

## [0.13.11] - 2026-11-29
### Fixed
- Dataset scripts (issue #10): every stress/make_dataset.py mode has an explicit, bounded class
  list (batch2 and batch5 were open-ended `CLASSES[6:]` / `[26:]`); each .npz stores its class
  names, indices into synth.CLASSES and build metadata, and stress/train.py checks them. New
  mode `full` (all 76 classes, 3-channel) and `train.py ... full` give a one-file rebuild; the
  README quick start uses it. A mode argument is now required.
- SIGINT_FLDIGI_SPLIT has no default (it was "test"); make_dataset sets train for training and
  the new "val" split for validation: every 5th train take per class is held out, so validation
  windows never come from a take used for training. Empty or overlapping splits (by file and by
  content hash) are refused. SIGINT_FLDIGI_HOLDOUT=0 reproduces the old datasets.
- stress/tune_oc.py and tune_mt.py set the train split themselves; run_all.py sets test. The
  committed results/tune_oc*.json and tune_mt*.json reproduce exactly from the train takes
  (8/8 bandwidths; test takes 3-4/8), so the thresholds were tuned on training takes as
  docs/accuracy_push_results.md says. tests/test_issue10_dataset_splits.py.

## [0.13.10] - 2026-11-29
### Security
- stress/sigidwiki_monitor.py hardening (issue #12): an API `error` object or a reply of the
  wrong shape stops the run (exit 2) instead of reading as zero signals; an empty list or one
  more than 20 % smaller than the snapshot is not saved without `--allow-shrink`; continue
  offsets must increase, with caps of 40 pages, 20,000 signals and 32 MiB per reply; redirects
  must stay on https://www.sigidwiki.com; snapshot and report are written atomically
  (temp file + os.replace) with closed files; wiki titles and values are Markdown-escaped and
  report links always point at sigidwiki. tests/test_issue12_sigidwiki_monitor.py.

## [0.13.9] - 2026-11-29
### Security
- Checkpoints load with `torch.load(weights_only=True)` everywhere: inference, fine-tune init
  and training resume (issue #7). The resume file now stores numpy's RNG state as plain lists.
### Changed
- New checkpoint format "sigint-ckpt-1" (stress/train.py): state_dict plus the ordered class
  names, input channels and feature version. predict() and the pipeline's band-plan, ACF and
  signature steps name classes from the model's own list, not synth.CLASSES. A load is refused
  when names, channels or feature version disagree with the weights or the code.
- Older plain state_dict models get a sidecar `<model>.json`; data/resnet18_modes_b15_10.json is
  added for the shipped model. Without one, a warning says the class list is assumed.
- data/SHA256SUMS lists the shipped model; a listed file whose hash differs is refused.
  tests/test_issue7_checkpoint.py.

## [0.13.8] - 2026-11-29
### Fixed
- `--wav` mode (issue #11): each file is cut into 15 s windows (a remainder is covered by one
  more window aligned to the file end, overlapping the previous one, never zero-padded); window
  time comes from `--wav-utc`, a WSJT-X YYMMDD_HHMMSS file name, or the file's mtime minus its
  length, instead of the processing time. An unreadable or too-short file, or a failing window,
  is reported as one JSON log line and skipped; the exit status is 1 if anything failed.
- features.spectrogram_mc raises a clear ValueError for anything but 180,000 samples and checks
  its (3, 128, 352) output. tests/test_issue11_wav_mode.py.

## [0.13.7] - 2026-11-29
### Added
- Reject path (issue #4), in ID-only mode as well as label mode: windows below -90 dBFS are
  logged as "silence" without running the classifier (all-zero input was dstar 0.69, 1e-7
  noise throb/fsq up to 1.00 with the 76-class model). Windows whose top probability is below
  0.7 are logged as "unknown". `--min-conf` and `--min-dbfs` change the thresholds.
- stress/tune_reject.py: confidence, energy score and level on tuning-seed windows plus
  out-of-class probes (results/reject_tune_b15.json). At SNR >= -10 dB the 0.7 gate rejects 29
  of 50 wrong windows and 15 of 2,691 correct ones; kept-window correctness 98.18 -> 99.22 %.
- run_all.py classifier test reports the gate's rejection rate (`reject_gate`).
### Known limits
- Loud out-of-class inputs that look like a class stay confident (steady carrier and mains
  hum -> ndb, linear sweep -> fst4). Training with outlier exposure is planned with the
  issue #2 retrain.

## [0.13.6] - 2026-11-29
### Fixed
- An exception while processing one live window (features, classifier, occupancy, ACF or
  signature checks, database, prompt, LLM submit) no longer ends capture (issue #6). The
  window is logged as one `window_failed {json}` line (time, exception, file:line) and
  counted in Pipeline.failures, and the loop moves on. Configuration and model-load errors
  still stop the program before the loop starts. tests/test_issue6_window_errors.py.

## [0.13.5] - 2026-11-29
### Fixed
- Live loop no longer drops windows whose last audio block arrives after the poll (issue #5):
  a window is retried until 5 s after its end instead of being marked done first. Fake-clock
  simulation, 60 min: main dropped 2.1 / 5.5 / 11.8 % of windows for callbacks 10 / 30 / 60 ms
  after a block boundary; now 0 %. Skips are logged with the real reason and counted.
- The start-up window that began before capture is skipped instead of being classified with
  unwritten zeros (88 % zeros in the simulation). RingBuffer.read_abs rejects start < 0,
  n < 0 and starts older than the ring.
- Block time anchor uses PortAudio's ADC timestamp when the host API gives one, else block
  length plus the stream's input latency. tests/test_issue5_live_loop.py.

## [0.13.4] - 2026-11-29
### Added
- Frame-sync signature check for digital voice on FM (sigint/signature.py dv_sync_score;
  docs/batch15_results.md 4a): DMR, P25, D-STAR, YSF and NXDN labels need their MMDVM sync word
  repeating at the frame interval, else "unknown". Wrong mode labels 815 -> 636; YSF <-> DMR
  mix-ups at SNR >= -10 dB 21 -> 0; 97.76% at >= -10 dB, 98.79% at >= 0 dB.
  (0.13.1-0.13.3 are reserved for the open GitHub issue fixes.)

## [0.13.0] - 2026-11-25
### Added
- Batch 15, digital voice heard on FM (docs/batch15_results.md): DMR, P25 Phase 1, D-STAR,
  Yaesu System Fusion and NXDN48 as 4FSK/GMSK baseband through an assumed FM audio chain.
  Rates and timing from ETSI TS 102 361-1, sigidwiki and Wikipedia; sync words, filters and
  levels from the MMDVM / MMDVMHost source. Syncs checked with DSDcc (10/10 transmissions per
  mode on clean audio; P25 by our own matcher). 76-class model data/resnet18_modes_b15_10.pt:
  97.81% at SNR >= -10 dB, 98.83% at >= 0 dB with signature checks. YSF <-> DMR is the main
  confusion (21 errors at >= -10 dB).
### Changed
- The 71-class model is replaced by the 76-class one; setup guide points to it.
- stress/make_dataset.py: older batch modes use fixed class ranges.

## [0.12.1] - 2026-11-24
### Added
- CCIR selcall signature check (sigidwiki tone table, 70/100 ms tones) in sigint/signature.py:
  a selcall label needs CCIR tones in sequence, else "unknown". False selcall labels 73 -> 0,
  wrong mode labels 700 -> 627; 98.33% at SNR >= -10 dB, 99.07% at >= 0 dB.
  docs/batch14_results.md 4a.
- stress/tune_signature.py: SIGINT_TUNE_ONLY tunes chosen checks and keeps the others.

## [0.12.0] - 2026-11-24
### Added
- Batch 14, IC-7100 VHF/UHF (docs/batch14_results.md): APRS (Dire Wolf modulator), POCSAG
  (ITU-R M.584-2), NOAA/EAS SAME (47 CFR 11.31, minimodem), MDC-1200 and CCIR 5-tone selcall.
  71-class model data/resnet18_modes_b14_10.pt: 98.41% at SNR >= -10 dB, 99.11% at >= 0 dB
  with signature checks. ACARS and FLEX dropped (no physical-layer source found).
### Changed
- The 66-class model is replaced by the 71-class one; setup guide points to it.

## [0.11.2] - 2026-11-24
### Added
- docs/setup_ic7300.md: one-page guide to running the ID-only pipeline on your own computer
  with the IC-7300 (packages, rig menu settings, device name, run command, results, checks).

## [0.11.1] - 2026-11-24
### Changed
- A WWV, DTMF, HamDRM or STANAG 4539 label whose signature is absent is now reported as
  "unknown" instead of the model's next choice (user's choice). Wrong mode labels 807 -> 612 on
  the 100-window test; 98.10% at SNR >= -10 dB, 99.00% at >= 0 dB. docs/batch11_results.md 4a.
- stress/run_all.py counts "unknown" in the confusion matrix (n_unknown fields).

## [0.11.0] - 2026-11-24
### Added
- Batch 11 (docs/batch11_results.md): STANAG 4539, STANAG 4529, 3G ALE (STANAG 4538), Link-11
  SLEW and STANAG 4481 FSK, built from Shoc and sigidwiki parameters (sigint/synth_b11.py).
  66-class model data/resnet18_modes_b11_10.pt: 98.20% at SNR >= -10 dB, 99.04% at >= 0 dB.
  STANAG 4197, Link-11 CLEW and STANAG 4481 PSK are reported as existing classes
  (mil110_39tone, mil110_16tone, stanag4285).
- STANAG 4539 signature check (ACF 119.6 ms) in sigint/signature.py; a 3G ALE check is present
  but switched off.
### Changed
- stress/train.py: SIGINT_MMAP=1 keeps the training array on disk (66 classes no longer fit in RAM).
- The 61-class model is replaced by the 66-class one.

## [0.10.1] - 2026-11-24
### Fixed
- Weak signals of other modes labelled WWV, DTMF or HamDRM: `sigint/signature.py` keeps those
  labels only when the published signature is present (WWV 1 s tick, DTMF row+column tone pair,
  DRM OFDM symbol timing), otherwise takes the next class. False labels 207 -> 65 on the
  100-window test; accuracy 98.42% at SNR >= -10 dB, 98.89% at >= 0 dB. Thresholds tuned on
  training windows (`stress/tune_signature.py`). See `docs/signature_check_results.md`.
### Added
- `stress/run_all.py` reports accuracy at SNR >= 0 dB.

## [0.10.0] - 2026-11-23
### Added
- Batch 10: fldigi IFKP, PSK-R, multi-carrier PSK and OFDM (real fldigi takes, `stress/record_b10.sh`),
  codec2 DATAC data modes (codec2's own modulator, `tools/datac_tx.c`) and HamDRM (modes A/B,
  built from published DRM/HamDRM parameters) in `sigint/synth_b10.py`; checks in
  `stress/verify_b10.py`. 61 classes, `data/resnet18_modes_b10_10.pt` (replaces
  `resnet18_modes_b9_10.pt`). 98.4% at SNR >= -10 dB. See `docs/batch10_results.md`.
### Known issues
- HamDRM joins WWV and DTMF as catch-alls for weak signals; HamDRM mode E not built.

## [0.9.0] - 2026-11-23
### Added
- Batch 9: WWV/WWVH, RWM, ARQ-E, CIS-36-50/50-50 (one class), XPA, XPA2 and Mazielka (X06)
  (`sigint/synth_b9.py`, checks in `stress/verify_b9.py`); 55 classes,
  `data/resnet18_modes_b9_10.pt` (replaces `resnet18_modes_b8_10.pt`). 98.4% at SNR >= -10 dB.
  See `docs/batch9_results.md`.
### Removed
- Codan Selcall and XPB from the batch 9 plan: no usable spec found.
### Known issues
- WWV is 90% at SNR >= -10 dB; WWV and DTMF act as catch-alls for weak bursty signals.

## [0.8.0] - 2026-11-23
### Added
- Batch 8: FreeDV 1600, 700C and 700D/E (codec2's own modulator via `tools/freedv_tx_min.c`),
  Robust Packet Radio and DTMF (`sigint/synth_b8.py`, checks in `stress/verify_b8.py`);
  48 classes, `data/resnet18_modes_b8_10.pt` (replaces `resnet18_modes_b7_10.pt`).
  98.5% at SNR >= -10 dB. See `docs/batch8_results.md`.
- `docs/signal_sources.md` (signal sources beyond sigidwiki) and `docs/batch_plan.md`
  (batches 9-13).
### Known issues
- DTMF is called for 108 weak windows of other modes (catch-all); not fixed.

## [0.7.0] - 2026-11-22
### Added
- Batch 7: ICAO SELCAL, GMDSS DSC, CCIR 493-4 selcall, HFDL and MSK144 (`sigint/synth_b7.py`,
  checks in `stress/verify_b7.py`); 43 classes, `data/resnet18_modes_b7_10.pt` (replaces
  `resnet18_modes_b6_10.pt`). 98.6% at SNR >= -10 dB; new modes 98.5-100%.
  See `docs/batch7_results.md`.

## [0.6.1] - 2026-11-22
### Added
- `stress/sigidwiki_monitor.py`: monthly check of sigidwiki's `[[Category:Signal]]` pages
  (Semantic MediaWiki ask API) against `data/sigidwiki_snapshot.json`; writes
  `docs/sigidwiki_changes/YYYY-MM-DD.md` listing new/removed signals, changed listed parameters,
  and edited pages, flagging the ones this project models.
- `VERSION` and this changelog.

## [0.6.0] - 2026-11-22 (commit ce98ee6)
### Added
- Batch 6: 8PSK (real fldigi), FSQ, HF PACKET, SITOR-A, NDB; 38 classes,
  `data/resnet18_modes_b6_10.pt`. 98.4% at SNR >= -10 dB. See `docs/batch6_results.md`.
### Removed
- CHU from the plan: sigidwiki lists it as shut down on 2026-06-22.

## [0.5.1] - 2026-11-21
### Added
- 3-channel spectrogram input, more fldigi training audio, Olivia/Contestia and MFSK/THOR
  fldigi trial-decode checks (`sigint/oc_check.py`, `sigint/mt_check.py`; decoded text never
  stored). 98.7% at SNR >= -10 dB with both checks. See `docs/accuracy_push_results.md`.
### Fixed
- Faulty NAVTEX test recording replaced.

## [0.5.0] - 2026-11-20
### Added
- Batch 5: STANAG 4285, MIL-STD-188-110 serial/16-tone/39-tone, PACTOR I/II/III (33 classes).
  See `docs/batch5_results.md`.

## [0.4.0] - 2026-11-19
### Added
- Batch 4: SSTV, WEFAX, 2G ALE, CW beacon, SITOR-B/NAVTEX (26 classes). See `docs/batch4_results.md`.

## [0.3.0] - 2026-11-19
### Added
- Batch 3: Olivia, Contestia, MFSK, THOR, DominoEX, MT63, Hell, THROB from real fldigi
  transmissions (21 classes); RF band-plan tie-breaker. See `docs/batch3_results.md`.

## [0.2.0] - 2026-11-19
### Added
- Batch 2: FT4, JS8, WSPR, JT65, JT9, FST4, Q65 (13 classes). See `docs/batch2_results.md`.

## [0.1.0] - 2026-11-19
### Added
- ID-only pipeline (capture, 15 s slicer, ResNet-18, occupancy, SQLite, Ollama explainer) with
  FT8, CW, RTTY, PSK31, SSB and noise; IC-7300 receivable-signal list
  `docs/ic7300_sigidwiki_signals.md`.

