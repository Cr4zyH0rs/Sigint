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

## [0.13.4] - 2026-11-29
### Added
- Frame-sync signature check for digital voice on FM (sigint/signature.py dv_sync_score;
  docs/batch15_results.md 4a): DMR, P25, D-STAR, YSF and NXDN labels need their MMDVM sync word
  repeating at the frame interval, else "unknown". Wrong mode labels 815 -> 636; YSF <-> DMR
  mix-ups at SNR >= -10 dB 21 -> 0; 97.76% at >= -10 dB, 98.79% at >= 0 dB.
  (0.13.1-0.13.3 are reserved for the open GitHub issue fixes.)

## [0.13.3] - 2026-11-29
### Fixed
- LLM and label-mode paths (issue #13, results/issue13_*.json, tests/test_issue13.py):
  - sigint/explain.py: `explain()` catches every `requests.RequestException` (incl.
    ChunkedEncodingError, TooManyRedirects) and checks the reply is a JSON object, so it no
    longer raises. Mock-Ollama fault test: 0/100 raised (old code: 29/100). A total deadline
    (`--llm-deadline`, default 45 s) caps all attempts of one window.
  - New sigint/jobs.py: live mode uses a bounded queue (4 pending, 30 s max wait) instead of an
    unbounded ThreadPoolExecutor; dropped jobs get an `LLM skipped (...)` row. Time-scaled
    test with a hanging Ollama, 100 windows: explanation delay max 75 s (old: 1353 s and
    growing; 92 of 100 rows still missing at the end).
  - Label-mode decoded text goes into the prompt as quoted JSON strings, 200 characters each,
    at most 20, inside a block marked as data; a decode can no longer add prompt lines.
  - Label-mode fldigi: the classified window itself is played into the `--fldigi-sink`
    PulseAudio sink with an estimated carrier, and text is read by RX offset (no clear_rx),
    so labels belong to the window and no text is lost. In live mode this runs in its own
    bounded queue, off the capture loop.
  - VERSION stays at 0.13.16 (newer main); this entry keeps its reserved number.

## [0.13.2] - 2026-11-29
### Fixed
- The harness can fail, GitHub issue #14 (https://github.com/Cr4zyH0rs/Sigint/issues/14):
  - `stress/run_all.py` exits 1 when a selected test raises (`harness_error`), reports a non-zero
    failure count, cannot reach a service (`error`), or (`end_to_end`) breaks the ID-only rule;
    exits 2 for an unknown test name. Each result JSON gets `passed` / `failure_reasons`;
    `--results-dir` (or `$SIGINT_RESULTS_DIR`) redirects output.
  - `stress/verify_b4.py` ... `verify_b9.py` record every comparison (measured, expected,
    tolerance, source URL) under `"checks"`, set `"all_ok"`, and exit 1 on any failed check
    (new `stress/verify_common.py`). Values that were literals or read from the generators' own
    lists are now measured from the audio: ALE symbol length and tone set, FSQ tones / IFK
    repeats / symbol length, packet shift and bit length, MIL-STD-188-110 16- and 39-tone grids
    and pilots, XPA and XPA2 tone sets and symbol lengths, DTMF row/column tones (unrestricted
    peak search, ITU-T Q.23 1.5 % tolerance). The `rpr_preamble_ms` field (a generator constant)
    was removed.
  - `verify_b5.py`: the PACTOR III carrier count used a 10 dB threshold that counted empty
    neighbouring slots; now 3 dB (used slots read 0..-1 dB, empty ones -5 dB or lower).
### Added
- Offline pytest suite (`tests/`, `pytest.ini`) and GitHub Actions workflow
  (`.github/workflows/ci.yml`): harness exit codes, offline stress tests, verify scripts, and
  negative tests that shift a generator's tones and expect the checks to fail.
- Pinned dependencies: `requirements.txt` (runtime), `requirements-label.txt` (faster-whisper,
  `--label-mode` only, previously missing from the README), `requirements-dev.txt` (pytest),
  `requirements-lock.txt` (full tested set, Linux x86-64, Python 3.13).
- `LICENSE` (MIT, owner's choice 2026-11-29), `SECURITY.md`, `.github/dependabot.yml`.
### Known deviations kept (now explicit tolerances, see the check notes)
- PACTOR III level 6 is about 180 Hz wider than ARRL's 300-2700 Hz at -40 dB; checked at -30 dB.
- MSK144 tones read 32-42 Hz high in the histogram (WSJT-X msk144sim audio); 50 Hz tolerance.
- RWM 10 pps minute pulse reads 521 ms: the generator's 0.5 s pulse abuts the 500 ms minute
  pulse; 498-525 ms allowed.

## [0.13.1] - 2026-11-29
### Fixed
- Repository hygiene, GitHub issue #15 (https://github.com/Cr4zyH0rs/Sigint/issues/15):
  - No fixed shared `/tmp` paths. `stress/runtime_env.py` / `stress/runtime_env.sh` accept
    `XDG_RUNTIME_DIR` only if it is owned by the user with mode 700 (XDG Base Directory spec),
    else make a private one with `mkdtemp` / `mktemp -d`. Recording "done" markers moved from
    `/tmp/claude-0` to `$SIGINT_STATE_DIR` (default `~/.local/state/sigint`, mode 700).
  - `stress/run_all.py`: temporary WAVs for `paplay` are removed in `finally`, so a failed
    `paplay` no longer leaves files behind.
  - All `stress/*.sh` runners use `set -euo pipefail`; a failed recording stops the runner and
    leaves no "done" marker, so a rerun retries that seed.
  - `tools/freedv_tx_min.c`, `tools/datac_tx.c`: check `freedv_open` for NULL, `malloc`, and
    `fwrite`/`fflush` results; exit 1 on error. Output bytes are unchanged (same SHA-256).
  - `.gitignore`: corrected the checkpoint comment; added `data/ckpt_*.pt`, `data/*.npz`,
    `*.sqlite-wal`, `*.sqlite-shm`, `.env`, `results/*.log`. The 10 run logs are no longer
    tracked (one held a local `/home/user/...` path); the JSON results stay as evidence.
  - README and `sigint/pipeline.py` usage now point at the tracked model
    `data/resnet18_modes_b15_10.pt`; `stress/run_all.py` defaults to it.
### Added
- `docs/MODEL_CARD.md`: SHA-256, size, scores and limits of the tracked model.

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
