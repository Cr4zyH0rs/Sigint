# sigint: IC-7300 signal-ID pipeline

Captures USB audio from the rig, cuts 15 s UTC-aligned 12 kHz windows, classifies
the mode with a ResNet-18 on spectrograms, measures centre frequency and bandwidth,
logs to SQLite and (optionally) asks a local Ollama model to explain each window.

**Default is ID-only**: mode, confidence, UTC time, audio offset and bandwidth. No
content decoder runs and no message text is stored. `--label-mode` (opt-in) also runs
jt9 / faster-whisper / fldigi, only for labelling amateur training data.

## Accuracy: what is measured

All figures so far are **synthetic, in-domain**: test audio comes from the same generators and
fldigi setup as training, and no over-the-air audio has been scored yet. On the shipped 76-class
model (`data/resnet18_modes_rx_10.pt`), **85.0 % of all test windows** (SNR −20 to +15 dB, through
a random receiver passband, 95 % CI 84.1–85.7 %) are labelled right; 97.1 % at −10 dB and up and
98.4 % at 0 dB and up. Some labels are much less reliable than the average (MIL-110 serial 53 %,
SSB 61 %, Contestia 64 % precision; "noise" 36 %, mostly weak signals). Details, per-class
precision with confidence intervals, the test set's limits, and the frozen off-air benchmark:
[`docs/evaluation.md`](docs/evaluation.md).

## Layout
- `sigint/capture.py`: sounddevice InputStream to ring buffer with UTC anchors
- `sigint/slicer.py`: 15 s UTC boundaries, resample to 12 kHz
- `sigint/features.py`: librosa STFT spectrogram; occupancy (centre / bandwidth)
- `sigint/model.py`: ResNet-18 (1-channel) classifier
- `sigint/decoders.py`: jt9, faster-whisper, fldigi (label mode only)
- `sigint/wsjtx_udp.py`: WSJT-X UDP Decode parser (port 2237)
- `sigint/cat.py`: dial frequency and mode from Hamlib rigctld (CAT)
- `sigint/db.py`: SQLite (WAL) log
- `sigint/explain.py`: Ollama `/api/generate` client
- `sigint/pipeline.py`: orchestration and CLI
- `sigint/synth.py`: synthetic FT8 (via WSJT-X ft8sim), CW, RTTY, PSK31, SSB (espeak-ng), noise
- `stress/`: dataset build, training, and the 100x stress harness (`run_all.py`)
- `results/`: JSON output of every stress run

## Run
Setup on your own computer with the IC-7300: see `docs/setup_ic7300.md`.

```
pip install numpy scipy librosa soundfile sounddevice torch torchvision requests
sudo apt install wsjtx            # jt9, ft8sim (training data + label mode)
# training data: the fldigi takes are not in the repo, record them first (stress/record_fldigi.py)
python stress/make_dataset.py 400 full && SIGINT_MMAP=1 python stress/train.py 10 full
python -m sigint.pipeline --model data/resnet18_modes_rx_10.pt --device "USB Audio CODEC" --dial-hz 14074000
# or read dial and mode live from Hamlib rigctld: --rigctld localhost:4532 (sigint/cat.py)
python stress/run_all.py --n 100 --seed 0      # all stress tests
```
