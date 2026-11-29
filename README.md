# sigint: IC-7300 signal-ID pipeline

Captures USB audio from the rig, cuts 15 s UTC-aligned 12 kHz windows, classifies
the mode with a ResNet-18 on spectrograms, measures centre frequency and bandwidth,
logs to SQLite and (optionally) asks a local Ollama model to explain each window.

**Default is ID-only**: mode, confidence, UTC time, audio offset and bandwidth. No
content decoder runs and no message text is stored. `--label-mode` (opt-in) also runs
jt9 / faster-whisper / fldigi, only for labelling amateur training data.

## Layout
- `sigint/capture.py`: sounddevice InputStream to ring buffer with UTC anchors
- `sigint/slicer.py`: 15 s UTC boundaries, resample to 12 kHz
- `sigint/features.py`: librosa STFT spectrogram; occupancy (centre / bandwidth)
- `sigint/model.py`: ResNet-18 (1-channel) classifier
- `sigint/decoders.py`: jt9, faster-whisper, fldigi (label mode only)
- `sigint/wsjtx_udp.py`: WSJT-X UDP Decode parser (port 2237)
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
# optional: retrain from scratch (writes data/resnet18_modes.pt, not tracked)
python stress/make_dataset.py 400 && python stress/train.py 8
python -m sigint.pipeline --model data/resnet18_modes_b15_10.pt --device "USB Audio CODEC" --dial-hz 14074000
python stress/run_all.py --n 100 --seed 0      # all stress tests
```

The tracked model is `data/resnet18_modes_b15_10.pt`; its hash and scores are in
`docs/MODEL_CARD.md`.

## Test rig audio (stress harness only)

`stress/run_all.py`, `stress/record_fldigi.py` and the `stress/*.sh` runners play and record
through a PulseAudio null sink named `radio`. They no longer use a fixed `/tmp/xdg` path
(issue #15). They use your `XDG_RUNTIME_DIR` (on most Linux desktops `/run/user/<uid>`), but
only if you own it and its mode is 700, as the XDG Base Directory spec requires
(https://specifications.freedesktop.org/basedir-spec/latest/#variables ). On a headless box,
start PulseAudio in a private directory and export it before running:

```
export XDG_RUNTIME_DIR="$(mktemp -d)"          # mode 700, owned by you
pulseaudio --start --exit-idle-time=-1
pactl load-module module-null-sink sink_name=radio
```
(`pulseaudio --start`: https://manpages.debian.org/stable/pulseaudio/pulseaudio.1.en.html ,
null sink: https://www.freedesktop.org/wiki/Software/PulseAudio/Documentation/User/Modules/#module-null-sink )

The recording runners keep "seed done" markers in `$SIGINT_STATE_DIR`
(default `~/.local/state/sigint`) instead of `/tmp`.
