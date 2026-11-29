# Frozen off-air benchmark (issue #3)

Real recordings off the receiver, used only to score released models (`stress/offair_eval.py`).
Never tune anything on them. See `docs/evaluation.md`.

Files:
- `manifest.csv`: one row per labelled stretch of a recording (header below).
- the recordings themselves (WAV, any rate, mono or stereo). WAVs are git-ignored, so keep them
  next to this file locally; their SHA-256 hashes are committed in `FROZEN`.
- `FROZEN`: written by the first run. Do not edit by hand.

manifest.csv columns:

    file,start_s,end_s,label,dial_hz,rig_mode,source,notes

- `label`: a class name from `sigint/synth.py` CLASSES, `noise`, or `other` (a real signal with
  no class; the right answer is "unknown").
- `start_s`, `end_s`: seconds into the file; at least 15 s.
- `dial_hz`, `rig_mode`: as the rig showed them (CAT), or empty.
- `source`: how the label is known, e.g. "WSJT-X decoded it", "NIST WWV schedule".

Example row (not a real recording):

    20261205_140000.wav,0,60,ft8,14074000,USB,own IC-7300,WSJT-X decoded 12 stations
