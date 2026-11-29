# Model card: `data/resnet18_modes_b15_10.pt`

Layout follows "Model Cards for Model Reporting" (Mitchell et al., 2019, https://arxiv.org/abs/1810.03993 ).
Added for GitHub issue #15 so a downloaded checkpoint can be checked against a known hash.

| Field | Value | Source |
|---|---|---|
| File | `data/resnet18_modes_b15_10.pt`, 44,941,259 bytes | `ls -l` on commit add6890 |
| SHA-256 | `24e57a7218cb843b1530225b22856518b68525cf66f5fb4d9088228c459d11e4` | `sha256sum` on commit add6890 |
| Version | 0.13.0 (batch 15) | `CHANGELOG.md` |
| Architecture | ResNet-18, 3-channel time-frequency input (`SIGINT_FEATS=mc`), 76 output classes | `sigint/model.py`, `stress/run_b15.sh` |
| Training | Fine-tuned 10 epochs from `resnet18_modes_b14_10.pt` on synthetic and fldigi-transmitted audio | `stress/run_b15.sh`, `results/train_history_b15_10.json` |
| Score | 97.81% at SNR >= -10 dB, 98.83% at SNR >= 0 dB, with signature checks | `docs/batch15_results.md`, `results/classifier_b15_10_seed5.json` |
| Main confusion | YSF <-> DMR (21 errors at >= -10 dB) | `docs/batch15_results.md` |

## Intended use

Naming the **type** of a received signal (mode, confidence, UTC, audio offset, bandwidth) from
IC-7300 / IC-7100 USB audio. It does not decode or store message content. See `docs/setup_ic7300.md`.

## Limits

- Trained and tested on synthetic or software-modulated audio with added noise, not on
  over-the-air recordings (`docs/batch15_results.md` and the earlier batch documents).
- Classes outside the 76 trained ones get a wrong label or, where a signature check exists,
  `unknown` (`docs/signature_check_results.md`).

## Verify a copy

```
sha256sum data/resnet18_modes_b15_10.pt      # Linux
shasum -a 256 data/resnet18_modes_b15_10.pt  # macOS
certutil -hashfile data\resnet18_modes_b15_10.pt SHA256   # Windows
```
The output must match the SHA-256 above. Tools: GNU coreutils `sha256sum`
(https://www.gnu.org/software/coreutils/manual/html_node/sha2-utilities.html ), Microsoft
`certutil` (https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/certutil ).

When a newer model replaces this one, update this card in the same commit.
