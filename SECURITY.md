# Security policy

## Supported versions

Only the latest release on `main` (see `VERSION` and `CHANGELOG.md`) gets fixes.

## Reporting a vulnerability

Please report security problems privately through GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
("Report a vulnerability" on the repository's **Security** tab), not in a public issue.
Include the version, what you ran, and what happened. Expect a first reply within 7 days.

## Scope notes

- The pipeline identifies signal types only. It does not decode, store or forward message
  content unless `--label-mode` is passed for labelling amateur training data (README).
- Model checkpoints are loaded with PyTorch. Only load checkpoints you trust: `torch.load`
  unpickles data ([PyTorch serialization notes](https://pytorch.org/docs/stable/notes/serialization.html)).
- Dependencies are pinned in `requirements*.txt` and watched by Dependabot
  (`.github/dependabot.yml`).
