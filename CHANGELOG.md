# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-30

### Added

- `steerscan.pixel`: bytes-only CPU detector (34 pixel-statistics features, logistic regression)
  with shipped weights `pixel_v1.json` and thresholds at 0.1% and 1% false-positive rate.
- `steerscan.probe`: linear activation probe on last-prompt-token hidden states, a reader for
  Hugging Face `hidden_states`, forward-hook recorder, and reference weights for Qwen/Qwen3.5-4B.
- `steerscan.fit`: fitting and evaluation recipes for both tiers (split protocol of the source
  study), `fit_probe` for other models.
- `recalibrate` (API and CLI) to set thresholds from a deployer's own clean images.
- CLI: `steerscan scan`, `steerscan info`, `steerscan recalibrate`.
- Reproduction scripts (`scripts/`), latency benchmark, CrossGuard baseline comparison (`benchmarks/`).
