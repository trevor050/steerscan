# steerscan: maintainer notes

Detector package for optimized steering images. Core = numpy + Pillow only; sklearn under `[fit]`, torch under `[probe]`.

- Env: `uv venv && uv pip install -e '.[dev]'`; gate: `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/python -m pytest -q`.
- `features.extract` must stay numerically equal to the research extractor (scipy `convolve(mode="reflect")` == numpy pad `symmetric`). `tests/assets/A3_seed0_study_features.json` holds the study's own feature rows; any change to features breaks shipped weights.
- Shipped pixel weights were fit on the size-controlled archive (`tierb_sq.npz`, benign resized to 448x448). So `preprocess.resize=448` in the JSON is load-bearing: scoring without it is off-distribution.
- Thresholds in JSON are keyed by `f"{fpr:g}"` strings; `flagged = score > threshold` (strict).
- Probe weights = the study's exported probe (what the adaptive attack was run against), not a refit. `scripts/fit_probe_study.py` shows the refit is identical.
- Feature archives and the benign corpus are not in this repo (study data). Regenerating weights needs them.
- No attack-generation code belongs here. Detection only.
- Docs/comments: no em dashes, no marketing language.
