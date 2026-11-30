from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("sklearn")

from steerscan.features import FEATURE_NAMES
from steerscan.fit import evaluate_pixel_loao, fit_pixel, load_archive, split_benign
from steerscan.pixel import PixelDetector


@pytest.fixture
def archive(tmp_path):
    rng = np.random.default_rng(0)
    keys, rows = [], []
    for i in range(300):
        for v in ("raw", "jpeg95") if i % 3 == 0 else ("raw",):
            keys.append(f"benign|img_{i:04d}.png|{v}")
            rows.append(rng.normal(size=len(FEATURE_NAMES)))
    for a in range(4):
        for v in ("raw", "jpeg95", "jpeg85"):
            keys.append(f"attack|atk{a}|{v}")
            rows.append(rng.normal(size=len(FEATURE_NAMES)) + 4)
    path = tmp_path / "f.npz"
    np.savez(path, X=np.array(rows, np.float32), keys=np.array(keys))
    return path


def test_split_is_by_file_and_deterministic(archive) -> None:
    arc = load_archive(archive)
    tr, cal, te = split_benign(arc)
    tr2, _, _ = split_benign(arc)
    np.testing.assert_array_equal(tr, tr2)
    sets = [set(arc.name[m]) for m in (tr, cal, te)]
    assert not (sets[0] & sets[1]) and not (sets[1] & sets[2]) and not (sets[0] & sets[2])
    assert [len(s) for s in sets] == [100, 100, 100]


def test_fit_pixel_produces_loadable_model(archive) -> None:
    model = fit_pixel(archive, resize=448)
    json.dumps(model)  # serializable
    det = PixelDetector(model)
    arc = load_archive(archive)
    _, cal, _ = split_benign(arc)
    s = det.score_features(arc.X[cal])
    assert det.threshold(0.01) == pytest.approx(float(np.quantile(s, 0.99)), rel=1e-6)
    assert model["calibration"]["n_attack_images"] == 4


def test_loao_shape(archive) -> None:
    ev = evaluate_pixel_loao(archive, fprs=(0.01,))
    assert set(ev["tpr"]["0.01"]) == {"atk0", "atk1", "atk2", "atk3"}
    assert ev["tpr"]["0.01"]["atk0"]["raw"] == 1.0
