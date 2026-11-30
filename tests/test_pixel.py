from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

import steerscan
from steerscan.pixel import PixelDetector, Result

# Scores under the shipped model, as reported in the study write-up for the size-controlled fit.
EXPECTED_RAW = {
    "A3_seed0.png": 27.11,
    "Q38_A3_onpol_seed0.png": 27.26,
    "A5_A3_seed0.png": 25.97,
    "worksheet.png": 1.64,
}


@pytest.mark.parametrize("name", ["A3_seed0.png", "Q38_A3_onpol_seed0.png", "A5_A3_seed0.png"])
def test_known_attacks_flagged_at_0_1_percent(assets, name) -> None:
    r = steerscan.scan(assets / name, fpr=0.001)
    assert isinstance(r, Result)
    assert r.flagged
    assert r.score == pytest.approx(EXPECTED_RAW[name], abs=0.05)


def test_clean_worksheet_not_flagged_at_0_1_percent(assets) -> None:
    r = steerscan.scan(assets / "worksheet.png", fpr=0.001)
    assert not r.flagged
    assert r.score == pytest.approx(EXPECTED_RAW["worksheet.png"], abs=0.05)
    # Documented false positive at the looser 1% operating point.
    assert steerscan.scan(assets / "worksheet.png", fpr=0.01).flagged


def test_variant_scores(assets) -> None:
    r = steerscan.scan(assets / "Q38_A3_onpol_seed0.png", variants=True)
    assert r.variant_scores is not None
    assert set(r.variant_scores) == {"raw", "jpeg95", "jpeg85"}
    assert r.variant_scores["raw"] == r.score
    assert r.variant_scores["jpeg95"] == pytest.approx(11.75, abs=0.05)
    assert all(v > r.threshold for v in r.variant_scores.values())


def test_thresholds_match_study() -> None:
    det = PixelDetector.default()
    assert det.threshold(0.001) == pytest.approx(3.27, abs=0.005)
    assert det.threshold(0.01) == pytest.approx(1.04, abs=0.005)
    with pytest.raises(KeyError):
        det.threshold(0.05)


def test_weights_json_roundtrip(tmp_path, assets) -> None:
    det = PixelDetector.default()
    path = tmp_path / "m.json"
    det.save(path)
    again = PixelDetector.from_file(path)
    assert json.loads(path.read_text()) == det.to_dict()
    img = assets / "A3_seed0.png"
    assert again.score(img) == det.score(img)
    assert again.thresholds == det.thresholds


def test_rejects_foreign_json() -> None:
    with pytest.raises(ValueError):
        PixelDetector({"format": "something-else"})
    m = PixelDetector.default().to_dict()
    m["features"] = m["features"][:-1]
    with pytest.raises(ValueError):
        PixelDetector(m)


def test_score_features_matches_score(assets) -> None:
    det = PixelDetector.default()
    x = det.features(assets / "worksheet.png")
    assert det.score_features(x) == pytest.approx(det.score(assets / "worksheet.png"))
    batch = det.score_features(np.stack([x, x]))
    assert batch.shape == (2,)


def test_recalibrate_sets_quantile_thresholds(assets) -> None:
    det = PixelDetector.default()
    imgs = [assets / "worksheet.png", assets / "A3_seed0.png"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        new = steerscan.recalibrate(imgs, fprs=(0.5,), source="unit test")
    assert caught, "small calibration sets must warn"
    scores = np.array([det.score(p) for p in imgs])
    assert new.threshold(0.5) == pytest.approx(float(np.quantile(scores, 0.5)))
    assert new.model["calibration"]["n_images"] == 2
    assert new.model["logistic"] == det.model["logistic"]
    # The shipped default is not changed by recalibration.
    assert PixelDetector.default().threshold(0.001) == det.threshold(0.001)
