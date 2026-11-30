from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from steerscan import features
from steerscan.pixel import PixelDetector


def test_feature_names() -> None:
    assert len(features.FEATURE_NAMES) == 34
    assert len(set(features.FEATURE_NAMES)) == 34


def test_extract_is_deterministic(assets) -> None:
    im = Image.open(assets / "worksheet.png").convert("RGB")
    a = features.extract(im)
    b = features.extract(im)
    assert a.dtype == np.float32 and a.shape == (34,)
    np.testing.assert_array_equal(a, b)


def test_input_types_agree(assets) -> None:
    det = PixelDetector.default()
    path = assets / "worksheet.png"
    raw = path.read_bytes()
    pil = Image.open(path)
    ref = det.features(path)
    np.testing.assert_array_equal(ref, det.features(str(path)))
    np.testing.assert_array_equal(ref, det.features(raw))
    np.testing.assert_array_equal(ref, det.features(bytearray(raw)))
    np.testing.assert_array_equal(ref, det.features(pil))


def test_matches_study_extractor(assets) -> None:
    """Features agree with the scipy-based research extractor to float32 precision."""
    gold = json.loads((assets / "A3_seed0_study_features.json").read_text())["features"]
    im = Image.open(assets / "A3_seed0.png")
    for variant, img in features.variants(im).items():
        np.testing.assert_allclose(features.extract(img), np.array(gold[variant], np.float32), rtol=2e-5, atol=1e-7)


def test_convolve_reflect_boundary() -> None:
    """Boundary rule is half-sample symmetric, like scipy.ndimage mode='reflect'."""
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    k = np.zeros((3, 3), np.float32)
    k[1, 0] = 1  # true convolution: out[r, c] = x[r, c + 1], so the image moves left by one column
    out = features._convolve(x, k)
    expected = np.concatenate([x[:, 1:], x[:, -1:]], axis=1)  # symmetric edge repeats the last column
    np.testing.assert_array_equal(out, expected)


def test_caller_image_is_not_modified(assets) -> None:
    im = Image.open(assets / "A3_seed0.png").convert("RGBA")
    before = im.tobytes()
    det = PixelDetector.default()
    det.scan(im, variants=True)
    assert im.mode == "RGBA"
    assert im.tobytes() == before


def test_preprocess_resize_and_cap() -> None:
    im = Image.new("RGB", (2000, 1000), (10, 20, 30))
    assert features.preprocess(im, resize=448).size == (448, 448)
    assert features.preprocess(im).size == (768, 384)
    assert im.size == (2000, 1000)


@pytest.mark.parametrize("mode", ["L", "P", "RGBA", "CMYK"])
def test_other_modes(mode) -> None:
    im = Image.new("RGB", (64, 48), (120, 30, 200)).convert(mode)
    buf = io.BytesIO()
    im.save(buf, "TIFF" if mode == "CMYK" else "PNG")
    s = PixelDetector.default().score(buf.getvalue())
    assert np.isfinite(s)
