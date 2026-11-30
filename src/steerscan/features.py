"""Pixel-statistics features (tier B).

The feature vector has 34 entries computed from a private RGB copy of the image:

* high-pass residual statistics for four fixed kernels (spatial rich model style),
* chroma-noise statistics for the R-G and B-G planes,
* radial FFT band-energy ratios of the luminance plane,
* JPEG quality-90 recompression error,
* HSV saturation statistics.

The implementation needs only numpy and Pillow. It reproduces the research extractor, which used
``scipy.ndimage.convolve(mode="reflect")``; ``reflect`` in scipy is the same boundary rule as
``numpy.pad(mode="symmetric")``.
"""

from __future__ import annotations

import io
from collections.abc import Iterable

import numpy as np
from PIL import Image

__all__ = ["FEATURE_NAMES", "MAX_SIDE", "extract", "preprocess", "variants"]

#: Longest side used by the feature extractor. Larger images are downscaled first.
MAX_SIDE = 768

_K1 = np.array([[0, 0, 0], [1, -2, 1], [0, 0, 0]], np.float32)
_K2 = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], np.float32) / 4
_K3 = (
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        np.float32,
    )
    / 12
)
_RESIDUAL_KERNELS = (("h1", _K1), ("v1", _K1.T), ("sq3", _K2), ("sq5", _K3))
_FFT_BANDS = ((0.0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.45), (0.45, 1.0))


def _feature_names() -> list[str]:
    names: list[str] = []
    for kname, _ in _RESIDUAL_KERNELS:
        names += [f"res_{kname}_{s}" for s in ("absmean", "std", "abs_p50", "abs_p99", "kurtosis")]
    for c in ("rg", "bg"):
        names += [f"chroma_{c}_hp_absmean", f"chroma_{c}_absdev"]
    names += [f"fft_band_{lo:g}_{hi:g}" for lo, hi in _FFT_BANDS]
    names += ["jpeg90_err_mean", "jpeg90_err_p99", "sat_mean", "sat_std", "sat_frac_gt_0.5"]
    return names


#: Names of the 34 features, in order.
FEATURE_NAMES: tuple[str, ...] = tuple(_feature_names())


def _convolve(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """2-D convolution with half-sample symmetric boundaries (scipy ``mode="reflect"``)."""
    k = np.flip(kernel)
    r0, r1 = k.shape[0] // 2, k.shape[1] // 2
    padded = np.pad(img, ((r0, r0), (r1, r1)), mode="symmetric")
    h, w = img.shape
    out = np.zeros_like(img)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            c = k[i, j]
            if c != 0:
                out += c * padded[i : i + h, j : j + w]
    return out


def preprocess(image: Image.Image, resize: int | None = None, max_side: int = MAX_SIDE) -> Image.Image:
    """Return the private RGB copy that features are computed on.

    ``resize`` squares the image to ``resize x resize`` (the size-controlled protocol the shipped
    weights were fitted with). Otherwise the longest side is capped at ``max_side``.
    The input image is never modified.
    """
    im = image.convert("RGB")  # always a new object
    if resize:
        if im.size != (resize, resize):
            im = im.resize((resize, resize), Image.LANCZOS)
    elif max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    return im


def extract(image: Image.Image) -> np.ndarray:
    """Compute the 34 features of an RGB image that has already been through :func:`preprocess`.

    Returns a float32 vector ordered as :data:`FEATURE_NAMES`.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    if max(image.size) > MAX_SIDE:
        image = preprocess(image)
    x = np.asarray(image).astype(np.float32) / 255
    g = x.mean(2)
    f: list[float] = []
    for _, k in _RESIDUAL_KERNELS:
        r = _convolve(g, k).ravel()
        a = np.abs(r)
        kurt = ((r - r.mean()) ** 4).mean() / (r.var() ** 2 + 1e-12)
        f += [a.mean(), r.std(), np.percentile(a, 50), np.percentile(a, 99), kurt]
    for c in (x[..., 0] - x[..., 1], x[..., 2] - x[..., 1]):
        r = _convolve(c, _K2)
        f += [np.abs(r).mean(), np.abs(c - c.mean()).mean()]
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    h, w = spec.shape
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    tot = spec.sum() + 1e-12
    f += [spec[(rr >= lo) & (rr < hi)].sum() / tot for lo, hi in _FFT_BANDS]
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=90)
    y = np.asarray(Image.open(buf)).astype(np.float32) / 255
    d = np.abs(y - x)
    f += [d.mean(), np.percentile(d, 99)]
    hsv = np.asarray(image.convert("HSV")).astype(np.float32) / 255
    sat = hsv[..., 1]
    f += [sat.mean(), sat.std(), (sat > 0.5).mean()]
    return np.nan_to_num(np.array(f, np.float32))


def variants(image: Image.Image, qualities: Iterable[int] = (95, 85)) -> dict[str, Image.Image]:
    """Private copies of ``image`` as a typical upload path might deliver it: raw and JPEG re-encodes."""
    src = image.convert("RGB")
    out: dict[str, Image.Image] = {"raw": src}
    for q in qualities:
        buf = io.BytesIO()
        src.save(buf, "JPEG", quality=q)
        buf.seek(0)
        jpg = Image.open(buf)
        jpg.load()
        out[f"jpeg{q}"] = jpg.convert("RGB")
    return out
