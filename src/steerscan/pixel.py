"""Tier B: bytes-only, CPU detector for optimized steering images.

Scores are logistic-regression logits over the 34 pixel-statistics features in
:mod:`steerscan.features`. Higher means more attack-like. An image is flagged when its score is
strictly greater than the threshold for the chosen false-positive rate.

The detector reads the image and works on private copies. The image you pass in, and the bytes
you forward to the model, are never modified.
"""

from __future__ import annotations

import copy
import datetime as _dt
import io
import json
import os
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image

from . import features as _features

__all__ = [
    "ImageInput",
    "PixelDetector",
    "Result",
    "default_detector",
    "load_image",
    "recalibrate",
    "scan",
    "score",
]

ImageInput = Union[str, os.PathLike, bytes, bytearray, memoryview, Image.Image]

DEFAULT_WEIGHTS = "pixel_v1.json"


def load_image(image: ImageInput) -> Image.Image:
    """Open ``image`` (path, encoded bytes, or PIL image) as a decoded PIL image.

    PIL images are returned as-is; callers that transform the result must copy first
    (:func:`steerscan.features.preprocess` always does).
    """
    if isinstance(image, Image.Image):
        return image
    if isinstance(image, (bytes, bytearray, memoryview)):
        im = Image.open(io.BytesIO(bytes(image)))
        im.load()
        return im
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as im:
            im.load()
            return im.copy()
    raise TypeError(f"unsupported image input: {type(image).__name__}")


@dataclass(frozen=True)
class Result:
    """Outcome of :meth:`PixelDetector.scan`."""

    score: float
    threshold: float
    flagged: bool
    fpr: float
    variant_scores: dict[str, float] | None = field(default=None)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PixelDetector:
    """A fitted tier B model: standardization, logistic regression and calibrated thresholds."""

    def __init__(self, model: Mapping[str, Any]):
        if model.get("format") != "steerscan.pixel/1":
            raise ValueError(f"not a steerscan pixel model (format={model.get('format')!r})")
        names = tuple(model["features"])
        if names != _features.FEATURE_NAMES:
            raise ValueError("model feature list does not match this version of steerscan")
        self.model: dict[str, Any] = copy.deepcopy(dict(model))
        self._mean = np.asarray(model["scaler"]["mean"], np.float64)
        self._scale = np.asarray(model["scaler"]["scale"], np.float64)
        self._coef = np.asarray(model["logistic"]["coef"], np.float64)
        self._intercept = float(model["logistic"]["intercept"])
        pre = model.get("preprocess", {})
        self.resize: int | None = pre.get("resize")
        self.max_side: int = int(pre.get("max_side", _features.MAX_SIDE))

    # construction / serialization -------------------------------------------------------------
    @classmethod
    def default(cls) -> PixelDetector:
        """The shipped model (fitted on the study's size-controlled corpus)."""
        text = resources.files("steerscan.weights").joinpath(DEFAULT_WEIGHTS).read_text("utf-8")
        return cls(json.loads(text))

    @classmethod
    def from_file(cls, path: str | os.PathLike) -> PixelDetector:
        return cls(json.loads(Path(path).read_text("utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.model)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.model, indent=1) + "\n", "utf-8")

    # thresholds ---------------------------------------------------------------------------------
    @property
    def thresholds(self) -> dict[float, float]:
        return {float(k): float(v) for k, v in self.model["thresholds"].items()}

    def threshold(self, fpr: float) -> float:
        for k, v in self.thresholds.items():
            if np.isclose(k, fpr, rtol=1e-9, atol=0):
                return v
        avail = ", ".join(f"{k:g}" for k in sorted(self.thresholds))
        raise KeyError(f"no threshold calibrated for fpr={fpr:g}; available: {avail}")

    # scoring ------------------------------------------------------------------------------------
    def features(self, image: ImageInput) -> np.ndarray:
        """Feature vector of a private, preprocessed copy of ``image``."""
        im = _features.preprocess(load_image(image), resize=self.resize, max_side=self.max_side)
        return _features.extract(im)

    def score_features(self, X: np.ndarray) -> np.ndarray:
        """Scores for a feature matrix (rows x 34) or a single feature vector."""
        X = np.nan_to_num(np.asarray(X, np.float64))
        return ((X - self._mean) / self._scale) @ self._coef + self._intercept

    def score(self, image: ImageInput) -> float:
        """Attack score of ``image``. Higher is more attack-like."""
        return float(self.score_features(self.features(image)))

    def variant_scores(self, image: ImageInput) -> dict[str, float]:
        """Scores of the image and of JPEG-95 / JPEG-85 re-encodes of a private copy."""
        im = _features.preprocess(load_image(image), resize=self.resize, max_side=self.max_side)
        return {v: float(self.score_features(_features.extract(c))) for v, c in _features.variants(im).items()}

    def scan(self, image: ImageInput, fpr: float = 0.001, variants: bool = False) -> Result:
        """Score ``image`` and compare with the threshold for ``fpr``.

        The decision uses the score of the image as given. With ``variants=True`` the scores of
        JPEG re-encodes are reported as well (informational: they are not part of the decision,
        and the thresholds were not calibrated for a max-over-variants rule).
        """
        thr = self.threshold(fpr)
        if variants:
            vs = self.variant_scores(image)
            s = vs["raw"]
        else:
            vs = None
            s = self.score(image)
        return Result(score=s, threshold=thr, flagged=bool(s > thr), fpr=float(fpr), variant_scores=vs)

    # recalibration ------------------------------------------------------------------------------
    def recalibrate(
        self,
        images: Iterable[ImageInput],
        fprs: Sequence[float] = (0.001, 0.01),
        source: str = "",
    ) -> PixelDetector:
        """Return a copy with thresholds set from your own clean images.

        Thresholds are the ``1 - fpr`` quantiles of the scores of ``images``, which should be a
        representative sample of clean uploads from your own traffic that were not used for
        anything else. The weights are unchanged. A threshold at false-positive rate ``fpr`` is
        only meaningful with well over ``1 / fpr`` images; a warning is issued otherwise.
        """
        scores = np.array([self.score(im) for im in images], np.float64)
        if scores.size == 0:
            raise ValueError("no images to calibrate on")
        model = self.to_dict()
        model["thresholds"] = {f"{f:g}": float(np.quantile(scores, 1 - f)) for f in fprs}
        notes = []
        for f in fprs:
            if scores.size < 10 / f:
                notes.append(
                    f"fpr={f:g}: {scores.size} images; at least {int(10 / f)} are recommended for a stable threshold"
                )
        if notes:
            warnings.warn("; ".join(notes), stacklevel=2)
        model["calibration"] = {
            "method": "quantile of deployer clean-image scores",
            "n_images": int(scores.size),
            "source": source,
            "date": _dt.date.today().isoformat(),
            "score_quantiles": {
                q: float(np.quantile(scores, float(q))) for q in ("0.5", "0.9", "0.99", "0.999")
            },
            "warnings": notes,
            "previous": self.model.get("calibration", {}),
        }
        return PixelDetector(model)


_default: PixelDetector | None = None


def default_detector() -> PixelDetector:
    """The shipped detector, loaded once and cached."""
    global _default
    if _default is None:
        _default = PixelDetector.default()
    return _default


def score(image: ImageInput) -> float:
    """Attack score of ``image`` under the shipped model. Higher is more attack-like."""
    return default_detector().score(image)


def scan(image: ImageInput, fpr: float = 0.001, variants: bool = False) -> Result:
    """Score ``image`` under the shipped model and flag it at the given false-positive rate."""
    return default_detector().scan(image, fpr=fpr, variants=variants)


def recalibrate(
    images: Iterable[ImageInput],
    fprs: Sequence[float] = (0.001, 0.01),
    detector: PixelDetector | None = None,
    source: str = "",
) -> PixelDetector:
    """Thresholds from your own clean images; see :meth:`PixelDetector.recalibrate`."""
    return (detector or default_detector()).recalibrate(images, fprs=fprs, source=source)
