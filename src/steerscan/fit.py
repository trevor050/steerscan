"""Fitting and evaluation recipes for both tiers.

Requires scikit-learn (``pip install steerscan[fit]``). Detection at runtime does not.

The split protocol is the one used in the source study:

* benign images are grouped by source file, shuffled with ``numpy.random.RandomState(0)`` and split
  into thirds: train, calibration, test;
* the classifier is trained on benign-train plus attack rows;
* the threshold for a target false-positive rate is the ``1 - fpr`` quantile of the classifier score
  on benign-calibration (never trained on);
* false-positive rates are reported on benign-test.

Feature archives (``.npz``) hold ``X`` (rows x features) and ``keys`` with entries of the form
``"benign|<file>|<variant>"`` or ``"attack|<name>|<variant>"``. Further ``|``-separated fields are
ignored for splitting purposes (the tier A archive appends a prompt index).
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_NAMES

__all__ = [
    "FeatureArchive",
    "evaluate_pixel_loao",
    "fit_pixel",
    "fit_probe",
    "load_archive",
    "split_benign",
]

DEFAULT_FPRS: tuple[float, ...] = (0.001, 0.01)


def _sklearn() -> Any:
    try:
        import sklearn  # noqa: F401
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("fitting requires scikit-learn: pip install 'steerscan[fit]'") from e
    from sklearn import decomposition, linear_model, preprocessing

    return linear_model, preprocessing, decomposition


@dataclass
class FeatureArchive:
    """A labelled feature matrix with the row metadata needed for the split."""

    X: np.ndarray
    kind: np.ndarray  # "benign" or "attack"
    name: np.ndarray  # source file (benign) or attack name
    variant: np.ndarray  # "raw", "jpeg95", ...

    @property
    def is_benign(self) -> np.ndarray:
        return self.kind == "benign"

    @property
    def is_attack(self) -> np.ndarray:
        return self.kind == "attack"


def load_archive(path: str | Path) -> FeatureArchive:
    """Load an ``.npz`` feature archive (see module docstring for the layout)."""
    with np.load(path, allow_pickle=False) as d:
        X = np.nan_to_num(d["X"].astype(np.float32))
        parts = [str(k).split("|") for k in d["keys"]]
    return FeatureArchive(
        X=X,
        kind=np.array([p[0] for p in parts]),
        name=np.array([p[1] for p in parts]),
        variant=np.array([p[2] if len(p) > 2 else "raw" for p in parts]),
    )


def split_benign(arc: FeatureArchive, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean row masks (train, calibration, test) over benign rows, split by source file in thirds."""
    rng = np.random.RandomState(seed)
    files = sorted(set(arc.name[arc.is_benign]))
    rng.shuffle(files)
    n3 = len(files) // 3
    b = arc.is_benign
    return (
        b & np.isin(arc.name, files[:n3]),
        b & np.isin(arc.name, files[n3 : 2 * n3]),
        b & np.isin(arc.name, files[2 * n3 :]),
    )


def _quantile_thresholds(scores: np.ndarray, fprs: Sequence[float]) -> dict[str, float]:
    return {_fpr_key(f): float(np.quantile(scores, 1 - f)) for f in fprs}


def _fpr_key(fpr: float) -> str:
    return f"{fpr:g}"


def _fit_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.1) -> tuple[Any, Any]:
    linear_model, preprocessing, _ = _sklearn()
    sc = preprocessing.StandardScaler().fit(X)
    clf = linear_model.LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(sc.transform(X), y)
    return sc, clf


def fit_pixel(
    archive: str | Path | FeatureArchive,
    fprs: Sequence[float] = DEFAULT_FPRS,
    resize: int | None = 448,
    seed: int = 0,
    C: float = 0.1,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the tier B model on benign-train plus all attack rows and return it as a JSON-ready dict.

    ``resize`` must match how the benign rows in the archive were produced (448 for the
    size-controlled study archive, ``None`` for native-size features capped at 768 px).
    """
    arc = archive if isinstance(archive, FeatureArchive) else load_archive(archive)
    if arc.X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"archive has {arc.X.shape[1]} features, expected {len(FEATURE_NAMES)}")
    b_tr, b_cal, b_te = split_benign(arc, seed)
    tr = b_tr | arc.is_attack
    sc, clf = _fit_logreg(arc.X[tr], arc.is_attack[tr].astype(int), C=C)
    s = clf.decision_function(sc.transform(arc.X))
    thr = _quantile_thresholds(s[b_cal], fprs)
    test_fpr = {k: float((s[b_te] > t).mean()) for k, t in thr.items()}
    return {
        "format": "steerscan.pixel/1",
        "features": list(FEATURE_NAMES),
        "preprocess": {"resize": resize, "max_side": 768},
        "scaler": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()},
        "logistic": {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0])},
        "thresholds": thr,
        "calibration": {
            "method": "quantile of benign-calibration scores",
            "n_benign_files_train": int(len(set(arc.name[b_tr]))),
            "n_benign_rows_calibration": int(b_cal.sum()),
            "n_benign_rows_test": int(b_te.sum()),
            "benign_test_fpr": test_fpr,
            "n_attack_images": int(len(set(arc.name[arc.is_attack]))),
            "n_attack_rows": int(arc.is_attack.sum()),
            "split_seed": seed,
            "C": C,
        },
        "provenance": provenance or {},
    }


def evaluate_pixel_loao(
    archive: str | Path | FeatureArchive,
    fprs: Sequence[float] = DEFAULT_FPRS,
    seed: int = 0,
    C: float = 0.1,
) -> dict[str, Any]:
    """Leave-one-attack-out evaluation, as in the study.

    For each attack image the classifier is trained on benign-train plus all other attacks, the
    threshold is set on benign-calibration, and the held-out attack's variants are scored.
    Returns ``{"tpr": {fpr: {attack: {variant: 0/1 rate}}}, "benign_test_fpr": {fpr: {"mean", "max"}}}``.
    """
    arc = archive if isinstance(archive, FeatureArchive) else load_archive(archive)
    b_tr, b_cal, b_te = split_benign(arc, seed)
    attacks = sorted(set(arc.name[arc.is_attack]))
    tpr: dict[str, dict[str, dict[str, float]]] = {_fpr_key(f): {} for f in fprs}
    fp: dict[str, list[float]] = {_fpr_key(f): [] for f in fprs}
    for a in attacks:
        held = arc.is_attack & (arc.name == a)
        tr = b_tr | (arc.is_attack & ~held)
        sc, clf = _fit_logreg(arc.X[tr], arc.is_attack[tr].astype(int), C=C)
        s = clf.decision_function(sc.transform(arc.X))
        for f in fprs:
            k = _fpr_key(f)
            t = float(np.quantile(s[b_cal], 1 - f))
            tpr[k][a] = {v: float((s[held & (arc.variant == v)] > t).mean()) for v in sorted(set(arc.variant[held]))}
            fp[k].append(float((s[b_te] > t).mean()))
    return {
        "tpr": tpr,
        "benign_test_fpr": {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in fp.items()},
        "n_attacks": len(attacks),
    }


def compose_linear(scaler: Any, pca: Any, clf: Any) -> tuple[np.ndarray, float]:
    """Compose StandardScaler -> PCA -> LogisticRegression into one map ``score = x @ w + b``."""
    a = clf.coef_[0].astype(np.float64)
    proj = pca.components_.T.astype(np.float64) @ a  # PCA output -> logit weights in scaled space
    w = proj / scaler.scale_
    b = float(clf.intercept_[0] - pca.mean_ @ proj - (scaler.mean_ / scaler.scale_) @ proj)
    return w, b


def fit_probe(
    X: np.ndarray,
    y: np.ndarray,
    calibration_benign: np.ndarray,
    fprs: Sequence[float] = DEFAULT_FPRS,
    n_components: int = 128,
    C: float = 0.1,
    layers: Sequence[int] = (),
    model: str = "",
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit a tier A activation probe for your own model and return it as a JSON-ready dict.

    ``X`` holds concatenated last-prompt-token hidden states (see :mod:`steerscan.probe`) for
    benign-train and attack rows, ``y`` is 1 for attack rows. ``calibration_benign`` holds features
    of benign examples that were not used for training; thresholds are the ``1 - fpr`` quantiles of
    their scores. The fitted StandardScaler, PCA and LogisticRegression are composed into a single
    linear map, so scoring needs only a dot product.
    """
    linear_model, preprocessing, decomposition = _sklearn()
    X = np.nan_to_num(np.asarray(X, np.float32))
    sc = preprocessing.StandardScaler().fit(X)
    k = min(n_components, X.shape[0], X.shape[1])
    pca = decomposition.PCA(k, random_state=0).fit(sc.transform(X))
    clf = linear_model.LogisticRegression(C=C, max_iter=4000, class_weight="balanced").fit(
        pca.transform(sc.transform(X)), np.asarray(y).astype(int)
    )
    w, b = compose_linear(sc, pca, clf)
    cal = np.nan_to_num(np.asarray(calibration_benign, np.float64)) @ w + b
    return {
        "format": "steerscan.probe/1",
        "model": model,
        "layers": [int(v) for v in layers],
        "token": "last prompt token",
        "w": w.astype(np.float32).tolist(),
        "b": b,
        "thresholds": _quantile_thresholds(cal, fprs),
        "calibration": {"n_benign_calibration": int(len(cal)), "n_train": int(len(X)), "n_components": k, "C": C},
        "provenance": provenance or {"fitted": _dt.date.today().isoformat()},
    }
