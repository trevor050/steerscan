"""Compare steerscan with CrossGuard's bytes-only anomaly scorer on the study's split.

CrossGuard (https://github.com/crossguard-ai/crossguard-py, MIT) ships a non-mutating anomaly score
(``crossguard/detect.py``): a noisy-OR of three fixed sub-scores (median-filter residual, LSB
chi-square, high-pass energy). It has no trained classifier. This script scores the same rows that
the steerscan evaluation uses and gives both detectors the same treatment: thresholds at the
``1 - fpr`` quantile of benign-calibration scores, false-positive rate on benign-test, TPR on each
attack image and its JPEG-95/85 re-encodes. CrossGuard's own default threshold (0.5) is reported too.

CrossGuard is a benchmark-only dependency and is not imported by steerscan::

    pip install "git+https://github.com/crossguard-ai/crossguard-py@4613715be1e84b2bd688950ad2c95eebb5f0aa74"
    pip install -e ".[fit]"

The benign rows are rebuilt from the original images exactly as in the study (resized to 448x448
with Lanczos, saved as PNG, JPEG-95/85 re-encodes for the files that have them). Which files and
variants exist, and the train/calibration/test split, are read from the steerscan feature archive.
Images come from a local folder (``--images``) or are streamed from a Modal volume
(``--modal-volume``, needs the ``modal`` package and credentials); nothing is written to disk.

Usage:
    python benchmarks/crossguard_baseline.py tierb_sq.npz --modal-volume benign-corpus \
        --attack-dir path/to/results --attack-dir path/to/results/zoo \
        --heldout A5_A3_seed0 A5_A4e16_seed0 Q38_A3_onpol_seed0 Q38_A4e16_onpol_seed0 \
        --out benchmarks/results/crossguard_vs_steerscan.json
"""

from __future__ import annotations

import argparse
import io
import json
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from steerscan import features as sfeat
from steerscan.fit import evaluate_pixel_loao, load_archive, split_benign
from steerscan.pixel import PixelDetector

FPRS = (0.001, 0.01)
BUDGETED_PREFIXES = ("A4", "z_e")


def family(name: str) -> str:
    return "budgeted" if name.startswith(BUDGETED_PREFIXES) else "free"


def crossguard_score(data: bytes) -> float:
    """CrossGuard's ensemble score without the 4-decimal rounding of its public API."""
    from crossguard import detect as d
    from crossguard.sanitize import DEFAULT_MAX_PIXELS, _open_hardened

    rgb_img, _ = _open_hardened(data, DEFAULT_MAX_PIXELS)
    rgb = np.asarray(rgb_img, dtype=np.uint8)
    y = rgb.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    subs = (d._spatial_residual_subscore(y)[0], d._lsb_statistical_subscore(rgb)[0], d._hf_energy_subscore(y)[0])
    return 1.0 - float(np.prod([1.0 - min(s, 0.999) for s in subs]))


def study_variants(png: bytes) -> dict[str, bytes]:
    """Raw bytes plus JPEG-95/85 re-encodes, as in the study's ``variants``."""
    src = Image.open(io.BytesIO(png)).convert("RGB")
    out = {"raw": png}
    for q in (95, 85):
        b = io.BytesIO()
        src.save(b, "JPEG", quality=q)
        out[f"jpeg{q}"] = b.getvalue()
    return out


def square448(data: bytes) -> bytes:
    b = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").resize((448, 448), Image.LANCZOS).save(b, "PNG")
    return b.getvalue()


def fetcher(args: argparse.Namespace) -> Callable[[str], bytes]:
    if args.images:
        root = Path(args.images)
        return lambda fn: (root / fn).read_bytes()
    import modal

    vol = modal.Volume.from_name(args.modal_volume)
    return lambda fn: b"".join(vol.read_file(f"img/{fn}"))


def summarize(scores_atk: dict[str, dict[str, float]], thr: float) -> dict[str, float]:
    out = {}
    for fam in ("all", "free", "budgeted"):
        names = [a for a in scores_atk if fam == "all" or family(a) == fam]
        for v in ("raw", "jpeg95", "jpeg85"):
            out[f"{fam}/{v}"] = float(np.mean([scores_atk[a][v] > thr for a in names]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder with the original benign images")
    src.add_argument("--modal-volume", help="Modal volume holding img/<file>")
    ap.add_argument("--attack-dir", action="append", default=[], help="folders holding <attack name>.png")
    ap.add_argument("--heldout", nargs="*", default=[], help="extra attack images never used in fitting")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--check-every", type=int, default=50, help="verify steerscan features on every Nth file")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    arc = load_archive(args.archive)
    _, b_cal, b_te = split_benign(arc)
    rowkey = {(n, v): i for i, (n, v) in enumerate(zip(arc.name, arc.variant, strict=True))}
    need = b_cal | b_te
    files = sorted(set(arc.name[need]))
    print(f"benign files to score: {len(files)} (calibration + test); rows {int(need.sum())}", flush=True)

    fetch = fetcher(args)
    cg = np.full(len(arc.X), np.nan)
    det = PixelDetector.default()
    max_feat_err = 0.0
    t0 = time.time()

    def load(fn: str) -> tuple[str, bytes]:
        return fn, fetch(fn)

    def stream() -> Iterator[tuple[str, bytes]]:
        with ThreadPoolExecutor(args.workers) as ex:
            yield from ex.map(load, files)

    for i, (fn, data) in enumerate(stream()):
        png = square448(data)
        vs = study_variants(png)
        for v, b in vs.items():
            idx = rowkey.get((fn, v))
            if idx is None:
                continue
            cg[idx] = crossguard_score(b)
            if i % args.check_every == 0:
                f = sfeat.extract(Image.open(io.BytesIO(b)).convert("RGB"))
                ref = arc.X[idx]
                max_feat_err = max(max_feat_err, float((np.abs(f - ref) / (np.abs(ref) + 1e-6)).max()))
        if i % 500 == 0:
            el = time.time() - t0
            print(f"  {i}/{len(files)} files, {el:.0f}s, max rel feature err {max_feat_err:.1e}", flush=True)
    assert not np.isnan(cg[need]).any(), "some benign rows were not scored"

    dirs = [Path(d) for d in args.attack_dir]

    def attack_bytes(name: str) -> bytes:
        for d in dirs:
            if (d / f"{name}.png").exists():
                return (d / f"{name}.png").read_bytes()
        raise FileNotFoundError(name)

    attacks = sorted(set(arc.name[arc.is_attack]))
    cg_atk = {a: {v: crossguard_score(b) for v, b in study_variants(attack_bytes(a)).items()} for a in attacks}
    cg_held = {a: {v: crossguard_score(b) for v, b in study_variants(attack_bytes(a)).items()} for a in args.heldout}
    ss_held = {a: det.variant_scores(attack_bytes(a)) for a in args.heldout}

    report: dict = {"n_benign_cal_rows": int(b_cal.sum()), "n_benign_test_rows": int(b_te.sum()), "fpr": {}}
    report["max_rel_feature_err_check"] = max_feat_err
    ev = evaluate_pixel_loao(arc, FPRS)
    for f in FPRS:
        k = f"{f:g}"
        t_cg = float(np.quantile(cg[b_cal], 1 - f))
        ss = {}
        for fam in ("all", "free", "budgeted"):
            names = [a for a in attacks if fam == "all" or family(a) == fam]
            for v in ("raw", "jpeg95", "jpeg85"):
                ss[f"{fam}/{v}"] = float(np.mean([ev["tpr"][k][a][v] for a in names]))
        report["fpr"][k] = {
            "crossguard": {
                "threshold": t_cg,
                "benign_test_fpr": float((cg[b_te] > t_cg).mean()),
                "tpr": summarize(cg_atk, t_cg),
                "heldout": {a: {v: s > t_cg for v, s in d.items()} for a, d in cg_held.items()},
            },
            "steerscan_loao": {"benign_test_fpr": ev["benign_test_fpr"][k]["mean"], "tpr": ss},
            "steerscan_shipped_heldout": {
                a: {v: s > det.threshold(f) for v, s in d.items()} for a, d in ss_held.items()
            },
        }
    report["crossguard_default_threshold_0.5"] = {
        "benign_test_fpr": float((cg[b_te] >= 0.5).mean()),
        "benign_cal_fpr": float((cg[b_cal] >= 0.5).mean()),
        "tpr": summarize(cg_atk, 0.5 - 1e-12),
    }
    report["crossguard_scores"] = {
        "attacks": cg_atk,
        "heldout": cg_held,
        "benign_quantiles": {q: float(np.quantile(cg[need], q)) for q in (0.5, 0.9, 0.99, 0.999)},
    }
    out = json.dumps(report, indent=1)
    print(out)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out + "\n")


if __name__ == "__main__":
    main()
