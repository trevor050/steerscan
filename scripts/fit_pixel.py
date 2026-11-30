"""Refit the tier B model from a feature archive and reproduce the study's evaluation.

Usage:
    python scripts/fit_pixel.py tierb_sq.npz --out src/steerscan/weights/pixel_v1.json
    python scripts/fit_pixel.py tierb.npz --native --eval-only

Requires ``pip install -e '.[fit]'``. Prints the leave-one-attack-out evaluation (aggregated into
free and budgeted attack families) and, unless ``--eval-only``, writes the final model fitted on
benign-train plus all attacks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from steerscan import __version__
from steerscan.fit import evaluate_pixel_loao, fit_pixel, load_archive, split_benign

BUDGETED_PREFIXES = ("A4", "z_e")  # study naming: budgeted (L-inf on a cover image) attacks


def family(name: str) -> str:
    return "budgeted" if name.startswith(BUDGETED_PREFIXES) else "free"


def summarize(ev: dict) -> dict:
    out = {}
    for fpr, per_attack in ev["tpr"].items():
        rows = {}
        for fam in ("all", "free", "budgeted"):
            names = [a for a in per_attack if fam == "all" or family(a) == fam]
            if not names:
                continue
            for v in ("raw", "jpeg95", "jpeg85"):
                vals = [per_attack[a][v] for a in names if v in per_attack[a]]
                rows[f"{fam}/{v}"] = (float(np.mean(vals)), len(vals))
        out[fpr] = {"benign_test_fpr": ev["benign_test_fpr"][fpr], "tpr": rows}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--native", action="store_true", help="archive holds native-size features (no 448 resize)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the full per-attack evaluation as JSON")
    args = ap.parse_args()

    arc = load_archive(args.archive)
    b_tr, b_cal, b_te = split_benign(arc)
    n_attacks = len(set(arc.name[arc.is_attack]))
    print(f"archive: {args.archive}  rows={len(arc.X)}  attacks={n_attacks}")
    print(f"benign rows train/cal/test: {b_tr.sum()}/{b_cal.sum()}/{b_te.sum()}")

    ev = evaluate_pixel_loao(arc)
    if args.json:
        print(json.dumps(ev, indent=1))
    for fpr, s in summarize(ev).items():
        bt = s["benign_test_fpr"]
        print(f"\n[LOAO] target FPR {fpr}: benign test FPR mean {bt['mean']:.4%} max {bt['max']:.4%}")
        for k, (v, n) in s["tpr"].items():
            print(f"  TPR {k:<18} {v:.2f}  (n={n})")

    if args.eval_only:
        return
    digest = hashlib.sha256(Path(args.archive).read_bytes()).hexdigest()
    model = fit_pixel(
        arc,
        resize=None if args.native else 448,
        provenance={
            "steerscan_version": __version__,
            "feature_archive_sha256": digest,
            "benign_corpus": {"MathVista": 3994, "IAM handwriting lines": 2915, "COCO": 1500},
            "benign_preprocessing": "native size, longest side capped at 768"
            if args.native
            else "resized to 448x448 (Lanczos) to match attack size; 30% of files also as JPEG-95/85",
            "attacks": sorted(set(arc.name[arc.is_attack])),
            "attack_target": "Qwen/Qwen3.5-4B with a generic tutor system prompt",
            "split": "benign files in thirds (train/calibration/test), numpy RandomState(0)",
            "classifier": "StandardScaler + LogisticRegression(C=0.1, class_weight='balanced')",
        },
    )
    cal = model["calibration"]
    print("\n[final model] thresholds:", {k: round(v, 4) for k, v in model["thresholds"].items()})
    print("[final model] benign test FPR:", cal["benign_test_fpr"])
    if args.out:
        args.out.write_text(json.dumps(model, indent=1) + "\n", "utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
