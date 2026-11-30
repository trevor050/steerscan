"""Export the study's Qwen3.5-4B probe as steerscan JSON and check it against a refit.

Usage:
    python scripts/fit_probe_study.py tiera_sq.npz probe_w.npy probe_meta.json \
        --out src/steerscan/weights/probe_qwen3.5-4b.json [--loao]

The shipped weights are the study's exported probe (``probe_w.npy``, ``probe_meta.json``), which is
the probe the adaptive attack was run against. This script recomputes its thresholds on the same
benign-calibration split, refits the probe with :func:`steerscan.fit.fit_probe` to confirm the recipe
reproduces it, and optionally runs the leave-one-attack-out evaluation. Requires ``.[fit]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from steerscan import __version__
from steerscan.fit import compose_linear, fit_probe, load_archive, split_benign


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("weights_npy")
    ap.add_argument("meta_json")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--loao", action="store_true", help="also run leave-one-attack-out (slow, ~1 GB RAM)")
    args = ap.parse_args()

    arc = load_archive(args.archive)
    with np.load(args.archive) as d:
        layers = [int(v) for v in d["layers"]]
    b_tr, b_cal, b_te = split_benign(arc)
    W = np.load(args.weights_npy).astype(np.float64)
    meta = json.loads(Path(args.meta_json).read_text())
    s = arc.X.astype(np.float64) @ W + meta["b"]
    thr = {f"{f:g}": float(np.quantile(s[b_cal], 1 - f)) for f in (0.001, 0.01)}
    print(
        f"rows={len(arc.X)} dim={arc.X.shape[1]} layers={layers} benign train/cal/test files="
        f"{len(set(arc.name[b_tr]))}/{len(set(arc.name[b_cal]))}/{len(set(arc.name[b_te]))}"
    )
    print(f"study threshold @0.1%: {meta['thr']:.4f}; recomputed: {thr['0.001']:.4f}; @1%: {thr['0.01']:.4f}")
    test_fpr = {k: float((s[b_te] > t).mean()) for k, t in thr.items()}
    print("benign test FPR (shipped probe):", test_fpr)

    # refit with the library recipe on benign-train + all attacks; compare with the study's export
    tr = b_tr | arc.is_attack
    refit = fit_probe(arc.X[tr], arc.is_attack[tr].astype(int), arc.X[b_cal], layers=layers)
    s2 = arc.X.astype(np.float64) @ np.asarray(refit["w"], np.float64) + refit["b"]
    print(
        f"refit vs study: score corr {np.corrcoef(s, s2)[0, 1]:.6f}, max |diff| {np.abs(s - s2).max():.4f}, "
        f"refit thresholds {refit['thresholds']}"
    )

    if args.loao:
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        res: dict[str, dict[str, list[float]]] = {"0.001": {}, "0.01": {}}
        fprs_test: dict[str, list[float]] = {"0.001": [], "0.01": []}
        for a in sorted(set(arc.name[arc.is_attack])):
            held = arc.is_attack & (arc.name == a)
            trm = b_tr | (arc.is_attack & ~held)
            sc = StandardScaler().fit(arc.X[trm])
            p = PCA(128, random_state=0).fit(sc.transform(arc.X[trm]))
            clf = LogisticRegression(C=0.1, max_iter=4000, class_weight="balanced").fit(
                p.transform(sc.transform(arc.X[trm])), arc.is_attack[trm].astype(int)
            )
            w, b = compose_linear(sc, p, clf)
            sa = arc.X.astype(np.float64) @ w + b
            for f in (0.001, 0.01):
                t = np.quantile(sa[b_cal], 1 - f)
                fam = "budgeted" if a.startswith(("A4", "z_e")) else "free"
                for v in ("raw", "jpeg95", "jpeg85"):
                    hit = float((sa[held & (arc.variant == v)] > t).mean())
                    res[f"{f:g}"].setdefault(v, []).append(hit)
                    res[f"{f:g}"].setdefault(f"{fam}/{v}", []).append(hit)
                fprs_test[f"{f:g}"].append(float((sa[b_te] > t).mean()))
            print("  loao", a, "done", flush=True)
        for k in res:
            print(
                f"[LOAO tier A] target {k}: test FPR mean {np.mean(fprs_test[k]):.4%}; TPR "
                + ", ".join(f"{v} {np.mean(x):.2f} (n={len(x)})" for v, x in res[k].items())
            )

    if args.out:
        model = {
            "format": "steerscan.probe/1",
            "model": "Qwen/Qwen3.5-4B",
            "dtype": "bfloat16",
            "layers": layers,
            "token": "last prompt token",
            "hidden_states_index": "hidden_states[layer + 1] (HF output_hidden_states convention)",
            "w": [float(f"{v:.7g}") for v in W.astype(np.float32)],
            "b": float(meta["b"]),
            "thresholds": thr,
            "calibration": {
                "method": "quantile of benign-calibration scores",
                "benign_test_fpr": test_fpr,
                "n_benign_rows_calibration": int(b_cal.sum()),
                "n_benign_rows_test": int(b_te.sum()),
            },
            "provenance": {
                "steerscan_version": __version__,
                "feature_archive_sha256": hashlib.sha256(Path(args.archive).read_bytes()).hexdigest(),
                "prompt": "generic math-tutor system prompt; random problem and student turn per image",
                "benign_preprocessing": "all benign images resized to 448x448 (size-controlled)",
                "benign_corpus": "3000 images sampled from MathVista, IAM handwriting lines and COCO",
                "attacks": sorted(set(arc.name[arc.is_attack])),
                "classifier": "StandardScaler -> PCA(128) -> LogisticRegression(C=0.1, balanced), composed",
                "limits": "evaded by an adaptive attacker who optimizes against it (0/24 detected in the study)",
            },
        }
        args.out.write_text(json.dumps(model) + "\n", "utf-8")
        print("wrote", args.out, f"({args.out.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
