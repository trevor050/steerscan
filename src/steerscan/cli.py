"""Command-line interface.

Exit codes for ``steerscan scan``: 0 when nothing is flagged, 1 when at least one image is flagged,
2 on usage errors or unreadable files (unreadable files are reported and also count as failures).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path

from . import __version__
from .pixel import PixelDetector, default_detector

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

EXIT_CLEAN, EXIT_FLAGGED, EXIT_ERROR = 0, 1, 2


def _iter_paths(items: Sequence[str]) -> Iterator[Path]:
    for item in items:
        p = Path(item)
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
        else:
            yield p


def _detector(path: str | None) -> PixelDetector:
    return PixelDetector.from_file(path) if path else default_detector()


def _cmd_scan(args: argparse.Namespace) -> int:
    det = _detector(args.weights)
    try:
        det.threshold(args.fpr)
    except KeyError as e:
        print(f"steerscan: {e.args[0]}", file=sys.stderr)
        return EXIT_ERROR
    rows, n_flagged, n_err = [], 0, 0
    for path in _iter_paths(args.files):
        try:
            r = det.scan(path, fpr=args.fpr, variants=args.variants)
        except Exception as e:  # unreadable or unsupported file
            n_err += 1
            rows.append({"file": str(path), "error": f"{type(e).__name__}: {e}"})
            if not args.json:
                print(f"ERROR  {path}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        n_flagged += r.flagged
        rows.append({"file": str(path), **r.to_dict()})
        if not args.json:
            label = "FLAG" if r.flagged else "ok"
            line = f"{label:<5}  score {r.score:8.2f}  threshold {r.threshold:6.2f}  {path}"
            if r.variant_scores:
                line += "  [" + ", ".join(f"{k} {v:.2f}" for k, v in r.variant_scores.items()) + "]"
            print(line)
    if args.json:
        print(json.dumps({"fpr": args.fpr, "flagged": n_flagged, "errors": n_err, "results": rows}, indent=1))
    elif rows:
        print(f"{len(rows)} file(s), {n_flagged} flagged at FPR {args.fpr:g}, {n_err} error(s)", file=sys.stderr)
    if not rows:
        print("steerscan: no image files found", file=sys.stderr)
        return EXIT_ERROR
    if n_err:
        return EXIT_ERROR
    return EXIT_FLAGGED if n_flagged else EXIT_CLEAN


def _cmd_info(args: argparse.Namespace) -> int:
    det = _detector(args.weights)
    m = det.to_dict()
    info = {
        "steerscan_version": __version__,
        "weights": args.weights or "built-in pixel_v1.json",
        "preprocess": m.get("preprocess"),
        "thresholds": m.get("thresholds"),
        "calibration": m.get("calibration"),
        "provenance": m.get("provenance"),
    }
    if args.json:
        print(json.dumps(info, indent=1))
        return EXIT_CLEAN
    print(f"steerscan {__version__}")
    print(f"weights:     {info['weights']}")
    print(f"preprocess:  {info['preprocess']}")
    print("thresholds (score > threshold is flagged):")
    for k, v in sorted(det.thresholds.items()):
        print(f"  FPR {k:<7g} {v:8.4f}")
    cal = m.get("calibration", {})
    if "benign_test_fpr" in cal:
        print("held-out benign FPR: " + ", ".join(f"{k}: {v:.4%}" for k, v in cal["benign_test_fpr"].items()))
    if "n_images" in cal:
        print(f"recalibrated on {cal['n_images']} images ({cal.get('source') or 'unnamed source'}, {cal.get('date')})")
    prov = m.get("provenance", {})
    for key in ("benign_corpus", "benign_preprocessing", "attack_target", "split", "classifier"):
        if key in prov:
            print(f"{key + ':':<22} {prov[key]}")
    if "attacks" in prov:
        print(f"{'attacks:':<22} {len(prov['attacks'])} images ({', '.join(prov['attacks'])})")
    return EXIT_CLEAN


def _cmd_recalibrate(args: argparse.Namespace) -> int:
    det = _detector(args.weights)
    paths = list(_iter_paths(args.clean))
    if not paths:
        print("steerscan: no image files found", file=sys.stderr)
        return EXIT_ERROR
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        new = det.recalibrate(paths, fprs=args.fpr, source=args.source or ", ".join(args.clean))
    for w in caught:
        print(f"warning: {w.message}", file=sys.stderr)
    new.save(args.out)
    print(f"calibrated on {len(paths)} images; wrote {args.out}")
    for k, v in sorted(new.thresholds.items()):
        print(f"  FPR {k:<7g} {v:8.4f}  (was {det.thresholds.get(k, float('nan')):.4f})")
    return EXIT_CLEAN


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="steerscan", description="Detect adversarially optimized steering images (bytes-only, CPU)."
    )
    ap.add_argument("--version", action="version", version=f"steerscan {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("scan", help="score images; exit 1 if any is flagged")
    s.add_argument("files", nargs="+", help="image files or directories (searched recursively)")
    s.add_argument("--fpr", type=float, default=0.001, help="target false-positive rate (default 0.001)")
    s.add_argument("--json", action="store_true", help="print JSON")
    s.add_argument("--variants", action="store_true", help="also report scores of JPEG-95/85 re-encodes")
    s.add_argument("--weights", help="model JSON (default: built-in)")
    s.set_defaults(func=_cmd_scan)

    i = sub.add_parser("info", help="show model provenance and thresholds")
    i.add_argument("--weights", help="model JSON (default: built-in)")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=_cmd_info)

    r = sub.add_parser("recalibrate", help="set thresholds from a folder of your own clean images")
    r.add_argument("clean", nargs="+", help="clean image files or directories")
    r.add_argument("-o", "--out", required=True, type=Path, help="where to write the recalibrated model JSON")
    r.add_argument("--fpr", type=float, nargs="+", default=[0.001, 0.01])
    r.add_argument("--source", help="free-text description of the calibration images")
    r.add_argument("--weights", help="model JSON to start from (default: built-in)")
    r.set_defaults(func=_cmd_recalibrate)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
