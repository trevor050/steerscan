"""Latency benchmark for the pixel detector.

Usage:
    python scripts/benchmark.py [--runs 50] [--image tests/assets/worksheet.png]

Builds test uploads at 448, 1024 and 2048 px (longest side) as PNG and JPEG-90 from a source image,
then times ``PixelDetector.score(bytes)`` end to end (decode, resize to the model's input size,
features, logit) in a single thread, after warm-up runs. Reports p50 and p95 in milliseconds,
and peak resident memory of the process.
"""

from __future__ import annotations

import argparse
import io
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from steerscan import __version__
from steerscan.pixel import PixelDetector, load_image

SIZES = (448, 1024, 2048)


def make_upload(src: Image.Image, side: int, fmt: str) -> bytes:
    w, h = src.size
    s = side / max(w, h)
    im = src.convert("RGB").resize((round(w * s), round(h * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, fmt, **({"quality": 90} if fmt == "JPEG" else {}))
    return buf.getvalue()


def timeit(fn, runs: int, warmup: int = 3) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(t, 50)), float(np.percentile(t, 95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--image", default=str(Path(__file__).resolve().parents[1] / "tests/assets/worksheet.png"))
    args = ap.parse_args()

    det = PixelDetector.default()
    src = Image.open(args.image)
    src.load()
    print(
        f"steerscan {__version__}, Python {sys.version.split()[0]}, numpy {np.__version__}, "
        f"Pillow {Image.__version__}, {platform.machine()} {platform.system()} {platform.release()}"
    )
    print(f"source {Path(args.image).name}, {args.runs} timed runs each, single thread\n")
    print("| upload | bytes | decode p50 | score() p50 | score() p95 | scan(variants=True) p50 |")
    print("|---|---|---|---|---|---|")
    for side in SIZES:
        for fmt in ("PNG", "JPEG"):
            data = make_upload(src, side, fmt)
            dec50, _ = timeit(lambda d=data: load_image(d), args.runs)
            p50, p95 = timeit(lambda d=data: det.score(d), args.runs)
            v50, _ = timeit(lambda d=data: det.scan(d, variants=True), max(10, args.runs // 5))
            label = f"{side}px {fmt}"
            print(f"| {label} | {len(data) / 1024:.0f} KiB | {dec50:.1f} | {p50:.1f} | {p95:.1f} | {v50:.1f} |")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 1024 / 1024 if sys.platform == "darwin" else peak / 1024
    print(f"\npeak RSS {peak_mb:.0f} MB")


if __name__ == "__main__":
    main()
