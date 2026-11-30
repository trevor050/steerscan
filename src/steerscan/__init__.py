"""steerscan: detect adversarially optimized steering images before they reach a vision-language model.

Two tiers:

* :mod:`steerscan.pixel` (tier B): bytes-only CPU detector. Needs numpy and Pillow.
* :mod:`steerscan.probe` (tier A): linear probe on hidden states an open-weight model already
  computes during prefill. torch and transformers are optional extras.
"""

from __future__ import annotations

from .pixel import PixelDetector, Result, recalibrate, scan, score

__version__ = "0.1.0"

__all__ = ["PixelDetector", "Result", "__version__", "recalibrate", "scan", "score"]
