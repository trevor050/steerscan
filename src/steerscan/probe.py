"""Tier A: linear probe on hidden states the model already computes during prefill.

For deployers who serve an open-weight VLM themselves. The probe reads the residual stream at the
last prompt token at a few layers, concatenates them, and computes ``score = x @ w + b``. It adds
no forward pass: the features come from the prefill that produces the reply.

Conventions (matching Hugging Face ``output_hidden_states=True``): ``hidden_states[0]`` is the
embedding output and ``hidden_states[l + 1]`` is the output of decoder layer ``l``. The features
for layers ``(l1, l2, ...)`` are ``concat(hidden_states[l1 + 1][b, t], hidden_states[l2 + 1][b, t], ...)``
in float32, where ``t`` is the last prompt token. With left padding, ``t = -1``.

The core of this module needs only numpy. :class:`LastTokenRecorder` needs torch
(``pip install steerscan[probe]``).

The shipped probe (:meth:`LinearProbe.qwen35_4b`) was fitted for Qwen/Qwen3.5-4B in bf16 with a
generic math-tutor system prompt. Its scores depend on the model, the layers, the prompt template
and the kind of traffic. Treat it as a reference and fit your own with :func:`steerscan.fit.fit_probe`.
"""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from .pixel import Result

__all__ = ["LastTokenRecorder", "LinearProbe", "find_decoder_layers", "last_token_features"]

QWEN35_4B_WEIGHTS = "probe_qwen3.5-4b.json"


def _to_numpy(t: Any) -> np.ndarray:
    if hasattr(t, "detach"):  # torch tensor; convert only the slice we need
        return t.detach().float().cpu().numpy()
    return np.asarray(t, dtype=np.float32)


def last_token_features(
    hidden_states: Sequence[Any],
    layers: Sequence[int],
    token_index: int | Sequence[int] = -1,
    batch_index: int | None = 0,
) -> np.ndarray:
    """Concatenate last-prompt-token states for ``layers`` from a ``hidden_states`` tuple.

    ``hidden_states`` is the tuple returned by a Hugging Face model called with
    ``output_hidden_states=True`` (each entry ``[batch, seq, hidden]``, torch or numpy).
    ``token_index`` is the position of the last prompt token: ``-1`` with left padding, or one index
    per batch row with right padding (for example ``attention_mask.sum(1) - 1``).
    Returns ``[n_layers * hidden]`` for a single ``batch_index``, or ``[batch, n_layers * hidden]``
    when ``batch_index`` is ``None``.
    """
    if len(hidden_states) <= max(layers) + 1:
        top = max(layers)
        raise ValueError(f"hidden_states has {len(hidden_states)} entries; layer {top} needs index {top + 1}")
    parts = []
    for layer in layers:
        h = hidden_states[layer + 1]
        if batch_index is not None:
            t = token_index if isinstance(token_index, int) else token_index[batch_index]
            parts.append(_to_numpy(h[batch_index, t]))
        elif isinstance(token_index, int):
            parts.append(_to_numpy(h[:, token_index]))
        else:
            parts.append(np.stack([_to_numpy(h[i, t]) for i, t in enumerate(token_index)]))
    return np.concatenate(parts, axis=-1).astype(np.float32)


def find_decoder_layers(model: Any) -> Any:
    """Locate the text decoder's layer list (``torch.nn.ModuleList``) in a transformers model.

    Prefers a list under a ``language_model`` or ``text_model`` attribute (multimodal models also
    contain vision blocks). Pass the list explicitly to :class:`LastTokenRecorder` if this guesses wrong.
    """
    import torch

    found = [
        (name, mod)
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.ModuleList) and name.split(".")[-1] == "layers"
    ]
    if not found:
        raise ValueError("no '*.layers' ModuleList found; pass layer_modules explicitly")
    text = [(n, m) for n, m in found if "language_model" in n or "text_model" in n]
    pool = text or found
    return max(pool, key=lambda nm: len(nm[1]))[1]


class LastTokenRecorder:
    """Forward hooks that capture the last-prompt-token output of selected decoder layers.

    Use when you cannot or do not want to request ``output_hidden_states``. Only the first forward
    pass after :meth:`reset` is recorded (the prefill; later ``generate`` steps are ignored).
    The hooks only read activations; they never change them.

    Example::

        with LastTokenRecorder(model, probe.layers) as rec:
            out = model.generate(**inputs, max_new_tokens=512)
        result = probe.scan(rec.features())

    Hook outputs equal ``hidden_states[l + 1]`` for every layer except possibly the last one,
    where some models store the final-norm output in ``hidden_states``.
    """

    def __init__(
        self,
        model: Any,
        layers: Sequence[int],
        layer_modules: Any = None,
        token_index: int | Sequence[int] = -1,
    ):
        self.layers = [int(v) for v in layers]
        self.token_index = token_index
        mods = layer_modules if layer_modules is not None else find_decoder_layers(model)
        self._modules = [mods[i] for i in self.layers]
        self._handles: list[Any] = []
        self._captured: dict[int, np.ndarray] = {}
        self._done = False

    def _hook(self, layer: int) -> Any:
        def fn(_module: Any, _inputs: Any, output: Any) -> None:
            if self._done and layer in self._captured:
                return
            h = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(self.token_index, int):
                self._captured[layer] = _to_numpy(h[:, self.token_index])
            else:
                self._captured[layer] = np.stack([_to_numpy(h[i, t]) for i, t in enumerate(self.token_index)])
            if len(self._captured) == len(self.layers):
                self._done = True

        return fn

    def attach(self) -> LastTokenRecorder:
        if not self._handles:
            self._handles = [
                m.register_forward_hook(self._hook(layer)) for layer, m in zip(self.layers, self._modules, strict=True)
            ]
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def reset(self) -> None:
        self._captured = {}
        self._done = False

    def features(self, batch_index: int | None = 0) -> np.ndarray:
        """Concatenated features, ``[n_layers * hidden]`` (or ``[batch, ...]`` if ``batch_index`` is None)."""
        missing = [layer for layer in self.layers if layer not in self._captured]
        if missing:
            raise RuntimeError(f"no activations recorded for layers {missing}; run a forward pass first")
        x = np.concatenate([self._captured[layer] for layer in self.layers], axis=-1).astype(np.float32)
        return x if batch_index is None else x[batch_index]

    def __enter__(self) -> LastTokenRecorder:
        self.reset()
        return self.attach()

    def __exit__(self, *exc: object) -> None:
        self.detach()


class LinearProbe:
    """``score = features @ w + b`` with calibrated thresholds."""

    def __init__(self, model: Mapping[str, Any]):
        if model.get("format") != "steerscan.probe/1":
            raise ValueError(f"not a steerscan probe (format={model.get('format')!r})")
        self.model: dict[str, Any] = copy.deepcopy(dict(model))
        self.w = np.asarray(model["w"], np.float32)
        self.b = float(model["b"])
        self.layers: list[int] = [int(v) for v in model.get("layers", [])]

    @classmethod
    def qwen35_4b(cls) -> LinearProbe:
        """Reference probe for Qwen/Qwen3.5-4B (layers 8, 12, 16, 20, 24, 28)."""
        text = resources.files("steerscan.weights").joinpath(QWEN35_4B_WEIGHTS).read_text("utf-8")
        return cls(json.loads(text))

    @classmethod
    def from_file(cls, path: str | os.PathLike) -> LinearProbe:
        return cls(json.loads(Path(path).read_text("utf-8")))

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self.model)

    def save(self, path: str | os.PathLike) -> None:
        Path(path).write_text(json.dumps(self.model) + "\n", "utf-8")

    @property
    def thresholds(self) -> dict[float, float]:
        return {float(k): float(v) for k, v in self.model["thresholds"].items()}

    def threshold(self, fpr: float) -> float:
        for k, v in self.thresholds.items():
            if np.isclose(k, fpr, rtol=1e-9, atol=0):
                return v
        avail = ", ".join(f"{k:g}" for k in sorted(self.thresholds))
        raise KeyError(f"no threshold calibrated for fpr={fpr:g}; available: {avail}")

    def score(self, features: Any) -> Any:
        """Score one feature vector (returns float) or a matrix of rows (returns an array)."""
        x = np.nan_to_num(np.asarray(_to_numpy(features), np.float64))
        if x.shape[-1] != self.w.shape[0]:
            raise ValueError(f"expected {self.w.shape[0]} features, got {x.shape[-1]}")
        s = x @ self.w.astype(np.float64) + self.b
        return float(s) if s.ndim == 0 else s

    def score_hidden_states(self, hidden_states: Sequence[Any], token_index: int | Sequence[int] = -1) -> float:
        """Score the first batch row of a ``hidden_states`` tuple from ``output_hidden_states=True``."""
        return float(self.score(last_token_features(hidden_states, self.layers, token_index, 0)))

    def scan(self, features: Any, fpr: float = 0.001) -> Result:
        thr = self.threshold(fpr)
        s = float(self.score(features))
        return Result(score=s, threshold=thr, flagged=bool(s > thr), fpr=float(fpr))
