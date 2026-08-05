"""Balanced context sampling for the unified CoCoTab protocol.

All four methods (Zero-Shot / Naive FT / PEFT / CoCoTab) and both backbones
share the EXACT SAME balanced draw of the training set as in-context data, so
the comparison is fair. The existing codebase only had a binary-only 50/50
sampler (`balanced_tabpfnv3_bx.py::balanced_idx`, seed hardcoded to 0); this
generalises to K classes and parameterises the seed, and is the single source
of truth used by every method wrapper.

Policy for minority classes with fewer than ``n // K`` samples: oversample
WITH REPLACEMENT so the returned context is always exactly ``n`` rows. This is
required to keep a fixed ctx=10000 on highly imbalanced insurance / talent
multiclass datasets. Callers that want the "cap at minority count" behaviour
can pass ``oversample=False``.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

SEED = 0


def balanced_sample(
    X: np.ndarray,
    y: np.ndarray,
    n: int,
    seed: int = SEED,
    oversample: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Balanced (per-class equal) subsample of ``X, y`` to ``n`` rows.

    For K classes, takes ``n // K`` rows from each class. Minority classes are
    oversampled with replacement when ``oversample=True`` (default) so the
    output is always exactly ``n`` rows; otherwise the minority class is capped
    and the output may be smaller than ``n``.

    Returns ``(X_ctx, y_ctx)`` — row-shuffled, dtype preserved.
    """
    if n <= 0 or n >= len(y):
        return X, y
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    K = len(classes)
    per = max(1, n // K)
    parts = []
    for c in classes:
        cls_idx = np.where(y == c)[0]
        if len(cls_idx) >= per:
            parts.append(rng.choice(cls_idx, per, replace=False))
        elif oversample:
            parts.append(rng.choice(cls_idx, per, replace=True))
        else:
            parts.append(cls_idx)  # cap at minority count
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return X[idx], y[idx]


def random_sample(
    X: np.ndarray,
    y: np.ndarray,
    n: int,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified-random subsample preserving original class ratio (no balancing).

    Mirrors `tabicl_unified_eval/eval.py::sample_random` — kept for the
    ``strategy="random"`` columns of the robustness table (Tab4), where the
    protocol is explicitly random rather than balanced.
    """
    if n <= 0 or n >= len(y):
        return X, y
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    ratios = counts / counts.sum()
    parts = []
    for cls, ratio in zip(classes, ratios):
        cls_idx = np.where(y == cls)[0]
        k = min(max(1, int(round(n * ratio))), len(cls_idx))
        parts.append(rng.choice(cls_idx, k, replace=False))
    idx = np.concatenate(parts)
    rng.shuffle(idx)
    return X[idx], y[idx]
