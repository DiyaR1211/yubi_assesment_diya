"""Calibration and accuracy metrics (all numpy, vectorised)."""
from __future__ import annotations

import numpy as np


def coverage(y, lo, hi) -> float:
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi) -> float:
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler / interval score (lower is better): width + (2/alpha) * miss distance."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    pen = (2.0 / alpha) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    return float(np.mean((hi - lo) + pen))


def pinball(y, qhat, tau: float) -> float:
    y, qhat = np.asarray(y, float), np.asarray(qhat, float)
    d = y - qhat
    return float(np.mean(np.maximum(tau * d, (tau - 1.0) * d)))


def interval_pinball(y, lo, hi, alpha: float) -> float:
    """Mean pinball loss of the two interval endpoints at tau=alpha/2 and 1-alpha/2."""
    return 0.5 * (pinball(y, lo, alpha / 2) + pinball(y, hi, 1 - alpha / 2))


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def coverage_by_group(y, lo, hi, groups) -> dict:
    y, lo, hi, groups = (np.asarray(a) for a in (y, lo, hi, groups))
    return {int(g): coverage(y[groups == g], lo[groups == g], hi[groups == g])
            for g in np.unique(groups)}


def rolling_mean(x, window: int) -> np.ndarray:
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(len(x))
    for i in range(len(x)):
        a = max(0, i + 1 - window)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out