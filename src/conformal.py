"""Conformal machinery: split / normalised / Mondrian quantiles and ACI.

Guarantee (split conformal): if calibration and test points are exchangeable,
    P(y in [mu - q*sigma, mu + q*sigma]) >= 1 - alpha,
with q = the ceil((n+1)(1-alpha))-th smallest normalised score |y-mu|/sigma.
Mondrian = the same recipe run separately inside each liquidity bucket, which
gives coverage *within* buckets instead of only on average.
Shift breaks exchangeability -> ACI (Gibbs & Candes 2021) adapts alpha online.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def conformal_quantile(scores, alpha: float) -> float:
    """Finite-sample-corrected conformal quantile. Returns +inf if n is too small."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0,1)")
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if n == 0 or k > n:
        return float("inf")
    return float(s[k - 1])


class MondrianConformal:
    """Per-bucket conformal quantiles with global fallback for thin buckets."""

    def __init__(self, min_bucket: int = 50):
        self.min_bucket = min_bucket
        self.scores_: dict[int, np.ndarray] = {}
        self.global_: np.ndarray = np.array([])

    def fit(self, scores: np.ndarray, buckets: np.ndarray):
        scores = np.asarray(scores, float)
        buckets = np.asarray(buckets, int)
        self.global_ = np.sort(scores)
        self.scores_ = {int(b): np.sort(scores[buckets == b]) for b in np.unique(buckets)}
        return self

    def bucket_quantile(self, bucket: int, alpha: float) -> float:
        s = self.scores_.get(int(bucket))
        if s is None or len(s) < self.min_bucket:
            s = self.global_
        return conformal_quantile(s, alpha)

    def quantiles(self, buckets: np.ndarray, alpha: float) -> np.ndarray:
        cache = {int(b): self.bucket_quantile(b, alpha) for b in np.unique(buckets)}
        return np.array([cache[int(b)] for b in buckets])

    def max_quantile(self, alpha: float) -> float:
        qs = [self.bucket_quantile(b, alpha) for b in self.scores_] + [conformal_quantile(self.global_, alpha)]
        return float(np.max(qs))


@dataclass
class ACIResult:
    lo: np.ndarray
    hi: np.ndarray
    covered: np.ndarray
    alpha_t: np.ndarray


def run_aci(mu, sigma, y, cal_scores, alpha: float = 0.1, gamma: float = 0.02,
            window: int = 400, min_window: int = 100,
            lo_floor: float = 1.0, hi_cap: float = 2e4) -> ACIResult:
    """Sequential Adaptive Conformal Inference on normalised scores.

    For t = 1..T: predict with q_t = quantile_{1-alpha_t}(score pool); observe y_t;
    err_t = 1[y_t outside]; alpha_{t+1} = alpha_t + gamma * (alpha - err_t).
    Pool = last `window` revealed scores once >= `min_window` exist, else the
    calibration scores. (Windowing makes the pool track the drifting regime.)
    The quantile is capped at the pool max instead of +inf so intervals stay finite.
    """
    mu, sigma, y = (np.asarray(a, float) for a in (mu, sigma, y))
    T = len(y)
    a_t = alpha
    seen: list[float] = []
    lo, hi, cov, trace = (np.empty(T) for _ in range(4))
    cal_scores = np.sort(np.asarray(cal_scores, float))
    for t in range(T):
        pool = np.sort(seen[-window:]) if len(seen) >= min_window else cal_scores
        level = min(max(1.0 - a_t, 0.0), 1.0)
        q = float(np.quantile(pool, level, method="higher"))
        lo[t] = max(mu[t] - q * sigma[t], lo_floor)
        hi[t] = min(mu[t] + q * sigma[t], hi_cap)
        err = float(not (lo[t] <= y[t] <= hi[t]))
        cov[t] = 1.0 - err
        trace[t] = a_t
        a_t = a_t + gamma * (alpha - err)
        seen.append(abs(y[t] - mu[t]) / sigma[t])
    return ACIResult(lo, hi, cov.astype(bool), trace)