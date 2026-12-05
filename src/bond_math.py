"""Bond math: monotone spread <-> clean-price map.

Everything statistical happens in *spread* space (stable, rate-robust). Prices are
obtained through a strictly DECREASING map price(spread). Because the map is
monotone, a conformal interval [lo, hi] in spread maps to the price interval
[P(hi), P(lo)] with *identical* coverage -- no re-calibration needed.

Conventions: semi-annual coupons, clean price per 100 face on a coupon date,
maturity in years (multiples of 0.5 => integer number of periods).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

FREQ = 2


def benchmark_yield(maturity, rate_shift_bp: float = 0.0):
    """Smooth Nelson-Siegel-style risk-free curve (decimal yield)."""
    m = np.asarray(maturity, dtype=float)
    level, slope, curv, tau = 0.048, -0.020, 0.010, 2.5
    x = m / tau
    loading = (1 - np.exp(-x)) / x
    y = level + slope * loading + curv * (loading - np.exp(-x))
    return y + rate_shift_bp / 1e4


def price_from_yield(y, coupon, maturity):
    """Clean price per 100 face; vectorised. y decimal, coupon in percent."""
    y = np.asarray(y, dtype=float)
    c = np.asarray(coupon, dtype=float) / FREQ
    n = np.asarray(maturity, dtype=float) * FREQ
    r = y / FREQ
    v = (1.0 + r) ** (-n)
    near_zero = np.abs(r) < 1e-12
    safe_r = np.where(near_zero, 1.0, r)
    annuity = np.where(near_zero, n, (1.0 - v) / safe_r)
    return c * annuity + 100.0 * v


def price_from_spread(spread_bp, coupon, maturity, rate_shift_bp: float = 0.0):
    y = benchmark_yield(maturity, rate_shift_bp) + np.asarray(spread_bp, dtype=float) / 1e4
    return price_from_yield(y, coupon, maturity)


def spread_from_price(price, coupon, maturity, rate_shift_bp: float = 0.0):
    """Inverse of price_from_spread (scalar root-find; used for round-trip checks)."""
    f = lambda s: price_from_spread(s, coupon, maturity, rate_shift_bp) - price
    return brentq(f, -400.0, 20000.0, xtol=1e-10)