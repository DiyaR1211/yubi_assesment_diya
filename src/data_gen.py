"""Seeded synthetic corporate-bond universe with a KNOWN latent value.

Why synthetic: the true value of an illiquid bond is unobservable in reality, so
calibration claims can only be *verified* where ground truth is known.

Mechanics (all parameterised; no per-bond hard-coding):
  * latent spread  = f(rating, maturity, sector) + illiquidity premium + idio noise
  * realised outcome y = latent + eps ("where it would actually clear"); eps scale
    grows with illiquidity and staleness -> heteroscedastic.
  * y is only OBSERVED (`labeled`) for bonds that traded; illiquid bonds rarely
    trade -> selection bias between labelled data and the bonds we must price.
  * `stress` in [0,1] (scalar or per-bond array) injects a regime shift: wider
    spreads, steeper rating slope, a sector shock, more illiquidity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_SECTORS = 6
SECTOR_BP = np.array([0.0, 10.0, 25.0, -5.0, 40.0, 15.0])
FEATURES = ["rating", "sector", "maturity", "coupon", "log_issue",
            "days_since_trade", "trades_30d"]
SHOCKED_SECTOR = 2


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_universe(n: int, seed: int, stress=0.0, illiquid_shift: float = 0.0,
                      id_offset: int = 0) -> pd.DataFrame:
    if n < 1:
        raise ValueError("n must be >= 1")
    rng = np.random.default_rng(seed)
    stress = np.broadcast_to(np.asarray(stress, dtype=float), (n,)).copy()

    rating = rng.choice(np.arange(1, 11), size=n,
                        p=np.array([2, 4, 8, 14, 18, 18, 14, 10, 7, 5], float) / 100)
    sector = rng.integers(0, N_SECTORS, size=n)
    maturity = np.clip(np.round(rng.lognormal(1.6, 0.8, n) * 2) / 2, 0.5, 30.0)
    log_issue = np.log(rng.lognormal(5.6, 0.8, n))
    coupon = np.clip(rng.normal(3.0 + 0.35 * rating, 0.7), 0.5, 15.0)

    # latent illiquidity (fixed scaling so regimes stay comparable)
    z = (-0.9 * (log_issue - 5.6) / 0.8 + 0.25 * (rating - 5.5) / 2.5
         + rng.normal(0, 0.8, n)) / 1.3 + illiquid_shift + 0.8 * stress
    days = rng.exponential(2.0 * np.exp(0.95 * z)).round(1)
    trades = rng.poisson(12.0 * np.exp(-0.85 * z))

    # latent value (bp)
    slope = 0.38 + 0.10 * stress
    base = 20.0 * np.exp(slope * (rating - 1))
    mat_mult = 1.0 + 0.30 * np.log1p(maturity) / np.log(31.0) * (0.4 + rating / 10.0)
    sec = SECTOR_BP[sector] * (rating / 5.0)
    sec = sec + np.where(sector == SHOCKED_SECTOR, 120.0 * stress, 0.0)
    illiq_prem = 14.0 * np.maximum(z, 0.0) * (1 + rating / 10)
    idio = rng.lognormal(0.0, 0.06, n)
    latent = np.maximum((base * mat_mult + sec + illiq_prem + 30.0 * stress) * idio, 2.0)

    # realised clearing outcome: heteroscedastic noise
    sd = (2.0 + 0.04 * latent) * (1.0 + 1.5 * _sigmoid(z)) * (1.0 + 0.02 * np.minimum(days, 60))
    y = np.maximum(latent + rng.normal(0, 1, n) * sd, 1.0)

    # label availability: illiquid bonds rarely trade (selection bias)
    p_label = np.clip(_sigmoid(-1.2 * z + 0.3), 0.08, 0.95)
    labeled = rng.random(n) < p_label

    return pd.DataFrame({
        "bond_id": np.arange(id_offset, id_offset + n),
        "rating": rating, "sector": sector, "maturity": maturity, "coupon": coupon,
        "log_issue": log_issue, "days_since_trade": days, "trades_30d": trades,
        "latent_spread": latent, "y_spread": y, "labeled": labeled,
        "true_illiquidity": z,
    })


def split_ids(df: pd.DataFrame, seed: int, fracs=(0.5, 0.25, 0.25)):
    """Disjoint train / calibration / test split by row (bond_id unique => leakage-free)."""
    rng = np.random.default_rng(seed + 10_007)
    idx = rng.permutation(len(df))
    n1 = int(fracs[0] * len(df))
    n2 = n1 + int(fracs[1] * len(df))
    return df.iloc[idx[:n1]], df.iloc[idx[n1:n2]], df.iloc[idx[n2:]]