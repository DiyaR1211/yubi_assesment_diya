"""Input validation, liquidity score and feature matrices."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_gen import FEATURES

REQUIRED = ["bond_id"] + FEATURES


def validate_frame(df: pd.DataFrame, require_labels: bool = False) -> pd.DataFrame:
    """Reject malformed input loudly (never silently impute a price)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if len(df) == 0:
        raise ValueError("empty frame")
    sub = df[REQUIRED]
    if sub.isna().any().any():
        raise ValueError("NaN values in required features")
    if not np.isfinite(sub.to_numpy(dtype=float)).all():
        raise ValueError("non-finite values in required features")
    if df["bond_id"].duplicated().any():
        raise ValueError("duplicate bond_id")
    if (df["rating"] < 1).any() or (df["rating"] > 10).any():
        raise ValueError("rating outside 1..10")
    if (df["maturity"] <= 0).any():
        raise ValueError("non-positive maturity")
    if (df["coupon"] < 0).any():
        raise ValueError("negative coupon")
    if (df["days_since_trade"] < 0).any() or (df["trades_30d"] < 0).any():
        raise ValueError("negative staleness / trade count")
    if require_labels:
        if "y_spread" not in df.columns or "labeled" not in df.columns:
            raise ValueError("labels required")
        lab = df[df["labeled"]]
        if lab["y_spread"].isna().any() or (lab["y_spread"] <= 0).any():
            raise ValueError("labelled spreads must be positive and finite")
    return df


def liquidity_score(df: pd.DataFrame) -> np.ndarray:
    """Higher = less liquid. Uses only observable market-structure features."""
    return (np.log1p(df["days_since_trade"].to_numpy(float))
            - 0.6 * np.log1p(df["trades_30d"].to_numpy(float))
            - 0.25 * df["log_issue"].to_numpy(float))


def tree_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[FEATURES].to_numpy(dtype=float)


def linear_matrix(df: pd.DataFrame, n_sectors: int) -> np.ndarray:
    base = df[["rating", "maturity", "coupon", "log_issue"]].to_numpy(float)
    extra = np.column_stack([
        np.log1p(df["days_since_trade"].to_numpy(float)),
        np.log1p(df["trades_30d"].to_numpy(float)),
        np.log(df["maturity"].to_numpy(float)),
    ])
    sec = np.zeros((len(df), n_sectors))
    s = df["sector"].to_numpy(int)
    ok = (s >= 0) & (s < n_sectors)
    sec[np.arange(len(df))[ok], s[ok]] = 1.0     # unseen sector -> all zeros
    return np.hstack([base, extra, sec])