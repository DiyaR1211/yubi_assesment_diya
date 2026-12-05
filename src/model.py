"""Illiquid-bond valuation engine: point estimate + calibrated price interval.

Pipeline (all in spread space, then mapped to price through bond_math):
  1. mu(x)     : HistGradientBoosting on log(spread), trained on LABELLED train bonds.
  2. sigma(x)  : HistGradientBoosting on log|out-of-fold residual| (5-fold OOF so the
                 scale model is not fooled by in-sample residuals shrinking to zero).
  3. scores    : |y - mu| / sigma on LABELLED calibration bonds (disjoint from train).
  4. Mondrian  : conformal quantile per liquidity bucket (bucket edges from train).
  5. OOD guard : unseen sector / out-of-envelope features -> widest bucket quantile
                 times an inflation factor (no comparables => say so with width).
  6. Monotone map spread -> price keeps coverage identical in price space.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from .bond_math import price_from_spread
from .conformal import MondrianConformal
from .data_gen import FEATURES, N_SECTORS
from .features import (linear_matrix, liquidity_score, tree_matrix,
                       validate_frame)

SECTOR_COL = FEATURES.index("sector")
HI_CAP = 2e4
LO_FLOOR = 1.0


def _gbm(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=seed,
        categorical_features=[SECTOR_COL])


class IlliquidValuationEngine:
    def __init__(self, alpha: float = 0.10, n_buckets: int = 4, seed: int = 0,
                 min_bucket: int = 50, ood_inflation: float = 1.25, oof_folds: int = 5):
        self.alpha, self.n_buckets, self.seed = alpha, n_buckets, seed
        self.min_bucket, self.ood_inflation, self.oof_folds = min_bucket, ood_inflation, oof_folds
        self.fitted = False

    # ---------------------------------------------------------------- fit
    def fit(self, train: pd.DataFrame, cal: pd.DataFrame) -> "IlliquidValuationEngine":
        validate_frame(train, require_labels=True)
        validate_frame(cal, require_labels=True)
        if set(train["bond_id"]) & set(cal["bond_id"]):
            raise ValueError("train/calibration overlap (leakage)")
        tr = train[train["labeled"]]
        ca = cal[cal["labeled"]]
        if len(tr) < 50:
            raise ValueError("need >= 50 labelled training bonds")
        if len(ca) < 1:
            raise ValueError("need >= 1 labelled calibration bond")

        X, y = tree_matrix(tr), np.log(tr["y_spread"].to_numpy(float))
        self.mu_model_ = _gbm(self.seed).fit(X, y)

        # out-of-fold residuals -> error-scale model
        oof = np.empty(len(tr))
        kf = KFold(self.oof_folds, shuffle=True, random_state=self.seed)
        for a, b in kf.split(X):
            oof[b] = _gbm(self.seed).fit(X[a], y[a]).predict(X[b])
        resid = np.abs(tr["y_spread"].to_numpy(float) - np.exp(oof))
        self.sigma_model_ = _gbm(self.seed).fit(np.column_stack([X, oof]), np.log(resid + 0.5))

        # baseline linear model (for the report)
        self.lin_model_ = Ridge(alpha=1.0).fit(linear_matrix(tr, N_SECTORS), y)

        # liquidity buckets from TRAIN features only
        ls = liquidity_score(train)
        self.edges_ = np.quantile(ls, np.linspace(0, 1, self.n_buckets + 1)[1:-1])

        # novelty envelope from training features
        self.known_sectors_ = set(int(s) for s in tr["sector"].unique())
        self.env_ = {c: (float(tr[c].min()), float(tr[c].max()))
                     for c in ("rating", "maturity", "coupon")}
        self.env_["liq"] = (float(ls.min()), float(ls.max()))

        # calibration
        mu, sig = self._mu_sigma(ca)
        scores = np.abs(ca["y_spread"].to_numpy(float) - mu) / sig
        self.conf_ = MondrianConformal(self.min_bucket).fit(scores, self._bucket(ca))
        self.cal_scores_ = scores
        self.n_cal_ = len(ca)
        self.fitted = True
        return self

    # ------------------------------------------------------------ helpers
    def _bucket(self, df: pd.DataFrame) -> np.ndarray:
        return np.searchsorted(self.edges_, liquidity_score(df), side="right")

    def _mu_sigma(self, df: pd.DataFrame):
        X = tree_matrix(df)
        lmu = self.mu_model_.predict(X)
        sig = np.exp(self.sigma_model_.predict(np.column_stack([X, lmu]))) + 0.5
        return np.exp(lmu), sig

    def ood_mask(self, df: pd.DataFrame) -> np.ndarray:
        ls = liquidity_score(df)
        m = ~df["sector"].astype(int).isin(self.known_sectors_).to_numpy()
        for c in ("rating", "maturity", "coupon"):
            lo, hi = self.env_[c]
            m |= (df[c] < lo).to_numpy() | (df[c] > hi).to_numpy()
        lo, hi = self.env_["liq"]
        m |= (ls < lo) | (ls > hi)
        return m

    def linear_point(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.lin_model_.predict(linear_matrix(df, N_SECTORS)))

    # ------------------------------------------------------------ predict
    def predict(self, df: pd.DataFrame, alpha: float | None = None,
                rate_shift_bp: float = 0.0) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("engine not fitted")
        validate_frame(df)
        alpha = self.alpha if alpha is None else alpha
        mu, sig = self._mu_sigma(df)
        mu = np.clip(mu, LO_FLOOR, HI_CAP)          # keeps lo <= point <= hi strictly
        bk = self._bucket(df)
        q = self.conf_.quantiles(bk, alpha)
        ood = self.ood_mask(df)
        if ood.any():
            q_ood = self.conf_.max_quantile(alpha) * self.ood_inflation
            q = np.where(ood, q_ood, q)
        q = np.where(np.isfinite(q), q, 1e9)                       # tiny-calibration guard
        lo = np.maximum(mu - q * sig, LO_FLOOR)
        hi = np.minimum(mu + q * sig, HI_CAP)
        c = df["coupon"].to_numpy(float)
        m = df["maturity"].to_numpy(float)
        return pd.DataFrame({
            "bond_id": df["bond_id"].to_numpy(),
            "spread_pt": mu, "spread_lo": lo, "spread_hi": hi,
            # monotone DEcreasing map: wide spread -> low price
            "price_pt": price_from_spread(mu, c, m, rate_shift_bp),
            "price_lo": price_from_spread(hi, c, m, rate_shift_bp),
            "price_hi": price_from_spread(lo, c, m, rate_shift_bp),
            "sigma": sig, "bucket": bk, "ood": ood,
        })