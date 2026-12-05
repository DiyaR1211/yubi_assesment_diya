"""Experiments A (in-distribution), B (stress + ACI), C (seed sweep), D (speed)."""
from __future__ import annotations

import platform
import time

import numpy as np
import pandas as pd
import sklearn

from . import metrics as M
from .bond_math import price_from_spread
from .conformal import conformal_quantile, run_aci
from .data_gen import generate_universe, split_ids
from .model import HI_CAP, LO_FLOOR, IlliquidValuationEngine

ALPHAS = [0.20, 0.10, 0.05]
CURVE_ALPHAS = np.round(np.arange(0.05, 0.55, 0.05), 2)


def _price_interval(df, lo, hi):
    c = df["coupon"].to_numpy(float)
    m = df["maturity"].to_numpy(float)
    return price_from_spread(hi, c, m), price_from_spread(lo, c, m)


def _baseline_intervals(eng, cal, te, alpha):
    """Two honest baselines built on the SAME point model."""
    from scipy.stats import norm
    ca = cal[cal["labeled"]]
    mu_c, _ = eng._mu_sigma(ca)
    res = np.abs(ca["y_spread"].to_numpy(float) - mu_c)
    mu_t, _ = eng._mu_sigma(te)
    g = norm.ppf(1 - alpha / 2) * res.std()               # naive Gaussian
    pc = conformal_quantile(res, alpha)                   # plain split conformal

    def mk(h):
        return np.maximum(mu_t - h, LO_FLOOR), np.minimum(mu_t + h, HI_CAP)

    return {"naive_gaussian": mk(g), "plain_split_conformal": mk(pc)}


# ----------------------------------------------------------------- A
def experiment_calm(n: int, seed: int) -> dict:
    df = generate_universe(n, seed)
    tr, ca, te = split_ids(df, seed)
    t0 = time.perf_counter()
    eng = IlliquidValuationEngine(seed=seed).fit(tr, ca)
    fit_s = time.perf_counter() - t0
    y = te["y_spread"].to_numpy(float)
    lab = te["labeled"].to_numpy()
    out = {"n_universe": n, "n_train_labeled": int(tr["labeled"].sum()),
           "n_cal_labeled": int(eng.n_cal_), "n_test": len(te),
           "fit_seconds": fit_s, "levels": {}}
    for a in ALPHAS:
        p = eng.predict(te, alpha=a)
        lo, hi = p["spread_lo"].to_numpy(), p["spread_hi"].to_numpy()
        plo, phi = _price_interval(te, lo, hi)
        ytrue_price = price_from_spread(y, te["coupon"], te["maturity"])
        base = _baseline_intervals(eng, ca, te, a)
        row = {
            "ours": {
                "coverage_all": M.coverage(y, lo, hi),
                "coverage_labeled": M.coverage(y[lab], lo[lab], hi[lab]),
                "coverage_unlabeled": M.coverage(y[~lab], lo[~lab], hi[~lab]),
                "coverage_price_space": M.coverage(ytrue_price, plo, phi),
                "coverage_latent_value": M.coverage(te["latent_spread"], lo, hi),
                "by_bucket": M.coverage_by_group(y, lo, hi, p["bucket"]),
                "width_bp": M.mean_width(lo, hi),
                "width_price": M.mean_width(plo, phi),
                "interval_score_bp": M.interval_score(y, lo, hi, a),
                "pinball_bp": M.interval_pinball(y, lo, hi, a)},
        }
        for name, (blo, bhi) in base.items():
            bplo, bphi = _price_interval(te, blo, bhi)
            row[name] = {
                "coverage_all": M.coverage(y, blo, bhi),
                "by_bucket": M.coverage_by_group(y, blo, bhi, p["bucket"]),
                "width_bp": M.mean_width(blo, bhi),
                "width_price": M.mean_width(bplo, bphi),
                "interval_score_bp": M.interval_score(y, blo, bhi, a),
                "pinball_bp": M.interval_pinball(y, blo, bhi, a)}
        out["levels"][str(a)] = row

    p = eng.predict(te)
    c = te["coupon"].to_numpy(float)
    m = te["maturity"].to_numpy(float)
    tp = price_from_spread(te["latent_spread"].to_numpy(float), c, m)   # latent true price
    lin = price_from_spread(eng.linear_point(te), c, m)
    out["point_error_price_MAE_vs_latent"] = {
        "gbm_model": M.mae(tp, p["price_pt"]), "ridge_baseline": M.mae(tp, lin)}
    out["point_error_spread_MAE_vs_latent_bp"] = {
        "gbm_model": M.mae(te["latent_spread"], p["spread_pt"]),
        "ridge_baseline": M.mae(te["latent_spread"], eng.linear_point(te))}
    # calibration curve (nominal vs empirical) on ALL test bonds
    curve = []
    for a in CURVE_ALPHAS:
        q = eng.predict(te, alpha=float(a))
        curve.append((1 - float(a), M.coverage(y, q["spread_lo"], q["spread_hi"])))
    out["calibration_curve"] = curve
    out["_engine"], out["_calm_test"], out["_cal"] = eng, te, ca
    return out


# ----------------------------------------------------------------- B
def experiment_stress(eng: IlliquidValuationEngine, n_stream: int, seed: int,
                      alpha: float = 0.10, gamma: float = 0.02) -> dict:
    """Engine trained/calibrated on CALM data; stream drifts calm -> full stress."""
    ramp = np.linspace(0.0, 1.0, n_stream)
    s = generate_universe(n_stream, seed + 777, stress=ramp, id_offset=10_000_000)
    s = s[s["labeled"]].reset_index(drop=True)    # feedback only where a trade prints
    T = len(s)
    p = eng.predict(s, alpha=alpha)
    y = s["y_spread"].to_numpy(float)
    static_cov = ((y >= p["spread_lo"]) & (y <= p["spread_hi"])).to_numpy()
    r = run_aci(p["spread_pt"], p["sigma"], y, eng.cal_scores_, alpha=alpha, gamma=gamma)
    q = T // 4
    res = {
        "n_stream": T, "alpha": alpha, "gamma": gamma, "target": 1 - alpha,
        "static": {"coverage": float(static_cov.mean()),
                   "coverage_last_quarter": float(static_cov[-q:].mean()),
                   "width_bp": M.mean_width(p["spread_lo"], p["spread_hi"])},
        "aci": {"coverage": float(r.covered.mean()),
                "coverage_last_quarter": float(r.covered[-q:].mean()),
                "width_bp": M.mean_width(r.lo, r.hi)},
        "rolling": {"static": M.rolling_mean(static_cov, 200).tolist(),
                    "aci": M.rolling_mean(r.covered, 200).tolist()},
    }
    return res


# ----------------------------------------------------------------- C
def experiment_seed_sweep(n: int, seeds, alpha: float = 0.10) -> dict:
    cov, bmin, wid = [], [], []
    for sd in seeds:
        df = generate_universe(n, sd)
        tr, ca, te = split_ids(df, sd)
        eng = IlliquidValuationEngine(seed=sd).fit(tr, ca)
        p = eng.predict(te, alpha=alpha)
        y = te["y_spread"].to_numpy(float)
        cov.append(M.coverage(y, p["spread_lo"], p["spread_hi"]))
        by = M.coverage_by_group(y, p["spread_lo"], p["spread_hi"], p["bucket"])
        bmin.append(min(by.values()))
        wid.append(M.mean_width(p["spread_lo"], p["spread_hi"]))
    cov = np.array(cov)
    return {"n_seeds": len(cov), "n_per_seed": n, "target": 1 - alpha,
            "coverage_mean": float(cov.mean()), "coverage_std": float(cov.std(ddof=1)),
            "coverage_min": float(cov.min()), "coverage_max": float(cov.max()),
            "worst_bucket_coverage_mean": float(np.mean(bmin)),
            "worst_bucket_coverage_min": float(np.min(bmin)),
            "width_bp_mean": float(np.mean(wid))}


# ----------------------------------------------------------------- D
def experiment_speed(eng: IlliquidValuationEngine, n: int = 100_000, seed: int = 99) -> dict:
    big = generate_universe(n, seed, id_offset=50_000_000)
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        eng.predict(big)
        ts.append(time.perf_counter() - t0)
    lat = []
    for i in range(300):
        row = big.iloc[i:i + 1]
        t0 = time.perf_counter()
        eng.predict(row)
        lat.append((time.perf_counter() - t0) * 1e3)
    lat = np.array(lat)
    best = min(ts)
    return {"batch_size": n, "batch_seconds_best": best,
            "throughput_bonds_per_sec": n / best,
            "single_bond_latency_ms": {"p50": float(np.percentile(lat, 50)),
                                       "p95": float(np.percentile(lat, 95)),
                                       "p99": float(np.percentile(lat, 99))}}


def environment(seed: int, n: int) -> dict:
    import os
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__, "cpu_count": os.cpu_count(),
            "platform": platform.platform(), "seed": seed, "universe_size": n}