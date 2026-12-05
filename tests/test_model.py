import math

import numpy as np
import pandas as pd
import pytest

from src.bond_math import price_from_spread
from src.data_gen import generate_universe, split_ids
from src.model import HI_CAP, LO_FLOOR, IlliquidValuationEngine


@pytest.fixture(scope="module")
def world():
    df = generate_universe(20000, 0)
    tr, ca, te = split_ids(df, 0)
    eng = IlliquidValuationEngine(seed=0).fit(tr, ca)
    return eng, tr, ca, te


# ---------------------------------------------------------------- ordering
def test_interval_brackets_point_in_spread_and_price(world):
    eng, _, _, te = world
    p = eng.predict(te)
    assert (p.spread_lo <= p.spread_pt).all() and (p.spread_pt <= p.spread_hi).all()
    assert (p.price_lo <= p.price_pt + 1e-9).all() and (p.price_pt <= p.price_hi + 1e-9).all()
    assert np.isfinite(p[["price_lo", "price_pt", "price_hi"]].to_numpy()).all()


def test_output_has_one_row_per_input_in_order(world):
    eng, _, _, te = world
    p = eng.predict(te)
    assert len(p) == len(te)
    assert (p.bond_id.to_numpy() == te.bond_id.to_numpy()).all()


# ---------------------------------------------------------------- coverage
def test_coverage_on_held_out_labelled_bonds(world):
    eng, _, _, te = world
    t = te[te.labeled]
    p = eng.predict(t)
    y = t.y_spread.to_numpy()
    cov = np.mean((y >= p.spread_lo) & (y <= p.spread_hi))
    n_cal = eng.n_cal_
    tol = 3 * math.sqrt(0.09 / len(t) + 0.09 / n_cal)   # test noise + calibration noise
    assert cov >= 0.90 - tol
    assert cov <= 0.95            # and not wastefully wide


def test_coverage_in_every_liquidity_bucket(world):
    eng, _, _, te = world
    t = te[te.labeled]
    p = eng.predict(t)
    y = t.y_spread.to_numpy()
    hit = ((y >= p.spread_lo) & (y <= p.spread_hi)).to_numpy()
    for b in np.unique(p.bucket):
        m = (p.bucket == b).to_numpy()
        tol = 3 * math.sqrt(0.09 / m.sum() + 0.09 / eng.n_cal_ * 4)
        assert hit[m].mean() >= 0.90 - tol, f"bucket {b}"


def test_overall_coverage_including_never_traded_bonds(world):
    # Documents the known selection-bias limitation: unlabeled bonds are a bit worse.
    eng, _, _, te = world
    p = eng.predict(te)
    y = te.y_spread.to_numpy()
    assert np.mean((y >= p.spread_lo) & (y <= p.spread_hi)) >= 0.85


def test_price_space_coverage_matches_spread_space(world):
    eng, _, _, te = world
    p = eng.predict(te)
    y = te.y_spread.to_numpy()
    c, m = te.coupon.to_numpy(float), te.maturity.to_numpy(float)
    y_price = price_from_spread(y, c, m)
    spread_hit = (y >= p.spread_lo) & (y <= p.spread_hi)
    price_hit = (y_price >= p.price_lo - 1e-9) & (y_price <= p.price_hi + 1e-9)
    assert (spread_hit.to_numpy() != price_hit.to_numpy()).sum() <= 5   # monotone map


# ---------------------------------------------------------------- behaviour
def test_illiquid_bonds_get_wider_intervals(world):
    eng, _, _, te = world
    p = eng.predict(te)
    w = (p.spread_hi - p.spread_lo).groupby(p.bucket).mean()
    assert w.loc[w.index.max()] > w.loc[w.index.min()]


def test_smaller_alpha_gives_wider_intervals_per_bond(world):
    eng, _, _, te = world
    w = {a: (lambda p: (p.spread_hi - p.spread_lo).to_numpy())(eng.predict(te, alpha=a))
         for a in (0.2, 0.1, 0.05)}
    assert (w[0.2] <= w[0.1] + 1e-9).all()
    assert (w[0.1] <= w[0.05] + 1e-9).all()


def test_point_model_beats_ridge_baseline(world):
    eng, _, _, te = world
    p = eng.predict(te)
    c, m = te.coupon.to_numpy(float), te.maturity.to_numpy(float)
    truth = price_from_spread(te.latent_spread.to_numpy(float), c, m)
    gbm = np.mean(np.abs(truth - p.price_pt))
    ridge = np.mean(np.abs(truth - price_from_spread(eng.linear_point(te), c, m)))
    assert gbm < ridge


# ---------------------------------------------------------------- no comparables
def test_unseen_sector_is_flagged_and_gets_the_widest_quantile(world):
    eng, _, _, te = world
    t = te.head(300).copy()
    t["sector"] = 99
    p = eng.predict(t)
    assert p.ood.all()
    q_implied = (p.spread_hi - p.spread_pt) / p.sigma
    assert (q_implied >= eng.conf_.max_quantile(0.1) * 1.25 * (1 - 1e-9)).all()
    assert np.isfinite(p[["price_lo", "price_hi"]].to_numpy()).all()


@pytest.mark.parametrize("maturity", [0.1, 60.0])
def test_extreme_maturity_is_flagged_and_stays_sane(world, maturity):
    eng, _, _, te = world
    t = te.head(200).copy()
    t["maturity"] = maturity
    p = eng.predict(t)
    assert p.ood.all()
    assert np.isfinite(p[["spread_lo", "spread_hi", "price_lo", "price_hi"]].to_numpy()).all()
    assert (p.spread_lo <= p.spread_hi).all()
    assert (p.price_lo <= p.price_hi).all()


def test_in_distribution_bonds_are_mostly_not_flagged(world):
    eng, _, _, te = world
    assert eng.predict(te).ood.mean() < 0.05


# ---------------------------------------------------------------- tiny calibration
def test_tiny_calibration_set_gives_finite_maximal_intervals(world):
    _, tr, ca, te = world
    small = ca[ca.labeled].head(5)
    eng = IlliquidValuationEngine(seed=0).fit(tr.head(4000), small)
    p = eng.predict(te.head(100))
    assert np.isfinite(p[["spread_lo", "spread_hi", "price_lo", "price_hi"]].to_numpy()).all()
    assert (p.spread_lo == LO_FLOOR).all() and (p.spread_hi == HI_CAP).all()


# ---------------------------------------------------------------- determinism / leakage / input
def test_same_seed_gives_identical_predictions():
    df = generate_universe(3000, 5)
    tr, ca, te = split_ids(df, 5)
    a = IlliquidValuationEngine(seed=5).fit(tr, ca).predict(te)
    b = IlliquidValuationEngine(seed=5).fit(tr, ca).predict(te)
    pd.testing.assert_frame_equal(a, b)


def test_train_calibration_test_ids_are_disjoint_and_exhaustive():
    df = generate_universe(5000, 2)
    tr, ca, te = split_ids(df, 2)
    s1, s2, s3 = set(tr.bond_id), set(ca.bond_id), set(te.bond_id)
    assert not (s1 & s2) and not (s1 & s3) and not (s2 & s3)
    assert len(s1 | s2 | s3) == len(df)


def test_fit_rejects_train_calibration_overlap(world):
    _, tr, ca, _ = world
    with pytest.raises(ValueError, match="overlap"):
        IlliquidValuationEngine(seed=0).fit(tr, pd.concat([ca, tr.head(10)]))


def test_fit_rejects_too_few_labelled_training_bonds(world):
    _, tr, ca, _ = world
    with pytest.raises(ValueError):
        IlliquidValuationEngine(seed=0).fit(tr[tr.labeled].head(20), ca)


def test_predict_before_fit_raises(world):
    _, _, _, te = world
    with pytest.raises(RuntimeError):
        IlliquidValuationEngine().predict(te)


@pytest.mark.parametrize("name", ["nan", "inf", "neg_maturity", "dup_id", "missing_col", "empty"])
def test_predict_rejects_bad_input(world, name):
    eng, _, _, te = world
    t = te.head(20).copy()
    if name == "nan":
        t.loc[t.index[0], "coupon"] = np.nan
    elif name == "inf":
        t.loc[t.index[0], "coupon"] = np.inf
    elif name == "neg_maturity":
        t.loc[t.index[0], "maturity"] = -1.0
    elif name == "dup_id":
        t.loc[t.index[1], "bond_id"] = t.loc[t.index[0], "bond_id"]
    elif name == "missing_col":
        t = t.drop(columns=["coupon"])
    elif name == "empty":
        t = t.iloc[:0]
    with pytest.raises(ValueError):
        eng.predict(t)