import numpy as np
import pandas as pd
import pytest

from src.data_gen import N_SECTORS, generate_universe, split_ids
from src.features import linear_matrix, liquidity_score, validate_frame


def test_generator_is_deterministic_and_seed_sensitive():
    a, b, c = generate_universe(500, 1), generate_universe(500, 1), generate_universe(500, 2)
    pd.testing.assert_frame_equal(a, b)
    assert not a["latent_spread"].equals(c["latent_spread"])


def test_generator_rejects_empty_universe():
    with pytest.raises(ValueError):
        generate_universe(0, 0)


def test_generated_data_passes_validation_and_has_unique_ids():
    d = generate_universe(2000, 3)
    validate_frame(d, require_labels=True)
    assert d.bond_id.is_unique
    o = generate_universe(10, 3, id_offset=5000)
    assert o.bond_id.min() == 5000


def test_stress_widens_spreads_and_hurts_liquidity():
    calm, stress = generate_universe(5000, 4, stress=0.0), generate_universe(5000, 4, stress=1.0)
    assert stress.latent_spread.mean() > 1.3 * calm.latent_spread.mean()
    assert stress.true_illiquidity.mean() > calm.true_illiquidity.mean()


def test_illiquid_bonds_are_stale_and_rarely_labelled():
    d = generate_universe(20000, 6)
    z = d.true_illiquidity
    hi, lo = d[z >= z.quantile(0.75)], d[z <= z.quantile(0.25)]
    assert hi.days_since_trade.mean() > lo.days_since_trade.mean()
    assert hi.trades_30d.mean() < lo.trades_30d.mean()
    assert hi.labeled.mean() < lo.labeled.mean()      # selection bias is built in


def test_noise_is_heteroscedastic():
    d = generate_universe(20000, 7)
    z = d.true_illiquidity
    err = (d.y_spread - d.latent_spread) / d.latent_spread
    assert err[z >= z.quantile(0.75)].std() > err[z <= z.quantile(0.25)].std()


def test_liquidity_score_direction():
    base = generate_universe(5, 0).copy()
    stale, active = base.copy(), base.copy()
    stale["days_since_trade"] += 30
    active["trades_30d"] += 30
    assert (liquidity_score(stale) > liquidity_score(base)).all()
    assert (liquidity_score(active) < liquidity_score(base)).all()


def test_linear_matrix_unseen_sector_is_all_zero_one_hot():
    d = generate_universe(10, 0).copy()
    d.loc[d.index[0], "sector"] = 99
    X = linear_matrix(d, N_SECTORS)
    sec = X[:, -N_SECTORS:]
    assert sec[0].sum() == 0
    assert (sec[1:].sum(axis=1) == 1).all()


@pytest.mark.parametrize("name", [
    "nan", "inf", "rating_high", "rating_low", "zero_maturity", "neg_coupon",
    "neg_days", "neg_trades", "dup_id", "missing_col", "empty"])
def test_validate_frame_rejects(name):
    d = generate_universe(50, 1).copy()
    i = d.index[0]
    if name == "nan":
        d.loc[i, "log_issue"] = np.nan
    elif name == "inf":
        d.loc[i, "coupon"] = np.inf
    elif name == "rating_high":
        d.loc[i, "rating"] = 11
    elif name == "rating_low":
        d.loc[i, "rating"] = 0
    elif name == "zero_maturity":
        d.loc[i, "maturity"] = 0.0
    elif name == "neg_coupon":
        d.loc[i, "coupon"] = -1.0
    elif name == "neg_days":
        d.loc[i, "days_since_trade"] = -1.0
    elif name == "neg_trades":
        d.loc[i, "trades_30d"] = -1
    elif name == "dup_id":
        d.loc[d.index[1], "bond_id"] = d.loc[i, "bond_id"]
    elif name == "missing_col":
        d = d.drop(columns=["sector"])
    elif name == "empty":
        d = d.iloc[:0]
    with pytest.raises(ValueError):
        validate_frame(d)


def test_validate_frame_label_rules():
    d = generate_universe(200, 1).copy()
    with pytest.raises(ValueError):
        validate_frame(d.drop(columns=["y_spread"]), require_labels=True)
    j = d.index[d.labeled][0]
    d.loc[j, "y_spread"] = -5.0
    with pytest.raises(ValueError):
        validate_frame(d, require_labels=True)