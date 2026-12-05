import numpy as np
import pytest

from src.bond_math import (benchmark_yield, price_from_spread,
                           price_from_yield, spread_from_price)


def brute_force_price(y, coupon, maturity):
    """Independent reference: discount every cash flow one by one."""
    r, c, n = y / 2, coupon / 2, int(round(maturity * 2))
    return sum(c / (1 + r) ** k for k in range(1, n + 1)) + 100 / (1 + r) ** n


@pytest.mark.parametrize("y", [0.01, 0.05, 0.12])
@pytest.mark.parametrize("m", [0.5, 3.0, 10.0, 30.0])
def test_par_bond_prices_at_100(y, m):
    assert price_from_yield(y, 100 * y, m) == pytest.approx(100.0, abs=1e-8)


@pytest.mark.parametrize("y", [0.0, 0.03, 0.08])
@pytest.mark.parametrize("c", [0.0, 4.5, 9.0])
@pytest.mark.parametrize("m", [0.5, 2.0, 7.5, 20.0])
def test_matches_brute_force_cashflow_sum(y, c, m):
    assert price_from_yield(y, c, m) == pytest.approx(brute_force_price(y, c, m), rel=1e-9)


def test_zero_yield_is_sum_of_cashflows():
    assert price_from_yield(0.0, 4.0, 10) == pytest.approx(140.0)


def test_price_strictly_decreasing_in_spread():
    s = np.linspace(0, 3000, 300)
    for c, m in [(2.0, 1.0), (5.0, 10.0), (8.0, 30.0)]:
        assert np.all(np.diff(price_from_spread(s, c, m)) < 0)


@pytest.mark.parametrize("s", [5.0, 50.0, 250.0, 1000.0])
@pytest.mark.parametrize("c", [2.0, 6.0])
@pytest.mark.parametrize("m", [1.0, 5.0, 10.0, 30.0])
def test_spread_price_round_trip(s, c, m):
    p = price_from_spread(s, c, m)
    assert spread_from_price(p, c, m) == pytest.approx(s, abs=1e-5)


def test_rate_shock_lowers_price():
    base = price_from_spread(100.0, 5.0, 10.0)
    assert price_from_spread(100.0, 5.0, 10.0, rate_shift_bp=100.0) < base


def test_rate_shift_moves_benchmark_exactly():
    d = benchmark_yield(5.0, 100.0) - benchmark_yield(5.0, 0.0)
    assert d == pytest.approx(0.01)


def test_higher_coupon_higher_price():
    assert price_from_yield(0.05, 6.0, 10) > price_from_yield(0.05, 4.0, 10)


def test_vectorised_equals_scalar():
    s = np.array([20.0, 150.0, 600.0])
    c = np.array([3.0, 5.0, 8.0])
    m = np.array([2.0, 7.0, 15.0])
    vec = price_from_spread(s, c, m)
    one = [float(price_from_spread(s[i], c[i], m[i])) for i in range(3)]
    assert vec == pytest.approx(one)