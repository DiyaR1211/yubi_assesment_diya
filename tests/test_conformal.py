import math

import numpy as np
import pytest

from src.conformal import MondrianConformal, conformal_quantile, run_aci


@pytest.mark.parametrize("n", [10, 20, 99, 150, 1000])
@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_quantile_uses_n_plus_1_correction(n, alpha):
    rng = np.random.default_rng(n)
    s = rng.random(n)
    k = math.ceil((n + 1) * (1 - alpha))
    assert conformal_quantile(s, alpha) == np.sort(s)[k - 1]


def test_quantile_differs_from_naive_index():
    # naive ceil(n*(1-alpha)) would return 9.0 here; the correct answer is 10.0
    assert conformal_quantile(np.arange(1, 11), 0.1) == 10.0
    assert conformal_quantile(np.arange(1, 21), 0.1) == 19.0
    assert conformal_quantile(np.arange(1, 100), 0.1) == 90.0


def test_too_few_scores_gives_infinite_interval():
    assert conformal_quantile(np.arange(1, 5), 0.1) == float("inf")
    assert conformal_quantile([], 0.1) == float("inf")


@pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
def test_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError):
        conformal_quantile([1.0, 2.0, 3.0], alpha)


def test_marginal_coverage_guarantee_holds_and_is_not_trivial():
    rng = np.random.default_rng(0)
    trials, n_cal, alpha = 4000, 200, 0.1
    hit = 0
    for _ in range(trials):
        cal = np.abs(rng.normal(size=n_cal))
        test = abs(rng.normal())
        hit += test <= conformal_quantile(cal, alpha)
    cov = hit / trials
    tol = 3 * math.sqrt(alpha * (1 - alpha) / trials)
    assert cov >= 1 - alpha - tol          # guarantee holds
    assert cov <= 1 - alpha + 0.02         # and the interval is not wastefully wide


def test_mondrian_buckets_are_separate_and_thin_buckets_fall_back():
    rng = np.random.default_rng(1)
    scores = np.concatenate([rng.uniform(0, 1, 1000), rng.uniform(0, 10, 1000),
                             rng.uniform(0, 100, 10)])
    buckets = np.concatenate([np.zeros(1000), np.ones(1000), np.full(10, 2)]).astype(int)
    mc = MondrianConformal(min_bucket=50).fit(scores, buckets)
    q0, q1 = mc.bucket_quantile(0, 0.1), mc.bucket_quantile(1, 0.1)
    assert q0 < 1.0 < q1                                   # buckets differ
    glob = conformal_quantile(scores, 0.1)
    assert mc.bucket_quantile(2, 0.1) == glob              # thin bucket -> global
    assert mc.bucket_quantile(7, 0.1) == glob              # unseen bucket -> global
    assert mc.max_quantile(0.1) >= max(q0, q1, glob)
    assert np.allclose(mc.quantiles(np.array([0, 1, 0]), 0.1), [q0, q1, q0])


def _drifting_stream(T, seed, final_scale):
    rng = np.random.default_rng(seed)
    mu = np.full(T, 100.0)
    sigma = np.ones(T)
    scale = np.linspace(1.0, final_scale, T)
    y = mu + rng.normal(size=T) * scale
    cal = np.abs(rng.normal(size=500))
    return mu, sigma, y, cal


def test_aci_recovers_coverage_where_static_conformal_fails():
    T, alpha = 3000, 0.1
    mu, sigma, y, cal = _drifting_stream(T, 3, final_scale=4.0)
    q = conformal_quantile(cal, alpha)
    static = (np.abs(y - mu) <= q * sigma)
    r = run_aci(mu, sigma, y, cal, alpha=alpha)
    last = slice(-T // 4, None)
    assert static[last].mean() < 0.6        # the shift really breaks static intervals
    assert r.covered[last].mean() > 0.80    # ACI repairs it


def test_aci_on_stationary_data_stays_near_target():
    T, alpha = 4000, 0.1
    mu, sigma, y, cal = _drifting_stream(T, 4, final_scale=1.0)
    r = run_aci(mu, sigma, y, cal, alpha=alpha)
    assert abs(r.covered.mean() - (1 - alpha)) < 0.03


def test_aci_intervals_are_finite_and_ordered():
    mu, sigma, y, cal = _drifting_stream(1000, 5, final_scale=3.0)
    r = run_aci(mu, sigma, y, cal)
    assert np.all(np.isfinite(r.lo)) and np.all(np.isfinite(r.hi))
    assert np.all(r.lo <= r.hi)