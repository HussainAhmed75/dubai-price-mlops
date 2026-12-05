import numpy as np

from dubai_mlops.metrics import price_metrics, psi, split_conformal_half_width


def test_perfect_prediction_has_zero_error():
    y = np.log([10_000, 12_000, 15_000])
    m = price_metrics(y, y)
    assert m["mdape_pct"] == 0 and m["within_10pct"] == 100


def test_psi_same_vs_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 20_000)
    assert psi(a, rng.normal(0, 1, 20_000)) < 0.01
    assert psi(a, rng.normal(1, 1, 20_000)) > 0.25


def test_conformal_covers_requested_share():
    r = np.random.default_rng(1).normal(0, 0.1, 5_000)
    hw = split_conformal_half_width(r, 0.8)
    assert 0.79 <= np.mean(np.abs(r) <= hw) <= 0.82
