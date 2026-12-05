"""Ürün dışı analiz kodu (experiments/): sıfırdan gradient descent ve Efron–Petrosian."""

import numpy as np
from efron_petrosian import efron_petrosian
from linear_gd import GradientDescentRegressor
from sklearn.linear_model import LinearRegression


def test_gradient_descent_matches_closed_form():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = X @ np.array([2.0, -1.0, 0.5]) + 3.0 + rng.normal(scale=0.1, size=200)
    gd = GradientDescentRegressor(learning_rate=0.1, n_iter=5000).fit(X, y)
    ref = LinearRegression().fit(X, y)
    assert np.allclose(gd.coef_, ref.coef_, atol=1e-4)
    assert abs(gd.intercept_ - ref.intercept_) < 1e-4
    assert gd.loss_history_[-1] < gd.loss_history_[0]


def test_efron_petrosian_recovers_distribution_under_double_truncation():
    rng = np.random.default_rng(3)
    n = 60000
    true = rng.geometric(0.15, n).clip(max=30)
    start = rng.integers(25, 60, n)  # yeni projeler ağırlıkta: gözlenen süreler kısa tarafa kayar
    first_end, last_end = 30, 62
    seen = (start + true >= first_end) & (start + true <= last_end)
    t, s = true[seen], start[seen]
    support, f, selection = efron_petrosian(t, np.maximum(1, first_end - s), last_end - s)
    naive_error = abs(t.mean() - true.mean())
    corrected_error = abs(float(support @ f) - true.mean())
    assert naive_error > 0.3
    assert corrected_error < naive_error / 3
    assert ((selection > 0) & (selection <= 1 + 1e-9)).all()
