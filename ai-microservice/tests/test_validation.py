"""Doğrulama çekirdeği: gruplu bölme ve yuvarlama kuralı."""

import numpy as np

from esticrete_ai.loglinear import interval_bounds, rounded_point
from esticrete_ai.validation import grouped_splits


def test_grouped_splits_keep_groups_apart():
    groups = np.repeat(np.arange(12), 5)
    folds = list(grouped_splits(groups))
    assert len(folds) == 15  # 5 kat × 3 tekrar
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
    for r in range(3):  # her tekrarda her satır bir kez testte
        tests = np.concatenate([test for _, test in folds[5 * r : 5 * r + 5]])
        assert sorted(tests) == list(range(len(groups)))


def test_interval_bounds_rounding_rule():
    center = np.log(np.array([0.2, 3.4, 10.0]))
    point = rounded_point(center)
    lower, upper = interval_bounds(center, -0.5, 0.5)
    assert (point >= 1).all() and (lower >= 1).all()
    assert (lower <= point).all() and (point <= upper).all()
    assert np.array_equal(lower, np.round(lower)) and np.array_equal(upper, np.round(upper))
    low_c, high_c = interval_bounds(center, -0.5, 0.5, integer=False)
    assert np.allclose(low_c, np.exp(center - 0.5)) and np.allclose(high_c, np.exp(center + 0.5))
