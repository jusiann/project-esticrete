"""Pickle'sız Random Forest: numpy tahmini sklearn'le birebir aynı."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from esticrete_ai.forest import Forest, fill, medians


def test_numpy_forest_matches_sklearn_exactly():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 5))
    x[::9, 2] = np.nan
    y = np.sin(x[:, 0]) + np.nan_to_num(x[:, 2]) * x[:, 1] + rng.normal(0, 0.1, 400)
    values = medians(x)
    rf = RandomForestRegressor(50, min_samples_leaf=3, max_features=0.5, random_state=0, n_jobs=1)
    rf.fit(fill(x, values), y)
    forest = Forest.from_sklearn(rf, values)
    x_new = rng.normal(size=(200, 5))
    x_new[::5, 3] = np.nan
    assert np.array_equal(forest.predict(x_new), rf.predict(fill(x_new, values)))
    again = Forest.from_arrays(forest.arrays())
    assert np.array_equal(again.predict(x_new), forest.predict(x_new))
    assert forest.n_trees == 50 and forest.left.dtype == np.int64
