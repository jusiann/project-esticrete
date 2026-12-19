"""Aynı kat üzerinde önbelleksiz API ile eşitlik ve sentetik sınır denetimleri."""

import numpy as np
import pandas as pd
from engine import estimators
from summary import save
from tables import ROOT, TASKS, data, features

from esticrete_ai.regressor import EsticreteRegressor
from esticrete_ai.validation import grouped_splits


def audit():
    g = data("time").province.to_numpy()
    tr, te = next(iter(grouped_splits(g)))
    x, _, y = features("time", tr)
    methods = ["auto", "auto-se", "linear", "linear-se", "lasso"]
    for name, r, _ in estimators(x.iloc[tr], y[tr], g[tr], methods):
        direct = EsticreteRegressor(rule="1se" if name.endswith("-se") else "min").fit(
            x.iloc[tr], y[tr], groups=g[tr], target="log", recipe=name.split("-")[0]
        )
        assert np.array_equal(direct.predict_interval(x.iloc[te]), r.predict_interval(x.iloc[te]))
        assert direct.selection_ == r.selection_
    import sys

    sys.path.insert(0, str(ROOT / "experiments"))
    import yontemler

    for task in TASKS:
        groups = data(task).province.to_numpy()
        train, test = next(iter(grouped_splits(groups)))
        features_x, _, target = features(task, train)
        candidate = EsticreteRegressor().fit(
            features_x.iloc[train], target[train], groups=groups[train], recipe="lasso"
        )
        baseline = yontemler.lasso().fit(features_x.iloc[train], np.log(target[train]))
        assert np.allclose(
            candidate.predict(features_x.iloc[test]),
            np.exp(baseline.predict(features_x.iloc[test])),
            rtol=1e-10,
            atol=1e-12,
        )
    x = pd.DataFrame({"x": np.ones(41)})
    y = np.r_[np.ones(40), 1000.0]
    g = np.r_[np.repeat(np.arange(4), 10), 4]
    r = EsticreteRegressor().fit(x, y, groups=g, recipe="lasso")
    b = r.predict_interval(x)
    assert np.isfinite(r.predict(x.assign(x=np.nan))).all()
    try:
        r.predict(x.drop(columns="x"))
    except KeyError:
        pass
    else:
        raise AssertionError("Sütun sözleşmesi değişti")
    save(
        "audit", dict(identical=len(methods), baselines=len(TASKS), inversion=bool((b[:, 1] > b[:, 2]).any()))
    )
    x = pd.DataFrame({"area": np.arange(1.0, 101.0)})
    r = EsticreteRegressor().fit(x, x.area, recipe="lasso")
    assert not np.isfinite(r.predict(pd.DataFrame({"area": [1e6]}))).all()
    print("API OK")


if __name__ == "__main__":
    audit()
