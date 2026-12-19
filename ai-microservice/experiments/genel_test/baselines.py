"""Bağımsız sklearn karşılaştırması. Kodlama yalnız dış eğitimde öğrenilir."""

import json
import time
import warnings

import numpy as np
import pandas as pd
from benchmark import PIECES, metrics
from sample import NAMES, split
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from esticrete_ai.regressor import EsticreteRegressor


def compare(name, i):
    x, y, g, test, truth, pos = split(name, i)
    cv = list(
        KFold(5, shuffle=True, random_state=0).split(x)
        if g is None
        else GroupKFold(5, shuffle=True, random_state=0).split(x, groups=g)
    )
    methods = {
        "Median": DummyRegressor(strategy="median"),
        "OLS": LinearRegression(),
        "RidgeCV": RidgeCV(alphas=np.logspace(-4, 4, 17), cv=cv, scoring="neg_mean_absolute_error"),
        "LassoCV": LassoCV(cv=cv, max_iter=10000),
        "RF": RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1),
        "HGB": HistGradientBoostingRegressor(random_state=0),
    }
    for method, model in methods.items():
        if (path := PIECES / f"{name}-{i}-{method}.json").exists():
            continue
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t = time.perf_counter()
            if method == "Median":
                model.fit(x, y)
            else:
                train = pd.get_dummies(x, dtype=float)
                model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model).fit(train, y)
            fit = time.perf_counter() - t
            t = time.perf_counter()
            a = (
                test
                if method == "Median"
                else pd.get_dummies(test, dtype=float).reindex(columns=train.columns, fill_value=0)
            )
            p = model.predict(a)
            pred = time.perf_counter() - t
        d = dict(
            name=name,
            fold=i,
            method=method,
            fit=fit,
            pred=pred * 1000,
            n=len(test),
            warnings=sorted(set(w.category.__name__ for w in caught)),
            **metrics(truth, p, pos),
        )
        path.write_text(json.dumps(d, allow_nan=False))
    if name == "calories" and not (PIECES.parent / f"food-{i}.json").is_file():
        formula = 4 * test.protein + 4 * test.carbs + 9 * test.fat
        reg = EsticreteRegressor().fit(x, y, recipe="linear", target="raw")
        d = {
            "atwater": metrics(truth, formula.to_numpy(), pos),
            "raw": metrics(truth, reg.predict(test), pos),
        }
        (PIECES.parent / f"food-{i}.json").write_text(json.dumps(d))


if __name__ == "__main__":
    for i in range(15):
        for name in NAMES:
            compare(name, i)
            print(name, i, flush=True)
