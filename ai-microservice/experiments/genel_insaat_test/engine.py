"""Dış kat başına tek eğitim havuzu. Ortak iç tahminler yalnız aynı fit girdilerinde paylaşılır."""

from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tables import FORBIDDEN, QTY, product

import esticrete_ai.regressor as er
from esticrete_ai.tabular import TableEncoder


def label(reg):
    e = next((e for e in reg.selection_ if e["secildi"]), None)
    if e is None:
        return "lasso"
    if "alpha" in e:
        return f"{e['tarif']}·{e['alpha']}"
    if "max_features" in e:
        return f"RF·{e['min_samples_leaf']}/{e['max_features']}"
    return "topluluk"


def estimators(x, y, g, methods):
    assert not FORBIDDEN.intersection(x.columns)
    original = er._oof
    cache = []

    def reuse(splits, enc, target, make):
        nonlocal cursor, shared
        sig = (
            tuple(tuple(test) for _, test in splits),
            make.__code__.co_firstlineno,
            tuple(str(c.cell_contents) for c in make.__closure__),
        )
        if cursor < len(cache):
            key, v, seconds = cache[cursor]
            assert sig == key
            shared += seconds
        else:
            start = perf_counter()
            v = original(splits, enc, target, make)
            cache.append((sig, v, perf_counter() - start))
        cursor += 1
        return v

    for name in methods:
        rule = "1se" if name.endswith("-se") else "min"
        recipe = name.split("-")[0]
        cursor = 0
        shared = 0
        start = perf_counter()
        with patch.object(er, "_oof", reuse):
            reg = er.EsticreteRegressor(rule=rule).fit(x, y, groups=g, target="log", recipe=recipe)
        seconds = perf_counter() - start + shared
        yield name, reg, seconds


def frame(task, idx, y, b, model, seconds, choice="", fold=0):
    lo, p, hi = b.T
    assert np.isfinite(p).all()
    interval = not np.isnan(lo).all()
    if interval:
        assert np.isfinite(b).all()
        bad = (lo > p) | (p > hi)
    else:
        bad = np.zeros(len(y), bool)
    if task not in QTY and task != "band" and not task.startswith("land"):
        lo, p, hi = (np.maximum(1, np.round(v)) for v in (lo, p, hi))
    ape = 100 * np.abs(p / y - 1)
    if task == "band":
        lo, p, hi, y = map(np.log, (lo, p, hi, y))
    return pd.DataFrame(
        dict(
            i=idx,
            y=y,
            p=p,
            err=p - y,
            ae=np.abs(p - y),
            ape=ape,
            cover=100 * ((lo <= y) & (y <= hi)) if interval else np.nan,
            width=hi - lo,
            bad=bad,
            method=model,
            sec=seconds,
            choice=choice,
            fold=fold,
        )
    )


def points(task, idx, y, p, name, seconds, fold):
    return frame(task, idx, y, np.column_stack([p * np.nan, p, p * np.nan]), name, seconds, fold=fold)


def predict(task, x, y, idx, reg, name, seconds=0, fold=0):
    b = reg.predict_interval(x)
    assert np.array_equal(reg.predict(x), b[:, 1])
    return frame(task, idx, y, b, name, seconds, label(reg), fold)


def baseline(task, x, y, g, xt, yt, idx, fold):
    cv = list(GroupKFold(5).split(x, groups=g) if g is not None else KFold(5).split(x))
    options = {
        "median": None,
        "ridge": RidgeCV(alphas=np.logspace(-4, 4, 17), cv=cv, scoring="neg_mean_absolute_error"),
        "lassocv": LassoCV(cv=cv, max_iter=10000),
        "rf": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=1, random_state=0),
        "hgb": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0),
    }
    for method, m in options.items():
        start = perf_counter()
        if m is None:
            med = np.exp(np.median(np.log(y)))
            sec = perf_counter() - start
            p = np.full(len(idx), med)
        else:
            encoder = TableEncoder.fit(x)
            pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
            pipe.fit(encoder.transform(x), np.log(y))
            sec = perf_counter() - start
            p = np.exp(pipe.predict(encoder.transform(xt)))
        yield points(task, idx, yt, p, method, sec, fold)


def fit_set(task, x, y, g, xt, yt, idx, fold, full=True, damaged=None):
    rows = []
    stress = []
    methods = ["auto", "auto-se", "linear", "linear-se", "lasso"] if full else ["auto", "lasso"]
    if not full and product(task) == "linear":
        methods.append("linear")
    for name, reg, seconds in estimators(x, y, g, methods):
        rows.append(predict(task, xt, yt, idx, reg, name, seconds, fold))
        if damaged and name in ("auto", "lasso"):
            for mode, dirty in damaged.items():
                try:
                    r = predict(task, dirty, yt, idx, reg, name, fold=fold)
                except KeyError:
                    if mode != "drop":
                        raise
                    continue
                stress.append(r.assign(mode=mode))
    if full:
        rows.extend(baseline(task, x, y, g, xt, yt, idx, fold))
    return pd.concat(rows, ignore_index=True), stress


def corruption(x, seed):
    rng = np.random.default_rng(seed)
    u = rng.random(x.shape)
    out = {f"miss-{pct}": x.mask(u < pct / 100) for pct in (10, 30, 50)}
    out["drop"] = x.iloc[:, 1:]
    out["blank"] = x.assign(**{x.columns[0]: np.nan})
    if "region" in x:
        tr = str.maketrans("İıŞşğüöç", "Iis sguoc".replace(" ", ""))
        out["typo"] = x.assign(region=x.region.str.translate(tr).str.lower() + " ")
    return out
