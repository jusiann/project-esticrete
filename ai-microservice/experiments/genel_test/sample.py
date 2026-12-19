"""Dış tablo okuma yok. Her çağrı aynı örnekleri oluşturur."""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes, load_linnerud, make_friedman1, make_regression
from sklearn.model_selection import RepeatedKFold

from esticrete_ai.validation import grouped_splits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/outputs/raporlar/genel-test"
if run_id := os.getenv("ESTICRETE_RUN_ID"):
    if not re.fullmatch("[a-z0-9]+(-[a-z0-9]+)*", run_id):
        raise ValueError("ESTICRETE_RUN_ID için küçük harf, sayı ve tire kullanın")
    OUT = OUT / run_id
OUT.mkdir(parents=True, exist_ok=True)
SEED = 403
NAMES = ["diabetes", "linnerud", "calories", "menu", "signed", "demand"] + [
    f"f{n}-{s}" for n in (200, 1000, 5000) for s in (0, 1)
]


def dataset(name):
    rng = np.random.default_rng(SEED)
    groups = None
    if name == "diabetes":
        x, y = load_diabetes(return_X_y=True, as_frame=True, scaled=False)
    elif name == "linnerud":
        x, targets = load_linnerud(return_X_y=True, as_frame=True)
        y = targets["Waist"]
    elif name.startswith("f"):
        n, s = map(int, name[1:].split("-"))
        x, y = make_friedman1(n_samples=n, n_features=5, noise=s, random_state=SEED)
    elif name == "signed":
        x, y = make_regression(
            n_samples=360, n_features=6, n_informative=4, noise=10, bias=-20, random_state=SEED
        )
        y[0] = 0
    elif name == "calories":
        n = 480
        k = rng.integers(4, size=n)
        patterns = [[2, 5, 1, 3], [4, 2, 3, 6], [1, 4, 1, 12], [1, 2, 5, 4]]
        p, c, f, _ = (100 * np.array([rng.dirichlet(patterns[i]) for i in k])).T
        x = pd.DataFrame(
            dict(
                protein=p,
                carbs=c,
                fat=f,
                sugar=c * rng.uniform(0, 0.5, n),
                fiber=c * rng.uniform(0, 0.25, n),
                category=np.array(["tahıl", "süt", "sebze", "çerez"])[k],
            )
        )
        x.loc[::9, "fiber"] = np.nan
        x.loc[::13, "category"] = None
        y = np.maximum(1, 4 * p + 4 * c + 9 * f + rng.normal(0, 5, n))
    elif name == "menu":
        groups = np.repeat(np.arange(40), 8)
        n = len(groups)
        k = rng.integers(3, size=n)
        qty = rng.uniform(100, 500, n)
        prep = rng.integers(5, 65, n)
        x = pd.DataFrame(dict(grams=qty, minutes=prep, course=np.array(["çorba", "ana", "tatlı"])[k]))
        y = (12 + qty * 0.05 + prep * 0.5 + np.array([0, 25, 5])[k]) * np.exp(
            rng.normal(0, 0.24, 40)[groups] + rng.normal(0, 0.05, n)
        )
    elif name == "demand":
        n = 400
        k = rng.integers(18, size=n)
        x = pd.DataFrame(
            dict(
                item="sku-" + pd.Series(k).astype(str),
                price=rng.uniform(1, 20, n),
                season=rng.choice(["kış", "yaz", "bahar"], n),
                stock=rng.integers(1, 60, n).astype(float),
                channel=rng.choice(list("ABCDE"), n),
            )
        )
        y = rng.poisson(np.exp(3 - 0.08 * x.price + 0.3 * (x.season == "yaz") + rng.normal(0, 0.45, 18)[k]))
        x = x.mask(rng.random(x.shape) < 0.18)
    else:
        raise KeyError(name)
    x = pd.DataFrame(x)
    x.columns = x.columns.map(str)
    return x, np.asarray(y, dtype=float), groups


def split(name, fold):
    x, y, g = dataset(name)
    folds = (
        RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(x)
        if g is None
        else grouped_splits(g, seed=SEED)
    )
    a, b = list(folds)[fold]
    assert not np.intersect1d(a, b).size
    if g is not None:
        assert not np.intersect1d(g[a], g[b]).size
    return x.iloc[a], y[a], None if g is None else g[a], x.iloc[b], y[b], bool((y > 0).all())
