"""Ana tabloda öne çıkan yalnız alan daire adayı için keşif amaçlı ek kontrol."""

import numpy as np
from engine import estimators, predict
from summary import metrics, paired, save
from tables import data, features
from transfer import masks


def run():
    t = "unit-area"
    p = data(t)
    g = p.province.to_numpy()
    results = []
    for key, mask in masks(t):
        tr, te = np.flatnonzero(~mask), np.flatnonzero(mask)
        if min(len(tr), len(te)) < 20:
            results.append(dict(test=key, n="n<20"))
            continue
        if len(np.unique(g[tr])) < 5:
            results.append(dict(test=key, n="grup yetersiz"))
            continue
        x, _, y = features(t, tr, key)
        predictions = {
            name: predict(t, x.iloc[te], y[te], te, reg, name, sec)
            for name, reg, sec in estimators(x.iloc[tr], y[tr], g[tr], ["linear", "lasso"])
        }
        a, b = predictions["linear"], predictions["lasso"]
        results.append(dict(test=key, **metrics(a), **paired(a, b, p), base=metrics(b)["mae"]))
    save("candidate", results)


if __name__ == "__main__":
    run()
