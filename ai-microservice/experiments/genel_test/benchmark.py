"""Her işlem yalnız bir dış katı görür. Ürün dosyası açılmaz."""

import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from sample import NAMES, OUT, split
from sklearn.metrics import r2_score

from esticrete_ai.regressor import EsticreteRegressor

PIECES = OUT / "folds"
PIECES.mkdir(exist_ok=True)
MODELS = ["auto", "1se", "linear", "lasso"]


def metrics(y, p, pos):
    e = np.abs(p - y)
    d = dict(mae=e.mean(), rmse=np.sqrt((e**2).mean()), r2=r2_score(y, p))
    if pos:
        d["mdape"] = 100 * np.median(e / y)
    return d


def measure(job):
    name, i, method = job
    path = PIECES / f"{name}-{i}-{method}.json"
    if path.exists():
        json.loads(path.read_text())
        return
    x, y, g, test, truth, positive = split(name, i)
    r = EsticreteRegressor(rule="1se" if method == "1se" else "min")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t = time.perf_counter()
        r.fit(x, y, groups=g, recipe="auto" if method == "1se" else method)
        fit = time.perf_counter() - t
        t = time.perf_counter()
        p = r.predict(test)
        pred = time.perf_counter() - t
        lo, mid, hi = r.predict_interval(test).T
    assert np.array_equal(mid, p) and np.isfinite([lo, mid, hi]).all()
    bad = int(((lo > mid) | (mid > hi)).sum())
    ckpt = r.save_pretrained(OUT / f"fold-{i}-{name}-{method}.ckpt")
    d = dict(
        name=name,
        fold=i,
        method=method,
        fit=fit,
        pred=pred * 1000,
        size=ckpt.stat().st_size / 1024,
        coverage=100 * ((lo <= truth) & (truth <= hi)).mean(),
        width=(hi - lo).mean(),
        bad=bad,
        n=len(test),
        transform=r.fitted_.target["transform"],
        cols=len(r.fitted_.encoder.output_names),
        selection=r.selection_,
        warnings=sorted(set(w.category.__name__ for w in caught)),
        **metrics(truth, p, positive),
    )
    path.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False))
    return (name, i, method, round(fit, 2))


def jobs():
    order = [
        "f5000-0",
        "f5000-1",
        "diabetes",
        "linnerud",
        "calories",
        "menu",
        "signed",
        "demand",
        "f200-0",
        "f200-1",
        "f1000-0",
        "f1000-1",
    ]
    assert set(order) == set(NAMES)
    return [(n, i, m) for i in range(15) for m in MODELS for n in order]


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        for future in as_completed([pool.submit(measure, j) for j in jobs()]):
            if result := future.result():
                print(*result, flush=True)
