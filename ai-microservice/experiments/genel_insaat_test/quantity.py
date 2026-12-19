"""Türkel proje dışı ölçüm. Sentetik havuz her dış eğitimde yeniden üretilir."""

import traceback
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
from engine import corruption, estimators, fit_set, points, predict
from summary import metrics, save, slices, summarize
from tables import OUT, QTY, data, quantities

from esticrete_ai import datasets as q
from esticrete_ai.cost.catalog import load_catalog


def run(task, kind):
    file = f"qty-{task}-{kind}"
    if (OUT / f"{file}.json").exists():
        return
    assumptions = load_catalog().group("varsayim")
    assert float(assumptions["sekil_katsayisi"]) == q.SHAPE_FACTOR
    assert float(assumptions["kat_yuksekligi_m"]) == q.FLOOR_HEIGHT
    p = data(task)
    y = p[task].to_numpy()
    groups = p.province.to_numpy()
    records, stress = [], []
    for f, g in enumerate(pd.unique(groups)):
        tr = np.flatnonzero(groups != g)
        te = np.flatnonzero(groups == g)
        start = perf_counter()
        x, xt, a, donors, v2 = quantities(task, tr, te, legacy=kind == "legacy")
        elapsed = perf_counter() - start
        if kind in ("product", "row"):
            x = x.assign(kat=x.kat.clip(lower=4))
            xt = xt.assign(kat=xt.kat.clip(lower=4))
        if kind == "row":
            for name, r, sec in estimators(x, a, None, ["auto", "lasso"]):
                records.append(predict(task, xt, y[te], te, r, name + "-row", sec, f))
        elif kind == "legacy":
            for name, r, sec in estimators(x, a, None, ["auto", "lasso"]):
                records.append(predict(task, xt, y[te], te, r, name, sec, f))
        else:
            records.append(points(task, te, y[te], v2, "v2", elapsed, f))
            scores, d = fit_set(
                task,
                x,
                a,
                donors,
                xt,
                y[te],
                te,
                f,
                damaged=corruption(xt, 403 + f) if kind == "raw" else None,
            )
            records.append(scores)
            stress.extend(d)
    rows = pd.concat(records, ignore_index=True)
    if kind in ("legacy", "row"):
        out = {"scores": {m: metrics(s) for m, s in rows.groupby("method")}, "slices": slices(task, rows)}
    else:
        out = summarize(task, rows, rows if stress else None, pd.concat(stress) if stress else None)
        if stress:
            out["scores"] = [s for s in out["scores"] if s["kind"] == "raw" and s["method"] != "v2"]
    save(file, out)
    print(task, kind, "OK", flush=True)


def safe(job):
    try:
        run(*job)
    except Exception as e:
        print(
            *job,
            type(e).__name__,
            [(f.name, f.lineno) for f in traceback.extract_tb(e.__traceback__)[-6:]],
            flush=True,
        )
        return False
    return True


if __name__ == "__main__":
    import sys

    jobs = [(t, k) for k in (sys.argv[1:] or ["product", "raw", "row", "legacy"]) for t in QTY]
    with ProcessPoolExecutor(min(len(jobs), 8)) as pool:
        if not all(pool.map(safe, jobs)):
            sys.exit(1)
