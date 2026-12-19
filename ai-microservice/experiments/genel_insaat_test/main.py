"""Yerel bağımsız ana koşu. Yalnız görev tamamlandığında toplu sonuç yazılır."""

import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from engine import corruption, fit_set
from summary import save, summarize
from tables import OUT, TASKS, data, features

from esticrete_ai.validation import grouped_splits


def run(task):
    if (OUT / f"main-{task}.json").exists():
        return
    p = data(task)
    g = p.province.to_numpy()
    prod, raw, stress = [], [], []
    for f, (tr, te) in enumerate(grouped_splits(g)):
        assert set(g[tr]).isdisjoint(g[te])
        x, z, y = features(task, tr)
        for a, buffer in [(x, prod), (z, raw)]:
            r, d = fit_set(
                task,
                a.iloc[tr],
                y[tr],
                g[tr],
                a.iloc[te],
                y[te],
                te,
                f,
                damaged=corruption(a.iloc[te], 403 + f) if a is z else None,
            )
            buffer.append(r)
            stress.extend(d)
        print(task, f + 1, flush=True)
    save("main-" + task, summarize(task, pd.concat(prod), pd.concat(raw), pd.concat(stress)))


def safe(task):
    try:
        run(task)
    except Exception as e:
        import traceback

        print(
            task,
            type(e).__name__,
            [(f.name, f.lineno) for f in traceback.extract_tb(e.__traceback__)[-6:]],
            flush=True,
        )
        return False
    return True


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        ok = list(pool.map(safe, sys.argv[1:] or TASKS))
    if not all(ok):
        sys.exit(1)
