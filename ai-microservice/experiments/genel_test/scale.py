"""Her ölçüm ayrı sürecin high-water RSS değerini içerir."""

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sample import OUT, SEED

from esticrete_ai.regressor import EsticreteRegressor


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        1024**2 if sys.platform == "darwin" else 1024
    )


def run(recipe, n, k):
    rng = np.random.default_rng(SEED)
    x = pd.DataFrame({f"c{i}": "v" + pd.Series(rng.integers(0, 25, n)).astype(str) for i in range(k)})
    x["q"] = rng.normal(size=n)
    y = 20 + 2 * x.q + 3 * (x.c0 == "v3") + rng.normal(size=n)
    t = time.perf_counter()
    baseline = rss()
    reg = EsticreteRegressor().fit(x, y, recipe=recipe)
    elapsed = time.perf_counter() - t
    start = time.perf_counter()
    p = reg.predict(x)
    predict = time.perf_counter() - start
    assert np.isfinite(p).all()
    result = dict(
        recipe=recipe,
        n=n,
        cols=len(reg.fitted_.encoder.output_names),
        fit=elapsed,
        pred=predict,
        base=baseline,
        peak=rss(),
        candidates=len(reg.selection_),
        choice=reg.fitted_.metadata["chosen"],
    )
    print(result, flush=True)
    (OUT / f"scale-{n}-{k}-{recipe}.json").write_text(json.dumps(result))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        for r in ("lasso", "linear", "auto"):
            for n, k in [(2000, 4), (20000, 4)]:
                path = OUT / f"scale-{n}-{k}-{r}.json"
                if path.is_file():
                    prior = json.loads(path.read_text())
                    assert prior["n"] == n and prior["recipe"] == r and prior["cols"] == 1 + 25 * k
                    continue
                limit = "3" if r == "auto" and n == 20000 else "1"
                subprocess.run(
                    [sys.executable, __file__, r, str(n), str(k)],
                    check=True,
                    env=dict(os.environ, LOKY_MAX_CPU_COUNT=limit),
                )
