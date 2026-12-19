"""Yeniden yüklenen tüm dış kat paketlerinden skorları ve test ayrımını doğrula."""

import json
from collections import Counter

import numpy as np
from benchmark import MODELS, PIECES, metrics
from checks import archive, bits
from sample import NAMES, OUT, dataset, split

from esticrete_ai.regressor import EsticreteRegressor


def verify(name, i):
    _, train_y, _, test, truth, pos = split(name, i)
    kinds = []
    for method in MODELS:
        path = OUT / f"fold-{i}-{name}-{method}.ckpt"
        logged = json.loads((PIECES / f"{name}-{i}-{method}.json").read_text())
        assert archive(path)[0] and logged["size"] * 1024 == path.stat().st_size
        loaded = EsticreteRegressor.from_pretrained(path)
        assert loaded.task_names == ["ozel"]
        kinds.append(loaded.tasks["ozel"]["kind"])
        assert logged["transform"] == ("log" if (train_y > 0).all() else "standard")
        p = loaded.predict(test, task="ozel")
        lo, mid, hi = loaded.predict_interval(test, task="ozel").T
        assert bits(p, mid) and np.isfinite([lo, mid, hi]).all()
        values = metrics(truth, p, pos)
        values.update(
            coverage=100 * ((lo <= truth) & (truth <= hi)).mean(),
            width=(hi - lo).mean(),
            bad=int(((lo > mid) | (mid > hi)).sum()),
            n=len(test),
        )
        assert ("mdape" in logged) == pos
        for k, value in values.items():
            np.testing.assert_allclose(logged[k], value, atol=1e-10, rtol=1e-10, err_msg=f"{path.name} · {k}")
    return kinds, test.index.to_numpy()


def main():
    counts = Counter()
    for name in NAMES:
        x, _, _ = dataset(name)
        for repeat in range(3):
            indices = []
            for i in range(repeat * 5, (repeat + 1) * 5):
                kinds, test = verify(name, i)
                counts.update(kinds)
                indices.extend(test)
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(x)))
        print(name, counts.total(), flush=True)
    assert counts.total() == len(MODELS) * len(NAMES) * 15
    (OUT / "verified.json").write_text(json.dumps(counts))


if __name__ == "__main__":
    main()
