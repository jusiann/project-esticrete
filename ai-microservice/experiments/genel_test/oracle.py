"""Her gerçek adayın dış MAE'sini seçim bittikten sonra hesapla. Seçime geri besleme yok."""

import json
import warnings

import numpy as np
from benchmark import PIECES
from sample import NAMES, OUT, split
from sklearn.exceptions import ConvergenceWarning

from esticrete_ai.regressor import (
    ALPHAS,
    FOREST_GRID,
    _forest_maker,
    _linear_candidates,
    _linear_maker,
    _target_forward,
    _target_inverse,
)
from esticrete_ai.tabular import TableEncoder


def label(e):
    if "alpha" in e:
        return f"{e['tarif']}({e['alpha']})"
    if "max_features" in e:
        return f"orman({e['min_samples_leaf']},{e['max_features']})"
    return e["tarif"]


def audit(name, i):
    fits = {m: json.loads((PIECES / f"{name}-{i}-{m}.json").read_text()) for m in ("auto", "linear", "1se")}
    x, y, _, test, truth, _ = split(name, i)
    z, info = _target_forward(y, "auto")
    learn = np.log(z) if info["transform"] == "log" else z
    enc = TableEncoder.fit(x.reset_index(drop=True))
    a, b = enc.transform(x), enc.transform(test)
    entries = fits["auto"]["selection"]
    cand = _linear_candidates(enc, a, ALPHAS)
    k = len(cand)
    assert len(entries) == k + len(FOREST_GRID) + 1
    assert all(
        {j: v for j, v in e.items() if j != "secildi"} == {j: v for j, v in f.items() if j != "secildi"}
        for e, f in zip(entries, fits["1se"]["selection"], strict=True)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pred = [_linear_maker(*c[1:])(a, learn)(b) for c in cand]
        pred.extend(_forest_maker(p, 200)(a, learn)(b) for p in FOREST_GRID)
    lin = min(range(k), key=lambda j: entries[j]["mae"])
    tree = min(range(k, len(pred)), key=lambda j: entries[j]["mae"])
    pred.append((pred[lin] + pred[tree]) / 2)
    scores = np.abs(_target_inverse(np.asarray(pred), info) - truth).mean(axis=1)
    result = {"scores": dict(zip(map(label, entries), scores.tolist(), strict=True))}
    for m, fit in fits.items():
        pool = fit["selection"]
        j = next(j for j, e in enumerate(pool) if e["secildi"])
        assert label(pool[j]) == label(entries[j])
        np.testing.assert_allclose(scores[j], fit["mae"], rtol=1e-9, atol=1e-9)
        best = int(np.argmin(scores[: len(pool)]))
        result[m] = dict(
            chosen=label(pool[j]),
            family=pool[j]["tarif"],
            best=label(pool[best]),
            hit=bool(abs(scores[j] - scores[best]) < 1e-9),
            regret=float(scores[j] - scores[best]),
            converged=pool[j]["yakinsadi"],
        )
    (OUT / f"oracle-{name}-{i}.json").write_text(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    for i in range(15):
        for name in NAMES:
            path = OUT / f"oracle-{name}-{i}.json"
            if path.exists():
                json.loads(path.read_text())
                continue
            audit(name, i)
            print(name, i, flush=True)
