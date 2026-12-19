"""Dağılım kayması, hacim, gruplama ve aynı eğitimde seçim kararlılığı."""

import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from engine import estimators, fit_set, label, points, predict
from summary import metrics, paired, save, slices
from tables import AREA, OUT, QTY, TASKS, data, features, product, quantities

from esticrete_ai.validation import grouped_splits


def masks(t):
    p = data(t)
    if t not in QTY:
        for region in sorted(p.region.unique()):
            yield "region-" + region, p.region.eq(region).to_numpy()
        for year in [2019, 2020] if t in ("time", "band") else [2020, 2022]:
            yield "year-" + str(year), p.start_year.gt(year).to_numpy()
        for cat in ["private", "public"]:
            yield "owner-" + cat, p.ownership.eq(cat).to_numpy()
        smallest = p.groupby("province").size().sort_values(kind="stable").index[:5]
        yield "small", p.province.isin(smallest).to_numpy()
    yield "large", p[AREA].ge(p[AREA].quantile(0.9)).to_numpy()


def summary(t, rows):
    p = data(t)
    result = {}
    base = rows[rows.method == product(t)]
    for m, s in rows.groupby("method"):
        result[m] = {**metrics(s), **paired(s, base, p)}
    return result


def fit_once(t, tr, te, f, mode):
    p = data(t)
    if t in QTY:
        x, xt, a, g, v = quantities(t, tr, te)
        x = x.assign(kat=x.kat.clip(lower=4))
        xt = xt.assign(kat=xt.kat.clip(lower=4))
        y = p[t].to_numpy()[te]
        scores, _ = fit_set(t, x, a, g, xt, y, te, f, full=False)
        return pd.concat([scores, points(t, te, y, v, "v2", 0, f)])
    x, _, y = features(t, tr, mode)
    scores, _ = fit_set(t, x.iloc[tr], y[tr], p.province.to_numpy()[tr], x.iloc[te], y[te], te, f, full=False)
    return scores


def shifts(t):
    out = []
    p = data(t)
    for key, mask in masks(t):
        tr, te = np.flatnonzero(~mask), np.flatnonzero(mask)
        if min(len(te), len(tr)) < 20:
            out.append(dict(test=key, n="n<20"))
            continue
        if p.iloc[tr].province.nunique() < 5:
            out.append(dict(test=key, n="grup yetersiz"))
            continue
        if key.startswith("region"):
            assert set(p.province.iloc[tr]).isdisjoint(p.province.iloc[te])
        rows = fit_once(t, tr, te, 0, key)
        out.append(dict(test=key, n=len(te), scores=summary(t, rows)))
    return out


def volume(t, pct):
    p = data(t)
    g = p.province.to_numpy()
    if t in QTY:
        splits = [(np.flatnonzero(g != v), np.flatnonzero(g == v)) for v in pd.unique(g)]
    else:
        splits = list(grouped_splits(g))
    rows = []
    sizes = []
    for f, (train, te) in enumerate(splits):
        order = np.random.default_rng(403 + f).permutation(train)
        tr = np.sort(order[: round(len(order) * pct / 100)])
        if len(tr) < 20:
            return dict(n="n<20")
        if len(np.unique(g[tr])) < 5:
            return dict(n="grup yetersiz")
        assert set(g[tr]).isdisjoint(g[te])
        sizes.append(len(tr))
        rows.append(fit_once(t, tr, te, f, f"vol-{pct}"))
    return dict(n=float(np.mean(sizes)), scores=summary(t, pd.concat(rows)))


def same_data(t):
    p = data(t)
    if t in QTY:
        x, _, y, g, _ = quantities(t, np.arange(len(p)), np.array([], int))
        x = x.assign(kat=x.kat.clip(lower=4))
    else:
        x, _, y = features(t, np.arange(len(p)))
        g = p.province.to_numpy()
    choices = []
    for seed in range(5):
        rng = np.random.default_rng(403 + seed)
        order = rng.permutation(len(x))
        _, codes = np.unique(g, return_inverse=True)
        new = rng.permutation(codes.max() + 1)[codes]
        # Üyelik korunur, karıştırılan grupların ve RF bootstrap satırlarının sırası yenilenir.
        choices.append(
            {
                m: label(r)
                for m, r, _ in estimators(x.iloc[order], y[order], new[order], ["auto", "auto-se", "linear"])
            }
        )
    return {
        k: dict(changes=sum(c[k] != choices[0][k] for c in choices[1:]), unique=len({c[k] for c in choices}))
        for k in choices[0]
    }


def row_calibration(t, legacy=False):
    p = data(t)
    g = p.province.to_numpy()
    rows = []
    for f, (a, b) in enumerate(grouped_splits(g)):
        x, _, y = features(t, a, legacy=legacy)
        for m, r, sec in estimators(x.iloc[a], y[a], g[a] if legacy else None, ["auto", "linear", "lasso"]):
            rows.append(predict(t, x.iloc[b], y[b], b, r, m if legacy else m + "-row", sec, f))
    all_rows = pd.concat(rows, ignore_index=True)
    return dict(
        scores={m: metrics(v) for m, v in all_rows.groupby("method")},
        slices=slices(t, all_rows) if not legacy else [],
    )


def first_pass(t):
    """C4 ilk ölçüm. Tabloyu terminal özetinden bağımsız kur, yalnız temiz örnekleri al."""
    from esticrete_ai.regressor import EsticreteRegressor

    p = data(t)
    g = p.province.to_numpy()
    rows = []
    if t in QTY:
        indices = [(np.flatnonzero(g != v), np.flatnonzero(g == v)) for v in pd.unique(g)]
    else:
        indices = list(grouped_splits(g))
    for f, (a, b) in enumerate(indices):
        if t in QTY:
            x, xt, y, groups, _ = quantities(t, a, b, legacy=True)
            pairs = [("auto", x, xt)]
            target = p[t].to_numpy()[b]
        else:
            x, z, truth = features(t, a, legacy=t == "band")
            y = np.exp(np.log(truth[a]))
            target = truth[b]
            groups = g[a]
            pairs = [("auto", x.iloc[a], x.iloc[b]), ("raw", z.iloc[a], z.iloc[b])]
        for name, train, test in pairs:
            r = EsticreteRegressor(inner_repeats=1).fit(train, y, groups=groups, target="log")
            rows.append(predict(t, test, target, b, r, name, fold=f))
    return {k: metrics(part) for k, part in pd.concat(rows).groupby("method")}


def job(pair):
    t, kind = pair
    filename = f"{kind}-{t}"
    if (OUT / f"{filename}.json").exists():
        return True
    try:
        if kind == "first":
            result = first_pass(t)
        elif kind == "shift":
            result = shifts(t)
        elif kind.startswith("volume"):
            result = volume(t, int(kind.split("-")[1]))
        elif kind == "stability":
            result = same_data(t)
        else:
            result = row_calibration(t, kind == "legacy")
        save(filename, result)
        print(t, kind, "OK", flush=True)
        return True
    except Exception as exc:
        print(
            t,
            kind,
            type(exc).__name__,
            [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)[-6:]],
            flush=True,
        )
        return False


def jobs():
    result = [("band", "legacy")] + [(t, "first") for t in [*TASKS, *QTY] if not t.endswith("-area")]
    for kind in ["shift", "row", "stability", "volume-50", "volume-25", "volume-10"]:
        result.extend((t, kind) for t in [*TASKS, *QTY] if t not in QTY or kind != "row")
    return result


if __name__ == "__main__":
    requested = [v for v in jobs() if not sys.argv[1:] or v[1] in sys.argv[1:]]
    with ProcessPoolExecutor(8) as pool:
        outcomes = list(pool.map(job, requested))
    sys.exit(0 if all(outcomes) else 1)
