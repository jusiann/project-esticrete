"""Yalnız anonim toplu özetler. Eşik tekrarlanan test sayısına değil benzersiz satıra uygulanır."""

import json

import numpy as np
import pandas as pd
from tables import AREA, OUT, QTY, data, product


def save(name, result):
    text = json.dumps(result, ensure_ascii=False, allow_nan=False)
    (OUT / f"{name}.json").write_text(text)


def metrics(s):
    n = s.i.nunique()
    if n < 20:
        return {"n": "n<20"}
    e = s.err.to_numpy()
    r = dict(
        n=int(n),
        mae=float(s.ae.mean()),
        rmse=float(np.sqrt(np.mean(e**2))),
        bias=float(e.mean()),
        mdape=float(s.ape.median()),
        mape=float(s.ape.mean()),
        seconds=float(s.groupby("fold").sec.first().mean()),
    )
    if s.y.var() > 0:
        r["r2"] = float(1 - np.mean(e**2) / s.y.var(ddof=0))
    if s.width.notna().all():
        r.update(coverage=float(s.cover.mean()), width=float(s.width.mean()), ordered=bool(not s.bad.any()))
        if s.width.std() > 1e-10 and s.ae.std() > 1e-10:
            r["corr"] = float(s.width.corr(s.ae, method="spearman"))
    return r


def paired(s, base, p):
    assert np.array_equal(s.i, base.i) and np.allclose(s.y, base.y)
    sample = pd.DataFrame(dict(group=p.province.to_numpy()[s.i], delta=s.ae.to_numpy() - base.ae.to_numpy()))
    agg = sample.groupby("group").delta.agg(["sum", "size"]).to_numpy()
    r = np.random.default_rng(403).integers(len(agg), size=(1000, len(agg)))
    sums = agg[r].sum(axis=1)
    lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
    return dict(delta=float(sample.delta.mean()), lo=float(lo), hi=float(hi))


def slices(task, allrows):
    p = data(task)
    labels = {
        "all": pd.Series("tümü", index=p.index),
        "area": pd.qcut(p[AREA], 4, labels=False, duplicates="drop").map(lambda x: f"Q{x + 1}"),
    }
    if task not in QTY:
        labels.update(
            province=p.province,
            owner=p.ownership,
            region=p.region,
            year=p.start_year,
            floor=pd.cut(p.floor_count, [0, 5, 10, 20, np.inf], labels=["1–5", "6–10", "11–20", "21+"])
            .astype(str)
            .fillna("eksik"),
        )
    result = []
    for col, v in labels.items():
        small = False
        for key, ix in v.groupby(v, observed=True).groups.items():
            if len(ix) < 20:
                small = True
                continue
            part = allrows[allrows.i.isin(ix)]
            for m, s in part.groupby("method"):
                if s.i.nunique() < 20:
                    small = True
                    continue
                dominant = s.choice.value_counts()
                result.append(
                    dict(
                        kind=col,
                        group=str(key),
                        model=m,
                        **metrics(s),
                        p10=float(s.err.quantile(0.1)),
                        p50=float(s.err.median()),
                        p90=float(s.err.quantile(0.9)),
                        top=str(dominant.index[0]),
                        share=float(100 * dominant.iloc[0] / len(s)),
                    )
                )
        if small:
            result.append(dict(kind=col, group="n<20", n="n<20"))
    return result


def summarize(task, rows, raw=None, stress=None):
    p = data(task)
    base = rows[rows.method == product(task)]
    out = {"scores": [], "damage": []}
    for kind, frame in [("product", rows), ("raw", raw)]:
        if frame is None:
            continue
        for name, s in frame.groupby("method"):
            out["scores"].append(dict(kind=kind, method=name, **metrics(s), **paired(s, base, p)))
    out["slices"] = slices(
        task, rows[rows.method.isin({product(task), "lasso", "auto", "auto-row", "lasso-row"})]
    )
    out["selection"] = {}
    for name in ["auto", "auto-se", "linear", "linear-se"]:
        choices = rows[rows.method == name].groupby("fold").choice.first()
        out["selection"][name] = {str(k): int(v) for k, v in choices.value_counts().items()}
    if stress is not None:
        for (mode, name), s in stress.groupby(["mode", "method"]):
            ref = raw[raw.method == name]
            out["damage"].append(dict(mode=mode, model=name, **metrics(s), **paired(s, ref, p)))
    return out
