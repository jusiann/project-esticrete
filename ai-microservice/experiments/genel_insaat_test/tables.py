"""Güvenli yerel tablolar. Kimlikler yalnız birleştirme ve bölme anahtarıdır."""

import logging
import os
import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from esticrete_ai import datasets as q
from esticrete_ai.completion.features import TARGETS, build_features, others
from esticrete_ai.completion.model import train_completion_model
from esticrete_ai.cost.band import band_features
from esticrete_ai.cost.reference import PRICE_MONTH, direct_mid, reference_tl
from esticrete_ai.data import load_features, load_projects
from esticrete_ai.duration.features import build_features as duration
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import completion_task

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/outputs/raporlar/genel-insaat-test"
if name := os.getenv("ESTICRETE_RUN"):
    if not re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", name):
        raise ValueError("Geçersiz koşu adı")
    OUT = OUT / name
OUT.mkdir(exist_ok=True, parents=True)
FIELDS = dict(zip(["floor", "unit", "land", "block"], TARGETS, strict=True))
TASKS = ["time", "band"] + [k + s for s in ("", "-area") for k in FIELDS]
QTY = ["concrete", "steel"]
FORBIDDEN = {
    "bedel_usd",
    "referans_tl",
    "ihale_no",
    "proje_id",
    "project_id",
    "oran",
    "ratio",
    "bina",
    "artik_bina",
}
AREA = "gross_area_m2"


def product(task):
    if task in QTY:
        return "v2"
    if task in ("time", "band"):
        return "lasso"
    return completion_task(
        FIELDS[task.split("-")[0]], "area_only" if task.endswith("-area") else "full"
    ).recipe


@lru_cache
def clean():
    path = get_settings().projects_csv
    p = load_projects(path)
    extras = pd.read_csv(
        path,
        sep=";",
        usecols=["proje_id", "supheli_neden", "kohort_626", "bedel_usd", "bant_kat", "bant_daire", "oran"],
    ).set_index("proje_id")
    p = p.join(extras, on="project_id", validate="one_to_one")
    p = p.loc[p.supheli_neden.fillna("").str.strip().eq("")].reset_index(drop=True)
    assert p.project_id.is_unique
    return p


@lru_cache
def data(task):
    if task in QTY:
        t = pd.read_csv(get_settings().turkel_csv, sep=";")
        t["province"] = t.bina.str.split("-").str[0]
        t[AREA] = t.alan_m2
        t["floor_count"] = t.kat_toplam
        t["concrete"] = t.m_beton_m3 / t.alan_m2
        t["steel"] = t.m_demir_kg / t.alan_m2
        return t
    p = clean()
    if task in ("time", "band"):
        a = p[p.kohort_626.eq(1)].reset_index(drop=True)
        assert len(a) == 626 and a.oran.gt(0).all()
        if task == "time":
            a["amenity_count"] = duration(a, load_features())["amenity_count"]
        else:
            a["ref"] = [
                reference_tl(r.bedel_usd, r.start_year, r.start_quarter, PRICE_MONTH) for r in a.itertuples()
            ]
        return a
    target = FIELDS[task.split("-")[0]]
    return p[p[target].gt(0)].reset_index(drop=True)


def band_table(p, tr, mode="main", legacy=False):
    if legacy:
        return p.bant_kat, p.bant_daire, p.oran.to_numpy(float)
    train = p.iloc[tr]
    donor = clean()
    if mode.startswith("year"):
        mask = donor.start_year.le(train.start_year.max())
    elif mode.startswith("owner"):
        mask = donor.ownership.isin(train.ownership.unique())
    elif mode == "large":
        mask = donor[AREA].le(train[AREA].max())
    elif mode.startswith("vol"):
        mask = donor.project_id.isin(train.project_id)
    else:
        mask = donor.province.isin(train.province.unique())
    if mode.startswith("region"):
        mask &= donor.region.isin(train.region.unique())
    assert not donor.loc[mask, "project_id"].isin(p.drop(index=tr).project_id).any()
    fit = train_completion_model(donor[mask], targets=("floor_count", "unit_count"))
    filled = q.fill_missing(p, fit)
    den = np.array([direct_mid(r) for r in filled.itertuples()])
    return filled.floors_used, filled.units_used, p.ref.to_numpy() / den


def features(task, tr, mode="main", legacy=False):
    p = data(task)
    if task == "time":
        x = duration(p)
        x["amenity_count"] = p.amenity_count
        raw = p[[AREA, "unit_count", "block_count", "ownership", "region", "amenity_count"]]
        y = p.duration_quarters.to_numpy(float)
    elif task == "band":
        floors, units, y = band_table(p, tr, mode, legacy)
        x = band_features(p[AREA], floors, units, p.block_count.fillna(1))
        raw = pd.DataFrame(dict(area=p[AREA], floors=floors, units=units, blocks=p.block_count))
    else:
        target = FIELDS[task.split("-")[0]]
        area = task.endswith("-area")
        x = build_features(p, target, area)
        raw = p[[AREA, "region", *([] if area else others(target))]]
        y = p[target].to_numpy(float)
        assert target not in raw
    assert not FORBIDDEN.intersection(set(raw) | set(x))
    assert np.isfinite(y).all() and (y > 0).all()
    return x, raw, y


def quantities(task, tr, te, legacy=False):
    t = data(task)
    train = t.iloc[tr].reset_index(drop=True)
    hold = t.iloc[te]
    k = train.kat_toplam.to_numpy(float)
    a = train[task].to_numpy(float)
    key = "beton" if task == "concrete" else "demir"
    if legacy:
        b, c = q.ols(k, a)
        fits = {key: (b, c, a / (b + c * k) - 1)}
        syn = pd.concat(
            [q.generate(train, fits, np.random.default_rng(s)) for s in range(5)], ignore_index=True
        )
        x = syn[["kat"]]
        xt = pd.DataFrame({"kat": hold.kat_toplam.to_numpy(float)})
        return x, xt, syn[key].to_numpy(), None, None
    wall = q.turkel_perde_yuzey(train)
    fit = {key: (q.AYY[key], *q.anchored_fit_v2(k, wall, a, q.AYY[key]))}
    parts = [q.generate_v2(train, fit, np.random.default_rng(s)) for s in range(20)]
    coef = np.mean(
        [q.ols_v2(d.kat.to_numpy(), d.perde_yuzey.to_numpy(), d[key].to_numpy()) for d in parts], axis=0
    )
    syn = pd.concat(parts, ignore_index=True)
    xt = pd.DataFrame({"kat": hold.kat_toplam.to_numpy(float), "perde_yuzey": q.turkel_perde_yuzey(hold)})
    point = coef[0] + coef[1] * np.maximum(0.0, xt.kat.to_numpy() - 4) + coef[2] * xt.perde_yuzey.to_numpy()
    group = syn.artik_bina.str.split("-").str[0].to_numpy()
    assert set(group).isdisjoint(hold.province)
    return syn[["kat", "perde_yuzey"]], xt, syn[key].to_numpy(), group, point
