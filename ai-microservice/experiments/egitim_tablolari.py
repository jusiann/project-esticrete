"""Final raporu 2.9 ve 3.1 eğitim tablolarının sayıları. YapıRadar'dan yalnız toplu özet (çeyreklikler) yazılır, satır yazılmaz.

uv run python experiments/egitim_tablolari.py
"""

import json
from pathlib import Path

import pandas as pd

from esticrete_ai.datasets import turkel_perde_yuzey
from esticrete_ai.products import latest, load_duration

GIRDI = "data/inputs/"
p = pd.read_csv(GIRDI + "yapiradar_projeler.csv", sep=";")
k = p[p["kohort_626"].astype(str).str.lower().isin(["1", "true", "1.0"])]
print("süre kümesi", len(k))
for ad, s in {
    "kapalı alan": k.kapali_alan_m2,
    "daire": k.daire_sayisi,
    "blok": k.blok_sayisi,
    "kat": k.kat_sayisi,
    "arsa": k.arsa_m2,
    "süre": k.sure_ceyrek,
    "özellik": k.ozellikler.fillna("").map(
        lambda t: len([x for x in str(t).replace("|", ",").split(",") if x.strip()])
    ),
}.items():
    q = s.dropna().quantile([0.25, 0.5, 0.75]).round(1).tolist()
    print(f"{ad:12s} n={s.notna().sum()} %25/%50/%75 = {q}")
print(
    "bölge",
    k.bolge.value_counts().to_dict(),
    "il",
    k.il.nunique(),
    "kamu",
    k.kamu_ozel.value_counts().to_dict(),
)

s = pd.read_csv(GIRDI + "sentetik_beton_demir.csv", sep=";")
print(len(s), s.split.value_counts().to_dict(), "kat", s.kat.min(), s.kat.max(), "tek kat aralığı")
print(s[s.proje.isin(["S00-001", "S00-002", "S00-003", "S00-004", "S00-005", "S00-006"])].to_string())
print("kat<=8 payı", (s.kat <= 8).mean(), "bodrumsuz payı", (s.perde_yuzey == 0).mean())
t = pd.read_csv(GIRDI + "turkel2016_binalar.csv", sep=";")
t["perde"] = turkel_perde_yuzey(t)
t["beton"], t["demir"] = t.m_beton_m3 / t.alan_m2, t.m_demir_kg / t.alan_m2
print("türkel", len(t), t.kat_toplam.min(), t.kat_toplam.max(), t.bodrum.min(), t.bodrum.max())
print(
    t.sort_values("kat_toplam")
    .iloc[[0, 32, 64]][
        ["bina", "kat_toplam", "bodrum", "alan_m2", "m_beton_m3", "m_demir_kg", "perde", "beton", "demir"]
    ]
    .to_string()
)

m = json.load(open("models/duration_v5.json", encoding="utf-8"))
print(
    pd.DataFrame(
        {"girdi": m["features"], "ort": m["means"], "sapma": m["scales"], "katsayı": m["coefficients"]}
    )
    .round(3)
    .to_string()
)
d = load_duration(latest(Path("models")))
for alan, daire, blok, ek in [(12000, 96, 3, ())]:
    e = d.explain_one(alan, daire, blok, "private", ek)
    print("İzmir örneği:", d.predict_one(alan, daire, blok, "private", ek))
    print(e)
