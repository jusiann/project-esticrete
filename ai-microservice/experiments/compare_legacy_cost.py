"""Yeni miktar / fiyat / maliyet çekirdeğini fizibilite çekirdeğiyle (documents/ml/core) aynı girdilerde karşılaştırır.

uv run python experiments/compare_legacy_cost.py [--legacy ../documents/ml/core]
Girdiler: 400 sentetik kalite projesi × 3 kalite + uç durum ızgarası. Fark sayılan: göreli fark > 1e-9.

1. Eşitlik: yeni çekirdek fizibilitenin katsayılarıyla (şap 0,72) çalıştırılır; fark 0 beklenir.
2. Güncel katsayıların etkisi: yeni katalogla (şap 0,825, Türkel 2016) doğrudan maliyetin değişimi.
"""

import argparse
import csv
import itertools
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from esticrete_ai.cost.estimate import estimate

LEGACY_COEFFICIENTS = {"sap_orani": 0.72}

ROOT = Path(__file__).resolve().parents[2]


def projects():
    path = ROOT / "documents" / "data" / "output" / "synthetic" / "test_kalite_projeler.csv"
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            base = {
                "il": r["il"], "kapali_alan_m2": float(r["kapali_alan_m2"]), "daire_sayisi": int(r["daire_sayisi"]),
                "blok_sayisi": int(r["blok_sayisi"]), "kat_sayisi": int(r["kat_sayisi"]), "bodrum_kat": int(r["bodrum_kat"]),
                "arsa_m2": float(r["arsa_m2"]), "ozellikler": [x for x in r["ozellikler"].split("|") if x],
            }  # fmt: skip
            for q in ("ekonomik", "standart", "lüks"):
                yield f"{r['id']}-{q}", dict(base, kalite=q)
    grid = itertools.product(
        (1, 4, 8, 15, 25, 40), (0, 2), (1, 3), (8, 120), ("kombi", "merkezi", None), ("2+1", None)
    )
    for i, (kat, bodrum, blok, daire, isitma, tip) in enumerate(grid):
        p = {"il": "İzmir", "kapali_alan_m2": daire * 130.0, "daire_sayisi": daire, "blok_sayisi": blok, "kat_sayisi": kat,
             "bodrum_kat": bodrum, "arsa_m2": 6000.0, "ozellikler": ["Ebeveyn Banyosu", "Sosyal tesis", "Kapalı Otopark"],
             "isitma_tipi": isitma, "daire_tipi": tip, "kapali_otopark_m2": 1500.0 if i % 2 else 0}  # fmt: skip
        if i % 5 == 0:
            p["bina_yuksekligi_m"] = kat * 3.4
        if i % 7 == 0:
            p["taban_alani_m2"] = 600.0
        if i % 11 == 0:
            p["kalem_kapat"], p["kalem_ac"] = ["K05"], ["O05"]
        yield f"grid{i}", p


def differs(a, b) -> bool:
    if a is None or b is None:
        return a is not b
    return not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", default=str(ROOT / "documents" / "ml" / "core"))
    args = parser.parse_args()
    sys.path.insert(0, args.legacy)
    import fiyat as legacy_price
    import maliyet as legacy_cost
    import motor as legacy_motor

    legacy_prices, _ = legacy_price.varsayilan_liste()
    n, item_diffs, total_diffs, band_diffs, kinds, changes = 0, Counter(), 0, 0, Counter(), []
    for _name, p in projects():
        n += 1
        old = legacy_cost.hesapla(legacy_motor.hesapla(p), p, legacy_prices, "2026-10")
        new = estimate(
            dict(p, parametre_override=LEGACY_COEFFICIENTS), price_month="2026-10", reference_band=False
        )
        current = estimate(p, price_month="2026-10", reference_band=False)["maliyet"]["dogrudan"]["orta"]
        changes.append(current / old["maliyet"]["dogrudan"]["orta"] - 1)
        for o, w in zip(old["kalemler"], new["kalemler"], strict=True):
            for key in ("aktif", "alt", "orta", "ust"):
                if (o[key] != w[key]) if key == "aktif" else differs(o[key], w[key]):
                    item_diffs[(o["kalem_id"], "miktar " + key)] += 1
            for b in ("alt", "orta", "ust"):
                if differs(o["tutar"][b], w["tutar"][b]):
                    item_diffs[(o["kalem_id"], "tutar " + b)] += 1
        if differs(old["maliyet"]["dogrudan"]["orta"], new["maliyet"]["dogrudan"]["orta"]):
            total_diffs += 1
        if any(differs(old["maliyet"]["dogrudan"][b], new["maliyet"]["dogrudan"][b]) for b in ("alt", "ust")):
            band_diffs += 1
        added = [w for w in new["uyarilar"] if w not in old["uyarilar"]]
        if [w for w in new["uyarilar"] if w in old["uyarilar"]] != old["uyarilar"]:
            kinds["uyarı metni"] += 1  # eski uyarılardan biri kaybolmuş ya da değişmiş
        for w in added:
            kinds["yeni: " + w.split(":")[0].split(" ")[0] + " " + w.split(":")[0].split(" ")[1]] += 1
    print(f"Karşılaştırılan proje: {n}")
    print(f"Doğrudan maliyetin orta değeri farklı proje: {total_diffs}")
    print(
        f"Alt / üst bandı farklı proje: {band_diffs} (fizibilitedeki T20 çakışma hatası 2026-11-18'de düzeltildi; "
        "yalnız T20 alt / üst tutarı değişir)"
    )
    print(f"Eski uyarısı kaybolan ya da değişen proje: {kinds.pop('uyarı metni', 0)}")
    for k, c in kinds.most_common():
        print(f"  {k}… (yeni makullük uyarısı): {c}")
    print(f"Kalem düzeyinde fark: {sum(item_diffs.values())}")
    c = np.array(changes) * 100
    print(
        f"\nGüncel katsayıların etkisi (şap 0,72 → 0,825): doğrudan maliyet değişimi medyan %{np.median(c):+.2f}, en az %{c.min():+.2f}, en çok %{c.max():+.2f}"
    )
    for (item, key), c in item_diffs.most_common(20):
        print(f"  {item} {key}: {c}")


if __name__ == "__main__":
    main()
