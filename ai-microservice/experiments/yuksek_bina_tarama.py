"""Yüksek bina kat taraması (Adım E1): 30.000 m², 3 blok, 2 bodrum, standart, İstanbul.

4, 6, 8, 10, 12, 15, 18, 22 kat boyunca motorun doğrudan TL/m² değerini, ÇŞB 2026 Tebliğ
eşdeğerini (÷ 1,25 × TÜİK 2026-01→10) ve kalem kalem TL/m² kırılımını basar.
Daire sayısı verilmezse (varsayılan) `completion_v4` ile her kat için tamamlanır (servisin
`/v1/estimate` akışıyla aynı); `--daire` ile sabit daire sayısı verilebilir.

    uv run python experiments/yuksek_bina_tarama.py
    uv run python experiments/yuksek_bina_tarama.py --daire 180
"""

import argparse

import numpy as np
import pandas as pd

from esticrete_ai import products
from esticrete_ai.cost.admin import building_class
from esticrete_ai.cost.catalog import load_catalog
from esticrete_ai.cost.estimate import estimate
from esticrete_ai.cost.prices import index_ratio
from esticrete_ai.settings import get_settings

FLOORS = (4, 6, 8, 10, 12, 15, 18, 22)
AREA = 30000
BLOCKS = 3
BASEMENT = 2
PRICE_MONTH = "2026-10"


def predict_units(floors: int, completion) -> int:
    frame = pd.DataFrame(
        {
            "gross_area_m2": [float(AREA)],
            "region": ["Marmara"],
            "floor_count": [float(floors)],
            "unit_count": [np.nan],
            "land_area_m2": [np.nan],
            "block_count": [float(BLOCKS)],
        }
    )
    return int(completion.predict_frame("unit_count", frame)[0].value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--daire", type=int, default=None, help="sabit daire sayısı (yoksa completion_v4)")
    parser.add_argument("--otopark", action="store_true", help="Kapalı Otopark özelliğini ekle")
    args = parser.parse_args()

    s = get_settings()
    cat = load_catalog()
    teblig_tl = cat.group("teblig_tl")
    idx = index_ratio("2026-01", PRICE_MONTH)
    completion = None if args.daire else products.load_completion(products.latest(s.models_dir))
    features = ["Kapalı Otopark"] if args.otopark else []

    summary, items_by_id = [], {}
    for k in FLOORS:
        units = args.daire or predict_units(k, completion)
        project = {
            "il": "İstanbul",
            "kapali_alan_m2": AREA,
            "kat_sayisi": k,
            "bodrum_kat": BASEMENT,
            "blok_sayisi": BLOCKS,
            "daire_sayisi": units,
            "kalite": "standart",
            "ozellikler": features,
        }
        res = estimate(project, price_month=PRICE_MONTH, reference_band=False)
        cls = building_class(float(k), cat)
        official = teblig_tl[cls] / 1.25 * idx
        motor = res["maliyet"]["dogrudan_tl_m2"]
        summary.append((k, units, cls, motor, official, motor / official))
        for r in res["kalemler"]:
            entry = items_by_id.setdefault(r["kalem_id"], {"ad": r["ad"], "grup": r["grup"], "vals": {}})
            entry["vals"][k] = (r["tutar"]["orta"] or 0.0) / AREA

    mode = f"sabit {args.daire} daire" if args.daire else "completion_v4 (daire tahminli)"
    print(
        f"Kat taraması: {AREA:,} m², {BLOCKS} blok, {BASEMENT} bodrum, standart, İstanbul ({mode}; {PRICE_MONTH})\n"
    )
    print("| Kat | Daire | Sınıf | Motor (TL/m²) | Tebliğ ÷1,25×TÜİK | Oran |")
    print("|---:|---:|---|---:|---:|---:|")
    for k, units, cls, motor, official, ratio in summary:
        print(f"| {k} | {units} | {cls} | {motor:,.0f} | {official:,.0f} | {ratio:.3f} |")

    m4, m22 = summary[0][3], summary[-1][3]
    o4, o22 = summary[0][4], summary[-1][4]
    print(
        f"\n4→22 kat değişimi: motor +{100 * (m22 / m4 - 1):.1f}% ({m4:,.0f} → {m22:,.0f}), "
        f"tebliğ +{100 * (o22 / o4 - 1):.1f}% ({o4:,.0f} → {o22:,.0f})\n"
    )

    print("| ID | Kalem | " + " | ".join(f"{k}k" for k in FLOORS) + " | Δ4→22 |")
    print("|---|---|" + "---:|" * (len(FLOORS) + 1))
    active = [
        (abs(info["vals"][22] - info["vals"][4]), info["vals"][22] - info["vals"][4], cid, info)
        for cid, info in items_by_id.items()
        if any(v > 0 for v in info["vals"].values())
    ]
    for _, delta, cid, info in sorted(active, reverse=True):
        cols = " | ".join(f"{info['vals'][k]:,.0f}" for k in FLOORS)
        print(f"| {cid} | {info['ad']} | {cols} | {delta:+,.0f} |")


if __name__ == "__main__":
    main()
