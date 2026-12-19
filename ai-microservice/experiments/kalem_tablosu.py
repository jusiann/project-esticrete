"""Bütün kalemlerin tek tablosu: formül, miktar, birim fiyat, tutar, pay, kaynak, güven (bir örnek proje için).

Çalıştırma (ai-microservice/): PYTHONPATH=src python3 experiments/kalem_tablosu.py [çıktı.csv]
Varsayılan proje maliyet_merdiveni.py ile aynı: Mavişehir testi (10.500 m², 10 kat + 1 bodrum, 80 daire, 2 blok, standart).
"""

import csv
import sys

from esticrete_ai.cost.estimate import estimate
from esticrete_ai.settings import get_settings

PROJECT = {
    "kapali_alan_m2": 10500,
    "kat_sayisi": 10,
    "daire_sayisi": 80,
    "blok_sayisi": 2,
    "bodrum_kat": 1,
    "kalite": "standart",
}


def rows(project=PROJECT, month="2026-10"):
    r = estimate(project, price_month=month)
    liste = {
        x["kalem_id"]: x
        for x in csv.DictReader(
            open(get_settings().catalog_dir / "kalem_liste.csv", encoding="utf-8"), delimiter=";"
        )
    }
    active = [k for k in r["kalemler"] if k["aktif"]]
    total = sum(k["tutar"]["orta"] or 0 for k in active)
    for k in r["kalemler"]:
        tl = (k["tutar"]["orta"] or 0.0) if k["aktif"] else 0.0
        yield {
            "kod": k["kalem_id"], "kalem": k["ad"], "asama": k.get("asama", ""), "birim": k["birim"],
            "formul": liste[k["kalem_id"]]["formul"], "kosul": liste[k["kalem_id"]]["kosul"].split("#")[0].strip(),
            "aktif": "evet" if k["aktif"] else "hayır", "miktar": round(k["orta"], 2) if k["aktif"] else 0,
            "birim_fiyat_tl": round(k.get("birim_fiyat") or 0, 2), "tutar_tl": round(tl), "tutar_usd": round(k.get("tutar_usd") or 0),
            "pay_yuzde": round(100 * tl / total, 2), "kaynak": k["kaynak"], "guven": k["guven"],
        }  # fmt: skip


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else None
    data = list(rows())
    if out:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]), delimiter=";")
            w.writeheader()
            w.writerows(data)
    for d in sorted(data, key=lambda d: -d["pay_yuzde"]):
        print(
            f"{d['kod']:5} {d['kalem'][:28]:28} {d['asama'][:12]:12} {d['miktar']:>11,.1f} {d['birim']:5} %{d['pay_yuzde']:5.2f} {d['kaynak']:9} {d['guven']}"
        )


if __name__ == "__main__":
    main()
