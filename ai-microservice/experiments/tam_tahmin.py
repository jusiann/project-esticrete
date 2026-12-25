"""Tek komutta tam tahmin: tamamlama → süre → maliyet, dört fiyat senaryosu.

Maliyet, süre ve tamamlama uygulamanın ana ucundan (/v1/estimate) gelir; ürünü değiştirmez. Yazılmayan kat, daire ve
blok tamamlama modeliyle doldurulur.
    uv run python experiments/tam_tahmin.py --alan 15000 --il Antalya
    uv run python experiments/tam_tahmin.py --alan 15000 --il Antalya --kat 8 --daire 120 --blok 3 --tum-ozellikler
"""

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")

from fastapi.testclient import TestClient  # noqa: E402
from sure import FEATURES  # noqa: E402

from esticrete_ai.api.app import app  # noqa: E402
from esticrete_ai.regions import region_of  # noqa: E402

VAT = 0.20


def tr(v: float, digits: int = 0) -> str:
    return f"{v:,.{digits}f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--alan", type=float, required=True, help="kapalı alan m² (bodrum dahil)")
    a.add_argument("--il", required=True)
    a.add_argument("--kat", type=int)
    a.add_argument("--daire", type=int)
    a.add_argument("--blok", type=int)
    a.add_argument("--bodrum", type=int, default=1)
    a.add_argument("--kalite", default="standart", choices=("ekonomik", "standart", "lüks"))
    a.add_argument("--ozellik", action="append", default=[], choices=FEATURES, help="tekrarlanabilir")
    a.add_argument("--tum-ozellikler", action="store_true", help="on özelliğin hepsi")
    a.add_argument("--baslangic", default="2027-1", help="başlangıç çeyreği YYYY-Ç")
    x = a.parse_args()
    region = region_of(x.il)
    if region is None:
        a.error(f"bilinmeyen il: {x.il}")
    feats = list(FEATURES) if x.tum_ozellikler else x.ozellik
    year, quarter = (int(v) for v in x.baslangic.split("-"))
    req = {"grossAreaM2": x.alan, "province": x.il, "basementFloors": x.bodrum, "quality": x.kalite,
           "features": feats}  # fmt: skip
    req |= {k: v for k, v in (("floorCount", x.kat), ("unitCount", x.daire), ("blockCount", x.blok)) if v}
    period = {"startYear": year, "startQuarter": quarter, "escalate": True}
    runs = {
        "Bugünkü fiyat, piyasa düzeyi (varsayılan)": {},
        "Bugünkü fiyat, resmî ÇŞB düzeyi": {"marketCalibration": False},
        f"{x.baslangic} başlangıç, resmî düzey": {**period, "marketCalibration": False},
        f"{x.baslangic} başlangıç, piyasa düzeyi": period,
    }
    with TestClient(app) as c:
        res = {}
        for name, extra in runs.items():
            r = c.post("/v1/estimate", json={**req, **extra})
            if r.status_code != 200:
                sys.exit(f"{name}: {r.status_code} {r.text}")
            res[name] = r.json()
    first, last = (res[k] for k in (list(res)[0], list(res)[-1]))
    d, cost = last["duration"], first["cost"]
    done = {i["field"]: int(i["value"]) for i in first["completions"]}
    p = {**done, **req}
    mark = lambda k: f"{p[k]}{' (tahmin)' if k not in req else ''}"  # noqa: E731
    print(f"\nPROJE  {x.il}, {tr(x.alan)} m², {x.kalite}, {x.bodrum} bodrum, {len(feats)} özellik")
    print(f"       kat {mark('floorCount')} · daire {mark('unitCount')} · blok {mark('blockCount')}")

    print("\nSÜRE")
    i5, i8 = d["interval50"], d["interval80"]
    print(f"  Ürün (Lasso)      {d['durationQuarters']} çeyrek ≈ {d['durationMonths']} ay")
    print(f"  Olası aralık      {i5['low']}–{i5['high']} çeyrek ≈ {3 * i5['low']}–{3 * i5['high']} ay (%50)")
    end = d["estimatedEnd"]
    print(f"  Bitiş             {end['year']} {end['quarter']}. çeyrek (başlangıç {x.baslangic})")
    print(
        "  Not: süre, inşaatın başlangıç ve bitiş çeyreği arasıdır. Ruhsat ve izin süreci ayrıca hesaplanmaz;"
    )
    print("       finansman ve yüklenici bilgisi modele girmez. Bunlar takvimi uzatabilir.")
    print(f"       Temkinli plan için %80 aralık: {i8['low']}–{i8['high']} çeyrek.")

    direct, total = cost["directCostTl"]["mid"], cost["totalCostTl"]["mid"]
    admin = cost["admin"]["totalTl"]
    print("\nMALİYET BASAMAKLARI (varsayılan)       milyon TL      TL/m²")
    for lab, v in (("Doğrudan yapım", direct), ("+ genel gider ve kâr", total - admin),
                   ("+ idari giderler", total), ("+ KDV (%20)", total * (1 + VAT))):  # fmt: skip
        print(f"  {lab:34s}{tr(v / 1e6, 1):>12s}{tr(v / x.alan):>11s}")
    print("\nSENARYOLAR                                 KDV hariç   KDV dahil   TL/m² (dahil)")
    for name, r in res.items():
        t = r["cost"]["totalCostTl"]["mid"]
        print(
            f"  {name:41s}{tr(t / 1e6, 1):>9s}{tr(t * (1 + VAT) / 1e6, 1):>12s}{tr(t * (1 + VAT) / x.alan):>16s}"
        )
    market = cost.get("market")
    if market and market.get("bandTl"):
        low, high = market["bandTl"]
        print(f"\n  Piyasa bandı (yayınların %25–%75 dilimi, KDV hariç): {tr(low / 1e6, 1)} – {tr(high / 1e6, 1)} milyon TL")
    print("  Arsa hariç. Tahmindir; gerçekleşen maliyetle doğrulanmadı.\n")


if __name__ == "__main__":
    main()
