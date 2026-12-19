"""Maliyet merdiveni, aşamalar ve malzeme / işçilik kırılımı (USD) tek projede; terminalde okunur rapor.

Çalıştırma (ai-microservice klasöründe):
    uv run python experiments/maliyet_merdiveni.py                      # Mavişehir testi (10.500 m², 10 kat, 80 daire)
    uv run python experiments/maliyet_merdiveni.py --alan 6900 --kat 12 --daire 48 --blok 1 --bodrum 2
    uv run python experiments/maliyet_merdiveni.py --piyasa 1.3 --kalemler   # piyasa katsayısı + kalem listesi
"""

import argparse

from esticrete_ai.cost.estimate import estimate


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--alan", type=float, default=10500, help="kapalı alan m²")
    a.add_argument("--kat", type=int, default=10, help="zemin üstü kat")
    a.add_argument("--daire", type=int, default=80)
    a.add_argument("--blok", type=int, default=2)
    a.add_argument("--bodrum", type=int, default=1)
    a.add_argument("--kalite", default="standart", choices=("ekonomik", "standart", "lüks"))
    a.add_argument("--ay", default="2026-10", help="fiyat ayı YYYY-AA")
    a.add_argument(
        "--piyasa", type=float, default=1.0, help="kullanıcı piyasa katsayısı (1,0 = resmî ÇŞB düzeyi)"
    )
    a.add_argument("--kdv", type=float, default=0.20)
    a.add_argument("--kalemler", action="store_true", help="kalem kalem USD listesini de yaz")
    x = a.parse_args()

    project = {"kapali_alan_m2": x.alan, "kat_sayisi": x.kat, "daire_sayisi": x.daire, "blok_sayisi": x.blok,
               "bodrum_kat": x.bodrum, "kalite": x.kalite}  # fmt: skip
    result = estimate(project, price_month=x.ay, vat=x.kdv, market_factor=x.piyasa)
    m, area = result["maliyet"], x.alan
    u, k = m["usd"], m["usd"]["kur"]
    direct = m["dogrudan"]["orta"]

    print(
        f"\n{x.alan:,.0f} m², {x.kat} kat + {x.bodrum} bodrum, {x.daire} daire, {x.blok} blok, {x.kalite}".replace(
            ",", "."
        )
    )
    print(f"Fiyat ayı {m['fiyat_ayi']}, kur {k:.4f} TL/USD ({u['kur_tarihi']}, {u['kur_kaynagi']})\n")

    print("MALİYET MERDİVENİ                                   +USD/m²   toplam USD/m²   toplam USD")
    for s in u["merdiven"]:
        rate = (
            f" (%{100 * s['oran']:.0f})"
            if s["oran"] and s["anahtar"] != "piyasa"
            else (f" (×{s['oran']:g})" if s["oran"] else "")
        )
        print(
            f"  {(s['ad'] + rate)[:48]:48} {s['ek_usd'] / area:8.0f} {s['toplam_usd_m2']:14.0f} {s['toplam_usd']:14,.0f}"
        )
    print(f"  → ana rakam (KDV hariç): {u['usd_m2']:.0f} USD/m²\n")

    print("AŞAMALAR (doğrudan)        USD/m²    pay   malzeme  işçilik  birleşik   tahmini işçilik payı")
    for name, v in m["asamalar"].items():
        if not v["orta"]:
            continue
        per = lambda key, v=v: v[key] / k / area  # noqa: E731
        print(
            f"  {name:22} {per('orta'):8.0f} {100 * v['orta'] / direct:5.1f}% {per('malzeme'):8.0f} {per('iscilik'):8.0f} "
            f"{per('birlesik'):9.0f}   %{100 * v['iscilik_tahmini'] / v['orta']:.0f}"
        )
    e = m["kirilim_tahmini"]
    print(f"  Toplam tahmini işçilik payı: %{100 * e['iscilik'] / (e['iscilik'] + e['malzeme']):.0f}\n")

    if x.kalemler:
        print("KALEMLER                                    aşama               miktar          USD   USD/m²")
        for r in sorted(result["kalemler"], key=lambda r: -(r.get("tutar_usd") or 0)):
            if r.get("tutar_usd"):
                print(
                    f"  {r['kalem_id']:5} {r['ad'][:34]:34} {r['asama'][:18]:18} {r['orta']:10.1f} {r['birim']:6} "
                    f"{r['tutar_usd']:11,.0f} {r['tutar_usd'] / area:7.1f}"
                )
        print()
    for w in result["uyarilar"]:
        print("  uyarı:", w)


if __name__ == "__main__":
    main()
