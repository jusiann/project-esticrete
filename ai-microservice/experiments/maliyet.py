"""Maliyeti terminalde dene: uygulamanın sekiz girdisiyle tek proje, TL rapor (merdiven, bant, aşamalar, en büyük kalemler).

Çalıştırma (ai-microservice klasöründe):
    uv run python experiments/maliyet.py --alan 10500 --il İzmir --kat 10 --daire 80 --blok 2 --bodrum 1
    uv run python experiments/maliyet.py --alan 12000 --il Antalya --ilce Muratpaşa --kat 8 --daire 96 --blok 3 \\
        --bodrum 1 --kalite standart --ozellik "Yüzme Havuzu" --ozellik "Kapalı Otopark" --kalemler 15

Girdiler: kapalı alan (bodrum dahil toplam inşaat alanı), il / ilçe (maliyet ulusal: yalnız kayıt), zemin üstü kat, daire,
blok, bodrum kat, kalite, özellikler. Fiyat ayı varsayılan 2026-10; ana rakam KDV hariç toplamdır.\n--kaydet: tam sonuç data/outputs/tahminler/ altına JSON (sistemin çıktıları outputs/'ta durur).
"""

import argparse
import json
from datetime import datetime

from esticrete_ai.cost.estimate import estimate
from esticrete_ai.settings import get_settings

FEATURES = ("Güvenlik Sistemleri", "Çocuk Oyun Alanları", "Spor Alanları", "Yüzme Havuzu", "Fitness",
            "Hamam / Spa / Sauna", "Jeneratör", "Kapalı Otopark", "Doğalgaz", "Peyzaj")  # fmt: skip


def tl(v: float) -> str:
    return f"{v:,.0f}".replace(",", ".")


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--alan", type=float, required=True, help="kapalı alan m² (bodrum dahil)")
    a.add_argument("--il", required=True)
    a.add_argument("--ilce", default="")
    a.add_argument("--kat", type=int, required=True, help="zemin üstü kat")
    a.add_argument("--daire", type=int, required=True)
    a.add_argument("--blok", type=int, default=1)
    a.add_argument("--bodrum", type=int, default=0)
    a.add_argument("--kalite", default="standart", choices=("ekonomik", "standart", "lüks"))
    a.add_argument("--ozellik", action="append", default=[], choices=FEATURES, help="tekrarlanabilir")
    a.add_argument("--ay", default="2026-10", help="fiyat ayı YYYY-AA")
    a.add_argument("--kdv", type=float, default=0.20)
    a.add_argument("--kalemler", type=int, default=10, help="en büyük kaç kalem yazılsın (0: hiç)")
    a.add_argument(
        "--kaydet", action="store_true", help="tam sonucu data/outputs/tahminler/ altına JSON olarak yaz"
    )
    x = a.parse_args()

    project = {"il": x.il, "ilce": x.ilce, "kapali_alan_m2": x.alan, "kat_sayisi": x.kat, "daire_sayisi": x.daire,
               "blok_sayisi": x.blok, "bodrum_kat": x.bodrum, "kalite": x.kalite, "ozellikler": x.ozellik}  # fmt: skip
    r = estimate(project, price_month=x.ay, vat=x.kdv)
    m, area = r["maliyet"], x.alan

    print(f"\n{x.il}{' / ' + x.ilce if x.ilce else ''}: {tl(area)} m², {x.kat} kat + {x.bodrum} bodrum, {x.daire} daire, "
          f"{x.blok} blok, {x.kalite}; özellikler: {', '.join(x.ozellik) or 'yok'}")  # fmt: skip
    print(f"Fiyat ayı {m['fiyat_ayi']}; {m['kapsam']}\n")
    print("MALİYET MERDİVENİ                                      ek TL             toplam TL     TL/m²")
    for s in m["merdiven"]:
        rate = f" (%{100 * s['oran']:.0f})" if s["oran"] else ""
        print(
            f"  {(s['ad'] + rate)[:46]:46} {tl(s['ek_tl']):>16} {tl(s['toplam_tl']):>21} {tl(s['toplam_tl_m2']):>9}"
        )
    print(f"\n  ANA RAKAM (KDV hariç): {tl(m['toplam']['orta'])} TL  ({tl(m['tl_m2'])} TL/m²)")
    print(f"  KDV dahil:             {tl(m['kdv_dahil']['orta'])} TL")
    print(f"  Kalem aralığı (KDV hariç, uç durum): {tl(m['toplam']['alt'])} – {tl(m['toplam']['ust'])} TL")
    b = m["turk_bandi"]
    if b:
        q = b["oran"]
        print(f"  Referans bandı (cost_band_v4, %80): {tl(b['toplam']['alt'])} – {tl(b['toplam']['ust'])} TL "
              f"(oran {q['q10']:.2f} / {q['q50']:.2f} / {q['q90']:.2f}; görülmemiş illerde kapsama "
              f"%{100 * b['kapsama_gorulmemis_il']:.0f})")  # fmt: skip
    print(
        f"  Fiyatlanan kalem: %{100 * m['kapsam_orani']:.0f} ölçülü, %{100 * m['odenek_orani']:.0f} ödenek\n"
    )

    direct = m["dogrudan"]["orta"]
    print("AŞAMALAR (doğrudan)                 TL      pay")
    for name, v in m["asamalar"].items():
        if v["orta"]:
            print(f"  {name:24} {tl(v['orta']):>16} {100 * v['orta'] / direct:6.1f}%")
    if x.kalemler:
        print(
            f"\nEN BÜYÜK {x.kalemler} KALEM (doğrudan)               miktar   birim          TL      pay  fiyat"
        )
        priced = [k for k in r["kalemler"] if (k.get("tutar") or {}).get("orta")]
        for k in sorted(priced, key=lambda k: -k["tutar"]["orta"])[: x.kalemler]:
            print(f"  {k['kalem_id']:5} {k['ad'][:30]:30} {k['orta']:10,.0f} {k['birim']:6} {tl(k['tutar']['orta']):>14} "
                  f"{100 * k['tutar']['orta'] / direct:6.1f}%  {(k.get('fiyat_sinifi') or '')[:14]}")  # fmt: skip
    print()
    for w in r["uyarilar"]:
        print("  uyarı:", w)
    if x.kaydet:
        out = get_settings().estimates_dir
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"maliyet-{x.il.lower().replace(' ', '-')}-{datetime.now():%Y%m%d-%H%M%S}.json"
        path.write_text(json.dumps({"girdi": project, "fiyat_ayi": x.ay, "sonuc": r}, ensure_ascii=False, indent=1, default=str),
                        encoding="utf-8")  # fmt: skip
        print(f"\n  kaydedildi: {path}")


if __name__ == "__main__":
    main()
