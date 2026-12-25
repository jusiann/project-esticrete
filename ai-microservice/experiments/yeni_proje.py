"""Serbest metinden uçtan uca tahmin: NLP ayrıştırma → boş alan tamamlama → süre → maliyet (USD).

API'yi sunucu açmadan, FastAPI TestClient ile çağırır; uygulamadaki akışın aynısıdır.

Çalıştırma (ai-microservice klasöründe):
    PYTHONPATH=src python experiments/yeni_proje.py experiments/ornek-proje.txt
    PYTHONPATH=src python experiments/yeni_proje.py --metin "İzmir'de 12.000 m² 3 blok konut"
    PYTHONPATH=src python experiments/yeni_proje.py experiments/ornek-proje.txt --kalemler --piyasa 1.3
    PYTHONPATH=src python experiments/yeni_proje.py experiments/ornek-proje.txt --bugun   # yapım dönemi artışı olmadan
"""

import argparse
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.regions import region_of

FEATURE_ALIASES = {"Güvenlik": "Güvenlik Sistemleri"}


def build_request(slots: dict, x) -> dict:
    """Uygulamanın sekiz girdisi: kapalı alan, il, kat, daire, blok, bodrum, kalite, özellikler (2026-12-05)."""
    province = slots.get("province") or x.il
    if not slots.get("grossAreaM2") or not region_of(province):
        sys.exit(f"Kapalı alan ve il gerekli. Bulunan: {slots}")
    req = {"grossAreaM2": slots["grossAreaM2"], "province": province, "basementFloors": x.bodrum,
           "quality": slots.get("quality") or "standart", "priceMonth": x.ay, "marketFactor": x.piyasa}  # fmt: skip
    for k in ("floorCount", "unitCount", "blockCount"):
        if slots.get(k) is not None:
            req[k] = slots[k]
    req["features"] = [FEATURE_ALIASES.get(f, f) for f in slots.get("features", [])]
    if slots.get("startYear"):
        req["startYear"], req["startQuarter"] = slots["startYear"], 1
    req["escalate"] = not x.bugun
    return req


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("dosya", nargs="?", help="proje metni (.txt)")
    a.add_argument("--metin", help="dosya yerine doğrudan metin")
    a.add_argument("--il", help="metinde il yoksa il (İzmir, Ankara …)")
    a.add_argument("--bodrum", type=int, default=1)
    a.add_argument("--ay", default="2026-10", help="fiyat ayı")
    a.add_argument("--piyasa", type=float, default=1.0, help="piyasa katsayısı (1,0 = ÇŞB düzeyi)")
    a.add_argument("--kalemler", action="store_true", help="en büyük 20 kalemi de yaz")
    a.add_argument(
        "--bugun", action="store_true", help="yapım dönemi fiyat artışını ekleme (bugünkü fiyatla maliyet)"
    )
    x = a.parse_args()
    text = x.metin or (
        Path(x.dosya).read_text(encoding="utf-8") if x.dosya else sys.exit("metin ya da dosya ver")
    )

    with TestClient(app) as c:
        p = c.post("/v1/nlp/parse", json={"text": text}).json()
        slots = {k: v for k, v in p["slots"].items() if v not in (None, [])}
        print("\n1) METİNDEN OKUNAN:", slots)
        if p["questions"] or p["missing"]:
            print("   sorulacak:", p["questions"], " eksik:", p["missing"])
        req = build_request(slots, x)
        r = c.post("/v1/estimate", json=req)
        if r.status_code != 200:
            sys.exit(f"Hata {r.status_code}: {r.text}")
        r = r.json()

    print("\n2) TAMAMLANAN ALANLAR (model tahmini)")
    for f in r["completions"]:
        print(
            f"   {f['field']:12} {f['value']:>8.0f}   %80: {f['interval80']['low']:.0f}–{f['interval80']['high']:.0f}"
        )
    if not r["completions"]:
        print("   (hepsi metinde vardı)")

    d = r["duration"]
    end = (
        f", bitiş ~{d['estimatedEnd']['year']} Ç{d['estimatedEnd']['quarter']}"
        if d.get("estimatedEnd")
        else ""
    )
    print(f"\n3) SÜRE: {d['durationQuarters']} çeyrek ({d['durationMonths']} ay){end}")
    print(
        f"   %50: {d['interval50']['low']}–{d['interval50']['high']} çeyrek, %80: {d['interval80']['low']}–{d['interval80']['high']} çeyrek"
    )

    m, u = r["cost"], r["cost"]["usd"]
    area = req["grossAreaM2"]
    print(f"\n4) MALİYET (fiyat ayı {m['priceMonth']}, kur {u['exchangeRate']:.2f} TL/USD)")
    for s in u["ladder"]:
        rate = f" ({s['rate']:.3g})" if s["rate"] else ""
        tl = f"{s['totalTl'] / area:9,.0f}".replace(",", ".")
        print(
            f"   {(s['label'] + rate)[:44]:44} {s['totalUsdPerM2']:7.0f} $/m²  {s['totalUsd'] / 1e6:7.2f} M$  {tl} TL/m²"
        )
    e = m.get("escalation")
    if e:
        print(
            f"   yapım dönemi {e['start']} – {e['end']} ({e['months']} ay): ×{e['factor']:.3f} (TCMB raporu); "
            f"bant ×{e['factorLow']:.3f} (TÜİK) – ×{e['factorHigh']:.3f} (piyasa anketi)"
        )
    a = m.get("admin")
    if a:
        print(
            f"   idari giderler (sınıf {a['buildingClass']}, resmî yaklaşık maliyet {a['officialCostTl'] / 1e6:.1f} M TL):"
        )
        for i in a["items"]:
            print(f"     {i['name'][:46]:46} {i['amountTl'] / 1e6:6.2f} M TL  ({i['confidence']} güven)")
    print(f"   → ANA RAKAM (KDV hariç): {u['usdPerM2']:.0f} $/m², {u['totalCostUsd']['mid'] / 1e6:.2f} M$")
    market = m.get("market")
    if market and market.get("bandTl"):
        k = u["exchangeRate"]
        low, high = market["bandTl"]
        print(f"   Piyasa bandı (yayınların %25–%75 dilimi): {low / k / 1e6:.2f} – {high / k / 1e6:.2f} M$")
    b = m.get("referenceBand")
    if b:
        k = u["exchangeRate"]
        t = b["totalCostTl"]
        print(f"   Türk projeleri bandı (%10–%90): {t['low'] / k / 1e6:.2f} – {t['high'] / k / 1e6:.2f} M$")

    print("\n5) AŞAMALAR (doğrudan)          $/m²    pay   tahmini işçilik")
    for ph in u["phases"]:
        if ph["amountUsd"]:
            print(
                f"   {ph['phase']:28} {ph['usdPerM2']:6.0f}  {100 * ph['share']:4.0f}%   %{100 * ph['estimatedLaborShare']:.0f}"
            )
    print(f"   Toplam tahmini işçilik payı: %{100 * u['estimatedLaborShare']:.0f}")

    if x.kalemler:
        print("\n6) EN BÜYÜK 20 KALEM                           miktar  birim        USD   $/m²  fiyat yolu")
        items = sorted((i for i in m["items"] if i.get("amountUsd")), key=lambda i: -i["amountUsd"])[:20]
        for i in items:
            print(
                f"   {i['itemId']:5} {i['name'][:34]:34} {i['quantity']['mid']:9.0f} {i['unit']:6} {i['amountUsd']:10,.0f} "
                f"{i['amountUsd'] / area:6.1f}  {(i.get('pricePolicy') or '')[:30]}"
            )
    for w in m.get("warnings", []):
        print("   uyarı:", w)
    print()


if __name__ == "__main__":
    main()
