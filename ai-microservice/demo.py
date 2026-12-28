# ruff: noqa: E501
"""Uçtan uca gösterim: serbest metin → NLP → tamamlama → süre → maliyet → imar. Web sunucusu gerekmez.

    cd ai-microservice
    uv run python demo.py "İzmir'de 3 bloklu, 8 katlı, 96 daireli, 12.000 m² site"
    uv run python demo.py "Ankara 5600 m2 40 daireli 7 katlı" --baslangic 2027-1 --kalemler

Ne yaptığını sırayla yazar; her adımın hangi dosyada olduğu başlıkta görünür (kod-rehberi.md ile birlikte okunur).
Eğitilmiş modeller (models/) ve yerel katalog (data/catalog/) gerekir: önce `uv run python training/train_all.py`.
"""

import argparse
import sys

from esticrete_ai.completion.model import CompletionModel
from esticrete_ai.cost.estimate import estimate
from esticrete_ai.duration.model import DurationModel
from esticrete_ai.nlp.parser import parse
from esticrete_ai.regions import region_of
from esticrete_ai.settings import get_settings
from esticrete_ai.zoning import Zoning, ZoningError
from esticrete_ai.zoning import check as zoning_check
from esticrete_ai.zoning import limits as zoning_limits
from tahmin import basement_floors


def tl(x: float) -> str:
    return f"{x:,.0f} TL".replace(",", ".")


def title(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metin", help="proje tarifi (serbest metin)")
    ap.add_argument("--baslangic", default="2027-1", help="başlangıç yıl-çeyrek, örn. 2027-1")
    ap.add_argument("--fiyat-ayi", default="2026-10")
    ap.add_argument("--kalemler", action="store_true", help="maliyet kalemlerini de yaz")
    args = ap.parse_args()
    settings = get_settings()
    year, quarter = (int(v) for v in args.baslangic.split("-"))

    # 1) NLP: metinden alanları çıkar (nlp/parser.py)
    title("1. METİNDEN ANLAŞILAN  [nlp/parser.py]")
    parsed = parse(args.metin)
    for k, v in parsed.slots.items():
        print(f"  {k:<22} {v}")
    for k, v in parsed.zoning.items():
        print(f"  imar: {k:<16} {v}")
    if parsed.questions:
        print("  Sorulacaklar:", ", ".join(parsed.questions))
    slots = parsed.slots
    province = slots.get("il")
    region = region_of(province)
    area = slots.get("kapali_alan_m2")
    if not province or not region or not area:
        sys.exit("\nEn az il ve kapalı alan (m²) gerekli; metne ekleyin (ör. 'Ankara, 5600 m2').")

    # 2) Tamamlama: yazılmayan daire / blok / arsa / kat tahmini (completion/)
    title("2. EKSİK ALANLARIN TAMAMLANMASI  [completion/]")
    completion = CompletionModel.load(settings.completion_model)
    known = {
        "gross_area_m2": area,
        "region": region,
        "unit_count": slots.get("daire_sayisi"),
        "land_area_m2": slots.get("arsa_m2"),
        "block_count": slots.get("blok_sayisi"),
        "floor_count": slots.get("kat"),
    }
    max_floors = None
    z = Zoning.from_project({**parsed.zoning, "arsa_m2": known["land_area_m2"]})
    if not z.empty():  # API'deki gibi: kat tahmini yasal kat sınırını aşmaz
        try:
            max_floors = zoning_limits(z, blocks=int(known["block_count"] or 1)).get("kat_en_cok")
        except ZoningError:
            pass
    filled = dict(known)
    names = {
        "floor_count": "kat sayısı",
        "unit_count": "daire sayısı",
        "land_area_m2": "arsa m²",
        "block_count": "blok sayısı",
    }
    for target, e in completion.complete(known, max_floors).items():
        filled[target] = e.value
        print(
            f"  {names[target]:<14} {e.value:g}   %80 aralık {e.interval_80[0]:g}–{e.interval_80[1]:g}   ({e.method})"
        )
    if all(known[t] is not None for t in known):
        print("  Hepsi yazılmış, tamamlama gerekmedi.")

    units, blocks, floors = int(filled["unit_count"]), int(filled["block_count"]), int(filled["floor_count"])

    # 3) Süre (duration/model.py)
    title("3. SÜRE  [duration/model.py]")
    duration = DurationModel.load(settings.duration_model).predict_one(
        gross_area_m2=area, unit_count=units, block_count=blocks, amenities=slots.get("ozellikler", [])
    )
    end = year * 4 + (quarter - 1) + duration.quarters
    print(f"  Tahmin        {duration.quarters} çeyrek ({duration.quarters * 3} ay)")
    print(f"  %50 aralık    {duration.interval_50[0]}–{duration.interval_50[1]} çeyrek")
    print(f"  %80 aralık    {duration.interval_80[0]}–{duration.interval_80[1]} çeyrek")
    print(f"  Başlangıç {year} Ç{quarter} ise bitiş ≈ {end // 4} Ç{end % 4 + 1}")

    # 4) Maliyet (cost/estimate.py)
    title("4. MALİYET  [cost/estimate.py]")
    project = {
        "kapali_alan_m2": area,
        "daire_sayisi": units,
        "blok_sayisi": blocks,
        "kat_sayisi": floors,
        "kalite": slots.get("kalite", "standart"),
        "ozellikler": slots.get("ozellikler", []),
    }
    if (basement := basement_floors(args.metin)) is not None:
        project["bodrum_kat"] = basement
    if filled.get("land_area_m2"):
        project["arsa_m2"] = filled["land_area_m2"]
    result = estimate(project, price_month=args.fiyat_ayi, market_calibration=True)
    m = result["maliyet"]
    print(f"  Doğrudan maliyet (orta)  {tl(m['dogrudan']['orta'])}   ({tl(m['dogrudan']['orta'] / area)}/m²)")
    print(
        f"  Uç durum (alt–üst)       {tl(m['dogrudan']['alt'])} – {tl(m['dogrudan']['ust'])}   (kalem sınırları toplamı; olasılık aralığı DEĞİL)"
    )
    market = m.get("piyasa") or {}
    band = None if market.get("bant_tl") else m["turk_bandi"]
    if market.get("bant_tl"):
        low, high = market["bant_tl"]
        print(f"  Toplam (KDV hariç)       {tl(m['toplam']['orta'])}   ({tl(m['tl_m2'])}/m²)")
        print(f"  Piyasa bandı             {tl(low)} – {tl(high)}   (yayınların %25–%75 dilimi)")
    if band:
        print(
            f"  Türk referans bandı      {tl(band['dogrudan']['alt'])} – {tl(band['dogrudan']['ust'])}   "
            f"(görülmemiş il kapsaması {band['kapsama_gorulmemis_il']:.2f})"
        )
    print(
        f"  Fiyatlı kalem payı       %{100 * m['kapsam_orani']:.0f}   (ödenekle girenler %{100 * m['odenek_orani']:.0f})"
    )
    heads: dict[str, float] = {}
    for r in result["kalemler"]:
        if r["tutar"]["orta"] is not None:
            heads[r["ana_baslik"]] = heads.get(r["ana_baslik"], 0.0) + r["tutar"]["orta"]
    print("\n  Ana başlıklar:")
    for h, v in sorted(heads.items(), key=lambda p: -p[1]):
        print(f"    {h:<34} {tl(v):>20}   %{100 * v / m['dogrudan']['orta']:.1f}")
    if args.kalemler:
        print("\n  Kalemler (aktif):")
        for r in result["kalemler"]:
            if r["aktif"]:
                amount = tl(r["tutar"]["orta"]) if r["tutar"]["orta"] is not None else "fiyat yok"
                print(f"    {r['kalem_id']:<5}{r['ad']:<42} {r['orta']:>12,.1f} {r['birim']:<5} {amount:>20}")

    # 5) İmar (zoning.py)
    zoning = Zoning.from_project(project)
    if not zoning.empty():
        title("5. İMAR SINIRLARI  [zoning.py]")
        try:
            lim = zoning_limits(zoning, blocks=blocks)
            for k, v in lim.items():
                print(f"  {k:<24} {v}")
            for w in zoning_check(project, lim, zoning):
                print("  UYARI:", w)
        except ZoningError as e:
            print("  imar hesaplanamadı:", e)

    if result["uyarilar"]:
        title("UYARILAR")
        for w in result["uyarilar"]:
            print(" -", w)


if __name__ == "__main__":
    main()
