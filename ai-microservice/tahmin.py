"""Düz yazıdan tek seferde tahmin: cümleyi yaz, süre ve maliyet hemen çıksın. Sunucu gerekmez, soru sorulmaz.

    cd ai-microservice
    uv run tahmin.py "İzmir'de 3 bloklu, 8 katlı, 96 daireli, 12.000 m² site"
    uv run tahmin.py "izmir 12000 m2 8 kat 96 daire 3 blok"        # virgülsüz de olur
    uv run tahmin.py "ankara 5600 m2 lüks" --kalemler              # 65 kalemin dökümüyle

En az il ve kapalı alan (m²) gerekir; kalanı model tamamlar. Uygulamanın kullandığı uçlardan geçer
(/v1/nlp/parse → /v1/estimate), bu yüzden sonuç servisle aynıdır. Aynı sonucun PDF'i için: rapor.py, adım adım
anlatım için: demo.py.
Eğitilmiş modeller (models/) ve yerel katalog (data/) gerekir.
"""

import argparse
import re
import sys
import warnings

warnings.filterwarnings("ignore")

from fastapi.testclient import TestClient  # noqa: E402

from esticrete_ai.api.app import app  # noqa: E402
from esticrete_ai.nlp.normalize import normalize  # noqa: E402

# (yanıttaki ad, ekrandaki ad, birim)
FIELDS = (
    ("province", "İl", ""),
    ("grossAreaM2", "Kapalı alan", " m²"),
    ("floorCount", "Kat", ""),
    ("unitCount", "Daire", ""),
    ("blockCount", "Blok", ""),
    ("landAreaM2", "Arsa", " m²"),
    ("basementFloors", "Bodrum kat", ""),
    ("quality", "Kalite", ""),
    ("features", "Özellikler", ""),
)
DEFAULTS = {"basementFloors": 1, "quality": "standart", "features": []}


def tr(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def million(value: float) -> str:
    return f"{tr(value / 1e6, 1)} milyon TL"


def basement_floors(text: str) -> int | None:
    """Ayrıştırıcı bodrum sayısını okumaz; yazıldıysa burada alınır ("2 bodrumlu", "bodrumsuz")."""
    text = normalize(text)
    if re.search(r"\bbodrumsuz\b|\bbodrum(?:u)? yok\b", text):
        return 0
    found = re.search(r"\b(\d)\s*(?:kat\s+)?bodrum", text)
    return int(found.group(1)) if found else None


def read_project(client: TestClient, text: str) -> tuple[dict, dict]:
    """Metin → (/v1/estimate isteği, arsa ve imar bilgisi)."""
    parsed = client.post("/v1/nlp/parse", json={"text": text}).json()
    slots = {k: v for k, v in parsed["slots"].items() if v not in (None, [])}
    keys = ("province", "grossAreaM2", "floorCount", "unitCount", "blockCount", "quality", "features")
    project = {k: slots[k] for k in keys if k in slots}
    basement = basement_floors(text)
    if basement is not None:
        project["basementFloors"] = basement
    return project, {"landAreaM2": slots["landAreaM2"]} if "landAreaM2" in slots else {}


def estimate(client: TestClient, project: dict, land: dict, **settings) -> dict:
    body = {**project, **settings}
    if land:
        body["zoning"] = {"parcelAreaM2": land["landAreaM2"]}
    response = client.post("/v1/estimate", json=body)
    if response.status_code != 200:
        detail = response.json().get("detail")
        reasons = detail if isinstance(detail, str) else "; ".join(d["msg"] for d in detail)
        sys.exit(f"Hesaplanamadı: {reasons}")
    return response.json()


def compute(text: str) -> tuple[list[tuple[str, str, str]], dict, dict]:
    """Metin → (proje satırları: ad, değer, kaynak; tahmin sonucu; idari giderler eklenmiş maliyet)."""
    with TestClient(app) as client:
        project, land = read_project(client, text)
        required = (("province", "il"), ("grossAreaM2", "kapalı alan (ör. 12000 m2)"))
        lacking = [name for key, name in required if key not in project]
        if lacking:
            sys.exit(f'Cümlede eksik: {" ve ".join(lacking)}. Örnek: "İzmir 12000 m2 8 kat 96 daire"')
        result = estimate(client, project, land, includeAdmin=False)  # yapım maliyeti ve piyasa bandı
        full = estimate(client, project, land)["cost"]  # proje, ruhsat ve yapı denetim eklenmiş hâli

    guessed = {c["field"]: c for c in result["completions"]}
    given = {**project, **land}
    rows = []
    for key, name, unit in FIELDS:
        if key in given:
            value, source = given[key], "yazdın"
        elif key in guessed:
            low, high = (guessed[key]["interval80"][k] for k in ("low", "high"))
            value, source = guessed[key]["value"], f"model tahmini, %80 aralık {tr(low)}–{tr(high)}"
        elif key in DEFAULTS:
            value, source = DEFAULTS[key], "varsayılan"
        else:
            continue
        shown = (", ".join(value) or "yok") if isinstance(value, list) else value
        rows.append((name, (shown if isinstance(shown, str) else tr(shown)) + unit, source))
    return rows, {**result, "grossAreaM2": project["grossAreaM2"]}, full


def show(text: str, items: bool = False) -> None:
    rows, result, full = compute(text)
    print("\nPROJE")
    for name, value, source in rows:
        print(f"  {name:<12}{value:<24}{source}")

    duration = result["duration"]
    half, wide = duration["interval50"], duration["interval80"]
    print("\nSÜRE")
    print(f"  Tahmin      {duration['durationQuarters']} çeyrek ({duration['durationMonths']} ay)")
    print(
        f"  Aralık      %50: {half['low']}–{half['high']} çeyrek   %80: {wide['low']}–{wide['high']} çeyrek"
    )

    cost, area = result["cost"], result["grossAreaM2"]
    total = cost["totalCostTl"]["mid"]
    print("\nMALİYET")
    print(f"  Yapım maliyeti (KDV hariç)      {million(total):>20}   {tr(total / area)} TL/m²")
    band = (cost.get("market") or {}).get("bandTl")
    if band:
        print(f"  Piyasa bandı (KDV hariç)        {tr(band[0] / 1e6, 1)} – {million(band[1])}")
    print("\n  Nasıl oluştu")
    for step in full["usd"]["ladder"]:
        print(f"    {step['label']:<44}{million(step['addedTl']):>18}")
    print(f"    {'Genel toplam (KDV dahil)':<44}{million(full['usd']['ladder'][-1]['totalTl']):>18}")

    direct = cost["directCostTl"]["mid"]
    print("\n  Doğrudan yapımın dağılımı")
    for heading in cost["headings"]:
        share = 100 * heading["amountTl"] / direct
        print(f"    {heading['heading']:<44}{million(heading['amountTl']):>18}   %{tr(share, 1)}")
    if items:
        print("\n  Kalemler")
        for item in (i for i in cost["items"] if i["active"]):
            amount = million(mid) if (mid := item["amountTl"]["mid"]) is not None else "fiyat yok"
            quantity = f"{tr(item['quantity']['mid'], 1)} {item['unit']}"
            print(f"    {item['itemId']:<5}{item['name'][:42]:<44}{quantity:>16}{amount:>20}")
    print("\n  Arsa ve finansman hariç. Tahmindir; gerçekleşen maliyetle doğrulanmadı.\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows terminalinde Türkçe harfler
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("metin", nargs="+", help="proje tarifi, tırnak içinde düz yazı")
    parser.add_argument("--kalemler", action="store_true", help="kalem kalem miktar ve tutarı da yaz")
    args = parser.parse_args()
    show(" ".join(args.metin), args.kalemler)


if __name__ == "__main__":
    main()
