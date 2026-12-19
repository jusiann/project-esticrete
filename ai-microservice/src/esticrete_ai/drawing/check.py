"""Çizimden motora: ölçülen değerlerle maliyet girdisi ve mevzuat ön kontrolü (resmî denetim değil).

Maliyet girdisi temel bilgilerdir (kapalı alan, kat, bodrum, daire, blok, taban, bina yüksekliği, kapalı otopark, daire tipi) ve
ölçülen çevreden şekil katsayısı; kalem miktarları motorun formülleriyle bu geometriden türer. Mevzuat ön kontrolü çizimdeki
asansör, yangın kapısı, sığınak, ikinci merdiven ve otoparkı motorun mevzuat kurallarıyla (aynı katalog) karşılaştırır.
"""

import math

from esticrete_ai.cost.quantities import compute_quantities, derive, parking_spaces
from esticrete_ai.drawing.catalog import thresholds


def cost_inputs(q: dict, quality: str = "standart") -> dict:
    """Ölçüden maliyet motoru girdisi (motorun Türkçe alan adlarıyla)."""
    p = {"kapali_alan_m2": round(q["gross_area_m2"], 1), "kat_sayisi": q["floor_count"], "bodrum_kat": q["basement_floors"],
         "daire_sayisi": q["unit_count"], "blok_sayisi": q["block_count"], "kalite": quality, "ozellikler": list(q["features"]),
         "bina_yuksekligi_m": q["floor_height_m"] * q["floor_count"]}  # fmt: skip
    if q.get("land_area_m2"):
        p["arsa_m2"] = round(q["land_area_m2"], 1)
    if q["closed_parking_m2"]:
        p["kapali_otopark_m2"] = round(q["closed_parking_m2"], 1)
    if q["unit_type"]:
        p["daire_tipi"] = q["unit_type"]
    if q["footprint_block_m2"]:
        p["taban_alani_m2"] = round(q["footprint_block_m2"], 2)
        if q.get(
            "perimeter_block_m"
        ):  # ölçülen çevre / kare çevresi: cephe ve dış duvar formülleri çizimin biçimini görür
            p["parametre_override"] = {
                "sekil_katsayisi": q["perimeter_block_m"] / (4 * math.sqrt(q["footprint_block_m2"]))
            }
    return p


def findings(q: dict, inputs: dict) -> list[dict]:
    """Çizimdeki miktar mevzuatın gerektirdiğinden azsa bulgu: {kalem, ad, cizimde, mevzuat, not}."""
    items = {r["kalem_id"]: r for r in compute_quantities(inputs) if r["aktif"]}
    d = derive(inputs)
    doors = q["doors"]
    drawn = {"I12": (doors.get("kapi_yangin", 0), "yangın kapısı bloğu"),
             "T05": (q["elevators_per_block"] * q["block_count"], "asansör mahalleri"),
             "K07": (q["shelter_m2"], "sığınak mahalleri")}  # fmt: skip
    out = []
    for item_id, (value, how) in drawn.items():
        if item_id in items and value < items[item_id]["orta"] - 1e-6:
            r = items[item_id]
            out.append({"kalem": item_id, "ad": r["ad"], "cizimde": round(value, 1), "mevzuat": round(r["orta"], 1), "birim": r["birim"],
                        "not": f"çizimdeki miktar ({how}) mevzuatın gerektirdiğinden az; maliyette mevzuat miktarı kullanılır"})  # fmt: skip
    if d["yapi_h"] > thresholds()["ikinci_merdiven_yapi_m"] and q["stairs_per_block"] < 2:
        out.append({"kalem": "O07", "ad": "Yangın Merdiveni", "cizimde": q["stairs_per_block"], "mevzuat": 2, "birim": "adet",
                    "not": f"yapı yüksekliği {d['yapi_h']:.1f} m > 21,50 m: konutta ikinci kaçış merdiveni (BYKHY 48/5)".replace(".", ",", 1)})  # fmt: skip
    if "open_parking" in q:
        need = parking_spaces(q["gross_area_m2"], q["unit_count"])
        have = q["open_parking"] + round(q["closed_parking_m2"] / 25)
        if have < need:
            out.append({"kalem": "—", "ad": "Otopark", "cizimde": have, "mevzuat": need, "birim": "araç",
                        "not": "açık otopark yeri + kapalı otopark (25 m² / araç varsayımı) otopark kuralından az (Otopark Yön.)"})  # fmt: skip
    return out
