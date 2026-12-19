"""Çizim okuyucu ve çizicinin ölçümü (yerel veri: data/drawings, fizibilite çizim setinin kopyası).

uv run python experiments/drawing_measure.py
1. Veri seti (manifest.csv): 27 sentetik, 4 örnek proje katı, 19 Swiss Dwellings katı (gerçek mimari plan, açık veri); doğru
   değerler beklenen.json. Ölçüt (ölçümden önce yazıldı, fizibilite planı §4): kat alanı sentetik / örnek %0,5, Swiss %2 içinde;
   sayılar (daire, pencere, ıslak hacim, daire tipi) doğru; tanınan mahal payı ≥ 0,95.
2. Bozulmuş set: 19 Swiss katı × 10 bozma türü (mm, döndürme, İngilizce katman / mahal adı, mahal sınırı yok, kopuk duvar, daire
   sınırı yok, bloksuz kapı / pencere, tek katman, karma). Okuyucunun yedek yollarının sınaması.
3. Çiz → oku: 9 düzen × 4 proje (kat, bodrum, arsa); çizicinin yazdığı mahaller okuyucuyla aynı ad, sınıf ve alanla okunuyor mu.
"""

import csv
import json
import statistics
import tempfile
import warnings
from pathlib import Path

from esticrete_ai.drawing.catalog import alternatives
from esticrete_ai.drawing.generator import generate
from esticrete_ai.drawing.measure import measure_project
from esticrete_ai.drawing.modules import rect_area
from esticrete_ai.settings import get_settings

warnings.filterwarnings("ignore")
SET = get_settings().drawings_dir
AREA_TOL = {"sentetik": 0.5, "ornek": 0.5, "swiss": 2.0}
CORRUPTIONS = ["mm", "döndürülmüş", "AIA katman", "İngilizce mahal", "yalnız yazı", "kopuk duvar", "daire sınırı yok",
               "bloksuz kapı / pencere", "tek katman", "karma (mm + döndürme + AIA + kopuk duvar)"]  # fmt: skip


def truth(r, b):
    if r["kaynak"] == "swiss":
        types = {f"{v - 1}+1" for v in b["daire_oda"].values()}
        return {"area": b["kontur_m2_cevrici"], "rooms": b["ic_mahal_m2"], "units": b["daire"], "windows": b["pencere_sayisi"],
                "wet": b["alt_tur"].get("BATHROOM", 0), "types": {t: sum(1 for v in b["daire_oda"].values() if f"{v - 1}+1" == t) for t in types},
                "balcony": False}  # fmt: skip
    if r["kaynak"] == "ornek":
        p = b["planlar"][Path(r["plan"]).name]
        return {"area": p["kontur_m2"], "rooms": p["mahal_m2"], "units": p["daire"], "windows": p["pencere_sayisi"],
                "wet": p["islak_sayisi"], "types": None, "balcony": True}  # fmt: skip
    return {"area": b["kontur_m2"], "rooms": b["mahal_m2"], "units": b["daire"], "windows": b["pencere_sayisi"], "wet": b["islak_sayisi"],
            "types": b["daire_tipleri"], "balcony": False}  # fmt: skip


def measured(path):
    s = measure_project([path])
    p, q = s["plans"][0], s["quantities"]
    if p.get("unmeasured"):
        raise ValueError("plan ölçülemedi")
    n = p.get("n", 1) or 1
    rooms = p["rooms"]
    return {"area": p["area_m2"], "units": p["unit_count"], "windows": len(p["windows"]), "wet": round((q["bathrooms"] + q["toilets"]) / n),
            "types": {k: round(v / n) for k, v in (q["unit_types"] or {}).items()}, "rooms_no_balcony": sum(m["area"] for m in rooms if m["cls"] != "balkon"),
            "rooms_all": sum(m["area"] for m in rooms), "unknown": sum(m["cls"] == "diger" for m in rooms), "room_count": len(rooms)}  # fmt: skip


def compare(r, path):
    d = truth(r, json.loads((SET / r["dogru"]).read_text(encoding="utf-8")))
    m = measured(path)
    ok = {k: m[k] == d[k] for k in ("units", "windows", "wet")}
    if d["types"] is not None:
        ok["types"] = {k: v for k, v in m["types"].items() if v} == {k: v for k, v in d["types"].items() if v}
    return {"area_err": abs(m["area"] / d["area"] - 1) * 100,
            "room_err": abs((m["rooms_all"] if d["balcony"] else m["rooms_no_balcony"]) / d["rooms"] - 1) * 100,
            "ok": ok, "recognized": 1 - m["unknown"] / max(1, m["room_count"])}  # fmt: skip


def dataset():
    rows = list(csv.DictReader((SET / "manifest.csv").open(encoding="utf-8"), delimiter=";"))
    print("## 1. Veri seti (doğru değerli)\n")
    print(
        "| Kaynak | n | Kat alanı medyan / en çok hata | Ölçüt içinde | Mahal alanı medyan hata | Sayılar doğru | Tanınan mahal |"
    )
    print("|---|---|---|---|---|---|---|")
    for source in ("sentetik", "ornek", "swiss"):
        res = [compare(r, SET / r["plan"]) for r in rows if r["kaynak"] == source]
        counts = [v for x in res for v in x["ok"].values()]
        a = [x["area_err"] for x in res]
        print(
            f"| {source} | {len(res)} | %{statistics.median(a):.2f} / %{max(a):.2f} | {sum(v <= AREA_TOL[source] for v in a)}/{len(res)} | "
            f"%{statistics.median(x['room_err'] for x in res):.2f} | {sum(counts)}/{len(counts)} | {statistics.mean(x['recognized'] for x in res):.3f} |"
        )


def corrupted():
    rows = [
        r
        for r in csv.DictReader((SET / "manifest.csv").open(encoding="utf-8"), delimiter=";")
        if r["kaynak"] == "swiss"
    ]
    print("\n## 2. Bozulmuş çizim seti (19 Swiss katı × bozma türü)\n")
    print("| Bozma türü | Okundu | Kat alanı %2 içinde | Sayılar doğru | Tanınan mahal |")
    print("|---|---|---|---|---|")
    for i, name in enumerate(CORRUPTIONS):
        res, failed = [], 0
        for r in rows:
            try:
                res.append(compare(r, SET / "bozuk" / f"t{i}" / f"{r['id']}.dxf"))
            except ValueError:
                failed += 1
        counts = [v for x in res for v in x["ok"].values()]
        print(
            f"| {name} | {len(res)}/{len(rows)} | {sum(x['area_err'] <= 2 for x in res)}/{len(rows)} | {sum(counts)}/{len(counts)} | "
            f"{statistics.mean(x['recognized'] for x in res):.3f} |"
        )


def round_trip():
    print("\n## 3. Çiz → oku (9 düzen × 4 proje)\n")
    combos = [(5, 0, None), (8, 1, 1500), (12, 2, 3000), (3, 1, 800)]
    total, exact, units_ok, drawn = 0, 0, 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for letter, row in alternatives().items():
            for floors, basement, land in combos:
                try:
                    folder, _, sheets = generate("olcum", letter, floors, basement, 3.0, "Ankara", land, tmp)
                except ValueError:
                    folder, _, sheets = generate(
                        "olcum", letter, floors, basement, 3.0, "Ankara", None, tmp
                    )  # parsel yetmedi: vaziyetsiz
                drawn += 1
                s = measure_project(sorted(folder.glob("*.dxf")))
                normal = (
                    next(p for p in s["plans"] if p["kind"] == "normal")
                    if floors > 1
                    else next(p for p in s["plans"] if p["kind"] == "zemin")
                )
                count = int(row["daire_kat"])
                rooms = sheets["normal_kat.dxf" if floors > 1 else "zemin_kat.dxf"]
                got = [(m["name"], m["area"]) for m in normal["rooms"]]
                total += len(rooms)
                for r in (
                    rooms
                ):  # her çizilen mahal: aynı ad ve alan (±0,01 m²) okunanlar arasında bir kez eşleşir
                    hit = next((g for g in got if g[0] == r[0] and abs(g[1] - rect_area(r)) <= 0.01), None)
                    if hit:
                        got.remove(hit)
                        exact += 1
                units_ok += s["quantities"]["unit_count"] == count * floors
    print(
        f"Çizilen proje {drawn}; normal katta mahal ad + alan (±0,01 m²) aynı {exact}/{total}; toplam daire sayısı doğru {units_ok}/{drawn}"
    )


if __name__ == "__main__":
    dataset()
    corrupted()
    round_trip()
