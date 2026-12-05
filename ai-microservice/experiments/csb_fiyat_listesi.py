"""ÇŞB poz paketlerinin ürün fiyat listesi: data/derived/csb/csb_fiyat_2026_10.csv (repo dışı).

uv run python experiments/csb_fiyat_listesi.py

`catalog/kalem_poz.csv`'deki her poz için ham ÇŞB listesinden (`data/raw/csb/csb_poz_2026_10.csv`) fiyat. Kural fizibilite
çekirdeğindeki `csb_oku.py fiyat_listesi_yaz` ile aynı: inşaat birim ÷ 1,25 (kâr ve genel gider düşülür); makine-tesisat
ve elektrik birim = birim fiyat + montaj, bölünmez, alt bant ek × 0,8; bant −%30 / +%50 (Class 5). Fiyat ayı 2026-10.
2026-12-05: kalem_poz.csv'ye yeni pozlar eklendiğinde liste servisin içinden yeniden üretilebilsin diye taşındı.
"""

import csv

from esticrete_ai.settings import get_settings

SINIF = "0 ÇŞB poz"
KAYNAK = "ÇŞB 2026 Ekim birim fiyat listesi (csb2026)"


def main() -> None:
    data = get_settings().raw_dir.parent
    raw = {r["poz_no"]: r for r in csv.DictReader(open(data / "raw" / "csb" / "csb_poz_2026_10.csv", encoding="utf-8"), delimiter=";")
           if r["liste"].endswith("_birim")}  # fmt: skip
    mapping = csv.DictReader(open(data / "catalog" / "kalem_poz.csv", encoding="utf-8"), delimiter=";")
    units = {}
    for e in mapping:
        units[e["poz_no"]] = e["poz_birim"]
    # kalem_poz dışında kullanılan pozlar: merkezi ısıtma kazanları ve ısı sayacı (`cost/estimate.py`), tünel kalıp referansı
    for r in csv.DictReader(open(data / "catalog" / "kazan_kapasite.csv", encoding="utf-8"), delimiter=";"):
        units[r["poz_no"]] = "adet"
    units.update({"25.250.4000": "adet", "15.180.1007": "m2"})
    rows, missing = [], []
    for no in sorted(units):
        r = raw.get(no)
        if r is None or not r["fiyat"]:
            missing.append(no)
            continue
        f = float(r["fiyat"]) + (float(r["montaj"]) if r["montaj"] else 0.0)
        if r["liste"] == "insaat_birim":
            f = f / 1.25
        low, high = 0.7 * f, 1.5 * f
        if r["liste"] in ("mak_tes_birim", "elektrik_birim"):
            low *= 0.8
        rows.append({"poz_no": no, "kalite": "", "il": "", "birim": units[no], "birim_fiyat": f"{f:.4f}", "alt": f"{low:.4f}",
                     "ust": f"{high:.4f}", "yil": 2026, "ay": 10, "olcek": "", "sinif": SINIF, "kaynak": KAYNAK, "yontem": r["liste"]})  # fmt: skip
    out = data / "derived" / "csb" / "csb_fiyat_2026_10.csv"
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} poz → {out}" + (f"; ham listede bulunamayan: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
