"""kalem_akademik_esleme.csv'nin fiyat_dayanagi ve en_kotu_dayanak sütunlarını güncel fiyat katmanından yeniden yazar.

Her kalem × kalite için `prices.unit_price` hangi yolu seçiyorsa o yazılır: "ÇŞB paketi" ya da sistem fiyat modelinin
sınıfı (1 tez + TÜİK, 2 piyasa-orta, 3 piyasa-düşük, 4 ödenek). en_kotu_dayanak: kalemin en zayıf sınıfı (ÇŞB = 1).

    uv run python experiments/kalem_fiyat_dayanagi.py
"""

import csv
from pathlib import Path

from esticrete_ai.cost.catalog import LEVELS, load_catalog
from esticrete_ai.cost.prices import default_price_list, unit_price


def label(found: dict | None) -> tuple[str, int]:
    if not found:
        return "fiyat yok", 5
    if found.get("yol") == "poz paketi":
        return "ÇŞB paketi", 1
    sinif = str(found.get("sinif") or "")
    return sinif, int(sinif[0]) if sinif[:1].isdigit() else 5


def main() -> None:
    path = Path(__file__).resolve().parents[2] / "documents/data/catalog/kalem_akademik_esleme_65-kalem.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8"), delimiter=";"))
    catalog, prices = load_catalog(), default_price_list()[0]
    changed = 0
    for r in rows:
        item = catalog.item(r["kalem_id"])
        if item.quality_independent:
            parts = {"genel": label(unit_price(r["kalem_id"], prices, "", catalog=catalog))}
        else:  # varsayılan açık olduğu ya da fiyatı bulunan kalite seviyeleri
            found = {q: unit_price(r["kalem_id"], prices, q, catalog=catalog) for q in LEVELS}
            parts = {q: label(f) for q, f in found.items() if q in item.levels or f}
        if len({p[0] for p in parts.values()}) == 1:
            text = f"genel: {next(iter(parts.values()))[0]}"
        else:
            text = " · ".join(f"{q}: {p[0]}" for q, p in sorted(parts.items()))
        worst = str(max(p[1] for p in parts.values()))
        if (r["fiyat_dayanagi"], r["en_kotu_dayanak"]) != (text, worst):
            print(f"{r['kalem_id']}: {r['fiyat_dayanagi']} → {text}")
            r["fiyat_dayanagi"], r["en_kotu_dayanak"], changed = text, worst, changed + 1
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"{changed} kalem güncellendi")


if __name__ == "__main__":
    main()
