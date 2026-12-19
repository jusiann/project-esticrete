"""Yerel metraj denetimi. Talep, gerçekleşen satın alma veya fiyat etiketi değildir."""

from pathlib import Path

import pandas as pd

from esticrete_ai.cost.quantities import compute_quantities
from esticrete_ai.cost.reference import engine_input
from esticrete_ai.datasets import band_projects
from esticrete_ai.settings import SERVICE_ROOT

ITEMS = {
    ("İç Kapı", "Adet"): "I03",
    ("Çelik Kapı", "Adet"): "I04",
    ("Seramik", "Metrekare"): "I01",
    ("Parke", "Metrekare"): "I02",
    ("Vitrifiye", "Takım"): "I05",
    ("Yangın Kapısı", "Adet"): "I12",
}


def main():
    path = SERVICE_ROOT.parent / "documents/data/input/yapiradar/talepler.csv"
    t = pd.read_csv(path, sep=";", usecols=["proje_id", "urun", "birim", "miktar"])
    projects = band_projects()
    print(len(t), t.proje_id.nunique())
    t = t[t.proje_id.isin(projects.project_id)]
    print(len(t), t.proje_id.nunique())
    t = t[t.miktar > 0].copy()
    t["kalem"] = [ITEMS.get(pair) for pair in zip(t.urun, t.birim, strict=True)]
    # Aynı kalem yeniden talep edilmiş olabilir. Parçalar toplanmaz.
    medians = t.groupby(["proje_id", "kalem"]).miktar.median()
    rows = []
    for seq, p in enumerate(projects.itertuples(), 1):
        if p.project_id not in medians.index.get_level_values(0):
            continue
        project = engine_input(p)
        engine = {r["kalem_id"]: r for r in compute_quantities(project)}
        for code, amount in medians.loc[p.project_id].items():
            item = engine[code]
            if not item["aktif"] or item["orta"] <= 0:
                continue
            area = item["birim"] == "m2"
            base = project["kapali_alan_m2" if area else "daire_sayisi"]
            rows.append(
                (
                    seq,
                    code,
                    item["birim"] + ("/m²" if area else "/daire"),
                    amount / base,
                    item["orta"] / base,
                    amount / item["orta"],
                )
            )
    df = pd.DataFrame(rows, columns=["sira", "kalem", "birim", "talep", "motor", "oran"])
    out = Path(SERVICE_ROOT, "data/outputs/raporlar")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "demand-quantity.csv", sep=";", index=False)
    print(df.sira.nunique(), len(df))
    print(
        df.groupby("kalem").agg(
            n=("sira", "size"), talep=("talep", "median"), motor=("motor", "median"), oran=("oran", "median")
        )
    )


if __name__ == "__main__":
    main()
