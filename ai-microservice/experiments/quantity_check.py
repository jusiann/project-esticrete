"""Miktar motorunun gerçek metrajla ölçümü: Türkel 2016 tezindeki 65 binanın ölçülmüş beton, demir, kalıp, şap ve duvar miktarı.

uv run python experiments/quantity_check.py
Dikkat: beton ve demir eğimi ile bazı katsayılar aynı 65 binadan türetildi; bu yüzden "katalog" sütunu iyimserdir.
"Bir bina dışarıda" sütununda katsayı ölçülen binayı görmeden yeniden kestirilir (eğim: doğrusal uyum; oran: medyan).
"""

import numpy as np
import pandas as pd

from esticrete_ai.cost.catalog import load_catalog
from esticrete_ai.cost.quantities import compute_quantities
from esticrete_ai.settings import get_settings

# kalem(ler) → ölçülen sütun, birim çarpanı
CHECKS = {
    "Hazır beton (K01)": (("K01",), "m_beton_m3", 1.0),
    "İnşaat demiri (K02)": (("K02",), "m_demir_kg", 1 / 1000),
    "Kalıp (G01)": (("G01",), "m_kalip_m2", 1.0),
    "Şap (I16)": (("I16",), "m_sap_m2", 1.0),
    "Duvar, dış + iç (K03a + K03b)": (("K03a", "K03b"), "m_duvar_m2", 1.0),
}


def mape(pred, true) -> float:
    return float(np.mean(np.abs(pred / true - 1)))


def main() -> None:
    d = pd.read_csv(get_settings().raw_dir / "literature" / "turkel2016_binalar.csv", sep=";")
    catalog = load_catalog()
    a = catalog.group("varsayim")
    predicted = {name: [] for name in CHECKS}
    for r in d.itertuples():
        project = {
            "kapali_alan_m2": r.alan_m2, "kat_sayisi": int(r.kat_toplam - r.bodrum), "bodrum_kat": int(r.bodrum),
            "daire_sayisi": int(r.daire), "blok_sayisi": 1, "kalip_sistemi": "tunel",  # Türkel binalarının hepsi tünel kalıp
        }  # fmt: skip
        q = {x["kalem_id"]: x["orta"] for x in compute_quantities(project, catalog)}
        for name, (ids, _, _) in CHECKS.items():
            predicted[name].append(sum(q[i] for i in ids))

    area, floors = d.alan_m2.to_numpy(), d.kat_toplam.to_numpy(dtype=float)
    excess = np.maximum(0, floors - 4)
    print(
        f"Türkel 2016, {len(d)} bina ({int(floors.min())}–{int(floors.max())} kat, {area.min():,.0f}–{area.max():,.0f} m²)\n"
    )
    print("| Kalem | Katalog MAPE | Medyan tahmin / ölçüm | Bir bina dışarıda MAPE |\n|---|---|---|---|")
    for name, (ids, column, unit) in CHECKS.items():
        true = d[column].to_numpy() * unit
        pred = np.array(predicted[name])
        if ids[0] in ("K01", "K02"):
            base = a["beton_m3_per_m2"] if ids[0] == "K01" else a["demir_kg_per_m2"] / 1000
            per_area = true / area - base
            loo = []
            for i in range(len(d)):
                keep = np.arange(len(d)) != i
                slope = np.sum(excess[keep] * per_area[keep]) / np.sum(
                    excess[keep] ** 2
                )  # kesişim sabit, yalnız eğim
                loo.append(area[i] * (base + slope * excess[i]))
        elif ids[0] in ("G01", "I16", "K03a"):  # oran: kalıp, şap, tünelde kâgir duvar (duvar_m2_per_m2_tunel)
            ratio = true / area
            loo = [area[i] * np.median(np.delete(ratio, i)) for i in range(len(d))]
        else:
            loo = None
        loo_text = (
            f"%{100 * mape(np.array(loo), true):.1f}" if loo is not None else "—"
        )
        print(f"| {name} | %{100 * mape(pred, true):.1f} | {np.median(pred / true):.2f} | {loo_text} |")


if __name__ == "__main__":
    main()
