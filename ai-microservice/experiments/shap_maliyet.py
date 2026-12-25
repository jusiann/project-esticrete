"""Maliyet faktörlerinin SHAP dökümü: motorun doğrudan maliyeti, girdilere Shapley değeriyle dağıtılır.

Referans, süre ve bant kohortundaki 626 konut projesinin ortanca projesidir; açıklanan proje raporun TC-08 örneğidir.
Motor kapalı kutu gibi çağrılır (resmî shap kütüphanesi, tam hesap). Ürün bağımlılığı değildir.
    uv run --with shap python experiments/shap_maliyet.py
"""

import bolumler
import numpy as np
import shap
from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.cost.estimate import estimate

INPUTS = [
    "Kapalı alan",
    "Kat sayısı",
    "Bodrum",
    "Daire sayısı",
    "Blok sayısı",
    "Kalite",
    "Özellikler",
    "Arsa alanı",
]
AMENITIES = ["Kapalı Otopark", "Güvenlik Sistemleri", "Peyzaj", "Çocuk Oyun Alanları"]
QUALITY = ["ekonomik", "standart", "lüks"]


def direct_cost(rows) -> np.ndarray:
    """Doğrudan maliyet, milyon TL. Sütunlar INPUTS sırasıyla; kalite sıra numarası, özellik var / yok."""
    out = []
    for area, floors, basement, units, blocks, quality, extra, land in np.asarray(rows, dtype=float):
        project = {"kapali_alan_m2": area, "kat_sayisi": int(floors), "bodrum_kat": int(basement), "daire_sayisi": int(units),
                   "blok_sayisi": int(blocks), "kalite": QUALITY[int(quality)], "ozellikler": AMENITIES if extra else [],
                   "arsa_m2": land}  # fmt: skip
        out.append(estimate(project, price_month="2026-10")["maliyet"]["dogrudan"]["orta"] / 1e6)
    return np.array(out)


def show(title: str, base: np.ndarray, target: np.ndarray) -> None:
    e = shap.explainers.Exact(direct_cost, shap.maskers.Independent(base[None, :]))(target[None, :])
    values, start = e.values[0], float(np.ravel(e.base_values)[0])
    print(
        f"\n{title}\nReferans {start:.1f} → proje {start + values.sum():.1f} milyon TL (motor {direct_cost(target[None, :])[0]:.1f})"
    )
    for i in np.argsort(-np.abs(values)):
        print(f"  {INPUTS[i]:<14}{base[i]:>9.0f} → {target[i]:>7.0f}   {values[i]:+8.1f}")


def main() -> None:
    projects = bolumler.duration_data()[0]
    columns = ("gross_area_m2", "floor_count", "unit_count", "block_count", "land_area_m2")
    area, floors, units, blocks, land = (float(projects[c].median()) for c in columns)
    body = {"grossAreaM2": 16800, "floorCount": 12, "unitCount": 136, "blockCount": 2, "basementFloors": 2, "quality": "standart",
            "features": AMENITIES, "province": "İstanbul"}  # fmt: skip
    with TestClient(app) as client:
        answer = client.post("/v1/estimate", json=body).json()
    target_land = next(c["value"] for c in answer["completions"] if c["field"] == "landAreaM2")
    print(f"TC-08 servis doğrudan maliyeti: {answer['cost']['directCostTl']['mid'] / 1e6:.1f} milyon TL")
    base = np.array([area, floors, 1, units, blocks, 1, 0, land])
    target = np.array([16800, 12, 2, 136, 2, 1, 1, target_land])
    show("TC-08 projesi, ortanca projeye göre", base, target)
    same = base.copy()
    same[0], same[3], same[7] = target[0], target[3], target[7]
    show("Alan, daire ve arsa eşitken", same, target)
    better = target.copy()
    better[5] = 2
    show("TC-08, standart yerine lüks", target, better)


if __name__ == "__main__":
    main()
