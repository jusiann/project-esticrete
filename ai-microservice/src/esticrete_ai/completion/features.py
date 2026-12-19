"""Tamamlama özellikleri: dört alan için aynı yapı. Eğitim ve çıkarım aynı fonksiyonu kullanır."""

import numpy as np
import pandas as pd

from esticrete_ai.duration.features import REGIONS, check_regions

TARGETS = ("floor_count", "unit_count", "land_area_m2", "block_count")
LOG_NAME = {
    "floor_count": "log_floors",
    "unit_count": "log_units",
    "land_area_m2": "log_land",
    "block_count": "log_blocks",
}
GROUP = "province"


def others(target: str) -> list[str]:
    """Hedef dışındaki üç alan: tam modelin girdileri."""
    return [t for t in TARGETS if t != target]


def build_features(projects: pd.DataFrame, target: str, area_only: bool = False) -> pd.DataFrame:
    """Kapalı alan ve bölge her zaman; tam modelde diğer üç alanın logu ve alana oranı
    (bilinmiyorsa NaN; model hattı eğitim medyanıyla doldurur).

    area_only: kullanıcı yalnız kapalı alanı yazdığında kullanılan küçük modelin girdileri (log alan + bölge).
    """
    p = projects
    check_regions(p["region"])
    x = pd.DataFrame(index=p.index)
    x["log_area"] = np.log(p["gross_area_m2"].astype(float))
    if not area_only:
        for column in others(target):
            values = p[column].astype(float) if column in p else pd.Series(np.nan, index=p.index)
            x[LOG_NAME[column]] = np.log(values.where(values > 0))
            x[f"{LOG_NAME[column]}_per_area"] = x[LOG_NAME[column]] - x["log_area"]
    for region in REGIONS[1:]:
        x[f"region_{region}"] = (p["region"] == region).astype(float)
    return x


def labelled(projects: pd.DataFrame, target: str) -> pd.DataFrame:
    """Hedef alanı kayıtlı (pozitif) projeler."""
    return projects[projects[target].notna() & (projects[target] > 0)].reset_index(drop=True)
