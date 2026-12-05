"""Süre modelinin özellik matrisi. Eğitim ve çıkarım aynı fonksiyonu kullanır."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from esticrete_ai.data import schema

TARGET = "duration_quarters"
GROUP = "province"
REGIONS = tuple(sorted(schema.REGIONS))
# Veride güvenlik iki yazımla geçiyor ("Güvenlik" ve "Güvenlik Sistemleri"); ikisi aynı özellik sayılır.
AMENITY_ALIASES = {"güvenlik": "Güvenlik Sistemleri"}
AREA_CENTER = float(np.log(5600.0))
AREA_RANGE = (float(np.log(1000.0)), float(np.log(96600.0)))
AMENITY_MAX = 20


def check_regions(regions: pd.Series) -> None:
    unknown = set(regions.dropna()) - set(REGIONS)
    if unknown or regions.isna().any():
        raise ValueError(
            f"bilinmeyen ya da boş bölge: {sorted(map(str, unknown)) or 'boş'}; geçerli: {', '.join(REGIONS)}"
        )


def standard_amenity(name) -> str:
    """Özellik adını standart yazıma çevirir ("Güvenlik" → "Güvenlik Sistemleri")."""
    text = str(name).strip()
    return AMENITY_ALIASES.get(text.casefold(), text)


def canonical_amenities(names) -> list[str]:
    """Serbest özellik listesi: boşlar atılır, yazım standartlaşır, tekrarlar birleşir."""
    seen: dict[str, str] = {}
    for name in names:
        if str(name).strip():
            standard = standard_amenity(name)
            seen.setdefault(standard.casefold(), standard)
    return list(seen.values())[:AMENITY_MAX]


def build_features(projects: pd.DataFrame, amenities: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sayısal özellik tablosu. Eksik değerler NaN kalır; doldurma model hattının işidir.

    Başlangıç yılı bilerek yoktur (sağdan kesilme). Arsa alanı yoktur: kazanç getirmedi, "arsa eksik" bilgisi
    kayıt biçiminin vekiliydi. Başlangıç çeyreği, il ve ilçe, özellik bayrakları da yoktur: 15 varyantlık ölçümde
    MAE farkı %1,2 (duration_v4 kartı). İl yalnız gruplama için kullanılır.
    """
    p = projects
    check_regions(p["region"])
    x = pd.DataFrame(index=p.index)
    x["log_area"] = np.log(p["gross_area_m2"])
    x["log_area_sq"] = (
        x["log_area"].clip(*AREA_RANGE) - AREA_CENTER
    ) ** 2  # alan–süre ilişkisi doğrusal değil (v2)
    x["log_units"] = np.log(p["unit_count"])
    x["log_blocks"] = np.log(p["block_count"])
    x["is_public"] = (p["ownership"] == "public").astype(float)
    for region in REGIONS[1:]:
        x[f"region_{region}"] = (p["region"] == region).astype(float)

    if amenities is not None:
        own = amenities[amenities["project_id"].isin(p["project_id"])]
        own = own.assign(feature=own["feature"].map(standard_amenity))
        counts = own.groupby("project_id")["feature"].nunique()
        x["amenity_count"] = (
            p["project_id"].map(counts).fillna(0).clip(upper=AMENITY_MAX).to_numpy(dtype=float)
        )
    return x


# --- Kesilmesiz kohort ----------------------------------------------------------------------------------------
# Veride yalnız bitişi gözlem penceresine düşen projeler var (çift taraflı kesilme); ölçüm bu yüzden kohortta yapılır.


def start_index(projects: pd.DataFrame) -> pd.Series:
    return projects["start_year"] * 4 + projects["start_quarter"] - 1


@dataclass(frozen=True)
class ObservationWindow:
    """Verideki ilk ve son bitiş çeyreği (çeyrek sırası olarak)."""

    first_end: int
    last_end: int

    @classmethod
    def from_projects(cls, projects: pd.DataFrame) -> "ObservationWindow":
        end = start_index(projects) + projects[TARGET]
        return cls(first_end=int(end.min()), last_end=int(end.max()))

    def bounds(self, projects: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Her proje için gözlenebilir en kısa ve en uzun süre."""
        start = start_index(projects).to_numpy()
        return np.maximum(1, self.first_end - start), self.last_end - start


def unbiased_cohort(projects: pd.DataFrame, window: ObservationWindow, max_duration: int) -> pd.Series:
    """Kısa ve uzun (max_duration çeyreğe kadar) bütün sürelerin gözlenebildiği projeler."""
    lower, upper = window.bounds(projects)
    return pd.Series((lower <= 1) & (upper >= max_duration), index=projects.index)
