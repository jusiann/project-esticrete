"""Süre modeli: log(süre, çeyrek) üzerinde Lasso; eğitim ortak regresörden (`regressor.train_loglinear`, sabit
tarif), tahmin tam çeyrek."""

from dataclasses import dataclass
from itertools import combinations
from math import exp, factorial

import numpy as np
import pandas as pd

from esticrete_ai.duration.features import GROUP, REGIONS, TARGET, build_features, canonical_amenities
from esticrete_ai.loglinear import LEVELS, LogLinearModel, lasso_pipeline

__all__ = [
    "LEVELS",
    "DurationEstimate",
    "DurationExplanation",
    "DurationModel",
    "FeatureEffect",
    "lasso_pipeline",
    "train_duration_model",
]

# Özellik sütunları kullanıcının anladığı gruplara toplanır (kapalı alanın iki terimi tek kalem olur).
EFFECT_GROUPS = (
    ("area", "Kapalı alan", ("log_area", "log_area_sq")),
    ("units", "Daire sayısı", ("log_units",)),
    ("blocks", "Blok sayısı", ("log_blocks",)),
    ("region", "Bölge", tuple(f"region_{r}" for r in REGIONS[1:])),
    ("ownership", "Mülkiyet", ("is_public",)),
    ("amenities", "Özellik sayısı", ("amenity_count",)),
)


@dataclass(frozen=True)
class DurationEstimate:
    quarters: int
    interval_50: tuple[int, int]
    interval_80: tuple[int, int]


@dataclass(frozen=True)
class FeatureEffect:
    key: str
    label: str
    log_effect: float  # log süreye katkı (kesin: ölçekli değer × katsayı)
    factor: float  # exp(log_effect): süreyi kaç kat değiştirdiği
    quarters: float  # referanstan çeyrek farkı; kalemlerin toplamı tahmin − referansa eşit


@dataclass(frozen=True)
class DurationExplanation:
    base_quarters: float  # exp(intercept): tüm özellikleri eğitim ortalamasında olan proje
    unrounded_quarters: float  # yuvarlanmamış tahmin
    effects: tuple[FeatureEffect, ...]  # |çeyrek etkisi| büyükten küçüğe


def shapley_quarters(logs: list[float], ref: float) -> list[float]:
    """Kalemlerin çeyrek katkısı. Model log ölçekte toplamsaldır, çeyrekte çarpımsal; çeyrek farkını kalemlere
    adil bölmek için v(S) = ref · exp(Σ_{k∈S} log_k) üzerinde Shapley değeri (kalem sayısı küçük, tam hesap).
    Toplam v(hepsi) − v(boş) = tahmin − referans eder; kalemin işareti log etkisinin işaretiyle aynıdır."""
    n = len(logs)
    out = []
    for k in range(n):
        others = [i for i in range(n) if i != k]
        total = 0.0
        for size in range(n):
            weight = factorial(size) * factorial(n - size - 1) / factorial(n)
            for subset in combinations(others, size):
                sub = sum(logs[i] for i in subset)
                total += weight * ref * (exp(sub + logs[k]) - exp(sub))
        out.append(total)
    return out


@dataclass(frozen=True)
class DurationModel(LogLinearModel):
    def explain(self, x: pd.DataFrame) -> list[DurationExplanation]:
        """Satır başına katkı dökümü; özellik grupları `EFFECT_GROUPS`. Tahmin değerini değiştirmez."""
        logs = self.log_contributions(x)
        column = {name: i for i, name in enumerate(self.features)}
        out = []
        for row, center in zip(logs, self.predict_log(x), strict=True):
            grouped = [
                (key, label, float(sum(row[column[c]] for c in cols if c in column)))
                for key, label, cols in EFFECT_GROUPS
            ]
            shares = shapley_quarters([g for _, _, g in grouped], exp(self.intercept))
            effects = sorted(
                (FeatureEffect(k, lab, g, exp(g), q) for (k, lab, g), q in zip(grouped, shares, strict=True)),
                key=lambda e: -abs(e.quarters),
            )
            out.append(DurationExplanation(exp(self.intercept), float(exp(center)), tuple(effects)))
        return out

    def explain_one(self, *args, **kwargs) -> DurationExplanation:
        """`predict_one` ile aynı girdiler; tek proje için katkı dökümü."""
        return self.explain(self._frame(*args, **kwargs))[0]

    def predict(self, x: pd.DataFrame) -> list[DurationEstimate]:
        return [DurationEstimate(*row) for row in self.predict_rounded(x)]

    def _frame(
        self,
        gross_area_m2: float,
        unit_count: float | None,
        block_count: float | None,
        region: str,
        ownership: str = "private",
        amenities: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        project = pd.DataFrame(
            {
                "project_id": [0],
                "gross_area_m2": [gross_area_m2],
                "unit_count": [np.nan if unit_count is None else unit_count],
                "block_count": [np.nan if block_count is None else block_count],
                "region": [region],
                "ownership": [ownership],
            }
        )
        names = canonical_amenities(amenities)  # tekrar, boş ve harf farkı sayıyı şişirmesin
        own = pd.DataFrame({"project_id": [0] * len(names), "feature": names})
        return build_features(project, own)

    def predict_one(self, *args, **kwargs) -> DurationEstimate:
        return self.predict(self._frame(*args, **kwargs))[0]


def train_duration_model(
    projects: pd.DataFrame, amenities: pd.DataFrame, alpha: float = 0.01, metadata: dict | None = None
) -> DurationModel:
    """Ortak regresörle sabit tarif. Aralık: il gruplu kat dışı artıkların kantilleri (model görmediği ilde ne
    kadar şaşıyorsa)."""
    from esticrete_ai.regressor import train_loglinear  # servis yolunda yüklenmesin

    x = build_features(projects, amenities)
    return train_loglinear(x, projects[TARGET], projects[GROUP], alpha, metadata, cls=DurationModel)
