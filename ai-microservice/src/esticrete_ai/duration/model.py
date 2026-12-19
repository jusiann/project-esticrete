"""Süre modeli: log(süre, çeyrek) üzerinde Lasso; eğitim ortak regresörden (`regressor.train_loglinear`, sabit
tarif), tahmin tam çeyrek."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from esticrete_ai.duration.features import GROUP, TARGET, build_features, canonical_amenities
from esticrete_ai.loglinear import LEVELS, LogLinearModel, lasso_pipeline

__all__ = ["LEVELS", "DurationEstimate", "DurationModel", "lasso_pipeline", "train_duration_model"]


@dataclass(frozen=True)
class DurationEstimate:
    quarters: int
    interval_50: tuple[int, int]
    interval_80: tuple[int, int]


@dataclass(frozen=True)
class DurationModel(LogLinearModel):
    def predict(self, x: pd.DataFrame) -> list[DurationEstimate]:
        return [DurationEstimate(*row) for row in self.predict_rounded(x)]

    def predict_one(
        self,
        gross_area_m2: float,
        unit_count: float | None,
        block_count: float | None,
        region: str,
        ownership: str = "private",
        amenities: tuple[str, ...] = (),
    ) -> DurationEstimate:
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
        return self.predict(build_features(project, own))[0]


def train_duration_model(
    projects: pd.DataFrame, amenities: pd.DataFrame, alpha: float = 0.01, metadata: dict | None = None
) -> DurationModel:
    """Ortak regresörle sabit tarif. Aralık: il gruplu kat dışı artıkların kantilleri (model görmediği ilde ne
    kadar şaşıyorsa)."""
    from esticrete_ai.regressor import train_loglinear  # servis yolunda yüklenmesin

    x = build_features(projects, amenities)
    return train_loglinear(x, projects[TARGET], projects[GROUP], alpha, metadata, cls=DurationModel)
