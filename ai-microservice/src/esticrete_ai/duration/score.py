"""Süre ölçümü: süreye özgü iki kıyas yöntemi (genel medyan, alan dilimi medyanı).

Çapraz doğrulama, aralık kapsaması ve skorlar `esticrete_ai.validation`'dadır; eski içe aktarmalar
bozulmasın diye buradan da dışa aktarılır.
"""

import numpy as np
import pandas as pd

from esticrete_ai.validation import (  # noqa: F401  (yeniden dışa aktarım)
    Predictor,
    Scores,
    coverage_by_province,
    cross_validate,
    log_target_predictor,
)

__all__ = [
    "Predictor",
    "Scores",
    "area_bin_predictor",
    "coverage_by_province",
    "cross_validate",
    "log_target_predictor",
    "median_predictor",
]


def median_predictor(x_train, y_train, x_test):
    """Referans: herkese eğitimdeki genel medyan süre."""
    return np.full(len(x_test), np.median(y_train))


def area_bin_predictor(n_bins: int = 5, column: str = "log_area") -> Predictor:
    """Referans: kapalı alanı eşit sayılı dilimlere böl, her dilimin medyan süresini ver."""

    def run(x_train, y_train, x_test):
        edges = np.quantile(x_train[column], np.linspace(0, 1, n_bins + 1))[1:-1]
        train_bin = np.digitize(x_train[column], edges)
        medians = pd.Series(y_train).groupby(train_bin).median()
        return medians.reindex(np.digitize(x_test[column], edges)).fillna(np.median(y_train)).to_numpy()

    return run
