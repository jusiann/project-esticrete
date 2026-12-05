"""Ölçüm: çapraz doğrulama (MAE çeyrek ana ölçüt), kıyas yöntemleri ve aralık kapsaması."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from esticrete_ai.loglinear import LEVELS, residual_quantiles

Predictor = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]


@dataclass(frozen=True)
class Scores:
    mae: float
    rmse: float
    r2: float
    within_1: float
    within_2: float
    fold_mae: tuple[float, ...]


# --- Kıyas yöntemleri ---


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


def log_target_predictor(model) -> Predictor:
    """Modeli log(süre) üzerinde eğitir, tahmini çeyreğe geri çevirir."""

    def run(x_train, y_train, x_test):
        fitted = clone(model).fit(x_train, np.log(y_train))
        return np.exp(fitted.predict(x_test))

    return run


# --- Çapraz doğrulama ---


def cross_validate(
    predictor: Predictor,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    repeats: int = 3,
    seed: int = 0,
    train_mask: pd.Series | None = None,
    test_mask: pd.Series | None = None,
) -> Scores:
    """Aynı gruptan (il ya da ilçe) proje hem eğitimde hem testte olmaz; maskeler satırları süzer."""
    y_arr = y.to_numpy(dtype=float)
    keep_train = np.ones(len(y_arr), bool) if train_mask is None else train_mask.to_numpy(dtype=bool)
    keep_test = np.ones(len(y_arr), bool) if test_mask is None else test_mask.to_numpy(dtype=bool)
    errors, truths, fold_mae = [], [], []
    for r in range(repeats):
        splitter = GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for train, test in splitter.split(x, y_arr, groups):
            train, test = train[keep_train[train]], test[keep_test[test]]
            pred = predictor(x.iloc[train], y_arr[train], x.iloc[test])
            err = pred - y_arr[test]
            errors.append(err)
            truths.append(y_arr[test])
            fold_mae.append(float(np.abs(err).mean()))
    e = np.concatenate(errors)
    total = np.concatenate(truths)
    return Scores(
        mae=float(np.abs(e).mean()),
        rmse=float(np.sqrt((e**2).mean())),
        r2=float(1 - (e**2).sum() / ((total - total.mean()) ** 2).sum()),
        within_1=float((np.abs(e) <= 1).mean()),
        within_2=float((np.abs(e) <= 2).mean()),
        fold_mae=tuple(fold_mae),
    )


# --- Aralık kapsaması ---


def _summarize(hits, widths, levels) -> dict[float, dict[str, float]]:
    return {
        level: {
            "coverage": float(np.concatenate(hits[level]).mean()),
            "mean_width": float(np.concatenate(widths[level]).mean()),
        }
        for level in levels
    }


def _interval_hits(y_test, center, bounds, hits, widths) -> None:
    point = np.maximum(1, np.round(np.exp(center)))
    for level, (low, high) in bounds.items():
        lower = np.minimum(np.maximum(1, np.round(np.exp(center + low))), point)
        upper = np.maximum(np.round(np.exp(center + high)), point)
        hits[level].append((y_test >= lower) & (y_test <= upper))
        widths[level].append(upper - lower)


def coverage_by_province(
    model, x, y, groups, levels=LEVELS, n_splits=5, repeats=3, seed=0, hidden: list[str] | None = None
) -> dict[float, dict[str, float]]:
    """İl gruplu dış katlarda aralığın gerçek süreyi kapsama oranı ve ortalama genişliği (çeyrek)."""
    y_arr = y.to_numpy(dtype=float)
    hits = {level: [] for level in levels}
    widths = {level: [] for level in levels}
    for r in range(repeats):
        for train, test in GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r).split(
            x, y_arr, groups
        ):
            x_train, y_train = x.iloc[train], y_arr[train]
            bounds = residual_quantiles(model, x_train, y_train, groups.iloc[train], levels, hidden=hidden)
            x_test = x.iloc[test].copy()
            if hidden:
                x_test[hidden] = np.nan
            center = clone(model).fit(x_train, np.log(y_train)).predict(x_test)
            _interval_hits(y_arr[test], center, bounds, hits, widths)
    return _summarize(hits, widths, levels)
