"""Tek doğrulama çekirdeği: ürün modelleri ve deneyler aynı bölmeyle, aynı skorla ölçülür.

Bölme: il gruplu 5 kat × 3 tekrar (`GroupKFold(5, shuffle=True, random_state=seed + tekrar)`); test
illeri eğitimde yok. Skorlar katlar birleştirildikten sonra hesaplanır (toplama sırası eski kodla aynı,
sayılar değişmez).

Bilerek ayrı kalan: `loglinear.residual_quantiles` aralık artıklarını karıştırmasız `GroupKFold(5)` ile
alır; bu aralığın tanımıdır, buradaki bölmeyle birleştirilmez. Yuvarlama kuralı (`interval_bounds`,
`rounded_point`) servis de kullandığı için `loglinear`'dadır.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from esticrete_ai.loglinear import LEVELS, interval_bounds, lasso_pipeline, residual_quantiles, rounded_point

Predictor = Callable[[pd.DataFrame, np.ndarray, pd.DataFrame], np.ndarray]

N_SPLITS, REPEATS = 5, 3


def grouped_splits(
    groups, n_splits: int = N_SPLITS, repeats: int = REPEATS, seed: int = 0
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(eğitim, test) satır indeksleri; aynı gruptan (il) satır hem eğitimde hem testte olmaz."""
    n = len(groups)
    for r in range(repeats):
        yield from GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + r).split(
            np.zeros(n), groups=groups
        )


# --- Tahminciler ---------------------------------------------------------------------------------------


def log_target_predictor(model) -> Predictor:
    """Modeli log(hedef) üzerinde eğitir, tahmini geri çevirir (yuvarlamadan)."""

    def run(x_train, y_train, x_test):
        fitted = clone(model).fit(x_train, np.log(y_train))
        return np.exp(fitted.predict(x_test))

    return run


def rounded_predictor(alpha: float) -> Predictor:
    """Ürün yolu: log hedefte Lasso, tam sayıya yuvarlanmış tahmin."""

    def run(x_train, y_train, x_test):
        fitted = lasso_pipeline(alpha).fit(x_train, np.log(y_train))
        return rounded_point(fitted.predict(x_test))

    return run


# --- Yöntem kıyası (log hedef) ------------------------------------------------------------------------

Make = Callable[[], object] | None  # sklearn uyumlu kestirici kuran fonksiyon; None = genel medyan


def fit_predict_log(make: Make, x_train, log_y_train, x_test) -> np.ndarray:
    """Log hedefte eğit, log tahmin ver; `make` None ise eğitimdeki genel medyan."""
    if make is None:
        return np.full(len(x_test), np.median(log_y_train))
    return make().fit(x_train, log_y_train).predict(x_test)


def oof_log(make: Make, x, log_y: np.ndarray, groups, repeat: int) -> tuple[np.ndarray, np.ndarray]:
    """Bir tekrarın gruplu katlarından (gerçek, tahmin) log dizileri, kat sırasıyla birleşik."""
    ys, ps = [], []
    for train, test in grouped_splits(groups, repeats=1, seed=repeat):
        ps.append(fit_predict_log(make, x.iloc[train], log_y[train], x.iloc[test]))
        ys.append(log_y[test])
    return np.concatenate(ys), np.concatenate(ps)


def run_methods(methods: dict, x, log_y: np.ndarray, groups, score: Callable, repeats: int = REPEATS,
                cache: Callable | None = None) -> dict:  # fmt: skip
    """Yöntem adı → score(gerçek, tahmin), dizi bütün tekrarların birleşimi.

    cache(ad, tekrar, hesapla) → (gerçek, tahmin) ya da None: parça önbelleği ve süre bütçesi için (deneyler).
    None dönen yöntem tabloya girmez."""
    out = {}
    for name, make in methods.items():
        parts = []
        for r in range(repeats):
            compute = lambda make=make, r=r: oof_log(make, x, log_y, groups, r)  # noqa: E731
            part = compute() if cache is None else cache(name, r, compute)
            if part is None:
                break
            parts.append(part)
        else:
            out[name] = score(np.concatenate([y for y, _ in parts]), np.concatenate([p for _, p in parts]))
    return out


# --- Süre skoru (tam çeyrek) ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scores:
    mae: float
    rmse: float
    r2: float
    within_1: float
    within_2: float
    fold_mae: tuple[float, ...]


def cross_validate(
    predictor: Predictor,
    x: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = N_SPLITS,
    repeats: int = REPEATS,
    seed: int = 0,
    train_mask: pd.Series | None = None,
    test_mask: pd.Series | None = None,
) -> Scores:
    """Gruplu katlarda MAE, RMSE, R², ±1 / ±2 isabet; maskeler eğitim ve test satırlarını süzer."""
    y_arr = y.to_numpy(dtype=float)
    keep_train = np.ones(len(y_arr), bool) if train_mask is None else train_mask.to_numpy(dtype=bool)
    keep_test = np.ones(len(y_arr), bool) if test_mask is None else test_mask.to_numpy(dtype=bool)
    errors, truths, fold_mae = [], [], []
    for train, test in grouped_splits(groups, n_splits, repeats, seed):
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


# --- Tamamlama skoru (MAE, MdAPE, tam isabet) ----------------------------------------------------------


def completion_scores(
    predict_log: Callable, x: pd.DataFrame, y: np.ndarray, groups, integer: bool, seed: int = 0
) -> dict:
    """`predict_log(x_eğitim, log_y_eğitim, x_test)` log tahmin verir; tam sayı hedefte en az 1'e
    yuvarlanır."""
    errors, pct, exact = [], [], []
    for train, test in grouped_splits(groups, seed=seed):
        log_pred = predict_log(x.iloc[train], np.log(y[train]), x.iloc[test])
        pred = rounded_point(log_pred) if integer else np.exp(log_pred)
        errors.append(np.abs(pred - y[test]))
        pct.append(np.abs(pred - y[test]) / y[test])
        exact.append(pred == y[test])
    e = np.concatenate(errors)
    return {"mae": float(e.mean()), "mdape": float(np.median(np.concatenate(pct))),
            "exact": float(np.concatenate(exact).mean()) if integer else None}  # fmt: skip


# --- Aralık kapsaması ----------------------------------------------------------------------------------


def coverage_by_province(
    model,
    x,
    y,
    groups,
    levels=LEVELS,
    n_splits=N_SPLITS,
    repeats=REPEATS,
    seed=0,
    hidden: list[str] | None = None,
) -> dict[float, dict[str, float]]:
    """Gruplu dış katlarda aralığın gerçek değeri kapsama oranı ve ortalama genişliği; aralık yalnız eğitim
    katının artıklarından. hidden: test satırlarında gizlenen sütunlar."""
    y_arr = y.to_numpy(dtype=float)
    hits = {level: [] for level in levels}
    widths = {level: [] for level in levels}
    for train, test in grouped_splits(groups, n_splits, repeats, seed):
        x_train, y_train = x.iloc[train], y_arr[train]
        bounds = residual_quantiles(model, x_train, y_train, groups.iloc[train], levels, hidden=hidden)
        x_test = x.iloc[test].copy()
        if hidden:
            x_test[hidden] = np.nan
        center = clone(model).fit(x_train, np.log(y_train)).predict(x_test)
        for level, (low, high) in bounds.items():
            lower, upper = interval_bounds(center, low, high)
            hits[level].append((y_arr[test] >= lower) & (y_arr[test] <= upper))
            widths[level].append(upper - lower)
    return {
        level: {
            "coverage": float(np.concatenate(hits[level]).mean()),
            "mean_width": float(np.concatenate(widths[level]).mean()),
        }
        for level in levels
    }
