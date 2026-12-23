"""Ortak ürün modeli: log(hedef) üzerinde doğrusal (Lasso) model. JSON olarak saklanır, pickle yok."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LEVELS = (0.5, 0.8)


def lasso_pipeline(alpha: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Lasso(alpha=alpha))


def residual_quantiles(
    model,
    x,
    y,
    groups,
    levels=LEVELS,
    n_splits: int = 5,
    hidden: list[str] | None = None,
    log_target: bool = True,
) -> dict[float, tuple]:
    """Her güven düzeyi için (alt, üst) log artık kantili; artıklar modelin görmediği gruplu katlardan.

    hidden: test satırlarında gizlenen sütunlar (kullanıcı bunları boş bıraktığında geçerli aralık).
    log_target=False: hedef zaten dönüştürülmüş (genel regresörün ölçeklenmiş ham hedefi); log alınmaz."""
    log_y = np.log(np.asarray(y, dtype=float)) if log_target else np.asarray(y, dtype=float)
    if hidden:
        oof = np.empty(len(log_y))
        for train, test in GroupKFold(n_splits=n_splits).split(x, log_y, groups):
            fitted = clone(model).fit(x.iloc[train], log_y[train])
            x_test = x.iloc[test].copy()
            x_test[hidden] = np.nan
            oof[test] = fitted.predict(x_test)
    else:
        oof = cross_val_predict(clone(model), x, log_y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    residual = log_y - oof
    return {
        level: (float(np.quantile(residual, (1 - level) / 2)), float(np.quantile(residual, (1 + level) / 2)))
        for level in levels
    }


def rounded_point(center: np.ndarray) -> np.ndarray:
    """Log merkezden tam sayı tahmin, en az 1."""
    return np.maximum(1, np.round(np.exp(center)))


def interval_bounds(center: np.ndarray, low: float, high: float, integer: bool = True) -> tuple:
    """Aralık sınırları: log merkez + artık kantili. Yuvarlama kuralı tek yerde (servis ve doğrulama aynı):
    tam sayı hedefte alt en az 1, alt ≤ tahmin ≤ üst; sürekli hedefte (bant oranı) yuvarlama yok."""
    if not integer:
        return np.exp(center + low), np.exp(center + high)
    point = rounded_point(center)
    lower = np.minimum(np.maximum(1, np.round(np.exp(center + low))), point)
    return lower, np.maximum(np.round(np.exp(center + high)), point)


def rounded_rows(center: np.ndarray, quantiles: dict) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
    """Log merkezden satır başına (tahmin, %50 aralık, %80 aralık); hepsi tam sayı, en az 1; alt ≤ tahmin
    ≤ üst. Log-doğrusal model ve .ckpt görevleri (orman, topluluk) aynı kuralı kullanır."""
    point = rounded_point(center)
    bounds = []
    for level in LEVELS:
        bounds += interval_bounds(center, *quantiles[str(level)])
    rows = zip(point, *bounds, strict=True)
    return [(int(p), (int(a), int(b)), (int(c), int(d))) for p, a, b, c, d in rows]


@dataclass(frozen=True)
class LogLinearModel:
    features: tuple[str, ...]
    fill_values: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    residual_quantiles: dict[str, tuple[float, float]]
    metadata: dict = field(default_factory=dict)

    @classmethod
    def fit(
        cls,
        x: pd.DataFrame,
        y,
        groups,
        alpha: float = 0.01,
        metadata: dict | None = None,
        log_target: bool = True,
    ):
        """log_target=False yalnız genel regresör için (hedef önceden dönüştürülmüş); ürün modelleri log
        hedefte."""
        pipeline = lasso_pipeline(alpha).fit(x, np.log(y) if log_target else np.asarray(y, dtype=float))
        imputer, scaler, lasso = (step for _, step in pipeline.steps)
        quantiles = residual_quantiles(lasso_pipeline(alpha), x, y, groups, LEVELS, log_target=log_target)
        return cls(
            features=tuple(x.columns),
            fill_values=tuple(float(v) for v in imputer.statistics_),
            means=tuple(float(v) for v in scaler.mean_),
            scales=tuple(float(v) for v in scaler.scale_),
            coefficients=tuple(float(v) for v in lasso.coef_),
            intercept=float(lasso.intercept_),
            residual_quantiles={str(k): v for k, v in quantiles.items()},
            metadata={"alpha": alpha, "n_train": int(len(x)), **(metadata or {})},
        )

    def predict_log(self, x: pd.DataFrame) -> np.ndarray:
        values = x[list(self.features)].to_numpy(dtype=float)
        values = np.where(np.isnan(values), np.array(self.fill_values), values)
        scaled = (values - np.array(self.means)) / np.array(self.scales)
        return scaled @ np.array(self.coefficients) + self.intercept

    def log_contributions(self, x: pd.DataFrame) -> np.ndarray:
        """Satır × özellik log katkısı: ölçekli değer × katsayı. Satır toplamı + intercept = `predict_log`
        (tam analitik; yaklaşım yok). Eksik değer eğitim medyanıyla dolar, yani katkısı sıfır olmaz."""
        values = x[list(self.features)].to_numpy(dtype=float)
        values = np.where(np.isnan(values), np.array(self.fill_values), values)
        return (values - np.array(self.means)) / np.array(self.scales) * np.array(self.coefficients)

    def predict_rounded(
        self, x: pd.DataFrame, quantiles: dict | None = None
    ) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
        """Satır başına (tahmin, %50 aralık, %80 aralık); hepsi tam sayı, en az 1; alt ≤ tahmin ≤ üst."""
        return rounded_rows(self.predict_log(x), quantiles or self.residual_quantiles)

    def effects(self) -> dict[str, float]:
        """Sıfırlanmamış özelliklerin ölçekli katsayıları, büyükten küçüğe."""
        pairs = zip(self.features, self.coefficients, strict=True)
        return dict(sorted(((n, c) for n, c in pairs if c != 0), key=lambda p: -abs(p[1])))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, raw: dict):
        raw = dict(raw)
        for key in ("features", "fill_values", "means", "scales", "coefficients"):
            raw[key] = tuple(raw[key])
        raw["residual_quantiles"] = {k: tuple(v) for k, v in raw["residual_quantiles"].items()}
        return cls(**raw)

    @classmethod
    def load(cls, path: Path):
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
