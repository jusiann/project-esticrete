"""Kıyaslarda kullanılan yöntemlerin sözlükleri: ad → kestirici kuran fonksiyon (None = genel medyan).

Hepsi log hedefte eğitilir ve log tahmin verir (`esticrete_ai.validation.run_methods`). Ürünü değiştirmez.
  MODELS                 ürün kıyası (`kiyas.py urun`): dokuz klasik regresyon yöntemi
  LOSS, TUNED, SYNTH     kendi modelimizi iyileştirme denemeleri (`kiyas.py kendi kayip|ayarli|sentetik`)
  BOOSTING               CatBoost ve XGBoost, sabit ve iç doğrulamayla ayarlı (`kiyas.py kendi boosting`)
  HAZIR, HAZIR_MIKTAR    hazır modeller (TabPFN-2, TabICL v2) ve klasik referanslar (`kiyas.py hazir`)
catboost ve xgboost ürün bağımlılığı değildir; yalnız `uv run --with catboost --with xgboost` ile yüklenir.
torch, tabpfn, tabicl ürün bağımlılığı değildir; hazır modeller yalnız `uv run --with tabpfn --with tabicl` ile
ve yerel ağırlıktan (models/experiment/, repo dışı) yüklenir.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    GammaRegressor,
    HuberRegressor,
    Lasso,
    LinearRegression,
    PoissonRegressor,
    QuantileRegressor,
    Ridge,
)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from esticrete_ai.settings import get_settings

# --- Ürün kıyası -------------------------------------------------------------------------------------------------


def pipe(est):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


MODELS = {
    "Genel medyan": None,
    "Doğrusal (OLS)": lambda: pipe(LinearRegression()),
    "Ridge (L2)": lambda: pipe(Ridge(1.0)),
    "Lasso (L1)": lambda: pipe(Lasso(alpha=0.01)),
    "kNN (k=25)": lambda: pipe(KNeighborsRegressor(25)),
    "Karar ağacı": lambda: pipe(DecisionTreeRegressor(min_samples_leaf=20, random_state=0)),
    "Random Forest": lambda: pipe(RandomForestRegressor(200, min_samples_leaf=5, random_state=0, n_jobs=-1)),
    "SVR (RBF)": lambda: pipe(SVR(C=1.0, epsilon=0.1)),
    "Gradient boosting": lambda: pipe(
        HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)
    ),
}


# --- Kendi modelimizi iyileştirme denemeleri ---------------------------------------------------------------


def lasso():
    return pipe(Lasso(alpha=0.01))


class RawTarget(BaseEstimator, RegressorMixin):
    """Log hedefle çağrılır (ürün kıyası düzeni), modeli ham hedefte eğitir; tahmini yine log olarak verir.
    Poisson ve Gamma GLM'leri log bağlantılıdır: kayıp ham ölçekte, model çarpımsal."""

    def __init__(self, est=None):
        self.est = est

    def fit(self, x, log_y):
        self.model_ = clone(self.est).fit(x, np.exp(log_y))
        return self

    def predict(self, x):
        return np.log(np.maximum(self.model_.predict(x), 1e-9))


# --- (a) kayıp fonksiyonu --------------------------------------------------------------------------------------

LOSS = {
    "Genel medyan": None,
    "Lasso, log hedef, kare kayıp (ürün)": lasso,
    "Poisson GLM (sayım kaybı, log bağ)": lambda: RawTarget(
        pipe(PoissonRegressor(alpha=1e-3, max_iter=1000))
    ),
    "Gamma GLM (log bağ)": lambda: RawTarget(pipe(GammaRegressor(alpha=1e-3, max_iter=1000))),
    "Huber, log hedef (aykırıya dayanıklı)": lambda: pipe(
        HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1000)
    ),
    "Medyan (quantile 0,5), log hedef": lambda: pipe(
        QuantileRegressor(quantile=0.5, alpha=1e-3, solver="highs")
    ),
}

# --- (b) ayarlı doğrusal olmayan ve topluluk --------------------------------------------------------------------


def tuned(est, grid):
    """İç doğrulama yalnız eğitim katında (3 kat); test illeri hiç görülmez."""
    return lambda: pipe(GridSearchCV(est, grid, cv=KFold(3, shuffle=True, random_state=0),
                                     scoring="neg_mean_absolute_error", n_jobs=-1))  # fmt: skip


GBM_GRID = {"learning_rate": [0.05, 0.1], "max_depth": [3, None], "min_samples_leaf": [10, 30]}
RF_GRID = {"min_samples_leaf": [3, 10], "max_features": [0.5, 1.0]}


class Mean(BaseEstimator, RegressorMixin):
    """Log tahminlerin ortalaması (basit topluluk)."""

    def __init__(self, makers=()):
        self.makers = makers

    def fit(self, x, log_y):
        self.models_ = [m().fit(x, log_y) for m in self.makers]
        return self

    def predict(self, x):
        return np.mean([m.predict(x) for m in self.models_], axis=0)


def gbm_tuned():
    return tuned(
        HistGradientBoostingRegressor(max_iter=200, random_state=0, early_stopping=False), GBM_GRID
    )()


def rf_tuned():
    return tuned(RandomForestRegressor(200, random_state=0, n_jobs=1), RF_GRID)()


def lasso_inter():
    return make_pipeline(SimpleImputer(strategy="median"), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                         GridSearchCV(Lasso(max_iter=20000), {"alpha": [0.003, 0.01, 0.03]},
                                      cv=KFold(3, shuffle=True, random_state=0), scoring="neg_mean_absolute_error"))  # fmt: skip


TUNED = {
    "Genel medyan": None,
    "Lasso (ürün)": lasso,
    "Lasso + ikili etkileşimler (alpha iç doğrulamayla)": lasso_inter,
    "Random Forest (iç doğrulamayla ayarlı)": rf_tuned,
    "Gradient boosting (iç doğrulamayla ayarlı)": gbm_tuned,
    "Topluluk: Lasso + ayarlı RF + ayarlı GBM": lambda: Mean((lasso, rf_tuned, gbm_tuned)),
    "Topluluk: etkileşimli Lasso + ayarlı RF + ayarlı GBM": lambda: Mean((lasso_inter, rf_tuned, gbm_tuned)),
}

# --- (d) sentetik büyütme ---------------------------------------------------------------------------------------


def _binary(a):
    return np.array([set(np.unique(c[~np.isnan(c)])) <= {0.0, 1.0} for c in a.T])


def jitter(a, rng, n):
    """Gerçek satırdan kopya + sürekli sütunlarda küçük Gauss gürültüsü (sütun std'sinin %10'u)."""
    rows = a[rng.integers(0, len(a), n)].copy()
    cont = ~_binary(a)
    rows[:, cont] += rng.normal(0, 0.1, (n, cont.sum())) * a[:, cont].std(axis=0)
    return rows


def smoter(a, rng, n, k=5):
    """SMOTER benzeri ara değer: rastgele satır ve en yakın k komşusundan biri arasında doğru üstünde bir nokta
    (hedef dahil); ikili sütunlar iki satırdan birinden alınır."""
    z = (a - a.mean(axis=0)) / np.where(a.std(axis=0) > 0, a.std(axis=0), 1)
    d = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nn = np.argsort(d, axis=1)[:, :k]
    i = rng.integers(0, len(a), n)
    j = nn[i, rng.integers(0, k, n)]
    u = rng.random((n, 1))
    rows = a[i] + u * (a[j] - a[i])
    b = _binary(a)
    pick = rng.random((n, b.sum())) < 0.5
    rows[:, b] = np.where(pick, a[i][:, b], a[j][:, b])
    return rows


def copula(a, rng, n):
    """Gauss kopulası: her sütun normal skora, korelasyon matrisinden örnek, geri dönüş eğitim satırlarının kantilleriyle."""
    from scipy.stats import norm, rankdata

    u = np.column_stack([rankdata(c) / (len(c) + 1) for c in a.T])
    zs = norm.ppf(u)
    c = np.corrcoef(zs, rowvar=False)
    s = rng.multivariate_normal(np.zeros(a.shape[1]), c + 1e-6 * np.eye(a.shape[1]), n)
    q = norm.cdf(s)
    return np.column_stack([np.quantile(a[:, k], q[:, k], method="inverted_cdf") for k in range(a.shape[1])])


class Augmented(BaseEstimator, RegressorMixin):
    """Eğitim katını sentetik satırlarla büyütür (oran × n), sonra modeli eğitir. Eksikler önce eğitim medyanıyla."""

    def __init__(self, maker=None, method=None, ratio=1.0, seed=0):
        self.maker, self.method, self.ratio, self.seed = maker, method, ratio, seed

    def fit(self, x, log_y):
        self.imp_ = SimpleImputer(strategy="median").fit(x)
        a = np.column_stack([self.imp_.transform(x), log_y])
        syn = self.method(a, np.random.default_rng(self.seed), int(self.ratio * len(a)))
        full = np.vstack([a, syn])
        self.model_ = self.maker().fit(full[:, :-1], full[:, -1])
        return self

    def predict(self, x):
        return self.model_.predict(self.imp_.transform(x))


def aug(maker, method, ratio=1.0):
    return lambda: Augmented(maker, method, ratio)


def gbm():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, random_state=0)


SYNTH = {
    "Genel medyan": None,
    "Lasso (ürün), yalnız gerçek": lasso,
    "Lasso + gürültülü kopya (1×)": aug(lasso, jitter),
    "Lasso + SMOTER ara değer (1×)": aug(lasso, smoter),
    "Lasso + Gauss kopulası (1×)": aug(lasso, copula),
    "Lasso + Gauss kopulası (3×)": aug(lasso, copula, 3.0),
    "Gradient boosting, yalnız gerçek": lambda: pipe(gbm()),
    "Gradient boosting + SMOTER (1×)": aug(gbm, smoter),
    "Gradient boosting + Gauss kopulası (1×)": aug(gbm, copula),
}

# --- (e) CatBoost ve XGBoost (danışman önerisi, 22 Aralık 2026) ------------------------------------------------

# İki kütüphanede aynı arama uzayı: ağaç sayısı, öğrenme hızı, derinlik
BOOST_GRID = {"n_estimators": [100, 300], "learning_rate": [0.03, 0.1], "max_depth": [2, 4, 6]}


def catboost(**kw):
    from catboost import CatBoostRegressor

    return CatBoostRegressor(random_seed=0, verbose=0, allow_writing_files=False, thread_count=1, **kw)


def xgboost(**kw):
    from xgboost import XGBRegressor

    return XGBRegressor(random_state=0, n_jobs=1, **kw)


FIXED_BOOST = {"n_estimators": 200, "learning_rate": 0.05}  # MODELS'taki Gradient boosting ile aynı
BOOSTING = {
    "Genel medyan": None,
    "Lasso (ürün)": lasso,
    "Gradient boosting (sabit ayar)": MODELS["Gradient boosting"],
    "Gradient boosting (iç doğrulamayla ayarlı)": gbm_tuned,
    "XGBoost (sabit ayar)": lambda: pipe(xgboost(**FIXED_BOOST)),
    "XGBoost (iç doğrulamayla ayarlı)": lambda: tuned(xgboost(), BOOST_GRID)(),
    "CatBoost (sabit ayar)": lambda: pipe(catboost(**FIXED_BOOST)),
    "CatBoost (iç doğrulamayla ayarlı)": lambda: tuned(catboost(), BOOST_GRID)(),
}


KENDI = {"kayip": LOSS, "ayarli": TUNED, "sentetik": SYNTH, "boosting": BOOSTING}
KENDI_BASLIK = {"kayip": "(a) Kayıp fonksiyonu", "ayarli": "(b) Ayarlı doğrusal olmayan modeller ve topluluk",
                "sentetik": "(d) Eğitim katında sentetik büyütme",
                "boosting": "(e) CatBoost ve XGBoost"}  # fmt: skip


# --- Hazır modeller ---------------------------------------------------------------------------------------------

HAZIR_DIR = get_settings().models_dir / "experiment"
TABPFN_CKPT = HAZIR_DIR / "tabpfn-v2-regressor.ckpt"
TABICL_CKPT = HAZIR_DIR / "tabicl-regressor-v2-20260212.ckpt"


def tabpfn():
    from tabpfn import TabPFNRegressor

    return TabPFNRegressor(
        model_path=str(TABPFN_CKPT), device="cpu", random_state=0, ignore_pretraining_limits=True
    )


def tabicl():
    from tabicl import TabICLRegressor

    return TabICLRegressor(
        model_path=str(TABICL_CKPT), allow_auto_download=False, device="cpu", random_state=0
    )


HAZIR = {
    "Genel medyan": None,
    "Lasso (ürün)": MODELS["Lasso (L1)"],
    "Random Forest (klasik)": MODELS["Random Forest"],
    "Gradient boosting (klasik)": MODELS["Gradient boosting"],
    "TabPFN-2 (hazır)": tabpfn,
    "TabICL v2 (hazır)": tabicl,
}
# Miktarda ürün log hedefte Lasso değil, ham hedefte doğrusal regresyon (quantity_v1); en yakın satır OLS
HAZIR_MIKTAR = {"Genel medyan": None, "Doğrusal (OLS, ürüne en yakın)": MODELS["Doğrusal (OLS)"],
                **{k: v for k, v in HAZIR.items() if k not in ("Genel medyan", "Lasso (ürün)")}}  # fmt: skip
HAZIR_EGITILEN = [k for k, v in HAZIR.items() if v is not None]
