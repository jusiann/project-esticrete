"""Süre modelinin sağlamlık ölçümleri. Ürünü değiştirmez.

Kıyaslar: il kümeli bootstrap (Lasso − referans), zaman bölmesi (2019–2020 eğitim, 2021 test), geri dönüşüm
düzeltmesi (smearing), tahmine ve gerçeğe göre üçte birlik ortalamalar, kat sayısının katkısı.
Çalıştırma: uv run python experiments/sure_saglamlik.py  →  data/outputs/raporlar/sure-saglamlik.txt
"""

import warnings

import numpy as np
import pandas as pd

from esticrete_ai.data import load_features, load_projects
from esticrete_ai.datasets import duration_cohort
from esticrete_ai.duration.features import GROUP, TARGET, build_features
from esticrete_ai.duration.score import area_bin_predictor, median_predictor
from esticrete_ai.loglinear import lasso_pipeline
from esticrete_ai.settings import get_settings
from esticrete_ai.validation import N_SPLITS, REPEATS, grouped_splits, rounded_predictor

ALPHA, DRAWS = 0.01, 5000


def smearing(x_train, y_train, x_test):
    """Duan düzeltmesi: medyan yerine ortalama tahmini (yuvarlanmaz)."""
    model = lasso_pipeline(ALPHA).fit(x_train, np.log(y_train))
    return np.exp(model.predict(x_test)) * np.exp(np.log(y_train) - model.predict(x_train)).mean()


def out_of_fold(predictor, x, y, groups):
    out = np.zeros((REPEATS, len(y)))
    for i, (train, test) in enumerate(grouped_splits(groups)):
        out[i // N_SPLITS, test] = predictor(x.iloc[train], y[train], x.iloc[test])
    return out


def score(pred, y):
    e = pred - y
    r2 = 1 - (e**2).sum() / (len(pred) * ((y - y.mean()) ** 2).sum())
    return f"MAE {np.abs(e).mean():.3f}  R2 {r2:.3f}  ort. hata {e.mean():+.2f}"


def bootstrap(diff, groups):
    codes, _ = pd.factorize(groups)
    n = codes.max() + 1
    weights = np.random.default_rng(0).multinomial(n, np.ones(n) / n, DRAWS)
    means = weights @ np.bincount(codes, diff, n) / (weights @ np.bincount(codes, minlength=n))
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{diff.mean():+.3f}  %95 GA [{low:+.3f}, {high:+.3f}]"


def main():
    warnings.filterwarnings("ignore")
    d = duration_cohort(load_projects())
    x, y, groups = build_features(d, load_features()), d[TARGET].to_numpy(float), d[GROUP]
    lasso = rounded_predictor(ALPHA)
    methods = {"genel medyan": median_predictor, "alan medyanı": area_bin_predictor(), "Lasso": lasso}
    oof = {k: out_of_fold(f, x, y, groups) for k, f in (methods | {"Lasso + smearing": smearing}).items()}
    lines = [f"Süre sağlamlık ölçümleri, n = {len(y)}, birim çeyrek", "", "1. İl gruplu 5 × 3"]
    lines += [f"   {k:<18}{score(p, y)}" for k, p in oof.items()]
    lines += ["", "2. MAE farkı, Lasso − referans (il kümeli bootstrap)"]
    for k in ("genel medyan", "alan medyanı"):
        lines.append(f"   {k:<18}{bootstrap((np.abs(oof['Lasso'] - y) - np.abs(oof[k] - y)).mean(0), groups)}")
    old, new = (d["start_year"] < 2021).to_numpy(), (d["start_year"] == 2021).to_numpy()
    lines += ["", f"3. Zaman: 2019–2020 eğitim ({old.sum()}), 2021 test ({new.sum()})"]
    lines += [f"   {k:<18}{score(f(x[old], y[old], x[new])[None], y[new])}" for k, f in methods.items()]
    mean = oof["Lasso"].mean(0)
    lines += ["", "4. Üçte birliklerde ortalama (gerçek / tahmin)"]
    for name, by in (("tahmine göre", mean), ("gerçeğe göre", y)):
        q = pd.qcut(pd.Series(by).rank(method="first"), 3, labels=False)
        lines.append(f"   {name:<18}" + "   ".join(f"{y[q == i].mean():.2f} / {mean[q == i].mean():.2f}" for i in range(3)))  # fmt: skip
    # Tahmine göre 10 eşit grup: yalnız toplu değerler (yedek slayt grafiği)
    q = pd.qcut(pd.Series(mean).rank(method="first"), 10, labels=False)
    lines += ["", "4b. Tahmine göre 10 grup (tahmin / gerçek ortalaması, gerçeğin %25 – %75'i)"]
    for i in range(10):
        low, high = np.percentile(y[q == i], [25, 75])
        lines.append(f"   grup {i + 1:<4}{mean[q == i].mean():.2f} / {y[q == i].mean():.2f}   {low:.2f} – {high:.2f}")
    known = d["floor_count"].notna().to_numpy()
    xk, yk, gk = x[known].reset_index(drop=True), y[known], groups[known].reset_index(drop=True)
    with_floors = xk.assign(log_floors=np.log(d["floor_count"][known].to_numpy()))
    lines += ["", f"5. Kat sayısı bilinen projeler ({known.sum()})"]
    lines += [f"   {k:<18}{score(out_of_fold(lasso, v, yk, gk), yk)}" for k, v in (("katsız", xk), ("katlı", with_floors))]  # fmt: skip
    text = "\n".join(lines) + "\n"
    (get_settings().models_dir.parent / "data/outputs/raporlar/sure-saglamlik.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
