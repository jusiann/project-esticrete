# ruff: noqa: B023  (lambda'lar döngüde hemen çağrılır; değişken sonradan değişmez)
"""Maliyetteki regresyon: beton ve demir miktarı (m² başına) ~ kat sayısı, Türkel 2016 (65 bina, 9–47 kat).

uv run python experiments/quantity_regression.py
Katalogdaki eğim (beton 0,0031 m³/m²/kat, demir 0,655 kg/m²/kat) bu doğrusal regresyonun eğimidir. Burada aynı veri
farklı yöntemlerle, "bir bina dışarıda" (LOO) doğrulamasıyla karşılaştırılır; ölçüt toplam miktarın MAPE'si değil
m² başına miktarın MAPE'sidir (alanla ölçeklenince aynı oran). Kesişim katalogda sabit (Ayyarkın 2023, 4 katlı bina);
OLS satırı kesişimi de veriden öğrenir (65 bina 9–47 katlı: düşük katlarda dışdeğerleme).
"""

import numpy as np
import pandas as pd
from linear_gd import GradientDescentRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from esticrete_ai.cost.catalog import load_catalog
from esticrete_ai.settings import get_settings

TARGETS = (
    ("Beton (m³/m²)", "m_beton_m3", "beton_m3_per_m2", 1.0),
    ("Demir (kg/m²)", "m_demir_kg", "demir_kg_per_m2", 1.0),
)


def loo(predict, n: int) -> np.ndarray:
    return np.array([predict(np.arange(n) != i, i) for i in range(n)])


def main() -> None:
    d = pd.read_csv(get_settings().raw_dir / "literature" / "turkel2016_binalar.csv", sep=";")
    area, floors = d.alan_m2.to_numpy(), d.kat_toplam.to_numpy(dtype=float)
    a = load_catalog().group("varsayim")
    one, two = floors[:, None], np.c_[floors, np.log(area)]
    excess = np.maximum(0, floors - 4)
    print(
        f"Türkel 2016, {len(d)} bina ({int(floors.min())}–{int(floors.max())} kat); LOO = bir bina dışarıda\n"
    )
    for title, column, base_name, _ in TARGETS:
        y = d[column].to_numpy() / area
        base = a[base_name]
        slope_name = "beton_kat_egimi" if "beton" in base_name else "demir_kat_egimi"

        def catalog(k, i):  # kesişim sabit, eğim eğitim binalarından
            return base + np.sum(excess[k] * (y[k] - base)) / np.sum(excess[k] ** 2) * excess[i]

        methods = {
            "Sabit oran (medyan)": lambda k, i: np.median(y[k]),
            "Katalog: sabit kesişim + öğrenilen eğim": catalog,
            "Doğrusal regresyon (kat)": lambda k, i: LinearRegression().fit(one[k], y[k]).predict(one[[i]])[0],
            "Doğrusal regresyon (kat + log alan)": lambda k, i: LinearRegression().fit(two[k], y[k]).predict(two[[i]])[0],
            "Ridge (kat + log alan)": lambda k, i: make_pipeline(StandardScaler(), Ridge(alpha=5.0)).fit(two[k], y[k]).predict(two[[i]])[0],
            "Doğrusal regresyon, sıfırdan gradient descent (kat)": lambda k, i: make_pipeline(StandardScaler(), GradientDescentRegressor()).fit(one[k], y[k]).predict(one[[i]])[0],
        }  # fmt: skip
        print(f"## {title}: ortalama {y.mean():.4f}, standart sapma {y.std():.4f}\n")
        print("| Yöntem | LOO MAPE | LOO R² | Medyan tahmin / ölçüm |\n|---|---|---|---|")
        for name, fn in methods.items():
            p = loo(fn, len(d))
            r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
            print(f"| {name} | %{100 * np.mean(np.abs(p / y - 1)):.1f} | {r2:.3f} | {np.median(p / y):.3f} |")
        fit = LinearRegression().fit(one, y)
        scale = 1000 if "demir" in slope_name else 1  # katalogda demir eğimi kg/m²/kat
        print(f"\nTüm 65 bina, doğrusal regresyon: y = {fit.intercept_:.4f} + {fit.coef_[0]:.5f} × kat (R² {fit.score(one, y):.3f}); "
              f"katalogdaki eğim {a[slope_name] / (1 if scale == 1 else 1):g}.\n")  # fmt: skip


if __name__ == "__main__":
    main()
