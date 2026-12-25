"""Bölge girdisi denemesi (final raporu 3.1): bölgeler arası süre ve m² bedeli farkı, bölgeli ve bölgesiz süre modeli.
YapıRadar'dan yalnız bölge özeti yazılır, satır yazılmaz. Karar (Adil, 24 Aralık): bölge duration_v5'te yok.

Fark: log(süre) ya da log(m² bedeli, USD) büyüklük, daire, özellik sayısı ve kamu/özel ile açıklanır (bedelde kat ve
blok da eklenir; kayıtsız kat ve daire tamamlama modelinden); kalan kısmın bölge ortalaması. Aralık: iller yeniden
örneklenerek (1.500 tekrar) %2,5–%97,5. Bedel gerçekleşen maliyet değildir; maliyet motoru bölge kullanmaz.

uv run python experiments/bolge_etkisi.py
"""

import warnings

import numpy as np
import pandas as pd

from esticrete_ai.data import load_features, load_projects
from esticrete_ai.datasets import duration_cohort
from esticrete_ai.duration.features import GROUP, REGIONS, TARGET, build_features
from esticrete_ai.loglinear import lasso_pipeline
from esticrete_ai.validation import coverage_by_province, cross_validate, rounded_predictor

warnings.filterwarnings("ignore")

p = pd.read_csv("data/inputs/yapiradar_projeler.csv", sep=";")
k = p[p["kohort_626"].astype(str).str.lower().isin(["1", "true", "1.0"])]
amenities = k.ozellikler.fillna("").map(
    lambda t: len([x for x in str(t).replace("|", ",").split(",") if x.strip()])
)
area = np.log(k.kapali_alan_m2)
units = np.log(k.daire_sayisi.fillna(k.daire_sayisi.median()))
common = [np.ones(len(k)), area, area**2, amenities, (k.kamu_ozel == "Kamu") * 1.0]
blocks = np.log(k.blok_sayisi.fillna(1).clip(lower=1))
filled = [np.log(k.bant_daire.astype(float)), np.log(k.bant_kat.astype(float)), blocks]
region, province = k.bolge.to_numpy(), k.il.to_numpy()
rows = {il: np.flatnonzero(province == il) for il in np.unique(province)}


def effect(target, columns):
    """Bölge başına fark (%) ve il örneklemeli %95 aralığı."""
    x, y = np.column_stack(columns), np.log(target.to_numpy(float))

    def residual(ix):
        return y[ix] - x[ix] @ np.linalg.lstsq(x[ix], y[ix], rcond=None)[0]

    point = residual(np.arange(len(y)))
    boot = {b: [] for b in np.unique(region)}
    rng = np.random.default_rng(0)
    for _ in range(1500):
        ix = np.concatenate([rows[il] for il in rng.choice(list(rows), len(rows))])
        r = residual(ix)
        for b, values in boot.items():
            if (mask := region[ix] == b).any():
                values.append(r[mask].mean())
    pct = {
        b: np.expm1([point[region == b].mean(), *np.percentile(v, [2.5, 97.5])]) * 100
        for b, v in boot.items()
    }
    return pct, point


duration, residuals = effect(k.sure_ceyrek, [*common, units])
price, _ = effect(k.bedel_usd_m2, [*common, *filled])
print("bölge; proje; ortalama süre (çeyrek); süre farkı [%95]; m² bedeli farkı [%95]")
for b in sorted(duration, key=lambda b: -duration[b][0]):
    m = region == b
    cells = ["%{:+.0f} [{:+.0f}..{:+.0f}]".format(*e[b]) for e in (duration, price)]
    print(f"{b}; {m.sum()}; {k.sure_ceyrek[m].mean():.1f}; {cells[0]}; {cells[1]}")
blacksea = k.assign(r=residuals)[region == "Karadeniz"].groupby("il").r.mean()
print(f"Karadeniz'de süre farkı pozitif il: {(blacksea > 0).sum()} / {len(blacksea)}")

# Aynı doğrulamada (il gruplu 5 parça × 3 tekrar) bölgesiz (duration_v5) ve bölge göstergeli (duration_v4) model
t = duration_cohort(load_projects())
target, groups = t[TARGET], t[GROUP]
plain = build_features(t, load_features())
with_region = plain.assign(**{f"region_{r}": (t["region"] == r).astype(float) for r in REGIONS[1:]})
single = pd.Series(np.arange(len(t)), index=t.index)  # rastgele bölme: aynı il iki yanda da olabilir
for name, x in (("bölgesiz (ürün)", plain), ("bölgeli", with_region)):
    s, c = cross_validate(rounded_predictor(0.01), x, target, groups), coverage_by_province(lasso_pipeline(0.01), x, target, groups)  # fmt: skip
    print(f"{name}: MAE {s.mae:.3f}, R² {s.r2:.3f}, %80 kapsama {c[0.8]['coverage']:.3f}, genişlik {c[0.8]['mean_width']:.2f}")
    print(f"{name}, rastgele bölme: MAE {cross_validate(rounded_predictor(0.01), x, target, single).mae:.3f}")

rng = np.random.default_rng(0)
provinces = np.array(sorted(groups.unique()))
error, bias = np.zeros((2, len(t))), np.zeros((2, len(t)))
for _ in range(3):
    fold = groups.map(dict(zip(rng.permutation(provinces), np.arange(len(provinces)) % 5, strict=True))).to_numpy()
    for f in range(5):
        train, test = fold != f, fold == f
        for i, x in enumerate((plain, with_region)):
            guess = np.round(np.exp(lasso_pipeline(0.01).fit(x[train], np.log(target[train])).predict(x[test])))
            error[i, test] += np.abs(guess - target[test]) / 3
            bias[i, test] += (guess - target[test]) / 3
delta = error[0] - error[1]
members = [np.flatnonzero(groups.to_numpy() == p) for p in provinces]
draws = [delta[np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])].mean() for _ in range(2000)]  # fmt: skip
low, high = np.percentile(draws, [2.5, 97.5])
print(f"MAE farkı (bölgesiz − bölgeli): {delta.mean():+.3f} [{low:+.2f}..{high:+.2f}]")
m = (t["region"] == "Karadeniz").to_numpy()
print(f"Karadeniz'de ortalama sapma: bölgesiz {bias[0][m].mean():+.1f}, bölgeli {bias[1][m].mean():+.1f} çeyrek")
