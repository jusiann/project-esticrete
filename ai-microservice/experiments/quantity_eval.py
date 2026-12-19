"""quantity_v2 doğruluğu: Türkel 2016 binalarında proje dışarıda (leave-one-project-out) sınama.

Her turda bir Türkel projesinin (A1, A2, ...) bütün blokları dışarıda kalır; sentetik veri kalan binalardan üretilir,
doğru / düzlem kurulur ve dışarıdaki bloklar tahmin edilir. Karşılaştırma:
    sabit ortalama, yalnız Türkel doğrusu, sentetikli (v1), sentetikli (v2, perde), eski katalog.
Ayyarkın (4 kat, bodrumsuz) bütün yöntemler için ayrıca raporlanır.

    uv run python experiments/quantity_eval.py
"""

import numpy as np
import pandas as pd

from esticrete_ai import datasets as q
from esticrete_ai.settings import get_settings  # noqa: E402

SEEDS = 20
OLD = {"beton": (0.32, 0.0031), "demir": (33.0, 0.655)}


def targets(t):
    return {"beton": (t.m_beton_m3 / t.alan_m2).to_numpy(), "demir": (t.m_demir_kg / t.alan_m2).to_numpy()}


def synthetic_line(t):
    """quantity_v1 yöntemi: t'den sapma + sentetik veri, tohum ortalaması → {ad: (4 kat değeri, eğim)}."""
    k, real = t.kat_toplam.to_numpy(float), targets(t)
    fits = {}
    for n, y in real.items():
        b0, b1 = q.ols(k, y)
        fits[n] = (b0, b1, y / (b0 + b1 * k) - 1)
    coefs = {n: [] for n in real}
    for seed in range(SEEDS):
        d = q.generate(t, fits, np.random.default_rng(seed))
        for n in real:
            coefs[n].append(q.ols(d.kat.to_numpy(), d[n].to_numpy()))
    out = {}
    for n, rows in coefs.items():
        b0, b1 = np.array(rows).mean(0)
        out[n] = (b0 + 4 * b1, b1)
    return out


def synthetic_plane_v2(t):
    """quantity_v2 yöntemi: Ayyarkın sabitli kat + perde_yuzey → {ad: (4 kat değeri, kat eğimi, perde eğimi)}."""
    k, p, real = t.kat_toplam.to_numpy(float), q.turkel_perde_yuzey(t), targets(t)
    fits = {n: (q.AYY[n], *q.anchored_fit_v2(k, p, y, q.AYY[n])) for n, y in real.items()}
    coefs = {n: [] for n in real}
    for seed in range(SEEDS):
        d = q.generate_v2(t, fits, np.random.default_rng(seed))
        for n in real:
            coefs[n].append(q.ols_v2(d.kat.to_numpy(), d.perde_yuzey.to_numpy(), d[n].to_numpy()))
    return {n: tuple(float(x) for x in np.array(rows).mean(0)) for n, rows in coefs.items()}


def catalog(at4, b1, k):
    return at4 + b1 * np.maximum(0, k - 4)


def catalog_v2(at4, b1, bp, k, p):
    return at4 + b1 * np.maximum(0, k - 4) + bp * p


def metrics(p, y):
    e = p - y
    return {"MAPE %": 100 * np.mean(np.abs(e / y)), "RMSE": float(np.sqrt(np.mean(e**2))),
            "R²": 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2), "en kötü %": 100 * np.max(np.abs(e / y))}  # fmt: skip


def main():
    t = pd.read_csv(get_settings().turkel_csv, sep=";")
    t["proje"] = t.bina.str.split("-").str[0]
    k, perde, real = t.kat_toplam.to_numpy(float), q.turkel_perde_yuzey(t), targets(t)
    methods = (
        "sabit ortalama",
        "yalnız Türkel doğrusu",
        "sentetikli (v1)",
        "sentetikli (v2, perde)",
        "eski katalog",
    )
    preds = {m: {n: np.zeros(len(t)) for n in real} for m in methods}
    groups = t.proje.unique()
    for g in groups:
        tr, te = t.proje != g, (t.proje == g).to_numpy()
        ktr, kte, pte = k[tr.to_numpy()], k[te], perde[te]
        sub = t[tr].reset_index(drop=True)
        syn = synthetic_line(sub)
        syn2 = synthetic_plane_v2(sub)
        for n, y in real.items():
            ytr = y[tr.to_numpy()]
            preds["sabit ortalama"][n][te] = ytr.mean()
            b0, b1 = q.ols(ktr, ytr)
            preds["yalnız Türkel doğrusu"][n][te] = b0 + b1 * kte
            preds["sentetikli (v1)"][n][te] = catalog(*syn[n], kte)
            preds["sentetikli (v2, perde)"][n][te] = catalog_v2(*syn2[n], kte, pte)
            preds["eski katalog"][n][te] = catalog(*OLD[n], kte)
    full = synthetic_line(t)
    full2 = synthetic_plane_v2(t)
    print(
        f"Türkel: {len(t)} bina, {len(groups)} proje; proje dışarıda sınama, sentetik {SEEDS} tohum × {q.N} proje\n"
    )
    for n, y in real.items():
        print(f"## {n} ({q.UNITS[n]})\n")
        print(
            "| Yöntem | MAPE % | RMSE | R² | En kötü % | Ayyarkın 4 kat hata % |\n|---|---|---|---|---|---|"
        )
        b0, b1 = q.ols(k, y)
        ayy = {"sabit ortalama": y.mean(), "yalnız Türkel doğrusu": b0 + 4 * b1, "sentetikli (v1)": full[n][0],
               "sentetikli (v2, perde)": full2[n][0], "eski katalog": OLD[n][0]}  # fmt: skip
        for m, p in preds.items():
            r = metrics(p[n], y)
            print(
                f"| {m} | {r['MAPE %']:.1f} | {r['RMSE']:.4g} | {r['R²']:.2f} | {r['en kötü %']:.1f} | "
                f"{100 * (ayy[m] / q.AYY[n] - 1):+.1f} |"
            )
        bands = [(0, 15), (15, 25), (25, 35), (35, 99)]
        p = preds["sentetikli (v2, perde)"][n]
        print("\nSentetikli (v2, perde), kat aralığına göre MAPE: " + ", ".join(
            f"{a}–{b if b < 99 else '+'} kat ({int(((k >= a) & (k < b)).sum())} bina) %"
            f"{100 * np.mean(np.abs(p[(k >= a) & (k < b)] / y[(k >= a) & (k < b)] - 1)):.1f}" for a, b in bands) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
