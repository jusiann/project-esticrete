"""quantity_v1 doğruluğu: Türkel 2016 binalarında proje dışarıda (leave-one-project-out) sınama.

Her turda bir Türkel projesinin (A1, A2, ...) bütün blokları dışarıda kalır; sentetik veri kalan binalardan üretilir,
doğru kurulur ve dışarıdaki bloklar tahmin edilir. Karşılaştırma:
    sabit ortalama, yalnız Türkel üzerinde doğru (sentetiksiz), sentetikli doğru (quantity_v1 yöntemi), eski katalog.
Ayyarkın (4 kat) bütün yöntemler için ayrıca raporlanır.

    uv run python experiments/quantity_eval.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import train_quantity as q  # noqa: E402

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


def catalog(at4, b1, k):
    return at4 + b1 * np.maximum(0, k - 4)


def metrics(p, y):
    e = p - y
    return {"MAPE %": 100 * np.mean(np.abs(e / y)), "RMSE": float(np.sqrt(np.mean(e**2))),
            "R²": 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2), "en kötü %": 100 * np.max(np.abs(e / y))}  # fmt: skip


def main():
    t = pd.read_csv(get_settings().raw_dir / "literature" / "turkel2016_binalar.csv", sep=";")
    t["proje"] = t.bina.str.split("-").str[0]
    k, real = t.kat_toplam.to_numpy(float), targets(t)
    preds = {m: {n: np.zeros(len(t)) for n in real} for m in ("sabit ortalama", "yalnız Türkel doğrusu", "sentetikli (v1)",
                                                               "eski katalog")}  # fmt: skip
    groups = t.proje.unique()
    for g in groups:
        tr, te = t.proje != g, (t.proje == g).to_numpy()
        ktr, kte = k[tr.to_numpy()], k[te]
        syn = synthetic_line(t[tr].reset_index(drop=True))
        for n, y in real.items():
            ytr = y[tr.to_numpy()]
            preds["sabit ortalama"][n][te] = ytr.mean()
            b0, b1 = q.ols(ktr, ytr)
            preds["yalnız Türkel doğrusu"][n][te] = b0 + b1 * kte
            preds["sentetikli (v1)"][n][te] = catalog(*syn[n], kte)
            preds["eski katalog"][n][te] = catalog(*OLD[n], kte)
    full = synthetic_line(t)
    print(f"Türkel: {len(t)} bina, {len(groups)} proje; proje dışarıda sınama, sentetik {SEEDS} tohum × {q.N} proje\n")
    for n, y in real.items():
        print(f"## {n} ({q.UNITS[n]})\n")
        print("| Yöntem | MAPE % | RMSE | R² | En kötü % | Ayyarkın 4 kat hata % |\n|---|---|---|---|---|---|")
        b0, b1 = q.ols(k, y)
        ayy = {"sabit ortalama": y.mean(), "yalnız Türkel doğrusu": b0 + 4 * b1, "sentetikli (v1)": full[n][0],
               "eski katalog": OLD[n][0]}  # fmt: skip
        for m, p in preds.items():
            r = metrics(p[n], y)
            print(f"| {m} | {r['MAPE %']:.1f} | {r['RMSE']:.4g} | {r['R²']:.2f} | {r['en kötü %']:.1f} | "
                  f"{100 * (ayy[m] / q.AYY[n] - 1):+.1f} |")
        bands = [(0, 15), (15, 25), (25, 35), (35, 99)]
        p = preds["sentetikli (v1)"][n]
        print("\nSentetikli (v1), kat aralığına göre MAPE: " + ", ".join(
            f"{a}–{b if b < 99 else '+'} kat ({int(((k >= a) & (k < b)).sum())} bina) %"
            f"{100 * np.mean(np.abs(p[(k >= a) & (k < b)] / y[(k >= a) & (k < b)] - 1)):.1f}" for a, b in bands) + "\n")  # fmt: skip


if __name__ == "__main__":
    main()
