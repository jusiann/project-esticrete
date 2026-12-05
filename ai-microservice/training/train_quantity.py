"""Beton ve demir miktar modelini eğitir: models/quantity_v1.json ve model kartı (repo dışı).

uv run python training/train_quantity.py

Model: doğrusal regresyon (en küçük kareler), girdi toplam kat adedi (bodrum dahil), hedef m² kapalı alan başına beton
(m³) ve demir (kg). Eğitim verisi yalnız iki kaynaktan türetilmiş sentetik projelerdir (Adil, 2026-12-05):
  - Türkel 2016 (turkel2016): 65 tünel kalıp bina, 9–47 kat, gerçek metraj.
  - Ayyarkın ve Bayram 2023 (ayyarkin2023): 4 katlı tek bina, 1.749,66 m², beton 0,32 m³/m², demir 33,15 kg/m².
Sentetik proje üretimi (100 proje, 50 tohum): projelerin yarısı 3–8 kat, yarısı Türkel'in kat dağılımından. Ortalama
eğri 9 kat ve üstünde Türkel doğrusu, 4–9 kat arası Ayyarkın'dan Türkel'in 9 kat değerine doğrusal geçiş. Projeler eğrinin
üstüne konmaz: Türkel binalarının doğruya göre gerçek göreli sapmaları (aynı binadan beton ve demir birlikte) eklenir,
böylece 4–9 kat aralığı boş kalmaz ve her katta altta ve üstte kalan projeler olur. Her tohumda doğru en küçük karelerle
kestirilir; model 50 tohumun ortalama katsayısıdır.
Katalog (`kalem_parametre.csv`) bu katsayıları kullanır: beton_m3_per_m2 / demir_kg_per_m2 = 4 kattaki değer,
*_kat_egimi = eğim (formül kat adedi − 4; 4 kat ve altında sabit). Tutarlılık testi: tests/test_cost.py.
"""

import json
from datetime import date

import numpy as np
import pandas as pd

from esticrete_ai.settings import get_settings

VERSION = "quantity_v1"
AYY = {"kat": 4, "alan": 1749.66, "beton": 0.32, "demir": 58.0e3 / 1749.66}
N, SEEDS = 100, 50
UNITS = {"beton": "m³/m²", "demir": "kg/m²"}


def ols(x, y):
    """(kesişim, eğim) en küçük kareler."""
    return np.polyfit(x, y, 1)[::-1]


def generate(t: pd.DataFrame, fits: dict, rng) -> pd.DataFrame:
    k = np.where(rng.random(N) < 0.5, rng.integers(3, 9, N), rng.choice(t.kat_toplam.to_numpy(), N)).astype(float)
    idx = rng.integers(0, len(t), N)  # sapmanın alındığı Türkel binası
    segment = np.where(k >= 9, "turkel", np.where(k < 4, "ayyarkin", "ayyarkin-turkel gecisi"))
    out = {"kat": k, "egri": segment, "artik_bina": t.bina.to_numpy()[idx]}
    for name, (b0, b1, rel) in fits.items():
        t9 = b0 + 9 * b1
        mean = np.where(k >= 9, b0 + b1 * k, np.where(k < 4, AYY[name], AYY[name] + (t9 - AYY[name]) * (k - 4) / 5))
        out[name] = mean * (1 + rel[idx])
    return pd.DataFrame(out)


def write_synthetic(d: pd.DataFrame, folder) -> None:
    """Eğitimde kullanılan sentetik veri: bütün tohumlar (SEEDS × N satır) ve örnek olarak tohum 0'ın 100 projesi.
    Açık kaynaklardan (Türkel 2016, Ayyarkın 2023) türer; yine de data/ repoya girmez."""
    folder.mkdir(parents=True, exist_ok=True)
    cols = ["tohum", "proje", "kat", "beton", "demir", "egri", "artik_bina"]
    d = d[cols].round({"beton": 4, "demir": 3})
    d.to_csv(folder / f"sentetik_beton_demir_{SEEDS}x{N}.csv", sep=";", index=False, encoding="utf-8")
    d[d.tohum == 0].to_csv(folder / f"sentetik_beton_demir_{N}.csv", sep=";", index=False, encoding="utf-8")


def mape(p, y) -> float:
    return float(100 * np.mean(np.abs(p / y - 1)))


def main() -> None:
    s = get_settings()
    t = pd.read_csv(s.raw_dir / "literature" / "turkel2016_binalar.csv", sep=";")
    k = t.kat_toplam.to_numpy(float)
    real = {"beton": t.m_beton_m3.to_numpy() / t.alan_m2.to_numpy(), "demir": t.m_demir_kg.to_numpy() / t.alan_m2.to_numpy()}
    fits = {}
    for n, y in real.items():
        b0, b1 = ols(k, y)
        fits[n] = (b0, b1, y / (b0 + b1 * k) - 1)

    coefs = {n: [] for n in real}
    frames = []
    for seed in range(SEEDS):
        d = generate(t, fits, np.random.default_rng(seed))
        frames.append(d.assign(tohum=seed, proje=[f"S{seed:02d}-{i + 1:03d}" for i in range(N)]))
        for n in real:
            coefs[n].append(ols(d.kat.to_numpy(), d[n].to_numpy()))
    write_synthetic(pd.concat(frames, ignore_index=True), s.derived_dir / "quantity")
    model = {"version": VERSION, "trained_on": date.today().isoformat(), "method": "doğrusal regresyon (en küçük kareler), "
             f"{SEEDS} tohum × {N} sentetik proje (Türkel 2016 + Ayyarkın 2023), tohum ortalaması", "targets": {}}  # fmt: skip
    card = [f"# Model kartı: {VERSION}", "", f"- Eğitim tarihi: {model['trained_on']}", f"- Yöntem: {model['method']}",
            "- Girdi: toplam kat adedi (bodrum dahil); hedef: m² kapalı alan başına miktar",
            "- Katalog formülü: değer(4 kat) + eğim × (kat adedi − 4); 4 kat ve altında sabit", ""]  # fmt: skip
    old = {"beton": (0.32, 0.0031), "demir": (33.0, 0.655)}
    for n, rows in coefs.items():
        c = np.array(rows)
        b0, b1 = c.mean(0)
        at4 = b0 + 4 * b1
        new = lambda kk, at4=at4, b1=b1: at4 + b1 * np.maximum(0, kk - 4)  # noqa: E731
        was = lambda kk, n=n: old[n][0] + old[n][1] * np.maximum(0, kk - 4)  # noqa: E731
        y = real[n]
        model["targets"][n] = {"intercept": float(b0), "slope": float(b1), "at_4_floors": float(at4),
                               "slope_p5_p95": [float(np.quantile(c[:, 1], 0.05)), float(np.quantile(c[:, 1], 0.95))],
                               "turkel_mape": mape(new(k), y), "turkel_mape_previous": mape(was(k), y),
                               "ayyarkin_error": float(100 * (at4 / AYY[n] - 1))}  # fmt: skip
        m = model["targets"][n]
        card += [f"## {n.capitalize()} ({UNITS[n]})", "",
                 f"- Doğru: {b0:.4f} + {b1:.5f} × kat adedi → 4 katta {at4:.4f}; eğim 50 tohumda %5–%95: "
                 f"{m['slope_p5_p95'][0]:.5f}–{m['slope_p5_p95'][1]:.5f}",
                 f"- Türkel 65 bina MAPE: %{m['turkel_mape']:.1f} (önceki katalog %{m['turkel_mape_previous']:.1f})",
                 f"- Ayyarkın (4 kat) hatası: %{m['ayyarkin_error']:+.1f}", ""]  # fmt: skip
    card += ["## Sınırlar", "",
             "- 4–9 kat arası gerçek ölçüm yalnız Ayyarkın'ın tek binası; o aralıktaki sentetik projelerin ortalaması "
             "Ayyarkın ile Türkel arasındaki geçiş varsayımıdır, ölçüm değildir.",
             "- Türkel binaları tek firmanın tünel kalıp binalarıdır (İstanbul); sapmalar bu binalardan taşınır.",
             "- Sentetik veri kaynaklardaki bilgiyi çoğaltmaz; 4–9 kat aralığını boş bırakmadan eğitmeyi sağlar."]  # fmt: skip
    out = s.models_dir
    out.mkdir(exist_ok=True)
    (out / f"{VERSION}.json").write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / f"{VERSION}.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
