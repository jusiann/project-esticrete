"""Beton ve demir miktar modelini eğitir: models/quantity_v1.json ve model kartı (repo dışı).

uv run python training/train_quantity.py

Model: doğrusal regresyon (en küçük kareler), girdi toplam kat adedi (bodrum dahil), hedef m² kapalı alan başına beton
(m³) ve demir (kg). Eğitim verisi yalnız iki kaynaktan türetilmiş sentetik projelerdir (Adil, 2026-12-05):
  - Türkel 2016 (turkel2016): 65 tünel kalıp bina, 9–47 kat, gerçek metraj.
  - Ayyarkın ve Bayram 2023 (ayyarkin2023): 4 katlı tek bina, 1.749,66 m², beton 0,32 m³/m², demir 33,15 kg/m².
Sentetik proje üretimi (100 proje, 50 tohum): projelerin yarısı 3–8 kat, yarısı Türkel'in kat dağılımından. Ortalama
eğri 9 kat ve üstünde Türkel doğrusu, 4–9 kat arası Ayyarkın'dan Türkel'in 9 kat değerine doğrusal geçiş. Projeler eğrinin
üstüne konmaz: Türkel binalarının doğruya göre gerçek göreli sapmaları (aynı binadan beton ve demir birlikte) eklenir,
böylece 4–9 kat aralığı boş kalmaz ve her katta altta ve üstte kalan projeler olur. Veri tek dosyaya yazılır
(`data/inputs/sentetik_beton_demir.csv`, `split` sütunu: tohum 0–39 train, 40–49 test) ve eğitim o dosyadan okunur: her
eğitim tohumunda doğru en küçük karelerle kestirilir, model eğitim tohumlarının ortalama katsayısıdır; test tohumları ve
gerçek binalar (Türkel 65, Ayyarkın) ölçüm içindir.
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
TRAIN_SEEDS = 40  # tohum 0–39 eğitim, 40–49 sentetik test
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


def write_synthetic(d: pd.DataFrame, path) -> None:
    """Eğitim verisi tek dosya (data/inputs/sentetik_beton_demir.csv): SEEDS × N satır; `split` sütunu tohuma göre
    train (ilk TRAIN_SEEDS tohum) ya da test. Açık kaynaklardan (Türkel 2016, Ayyarkın 2023) türer; yine de repo dışında."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = d.assign(split=np.where(d.tohum < TRAIN_SEEDS, "train", "test"))
    cols = ["tohum", "split", "proje", "kat", "beton", "demir", "egri", "artik_bina"]
    d[cols].round({"beton": 4, "demir": 3}).to_csv(path, sep=";", index=False, encoding="utf-8")


def mape(p, y) -> float:
    return float(100 * np.mean(np.abs(p / y - 1)))


def main() -> None:
    s = get_settings()
    t = pd.read_csv(s.turkel_csv, sep=";")
    k = t.kat_toplam.to_numpy(float)
    real = {"beton": t.m_beton_m3.to_numpy() / t.alan_m2.to_numpy(), "demir": t.m_demir_kg.to_numpy() / t.alan_m2.to_numpy()}
    fits = {}
    for n, y in real.items():
        b0, b1 = ols(k, y)
        fits[n] = (b0, b1, y / (b0 + b1 * k) - 1)

    frames = [generate(t, fits, np.random.default_rng(seed)).assign(tohum=seed, proje=[f"S{seed:02d}-{i + 1:03d}" for i in range(N)])
              for seed in range(SEEDS)]  # fmt: skip
    write_synthetic(pd.concat(frames, ignore_index=True), s.synthetic_csv)
    data = pd.read_csv(s.synthetic_csv, sep=";")  # eğitim dosyadan: ne yazıldıysa o öğrenilir
    train, test = data[data.split == "train"], data[data.split == "test"]
    coefs = {n: [ols(g.kat.to_numpy(), g[n].to_numpy()) for _, g in train.groupby("tohum")] for n in real}
    model = {"version": VERSION, "trained_on": date.today().isoformat(), "method": "doğrusal regresyon (en küçük kareler), "
             f"{SEEDS} tohum × {N} sentetik proje (Türkel 2016 + Ayyarkın 2023); eğitim {TRAIN_SEEDS} tohum (tohum başına doğrunun "
             f"ortalaması), test {SEEDS - TRAIN_SEEDS} tohum", "targets": {}}  # fmt: skip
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
                               "ayyarkin_error": float(100 * (at4 / AYY[n] - 1)),
                               "synthetic_test_mape": mape(new(test.kat.to_numpy()), test[n].to_numpy()),
                               "synthetic_train_mape": mape(new(train.kat.to_numpy()), train[n].to_numpy())}  # fmt: skip
        m = model["targets"][n]
        card += [f"## {n.capitalize()} ({UNITS[n]})", "",
                 f"- Doğru: {b0:.4f} + {b1:.5f} × kat adedi → 4 katta {at4:.4f}; eğim eğitim tohumlarında %5–%95: "
                 f"{m['slope_p5_p95'][0]:.5f}–{m['slope_p5_p95'][1]:.5f}",
                 f"- Sentetik MAPE: eğitim %{m['synthetic_train_mape']:.1f}, test %{m['synthetic_test_mape']:.1f} "
                 f"({len(test)} görülmemiş sentetik proje)",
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
