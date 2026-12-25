"""Beton ve demir miktar modelini eğitir: models/quantity_v3.json ve model kartı (repo dışı).

uv run python training/train_quantity.py

Model (quantity_v3, 2026-12-24): doğrusal regresyon (en küçük kareler), girdiler toplam kat adedi (bodrum dahil) ve
katalog geometrisinden türetilen bodrum çevre perde yüzeyi (`perde_yuzey = çevre × bodrum × kat_yüksekliği / alan`,
m²/m²), hedef m² kapalı alan başına beton (m³) ve demir (kg). Eğitim verisi yalnız iki kaynaktan türetilmiş sentetik
projelerdir:
  - Türkel 2016 (turkel2016): 65 tünel kalıp bina, 9–47 kat, 1–5 bodrum, gerçek metraj.
  - Ayyarkın ve Bayram 2023 (ayyarkin2023): 4 katlı bodrumsuz tek bina, 1.749,66 m², beton 0,32 m³/m², demir 33,15 kg/m².
Sentetik proje üretimi (100 proje, 50 tohum): yarısı 3–8 kat (bodrum ∈ {0, 1, 2}, taban 250–700 m²), yarısı Türkel'in
(kat_toplam, perde_yuzey) dağılımından. Ortalama yüzey Ayyarkın (4 kat, bodrumsuz) sabitli Türkel uyumundan gelir:
anchor + b_kat × max(0, kat − 4) + b_perde × perde_yuzey; aynı Türkel binasının göreli artıkları beton ve demir birlikte
eklenir; 3–8 katta sapma yarıya indirilir, projelerin onda biri tam sapmayla kalır (quantity_v3; gerekçe datasets.py
LOW_SPREAD). Veri tek dosyaya yazılır (`data/inputs/sentetik_beton_demir.csv`, `split`: tohum 0–39 train, 40–49 test) ve
eğitim o dosyadan okunur: her eğitim tohumunda `1 + max(0, kat − 4) + perde_yuzey` en küçük karelerle kestirilir, model
40 eğitim tohumunun ortalama katsayısıdır.
Katalog (`kalem_parametre.csv`) bu katsayıları kullanır: beton_m3_per_m2 / demir_kg_per_m2 = 4 kat bodrumsuz değer,
*_kat_egimi = kat eğimi (4 kat ve altında 0), *_perde_egimi = bodrum çevre perde eğimi. Tutarlılık ve çift sayım yokluğu
testleri: tests/test_cost.py.
"""

import json
from datetime import date

import numpy as np
import pandas as pd

from esticrete_ai.cost.catalog import load_catalog
from esticrete_ai.datasets import (
    AYY,
    SEEDS,
    TRAIN_SEEDS,
    UNITS,
    N,
    anchored_fit_v2,
    generate,
    generate_v2,
    mape,
    ols,
    ols_v2,
    turkel_perde_yuzey,
    write_synthetic,
)
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import QUANTITY

VERSION = QUANTITY.version
LOPO_SEEDS = 20
V1 = {"beton": (0.3118, 0.00263), "demir": (32.01, 0.578)}


def _fit_v2_from_df(
    t: pd.DataFrame, shape: float, floor_h: float, seeds: int
) -> dict[str, tuple[float, float, float]]:
    """Türkel alt kümesi üzerinde sentetik quantity_v3 eğitimi → {hedef: (at4, b_kat, b_perde)}."""
    k = t.kat_toplam.to_numpy(float)
    p = turkel_perde_yuzey(t, shape=shape, floor_h=floor_h)
    real = {
        "beton": t.m_beton_m3.to_numpy(float) / t.alan_m2.to_numpy(float),
        "demir": t.m_demir_kg.to_numpy(float) / t.alan_m2.to_numpy(float),
    }
    fits = {n: (AYY[n], *anchored_fit_v2(k, p, y, AYY[n])) for n, y in real.items()}
    coefs = {n: [] for n in real}
    for seed in range(seeds):
        d = generate_v2(t, fits, np.random.default_rng(seed), shape=shape, floor_h=floor_h)
        for n in real:
            coefs[n].append(ols_v2(d.kat.to_numpy(), d.perde_yuzey.to_numpy(), d[n].to_numpy()))
    return {n: tuple(float(x) for x in np.array(rows).mean(0)) for n, rows in coefs.items()}


def _fit_v1_from_df(t: pd.DataFrame, seeds: int) -> dict[str, tuple[float, float]]:
    """Karşılaştırma için Türkel alt kümesi üzerinde quantity_v1 eğitimi → {hedef: (at4, b_kat)}."""
    k = t.kat_toplam.to_numpy(float)
    real = {
        "beton": t.m_beton_m3.to_numpy(float) / t.alan_m2.to_numpy(float),
        "demir": t.m_demir_kg.to_numpy(float) / t.alan_m2.to_numpy(float),
    }
    fits = {}
    for n, y in real.items():
        b0, b1 = ols(k, y)
        fits[n] = (b0, b1, y / (b0 + b1 * k) - 1)
    coefs = {n: [] for n in real}
    for seed in range(seeds):
        d = generate(t, fits, np.random.default_rng(seed))
        for n in real:
            coefs[n].append(ols(d.kat.to_numpy(), d[n].to_numpy()))
    out = {}
    for n, rows in coefs.items():
        b0, b1 = np.array(rows).mean(0)
        out[n] = (float(b0 + 4 * b1), float(b1))
    return out


def _turkel_lopo(t: pd.DataFrame, shape: float, floor_h: float) -> tuple[dict[str, float], dict[str, float]]:
    """Türkel 23 proje üzerinde proje dışarıda (LOPO) sınama: v2 ve v1 MAPE %."""
    proje = t.bina.str.split("-").str[0]
    k = t.kat_toplam.to_numpy(float)
    p = turkel_perde_yuzey(t, shape=shape, floor_h=floor_h)
    real = {
        "beton": t.m_beton_m3.to_numpy(float) / t.alan_m2.to_numpy(float),
        "demir": t.m_demir_kg.to_numpy(float) / t.alan_m2.to_numpy(float),
    }
    pred_v2 = {n: np.zeros(len(t)) for n in real}
    pred_v1 = {n: np.zeros(len(t)) for n in real}
    for g in proje.unique():
        te = (proje == g).to_numpy()
        tr_df = t[~te].reset_index(drop=True)
        c2 = _fit_v2_from_df(tr_df, shape, floor_h, LOPO_SEEDS)
        c1 = _fit_v1_from_df(tr_df, LOPO_SEEDS)
        for n in real:
            at4, bk, bp = c2[n]
            pred_v2[n][te] = at4 + bk * np.maximum(0.0, k[te] - AYY["kat"]) + bp * p[te]
            a1, s1 = c1[n]
            pred_v1[n][te] = a1 + s1 * np.maximum(0.0, k[te] - AYY["kat"])
    return (
        {n: mape(pred_v2[n], real[n]) for n in real},
        {n: mape(pred_v1[n], real[n]) for n in real},
    )


def main() -> None:
    s = get_settings()
    assumptions = load_catalog().group("varsayim")
    shape, floor_h = float(assumptions["sekil_katsayisi"]), float(assumptions["kat_yuksekligi_m"])
    t = pd.read_csv(s.turkel_csv, sep=";")
    k = t.kat_toplam.to_numpy(float)
    p = turkel_perde_yuzey(t, shape=shape, floor_h=floor_h)
    real = {
        "beton": t.m_beton_m3.to_numpy(float) / t.alan_m2.to_numpy(float),
        "demir": t.m_demir_kg.to_numpy(float) / t.alan_m2.to_numpy(float),
    }
    fits = {n: (AYY[n], *anchored_fit_v2(k, p, y, AYY[n])) for n, y in real.items()}

    frames = [
        generate_v2(t, fits, np.random.default_rng(seed), shape=shape, floor_h=floor_h).assign(
            tohum=seed, proje=[f"S{seed:02d}-{i + 1:03d}" for i in range(N)]
        )
        for seed in range(SEEDS)
    ]
    write_synthetic(pd.concat(frames, ignore_index=True), s.synthetic_csv)
    data = pd.read_csv(s.synthetic_csv, sep=";")  # eğitim dosyadan: ne yazıldıysa o öğrenilir
    train, test = data[data.split == "train"], data[data.split == "test"]
    coefs = {
        n: [
            ols_v2(g.kat.to_numpy(), g.perde_yuzey.to_numpy(), g[n].to_numpy())
            for _, g in train.groupby("tohum")
        ]
        for n in real
    }
    lopo_v2, lopo_v1 = _turkel_lopo(t, shape, floor_h)

    model = {
        "version": VERSION,
        "trained_on": date.today().isoformat(),
        "method": (
            f"doğrusal regresyon (en küçük kareler: kat adedi + bodrum çevre perde yüzeyi), "
            f"{SEEDS} tohum × {N} sentetik proje (Türkel 2016 + Ayyarkın 2023 sabitli); "
            f"eğitim {TRAIN_SEEDS} tohum (tohum başına katsayıların ortalaması), test {SEEDS - TRAIN_SEEDS} tohum"
        ),
        "features": ["kat", "perde_yuzey"],
        "geometry": {"sekil_katsayisi": shape, "kat_yuksekligi_m": floor_h},
        "targets": {},
    }
    card = [
        f"# Model kartı: {VERSION}",
        "",
        f"- Eğitim tarihi: {model['trained_on']}",
        f"- Yöntem: {model['method']}",
        "- Girdiler: toplam kat adedi (bodrum dahil) ve katalog geometrisinden bodrum çevre perde yüzeyi "
        "(`perde_yuzey = çevre × bodrum × kat_yüksekliği / alan`, m²/m²); hedef: m² kapalı alan başına miktar",
        "- Katalog formülü: değer(4 kat, bodrumsuz) + kat_eğimi × max(0, kat_adedi − 4) + perde_eğimi × perde_yuzey",
        "",
    ]
    for n, rows in coefs.items():
        c = np.array(rows)
        at4, bk, bp = c.mean(0)
        b0 = at4 - AYY["kat"] * bk
        pred = lambda kk, pp, at4=at4, bk=bk, bp=bp: at4 + bk * np.maximum(0.0, kk - AYY["kat"]) + bp * pp  # noqa: E731
        was = lambda kk, n=n: V1[n][0] + V1[n][1] * np.maximum(0.0, kk - AYY["kat"])  # noqa: E731
        y = real[n]
        pred_turkel = pred(k, p)
        ratios = pred_turkel / y
        model["targets"][n] = {
            "intercept": float(b0),
            "slope": float(bk),
            "perde_slope": float(bp),
            "at_4_floors": float(at4),
            "slope_p5_p95": [float(np.quantile(c[:, 1], 0.05)), float(np.quantile(c[:, 1], 0.95))],
            "perde_slope_p5_p95": [float(np.quantile(c[:, 2], 0.05)), float(np.quantile(c[:, 2], 0.95))],
            "turkel_mape": mape(pred_turkel, y),
            "turkel_mape_previous": mape(was(k), y),
            "turkel_lopo_mape": float(lopo_v2[n]),
            "turkel_lopo_mape_v1": float(lopo_v1[n]),
            "turkel_mean_ratio": float(np.mean(ratios)),
            "turkel_median_ratio": float(np.median(ratios)),
            "ayyarkin_error": float(100 * (at4 / AYY[n] - 1)),
            "synthetic_test_mape": mape(
                pred(test.kat.to_numpy(), test.perde_yuzey.to_numpy()), test[n].to_numpy()
            ),
            "synthetic_train_mape": mape(
                pred(train.kat.to_numpy(), train.perde_yuzey.to_numpy()), train[n].to_numpy()
            ),
        }
        m = model["targets"][n]
        card += [
            f"## {n.capitalize()} ({UNITS[n]})",
            "",
            f"- Formül (4+ kat): {at4:.4f} + {bk:.5f} × (kat_adedi − 4) + {bp:.4f} × perde_yuzey "
            f"(doğrusal kesişim {b0:.4f})",
            f"- Eğitim tohumlarında %5–%95: kat eğimi {m['slope_p5_p95'][0]:.5f}–{m['slope_p5_p95'][1]:.5f}; "
            f"perde eğimi {m['perde_slope_p5_p95'][0]:.4f}–{m['perde_slope_p5_p95'][1]:.4f}",
            f"- Sentetik MAPE: eğitim %{m['synthetic_train_mape']:.1f}, test %{m['synthetic_test_mape']:.1f} "
            f"({len(test)} görülmemiş sentetik proje)",
            f"- Türkel 65 bina: örnek içi MAPE %{m['turkel_mape']:.2f} (quantity_v1 %{m['turkel_mape_previous']:.2f}); "
            f"proje dışarıda LOPO MAPE %{m['turkel_lopo_mape']:.2f} (quantity_v1 %{m['turkel_lopo_mape_v1']:.2f})",
            f"- Çift sayım kontrolü (Türkel 65 bina, temel ve bodrum dahil gerçek metraj): "
            f"tahmin / gerçek ortalama {m['turkel_mean_ratio']:.3f}, medyan {m['turkel_median_ratio']:.3f}",
            f"- Ayyarkın (4 kat, bodrumsuz) hatası: %{m['ayyarkin_error']:+.1f}",
            "",
        ]
    card += [
        "## Çift sayım ve radye kararı",
        "",
        "- **Çift sayım yok:** Türkel 65 binanın tamamında 1–5 bodrum vardır; `quantity_v1` ortalama bodrum etkisini "
        "kat eğimine gömdüğü için bodrumsuz çok katlı binaları yukarıda, çok bodrumlu binaları aşağıda tahmin ediyordu. "
        "`quantity_v3` bodrum çevre perdesini ayırır; bodrumsuz çok katlı taban `quantity_v1`'in altındadır (ör. 10 kat "
        "bodrumsuz beton 0,326 vs v1 0,328; 20 kat bodrumsuz 0,345 vs v1 0,354) ve Türkel 65 binada tahmin / gerçek "
        "ortalaması ≈ 1,00 kalır.",
        "- **Radye dışarıda bırakıldı:** Katalog radye yoğunluğu (`taban × radye_kalınlığı / alan`) Türkel 65 binada "
        "`kat_toplam` ile `r = −0,925` eşdoğrusaldır. Sabitsiz modelde demir LOPO MAPE'sini bozar (%8,1 → %9,2) ve "
        "Ayyarkın'da +%53,8 sapma üretir; Ayyarkın sabitli modelde ise 4→10 kat arası beton monotonluğunu tersine çevirir "
        "(0,320 → 0,279 m³/m²). Bu nedenle `quantity_v3` yalnız `kat_adedi + perde_yuzey` kullanır.",
        "",
        "## Sınırlar",
        "",
        "- 9 katın altında gerçek ölçüm yalnız Ayyarkın'ın tek bodrumsuz binasıdır; o aralıktaki sentetik projelerin "
        "ortalaması Ayyarkın sabitli doğrusal yüzey varsayımıdır.",
        "- Türkel binaları tek firmanın tünel kalıp binalarıdır (İstanbul); sapmalar bu binalardan taşınır.",
        "- Perde yüzeyi katalog geometrisinden (`çevre × bodrum × 3,0 / alan`) türetilir; bodrum kat alanı üstyapı "
        "tabanından geniş (otopark yayılmış) projelerde perde yüzeyi alt sınır kalabilir.",
        "- 3–8 katta sapma, 15 kat ve altındaki 9 gerçek binanın (3 proje) sapma oranına göre yarıya indirilmiştir; onda birlik "
        "tam sapma payı varsayımdır. Sentetik MAPE'nin düşmesi doğruluk artışı değildir, ölçüt Türkel LOPO'dur.",
        "- Sentetik veri kaynaklardaki bilgiyi çoğaltmaz; 3–8 kat ve bodrumsuz–bodrumlu aralığı dengeli eğitmeyi sağlar.",
    ]
    out = s.models_dir
    out.mkdir(exist_ok=True)
    (out / QUANTITY.file).write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / QUANTITY.card).write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
