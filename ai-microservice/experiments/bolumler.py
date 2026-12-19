"""Kıyas bölümleri: her tablonun verisi (girdi, log hedef, grup), başlığı ve skoru tek yerde.

Ürün kıyası (`kiyas.py urun`), kendi modelimizin denemeleri (`kiyas.py kendi`) ve hazır model kıyası
(`kiyas.py hazir`) aynı tabloları farklı yöntem listeleriyle doldurur; doğrulama `esticrete_ai.validation`
(il gruplu 5 kat × 3 tekrar, test illeri eğitimde yok). Miktarda Türkel projesi dışarıda bırakılır.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from esticrete_ai.settings import get_settings
from esticrete_ai.validation import fit_predict_log, run_methods


@dataclass(frozen=True)
class Table:
    key: str  # bölüm içindeki tablo: "" ya da tamamlama hedefi (parça anahtarlarında kullanılır)
    title: str
    header: list[str]
    note: str
    x: pd.DataFrame
    log_y: np.ndarray
    groups: pd.Series
    score: Callable  # (gerçek log, tahmin log) → tablo hücreleri


def table(title, header, rows, note=""):
    lines = [f"## {title}", "", "| Model | " + " | ".join(header) + " |", "|---" * (len(header) + 1) + "|"]
    lines += [f"| {n} | " + " | ".join(v) + " |" for n, v in rows.items()]
    return "\n".join(lines + ([""] + [note] if note else []) + [""])


# --- Veri --------------------------------------------------------------------------------------------------------


def duration_data():
    """(projeler, girdi, süre, il): duration_v4'ün kesilmesiz kohortu (626)."""
    from esticrete_ai.data import load_features, load_projects
    from esticrete_ai.datasets import duration_cohort
    from esticrete_ai.duration.features import GROUP, TARGET, build_features

    p = duration_cohort(load_projects())
    return p, build_features(p, load_features()), p[TARGET].to_numpy(float), p[GROUP]


def band_data():
    """(tablo, girdi, oran, il): bant eğitiminin YapıRadar tablosuna yazdığı oran ve bant_kat / bant_daire.
    Kayıtsız kat ve daire tüm veriyle eğitilmiş tamamlama modelinden; ürün doğrulaması bunu kat içinde yeniden
    yapar (kıyas için fark yok sayıldı)."""
    from esticrete_ai.cost.band import band_features

    p = pd.read_csv(get_settings().projects_csv, sep=None, engine="python")
    p = p[p["oran"].notna() & (p["oran"] > 0)].reset_index(drop=True)
    x = band_features(p.kapali_alan_m2, p.bant_kat, p.bant_daire, p.blok_sayisi.fillna(1))
    return p, x, p.oran.to_numpy(float), p["il"]


# --- Skorlar -----------------------------------------------------------------------------------------------------


def duration_score(ly, lp):
    yy, pp = np.round(np.exp(ly)), np.maximum(1, np.round(np.exp(lp)))
    e = pp - yy
    r2 = 1 - np.sum(e**2) / np.sum((yy - yy.mean()) ** 2)
    return [
        f"{np.abs(e).mean():.3f}",
        f"{np.sqrt(np.mean(e**2)):.3f}",
        f"{r2:.3f}",
        f"{np.mean(np.abs(e) <= 1):.1%}",
    ]


def band_score(ly, lp):
    e = lp - ly
    return [
        f"{np.abs(e).mean():.4f}",
        f"{np.median(np.abs(e)):.4f}",
        f"{np.exp(np.abs(e).mean()) - 1:.1%}",
    ]


def completion_score(integer: bool):
    def score(ly, lp):
        yy = np.exp(ly)
        pp = np.maximum(1, np.round(np.exp(lp))) if integer else np.exp(lp)
        yy = np.round(yy) if integer else yy
        e = np.abs(pp - yy)
        return [f"{e.mean():.3f}" if integer else f"{e.mean():.0f} m²", f"{np.median(e / yy):.1%}",
                f"{np.mean(pp == yy):.1%}" if integer else "—"]  # fmt: skip

    return score


# --- Bölümler ----------------------------------------------------------------------------------------------------


def duration_tables() -> list[Table]:
    p, x, y, g = duration_data()
    return [Table("", f"Süre (duration_v4 girdileri, {len(p)} proje, hedef log çeyrek)",
                  ["MAE (çeyrek)", "RMSE", "R²", "±1 çeyrek"], "Ürün: Lasso.", x, np.log(y), g, duration_score)]  # fmt: skip


def band_tables() -> list[Table]:
    p, x, y, g = band_data()
    return [Table("", f"Maliyet bandı (cost_band_v4 girdileri, {len(p)} proje, hedef log oran)",
                  ["log oran MAE", "medyan |hata|", "≈ ortalama sapma"],
                  "Ürün: Lasso. Not: kayıtsız kat ve daire tüm veriyle eğitilmiş tamamlama modelinden (tablodaki bant_kat, bant_daire); "
                  "ürün doğrulaması bunu kat içinde yeniden yapar, kıyas için fark yok sayıldı.",
                  x, np.log(y), g, band_score)]  # fmt: skip


def completion_tables(area_only: bool = False) -> list[Table]:
    """area_only: ürünün "yalnız alan" senaryosu (kullanıcı yalnız alanı ve bölgeyi yazmış; `build_features(..., True)`)."""
    from esticrete_ai.completion.features import GROUP, TARGETS, build_features, labelled
    from esticrete_ai.data import load_projects

    projects, out = load_projects(), []
    names = {"floor_count": "Kat", "unit_count": "Daire", "land_area_m2": "Arsa (m²)", "block_count": "Blok"}
    for t in TARGETS:
        k = labelled(projects, t).reset_index(drop=True)
        out.append(Table(t, f"Tamamlama: {names[t]} ({len(k)} proje, {'yalnız alan ve bölgeyle' if area_only else 'yazılan alanlarla'})", ["MAE", "MdAPE", "tam isabet"],
                         "Ürün: Lasso (yalnız alan modeli)." if area_only else
                         "Ürün: Lasso. OLS katta çöküyor: oran sütunları log sütunlarının tam doğrusal birleşimi.",
                         build_features(k, t, area_only), np.log(k[t].to_numpy(float)), k[GROUP],
                         completion_score(t != "land_area_m2")))  # fmt: skip
    return out


TABLES = {"sure": duration_tables, "bant": band_tables, "tamamlama": completion_tables,
          "tamamlama-alan": lambda: completion_tables(area_only=True)}  # fmt: skip


def render(section: str, methods: dict, cache_for: Callable | None = None) -> str:
    """Bölümün tabloları; cache_for(sıra, tablo) → run_methods'un parça önbelleği (deneyler)."""
    tables = TABLES[section]()
    return "\n".join(
        table(t.title, t.header, run_methods(methods, t.x, t.log_y, t.groups, t.score,
                                             cache=cache_for(i, t) if cache_for else None), t.note)
        for i, t in enumerate(tables)
    )  # fmt: skip


def quantity(methods: dict, seeds: int = 5) -> str:
    """Beton / demir: Türkel 65 bina, proje dışarıda bırakılır; eğitim o proje olmadan üretilen sentetik veri."""
    from esticrete_ai import datasets as q

    t = pd.read_csv(get_settings().turkel_csv, sep=";")
    t["proje"] = t.bina.str.split("-").str[0]
    k = t.kat_toplam.to_numpy(float)
    real = {"beton": (t.m_beton_m3 / t.alan_m2).to_numpy(), "demir": (t.m_demir_kg / t.alan_m2).to_numpy()}
    preds = {n: {m: np.zeros(len(t)) for m in methods} for n in real}
    for g in t.proje.unique():
        tr, te = (t.proje != g).to_numpy(), (t.proje == g).to_numpy()
        sub = t[tr].reset_index(drop=True)
        fits = {}
        for n, y in real.items():
            b0, b1 = q.ols(k[tr], y[tr])
            fits[n] = (b0, b1, y[tr] / (b0 + b1 * k[tr]) - 1)
        syn = pd.concat(
            [q.generate(sub, fits, np.random.default_rng(s)) for s in range(seeds)], ignore_index=True
        )
        xs, xt = syn[["kat"]], pd.DataFrame({"kat": k[te]})
        for n in real:
            ys = np.log(syn[n].to_numpy())
            for m, make in methods.items():
                preds[n][m][te] = np.exp(fit_predict_log(make, xs, ys, xt))
    out = []
    for n, y in real.items():
        rows = {}
        for m, p in preds[n].items():
            e = p - y
            r2 = 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)
            rows[m] = [
                f"{100 * np.mean(np.abs(e / y)):.1f}",
                f"{r2:.2f}",
                f"{100 * np.max(np.abs(e / y)):.1f}",
            ]
        out.append(table(f"Beton/demir: {n} ({q.UNITS[n]}), Türkel 65 bina, proje dışarıda; eğitim sentetik ({seeds} tohum)",
                         ["MAPE %", "R²", "en kötü %"], rows,
                         "Ürün (quantity_v1): sentetik veride en küçük kareler doğrusu, hedef m² başına (log değil); burada bütün modeller log hedefte."))  # fmt: skip
    return "\n".join(out)
