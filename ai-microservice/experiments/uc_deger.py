"""Uç değer deneyi (yalnız ölçüm; ürüne, model kartlarına ve veri tablosuna yazmaz).

Soru 1 (bant): oran = YapıRadar referansı / motor doğrudan maliyeti için %80 bant proje büyüklüğüne göre
eşit kapsama veriyor mu? Sabit genişlik yerine büyüklüğe bağlı (yerel) aralık daha iyi mi?
Soru 2 (süre): R² düşüklüğü hangi uçlarda? Kısa ve uzun projelerde hata, sapma ve kapsama; yerel aralık.
Doğrulama: il gruplu 5 kat × 3 tekrar (ürünle aynı bölme). Aralıklar eğitim katının iç il gruplu artıklarından.
Çalıştırma: uv run python experiments/uc_deger.py [bant|sure]
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

from esticrete_ai.loglinear import lasso_pipeline
from esticrete_ai.validation import grouped_splits

ALPHA = 0.01
LEVELS = {"%80": (0.10, 0.90), "%50": (0.25, 0.75)}
CACHE = Path.home() / "uc_deger_cache.npz"


def inner_residuals(x, log_y, groups):
    oof = cross_val_predict(lasso_pipeline(ALPHA), x, log_y, groups=groups, cv=GroupKFold(n_splits=5))
    return log_y - oof


def intervals(method, level, res, size_tr, size_te, center_te):
    """Log aralık (alt, üst) test satırları için."""
    lo_q, hi_q = LEVELS[level]
    if method == "sabit":
        lo, hi = np.quantile(res, [lo_q, hi_q])
        return center_te + lo, center_te + hi
    if method == "dilim":  # büyüklük üçlüleri, her dilimin kendi artık kantilleri
        edges = np.quantile(size_tr, [1 / 3, 2 / 3])
        b_tr, b_te = np.digitize(size_tr, edges), np.digitize(size_te, edges)
        lo = np.empty(len(size_te))
        hi = np.empty(len(size_te))
        for b in range(3):
            q = np.quantile(res[b_tr == b], [lo_q, hi_q])
            lo[b_te == b], hi[b_te == b] = q
        return center_te + lo, center_te + hi
    if method == "olcek":  # |artık| büyüklükle doğrusal; standartlaştırılmış artık kantilleri
        reg = LinearRegression().fit(size_tr.reshape(-1, 1), np.abs(res))
        s_tr = np.maximum(reg.predict(size_tr.reshape(-1, 1)), 0.05)
        s_te = np.maximum(reg.predict(size_te.reshape(-1, 1)), 0.05)
        lo, hi = np.quantile(res / s_tr, [lo_q, hi_q])
        return center_te + lo * s_te, center_te + hi * s_te
    raise ValueError(method)


def run(x, log_y, groups, size, transform):
    """Her yöntem için test satırlarının (gerçek, merkez, alt, üst); 3 tekrarın birleşimi."""
    out = {(m, lv): [] for m in ("sabit", "dilim", "olcek") for lv in LEVELS}
    meta = []
    for train, test in grouped_splits(groups):
        res = inner_residuals(x.iloc[train], log_y[train], groups[train])
        fit = lasso_pipeline(ALPHA).fit(x.iloc[train], log_y[train])
        center = fit.predict(x.iloc[test])
        meta.append(pd.DataFrame({"y": log_y[test], "c": center, "size": size[test]}))
        for (m, lv) in out:
            lo, hi = intervals(m, lv, res, size[train], size[test], center)
            out[(m, lv)].append(np.column_stack([lo, hi]))
    meta = pd.concat(meta, ignore_index=True)
    return meta, {k: np.vstack(v) for k, v in out.items()}


def report(meta, bounds, transform, unit, title):
    y, c = transform(meta["y"].to_numpy()), transform(meta["c"].to_numpy())
    err = c - y
    edges = np.quantile(meta["size"], [1 / 3, 2 / 3])
    tercile = np.digitize(meta["size"], edges)
    ytert = np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))
    names = ["küçük", "orta", "büyük"]
    print(f"\n=== {title}  (n={len(y)} test satırı, 3 tekrar birleşik) ===")
    print(f"R² (merkez, {unit} ölçeğinde): {1 - (err**2).sum() / ((y - y.mean())**2).sum():.3f}   MAE {np.abs(err).mean():.3f} {unit}")
    print("\nMerkez hatası ve sapma (tahmin − gerçek):")
    rows = []
    for lab, key, nm in (("büyüklüğe göre", tercile, names), ("gerçek değere göre", ytert, ["düşük", "orta", "yüksek"])):
        for b in range(3):
            m = key == b
            rows.append((lab, nm[b], m.sum(), np.abs(err[m]).mean(), err[m].mean()))
    print(pd.DataFrame(rows, columns=["gruplama", "dilim", "n", f"MAE({unit})", "sapma"]).round(3).to_string(index=False))
    print("\nAralık kapsaması ve genişlik (hedef: %80→0,80; %50→0,50):")
    rows = []
    for (m, lv), b in bounds.items():
        lo, hi = transform(b[:, 0]), transform(b[:, 1])
        inside = (y >= lo) & (y <= hi)
        row = {"yöntem": m, "düzey": lv, "kapsama": inside.mean(), f"ort.genişlik({unit})": (hi - lo).mean()}
        for t in range(3):
            row[f"kap.{names[t]}"] = inside[tercile == t].mean()
            row[f"gen.{names[t]}"] = (hi - lo)[tercile == t].mean()
        for t, nm in enumerate(["düşük", "yüksek"]):
            k = 0 if t == 0 else 2
            row[f"kap.gerçek-{nm}"] = inside[ytert == k].mean()
        rows.append(row)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


def band():
    from esticrete_ai.cost.band import band_features
    from esticrete_ai.cost.reference import PRICE_MONTH, direct_mid, reference_tl
    from esticrete_ai.datasets import band_projects

    p = band_projects()
    if CACHE.exists():
        z = np.load(CACHE)
        ratio = z["ratio"]
    else:
        point = np.array([direct_mid(r) for r in p.itertuples()])
        ref = np.array([reference_tl(r.bedel_usd, r.start_year, r.start_quarter, PRICE_MONTH) for r in p.itertuples()])
        ratio = ref / point
        np.savez(CACHE, ratio=ratio)
    x = band_features(p["gross_area_m2"], p["floors_used"], p["units_used"], p["block_count"].fillna(1))
    groups = p["province"].to_numpy()
    meta, bounds = run(x, np.log(ratio), groups, x["log_alan"].to_numpy(), None)
    print(f"Bant: {len(p)} proje; oran medyanı {np.median(ratio):.3f}; kapalı alan medyanı {p['gross_area_m2'].median():,.0f} m²")
    report(meta, bounds, np.exp, "× oran", "MALİYET BANDI (oran = referans / motor doğrudan)")
    print("\nNot: kat ve daire sayısı kayıtsız projelerde tamamlama çıktısı tüm veriyle üretilmiştir (sızıntı küçük, karşılaştırma için yeterli).")


def sure():
    from esticrete_ai.data import load_features, load_projects
    from esticrete_ai.datasets import duration_cohort
    from esticrete_ai.duration.features import GROUP, TARGET, build_features

    train = duration_cohort(load_projects())
    x, y = build_features(train, load_features()), train[TARGET].to_numpy(dtype=float)
    groups = train[GROUP].to_numpy()
    size = x["log_area"].to_numpy()
    meta, bounds = run(x, np.log(y), groups, size, None)
    print(f"Süre: {len(train)} proje; süre medyanı {np.median(y):.0f} çeyrek; aralık {y.min():.0f}–{y.max():.0f}")
    report(meta, bounds, np.exp, "çeyrek", "SÜRE (tam sayıya yuvarlama yok)")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250)
    {"bant": band, "sure": sure}[sys.argv[1]]()
