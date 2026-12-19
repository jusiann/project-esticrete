"""DENEME (üretim modeline girmez): beton/demir m² başına miktarını kata bağlamanın üç yolu, Kafkas (2024) verisiyle.
Veri: Kafkas (2024), J. Sci. Reports-A 57, Tablo 3-6: bodrum üstü 1-4 katlı, 341,9 m² plan alanlı betonarme konut tasarımları
(Protastructure, TBDY 2018, C30/S420), 4 zemin sınıfı x 3 temel tipi. Metraj tüm bina için, kapalı alan = 341,9 x (kat+1) (bodrumlu)
varsayılmıştır; makale bunu açıkça söylemez (varsayım duyarlılığı alt tabloda: bodrumsuz alan).
Yöntemler: M0 katalog (Ayyarkın tabanı + Türkel OLS eğimi), M1 yalnız Türkel OLS, M2 Türkel + Kafkas doğrusal, M3 Türkel + Kafkas ikinci derece,
M4 Türkel + Kafkas parçalı doğrusal (bükülme 6. katta).
Çalıştırma (ai-microservice/): PYTHONPATH=src python3 experiments/quantity_kafkas.py"""

import numpy as np
import pandas as pd

from esticrete_ai.settings import get_settings

BASE = 341.9
# (kat_ust, temel, beton_m3, demir_ton_toplam)  temel: I izole, C sürekli, R radye; sıra: ZB, ZC, ZD, ZE
K = {
    "ZB": [
        (1, "I", 251.127, 24.580),
        (1, "C", 223.763, 24.529),
        (1, "R", 282.040, 26.901),
        (2, "I", 326.306, 33.160),
        (2, "C", 311.011, 34.012),
        (2, "R", 367.555, 35.926),
        (3, "I", 410.281, 42.089),
        (3, "C", 406.363, 44.882),
        (3, "R", 469.393, 45.699),
        (4, "I", 497.994, 50.315),
        (4, "C", 498.127, 55.021),
        (4, "R", 571.231, 55.698),
    ],
    "ZC": [
        (1, "I", 325.623, 27.539),
        (1, "C", 224.214, 24.536),
        (1, "R", 282.084, 27.978),
        (2, "I", 446.768, 38.840),
        (2, "C", 313.836, 34.834),
        (2, "R", 377.375, 38.033),
        (3, "I", 508.595, 47.484),
        (3, "C", 411.536, 46.337),
        (3, "R", 472.666, 47.691),
        (4, "I", 567.790, 56.046),
        (4, "C", 507.343, 56.537),
        (4, "R", 577.778, 57.896),
    ],
    "ZD": [
        (1, "I", 358.480, 29.119),
        (1, "C", 228.568, 25.040),
        (1, "R", 282.084, 28.525),
        (2, "I", 505.339, 41.508),
        (2, "C", 331.419, 35.352),
        (2, "R", 383.921, 38.389),
        (3, "I", 638.888, 53.362),
        (3, "C", 436.353, 46.389),
        (3, "R", 489.033, 48.843),
        (4, "I", 708.586, 62.178),
        (4, "C", 538.741, 56.981),
        (4, "R", 590.739, 59.347),
    ],
    "ZE": [
        (1, "I", 407.960, 31.277),
        (1, "C", 234.929, 25.397),
        (1, "R", 282.084, 28.625),
        (2, "I", 592.598, 45.512),
        (2, "C", 342.506, 35.454),
        (2, "R", 393.741, 39.015),
        (3, "I", 747.122, 60.589),
        (3, "C", 453.932, 46.705),
        (3, "R", 501.983, 50.391),
        (4, "I", 873.159, 69.676),
        (4, "C", 560.361, 56.989),
        (4, "R", 603.963, 60.094),
    ],
}
AYYARKIN = {"beton": 0.32, "demir": 33.0}
CSB = {
    "beton": 0.38,
    "demir": 34.0,
}  # yaklaşık metraj katsayısı (üçüncü taraf kopya; resmi orijinali doğrulanmadı)


def load(basement=True):
    t = pd.read_csv(get_settings().turkel_csv, sep=";")
    turkel = pd.DataFrame(
        {
            "kat": t.kat_toplam.astype(float),
            "beton": t.m_beton_m3 / t.alan_m2,
            "demir": t.m_demir_kg / t.alan_m2,
            "w": 1.0,
            "src": "T",
        }
    )
    rows = []
    for zemin, lst in K.items():
        for n, tmp, c, d in lst:
            floors = n + (1 if basement else 0)
            rows.append(
                dict(
                    kat=float(floors),
                    beton=c / (BASE * floors),
                    demir=d * 1000 / (BASE * floors),
                    w=1 / 12,
                    src="K",
                    n=n,
                    temel=tmp,
                    zemin=zemin,
                )
            )
    return turkel, pd.DataFrame(rows)


def design(kat, kind):
    k = np.asarray(kat, float)
    if kind == "lin":
        return np.c_[np.ones_like(k), k]
    if kind == "quad":
        return np.c_[np.ones_like(k), k, k**2]
    if kind == "pw":
        return np.c_[np.ones_like(k), k, np.maximum(0, k - 6)]
    raise ValueError(kind)


def fit_predict(train, kind, target, kat_new):
    X = design(train.kat, kind)
    w = np.sqrt(train.w.to_numpy())
    beta, *_ = np.linalg.lstsq(X * w[:, None], train[target].to_numpy() * w, rcond=None)
    return design(kat_new, kind) @ beta


def predictor(name, target, turkel, kaf, held=None):
    """Eğitim kümesinden kat -> y tahmin fonksiyonu döndürür. held: dışarıda bırakılan Türkel indeksleri / Kafkas kat sayısı."""
    tr_t, tr_k = turkel, kaf
    if held is not None and held[0] == "T":
        tr_t = turkel.drop(index=held[1])
    if held is not None and held[0] == "K":
        tr_k = kaf[kaf.kat != held[1]]
    if name == "M0":
        b = np.polyfit(tr_t.kat, tr_t[target], 1)[0]
        return lambda k: AYYARKIN[target] + b * np.maximum(0, np.asarray(k, float) - 4)
    if name == "M1":
        c = np.polyfit(tr_t.kat, tr_t[target], 1)
        return lambda k: np.polyval(c, np.asarray(k, float))
    kind = {"M2": "lin", "M3": "quad", "M4": "pw"}[name]
    pool = pd.concat([tr_t, tr_k], ignore_index=True)
    return lambda k: fit_predict(pool, kind, target, k)


def mape(y, p):
    return float(np.mean(np.abs(y - p) / y)) * 100


def evaluate(basement=True):
    turkel, kaf = load(basement)
    out = []
    for target in ("beton", "demir"):
        for name in ("M0", "M1", "M2", "M3", "M4"):
            # E1: Türkel LOO (Türkel(-i) + tüm Kafkas)
            e1 = []
            for i in turkel.index:
                f = predictor(name, target, turkel, kaf, ("T", i))
                e1.append(abs(f([turkel.kat[i]])[0] - turkel[target][i]) / turkel[target][i])
            # E2: Kafkas, bir kat sayısını dışarıda bırak (Türkel + diğer Kafkas katları)
            e2 = []
            for k in sorted(kaf.kat.unique()):
                f = predictor(name, target, turkel, kaf, ("K", k))
                sub = kaf[kaf.kat == k]
                e2.append(mape(sub[target].to_numpy(), f(sub.kat.to_numpy())))
            f_all = predictor(name, target, turkel, kaf)
            out.append(
                dict(
                    hedef=target,
                    model=name,
                    turkel_LOO=100 * np.mean(e1),
                    kafkas_kat_disarida=np.mean(e2),
                    **{f"kat{k}": float(f_all([k])[0]) for k in (3, 5, 7, 9)},
                )
            )
    return pd.DataFrame(out)


if __name__ == "__main__":
    turkel, kaf = load(True)
    print("Kafkas, kat (bodrum dahil) bazında ortalama m² başına değer (12 tasarım: 4 zemin x 3 temel):")
    g = kaf.groupby("kat")[["beton", "demir"]].agg(["mean", "std", "min", "max"]).round(3)
    print(g.to_string())
    print("\nTürkel kat aralığı:", int(turkel.kat.min()), "-", int(turkel.kat.max()), f"; n={len(turkel)}")
    print("\nANA SONUÇ (alan = 341,9 x (kat+1), bodrumlu varsayım); hata %, tahmin: beton m³/m², demir kg/m²")
    pd.options.display.float_format = "{:.3f}".format
    print(evaluate(True).to_string(index=False))
    print(f"\nÇŞB yaklaşık metraj referansı (düz): beton {CSB['beton']}, demir {CSB['demir']}")
    print("\nDUYARLILIK: alan = 341,9 x kat (bodrumsuz varsayım)")
    print(evaluate(False).to_string(index=False))
