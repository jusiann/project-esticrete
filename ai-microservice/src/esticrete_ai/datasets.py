"""Eğitim kümeleri: ürün modellerinin ve deneylerin hangi satırlarla öğrendiği tek yerde.

Yalnız eğitim betikleri ve deneyler içindir; servis bu modülü içe aktarmaz (`tests/test_boundaries.py`),
çünkü bant kümesi motorun bilmediği `bedel_usd` sütununu okur.

- Süre ve bant: kesilmesiz kohort (`duration_cohort`, 626 proje; çift taraflı kesilme,
  sure-modeli-sonuclari §7).
- Bant: kohortun bedeli olan projeleri (`band_projects`); kayıtsız kat ve daire tamamlama modelinden
  (`fill_missing`).
- Tamamlama: alanı kayıtlı projeler (`esticrete_ai.completion.features.labelled`); deneylerde eksik dört
  alan (`completed`).
- Miktar: Türkel 2016 + Ayyarkın 2023'ten sentetik beton / demir verisi (`generate_v2`, `write_synthetic`).
"""

import numpy as np
import pandas as pd

from esticrete_ai.completion.features import TARGETS
from esticrete_ai.data import load_projects, suspicious_reason
from esticrete_ai.duration.features import ObservationWindow, unbiased_cohort
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import COMPLETION_FIELDS, QUANTITY_UNITS

# --- Süre ve bant: kesilmesiz kohort ----------------------------------------------------------------------

MAX_DURATION = 20


def duration_cohort(projects: pd.DataFrame) -> pd.DataFrame:
    """Kesilmesiz kohort (kısa ve 20 çeyreğe kadar uzun süreler gözlenebilen projeler), şüpheli satırlar
    çıkarılmış."""
    mask = unbiased_cohort(projects, ObservationWindow.from_projects(projects), MAX_DURATION)
    return projects[mask & (suspicious_reason(projects) == "")].reset_index(drop=True)


# --- Eksik alanları tamamlama modeliyle doldurma ----------------------------------------------------------

COMPLETION_TR = COMPLETION_FIELDS  # servis içi ad → Türkçe kısa ad


def fill_missing(p: pd.DataFrame, model) -> pd.DataFrame:
    """Kayıtsız kat ve daire sayısı tamamlama modelinden (serviste kullanıcı boş bıraktığında olanın
    aynısı): her tahmin yalnız projenin kayıtlı alanlarını kullanır. floors_used ve units_used motor
    girdisidir."""
    p = p.copy()
    for target, column in (("floor_count", "floors_used"), ("unit_count", "units_used")):
        predicted = [e.value for e in model.predict_frame(target, p)]
        p[column] = np.where(p[target].notna(), p[target], predicted).astype(int)
    return p


def completed(p: pd.DataFrame, model) -> pd.DataFrame:
    """Eksik kat, daire, arsa, blok tamamlama modelinden (yalnız kayıtlı alanlarla, serviste olduğu gibi);
    `doldurulan` sütunu hangi alanların dolduğunu yazar."""
    q = p.copy()
    filled = pd.Series("", index=q.index)
    for t in TARGETS:
        miss = q[t].isna() | (q[t] <= 0)
        if miss.any():
            est = model.predict_frame(t, p[miss])
            q.loc[miss, t] = [e.value for e in est]
            filled[miss] = filled[miss] + "|" + COMPLETION_TR[t]
    q["doldurulan"] = filled.str.strip("|")
    return q


# --- Bant kümesi ------------------------------------------------------------------------------------------


def band_projects() -> pd.DataFrame:
    """Bant kalibrasyon kümesi: süre kohortunun bedeli olan projeleri (2019–2021; sabit 550 kestirimi yok).
    Kat ya da daire sayısı kayıtlı değilse tamamlama modelinin tahmini kullanılır (floor_known, unit_known
    sütunları ayırır)."""
    from esticrete_ai.completion.model import CompletionModel

    settings = get_settings()
    p = load_projects()
    # bedel_usd yükleyicide bilerek okunmaz (sızıntı sütunu); yalnız bu kalibrasyon için ayrıca okunur
    raw = pd.read_csv(settings.projects_csv, sep=";", encoding="utf-8-sig", usecols=["proje_id", "bedel_usd"])
    p["bedel_usd"] = p["project_id"].map(raw.set_index("proje_id")["bedel_usd"])
    in_cohort = p["project_id"].isin(duration_cohort(p)["project_id"])
    p = p[in_cohort & (p["bedel_usd"] > 0)].copy()
    p["floor_known"], p["unit_known"] = p["floor_count"].notna(), p["unit_count"].notna()
    return fill_missing(p.reset_index(drop=True), CompletionModel.load(settings.completion_model))


# --- Miktar: sentetik beton / demir verisi (quantity_v1 / quantity_v3) ------------------------------------

AYY = {
    "kat": 4,
    "alan": 1749.66,
    "beton": 0.32,
    "demir": 58.0e3 / 1749.66,
}  # Ayyarkın ve Bayram 2023, 4 katlı bina (bodrumsuz)
N, SEEDS = 100, 50
TRAIN_SEEDS = 40  # tohum 0–39 eğitim, 40–49 sentetik test
UNITS = QUANTITY_UNITS
SHAPE_FACTOR = 1.15  # kalem_parametre.csv sekil_katsayisi (çizim kataloğu 9 plan medyanı)
FLOOR_HEIGHT = 3.0  # kalem_parametre.csv kat_yuksekligi_m
# quantity_v3: 3–8 katlı sentetik projede sapmanın ölçeği. 15 kat ve altındaki 9 gerçek binanın göreli
# sapması, 65 binanınkinin beton 0,52, demir 0,50 katıdır (standart sapma). FULL_SHARE payı tam sapmayı
# korur (nadir değerler).
LOW_SPREAD, FULL_SHARE = 0.5, 0.1


def ols(x, y):
    """(kesişim, eğim) en küçük kareler."""
    return np.polyfit(x, y, 1)[::-1]


def turkel_perde_yuzey(
    t: pd.DataFrame, shape: float = SHAPE_FACTOR, floor_h: float = FLOOR_HEIGHT
) -> np.ndarray:
    """Katalog geometrisinden bodrum çevre perde yüzeyi / brüt alan (m²/m²):
    taban = alan / kat_toplam, çevre = 4 × √taban × şekil katsayısı,
    perde_yuzey = çevre × bodrum × kat_h / alan. Türkel binaları tek bloktur (blok = 1);
    formül `quantities.derive` ile aynıdır."""
    area = t.alan_m2.to_numpy(float)
    footprint = area / t.kat_toplam.to_numpy(float)
    perimeter = 4.0 * np.sqrt(footprint) * shape
    return (perimeter * t.bodrum.to_numpy(float) * floor_h) / area


def anchored_fit_v2(
    kat: np.ndarray, perde: np.ndarray, y: np.ndarray, anchor: float
) -> tuple[float, float, np.ndarray]:
    """Ayyarkın (4 kat, bodrumsuz) sabitli en küçük kareler:
    y − anchor = b_kat × (kat − 4) + b_perde × perde_yuzey. Dönen: (b_kat, b_perde, göreli artıklar)."""
    x = np.column_stack([kat - AYY["kat"], perde])
    bk, bp = np.linalg.lstsq(x, y - anchor, rcond=None)[0]
    fitted = anchor + bk * (kat - AYY["kat"]) + bp * perde
    return float(bk), float(bp), y / fitted - 1.0


def ols_v2(kat: np.ndarray, perde: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(at_4_floors, b_kat, b_perde) en küçük kareler: y ~ 1 + max(0, kat − 4) + perde_yuzey."""
    x = np.column_stack([np.ones(len(kat)), np.maximum(0.0, kat - AYY["kat"]), perde])
    at4, bk, bp = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(at4), float(bk), float(bp)


def generate(t: pd.DataFrame, fits: dict, rng) -> pd.DataFrame:
    """Bir tohumun N sentetik projesi (v1): yarısı 3–8 kat, yarısı Türkel'in kat dağılımından; ortalama
    eğri 9 kat ve üstünde Türkel doğrusu, 4–9 kat arası Ayyarkın'dan Türkel'in 9 kat değerine doğrusal
    geçiş; Türkel binalarının gerçek göreli sapmaları eklenir."""
    k = np.where(rng.random(N) < 0.5, rng.integers(3, 9, N), rng.choice(t.kat_toplam.to_numpy(), N)).astype(
        float
    )
    idx = rng.integers(0, len(t), N)  # sapmanın alındığı Türkel binası
    segment = np.where(k >= 9, "turkel", np.where(k < 4, "ayyarkin", "ayyarkin-turkel gecisi"))
    out = {"kat": k, "egri": segment, "artik_bina": t.bina.to_numpy()[idx]}
    for name, (b0, b1, rel) in fits.items():
        t9 = b0 + 9 * b1
        mean = np.where(
            k >= 9, b0 + b1 * k, np.where(k < 4, AYY[name], AYY[name] + (t9 - AYY[name]) * (k - 4) / 5)
        )
        out[name] = mean * (1 + rel[idx])
    return pd.DataFrame(out)


def generate_v2(
    t: pd.DataFrame,
    fits: dict[str, tuple[float, float, float, np.ndarray]],
    rng,
    shape: float = SHAPE_FACTOR,
    floor_h: float = FLOOR_HEIGHT,
) -> pd.DataFrame:
    """Bir tohumun N sentetik projesi (quantity_v3: kat adedi + bodrum çevre perde yüzeyi):
    yarısı 3–8 kat (bodrum ∈ {0, 1, 2}, taban 250–700 m² → katalog perde yüzeyi), yarısı Türkel'in
    (kat_toplam, perde_yuzey) dağılımından. Ortalama yüzey Ayyarkın (4 kat, bodrumsuz) noktasından başlar:
    anchor + b_kat × max(0, kat − 4) + b_perde × perde_yuzey; Türkel binalarının gerçek göreli sapmaları
    (aynı binadan beton ve demir birlikte) eklenir. 3–8 katta sapmanın ortalama çevresindeki
    kısmı LOW_SPREAD ile daraltılır,
    FULL_SHARE kadarı tam bırakılır; ortalama sapma, yani beklenen miktar değişmez."""
    k_t = t.kat_toplam.to_numpy(float)
    p_t = turkel_perde_yuzey(t, shape=shape, floor_h=floor_h)
    is_low = rng.random(N) < 0.5
    k_low = rng.integers(3, 9, N).astype(float)
    bod_low = np.minimum(rng.choice([0, 1, 2], N, p=[0.4, 0.45, 0.15]), np.maximum(0.0, k_low - 2.0))
    tab_low = rng.uniform(250.0, 700.0, N)
    cev_low = 4.0 * np.sqrt(tab_low) * shape
    p_low = (cev_low * bod_low * floor_h) / (tab_low * k_low)
    ti = rng.integers(0, len(t), N)
    k = np.where(is_low, k_low, k_t[ti])
    p = np.where(is_low, p_low, p_t[ti])
    ri = rng.integers(0, len(t), N)  # sapmanın alındığı Türkel binası (beton ve demir birlikte)
    scale = np.where(is_low & (rng.random(N) >= FULL_SHARE), LOW_SPREAD, 1.0)
    segment = np.where(~is_low, "turkel", np.where(k < AYY["kat"], "ayyarkin", "ayyarkin-turkel gecisi"))
    out = {"kat": k, "perde_yuzey": p, "egri": segment, "artik_bina": t.bina.to_numpy()[ri]}
    for name, (anchor, bk, bp, rel) in fits.items():
        mean = anchor + bk * np.maximum(0.0, k - AYY["kat"]) + bp * p
        out[name] = mean * (1.0 + rel.mean() + scale * (rel[ri] - rel.mean()))
    return pd.DataFrame(out)


def write_synthetic(d: pd.DataFrame, path) -> None:
    """Eğitim verisi tek dosya (data/inputs/sentetik_beton_demir.csv): SEEDS × N satır; `split` sütunu
    tohuma göre train (ilk TRAIN_SEEDS tohum) ya da test. Açık kaynaklardan (Türkel 2016, Ayyarkın 2023)
    türer; yine de repo dışında."""
    path.parent.mkdir(parents=True, exist_ok=True)
    d = d.assign(split=np.where(d.tohum < TRAIN_SEEDS, "train", "test"))
    cols = ["tohum", "split", "proje", "kat"]
    rounds = {"beton": 4, "demir": 3}
    if "perde_yuzey" in d.columns:
        cols.append("perde_yuzey")
        rounds["perde_yuzey"] = 5
    cols += ["beton", "demir", "egri", "artik_bina"]
    d[cols].round(rounds).to_csv(path, sep=";", index=False, encoding="utf-8")


def mape(p, y) -> float:
    return float(100 * np.mean(np.abs(p / y - 1)))
