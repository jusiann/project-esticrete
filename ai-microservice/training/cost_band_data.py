"""Referans bandı kalibrasyon verisi (yalnız eğitim ve deneyler): YapıRadar bedelini fiyat ayına taşıyıp motor girdisine çevirir.

Çalışma zamanı bandı `esticrete_ai.cost.estimate`'dedir; bu dosya motorun bilmediği `bedel_usd` sütununu okur. TCMB kuru
`esticrete_ai.cost.currency`'den gelir (motor da sonucu aynı kurla USD'ye çevirir).
Referans = YapıRadar proje bedeli (USD × TCMB kuru) ÷ 1,25 (kâr + genel gider; tebliğdeki %15 + %10 ile aynı varsayım).
"""

import numpy as np
import pandas as pd

from esticrete_ai.cost.currency import usd_rate
from esticrete_ai.cost.prices import index_value
from esticrete_ai.settings import get_settings

OVERHEAD = 1.25
FIRST_YEAR = 2023  # yalnız cohort="bedel2023" için: 2023+ bedelleri çoğunlukla sabit 550 USD/m² kestirimidir (güvenilmez)
LEVELS = (0.10, 0.90)


def reference_tl(bedel_usd: float, start_year: int, start_quarter: int, price_month: str) -> float:
    """Referans doğrudan maliyet (TL, fiyat ayında): bedel USD × başlangıç ayının TCMB kuru × TÜİK endeksiyle fiyat ayına
    taşıma ÷ 1,25. Başlangıç ayı çeyreğin ortası. (Önceden bütün projeler bugünkü kurla çevriliyordu; referans / tahmin oranı
    yıla göre kayıyordu: 2023 0,95 → 2025 1,11. Bu yol kaymayı kaldırır, 2026-11-18.)"""
    return reference_parts(bedel_usd, start_year, start_quarter, price_month)["referans_tl"]


def reference_parts(bedel_usd: float, start_year: int, start_quarter: int, price_month: str) -> dict:
    """reference_tl'nin ara adımları (eğitim tablosu için): başlangıç ayı, TCMB kuru, TÜİK taşıma çarpanı, referans TL."""
    month = f"{int(start_year)}-{(int(start_quarter) - 1) * 3 + 2:02d}"
    rate = usd_rate(f"{month}-31").value
    moved = index_value(price_month)[0] / index_value(month)[0]
    return {"baslangic_ayi": month, "usd_kuru": rate, "tuik_carpani": moved,
            "referans_tl": float(bedel_usd) * rate * moved / OVERHEAD}  # fmt: skip


def fill_missing(p: pd.DataFrame, model) -> pd.DataFrame:
    """Kayıtsız kat ve daire sayısı tamamlama modelinden (serviste kullanıcı boş bıraktığında olanın aynısı): her tahmin
    yalnız projenin kayıtlı alanlarını kullanır. floors_used ve units_used motor girdisidir."""
    p = p.copy()
    for target, column in (("floor_count", "floors_used"), ("unit_count", "units_used")):
        predicted = [e.value for e in model.predict_frame(target, p)]
        p[column] = np.where(p[target].notna(), p[target], predicted).astype(int)
    return p


def reference_projects(cohort: str = "ortak") -> pd.DataFrame:
    """Kalibrasyon kümesi: bedeli ve daire sayısı olan konut projeleri.
    cohort="ortak" (varsayılan): süre modelinin kesilmesiz kohortu (2019–2021, bedel çeşitli, sabit 550 yok); iki model aynı projelerle.
    cohort="bedel2023": başlangıcı FIRST_YEAR ve sonrası (eski küme).
    Kat ya da daire sayısı kayıtlı değilse tamamlama modelinin tahmini kullanılır (floor_known, unit_known sütunları ayırır)."""
    from esticrete_ai.completion.model import CompletionModel
    from esticrete_ai.data import load_projects

    settings = get_settings()
    p = load_projects()
    # bedel_usd yükleyicide bilerek okunmaz (sızıntı sütunu); yalnız bu dış kalibrasyon için ayrıca okunur
    raw = pd.read_csv(settings.projects_csv, sep=";", encoding="utf-8-sig", usecols=["proje_id", "bedel_usd"])
    p["bedel_usd"] = p["project_id"].map(raw.set_index("proje_id")["bedel_usd"])
    if cohort == "ortak":
        from train_duration import select  # süre modelinin eğitim kümesi (training/ dizininden çalışırken)

        in_cohort = p["project_id"].isin(select(p)["project_id"])
    else:
        in_cohort = p["start_year"] >= FIRST_YEAR
    p = p[in_cohort & (p["bedel_usd"] > 0)].copy()
    p["floor_known"], p["unit_known"] = p["floor_count"].notna(), p["unit_count"].notna()
    return fill_missing(p.reset_index(drop=True), CompletionModel.load(settings.completion_model))


def engine_input(r) -> dict:
    return {
        "il": r.province, "kapali_alan_m2": float(r.gross_area_m2), "daire_sayisi": int(r.units_used),
        "blok_sayisi": int(r.block_count) if r.block_count == r.block_count else 1, "kat_sayisi": int(r.floors_used),
        "arsa_m2": float(r.land_area_m2) if r.land_area_m2 == r.land_area_m2 else 0.0, "ozellikler": [], "kalite": "standart",
    }  # fmt: skip
