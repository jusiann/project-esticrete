"""Maliyet bandının referansı (yalnız eğitim ve deneyler): YapıRadar bedelini fiyat ayına taşıyıp motor girdisine çevirir.

Servis bu modülü içe aktarmaz (`tests/test_boundaries.py`): motorun bilmediği `bedel_usd` bilgisi yalnız buradan ve
`esticrete_ai.datasets`'ten geçer. Çalışma zamanı bandı `esticrete_ai.cost.estimate`'dedir. TCMB kuru
`esticrete_ai.cost.currency`'den gelir (motor da sonucu aynı kurla USD'ye çevirir).
Referans = YapıRadar proje bedeli (USD × TCMB kuru) ÷ 1,25 (kâr + genel gider; tebliğdeki %15 + %10 ile aynı varsayım).
"""

from esticrete_ai.cost.currency import usd_rate
from esticrete_ai.cost.estimate import estimate
from esticrete_ai.cost.prices import index_value

PRICE_MONTH = "2026-10"  # bandın kalibre edildiği fiyat ayı
OVERHEAD = 1.25
FIXED_BAND = (0.10, 0.90)  # v3'ün sabit bandı (oranların %10 ve %90 dilimi); kartta kıyas satırı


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


def engine_input(r) -> dict:
    """Projenin motor girdisi: motora giren kat ve daire (`floors_used`, `units_used`), standart kalite, özelliksiz."""
    return {
        "il": r.province, "kapali_alan_m2": float(r.gross_area_m2), "daire_sayisi": int(r.units_used),
        "blok_sayisi": int(r.block_count) if r.block_count == r.block_count else 1, "kat_sayisi": int(r.floors_used),
        "arsa_m2": float(r.land_area_m2) if r.land_area_m2 == r.land_area_m2 else 0.0, "ozellikler": [], "kalite": "standart",
    }  # fmt: skip


def direct_mid(r) -> float:
    """Motorun doğrudan maliyet tahmini (orta), fiyat ayında; referans bandı uygulanmadan."""
    return estimate(engine_input(r), price_month=PRICE_MONTH, reference_band=False)["maliyet"]["dogrudan"][
        "orta"
    ]
