"""TCMB USD satış kuru (tcmb2026): `data/raw/tcmb_usd_try.csv`, her ayın 15'i ya da sonraki ilk iş günü bülteni.

Maliyet hesabı TL'de yapılır (ÇŞB rayiçleri ve TÜİK endeksi TL); sonuç fiyat ayının kuruyla USD'ye çevrilir. Kur, fiyat
ayının son gününde ya da öncesindeki en yakın bültendir; fiyat ayı kur verisinin sonundan sonraysa son bülten kullanılır
ve bu bir uyarıyla bildirilir (`ExchangeRate.stale`).
"""

import csv
from dataclasses import dataclass
from functools import lru_cache

from esticrete_ai.settings import get_settings

SOURCE = "TCMB döviz satış kuru (tcmb2026)"


@dataclass(frozen=True)
class ExchangeRate:
    value: float
    date: str
    stale: bool = False  # fiyat ayında bülten yok, daha eski bülten kullanıldı


@lru_cache
def _rows() -> tuple[tuple[str, float], ...]:
    with (get_settings().index_dir / "tcmb_usd_try.csv").open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f, delimiter=";"), key=lambda x: x["tarih"])
    return tuple((r["tarih"], float(r["doviz_satis"])) for r in rows)


def usd_rate(date: str | None = None) -> ExchangeRate:
    """Verilen tarihte ya da öncesindeki en yakın bülten (öncesinde yoksa en eski bülten)."""
    rows = _rows()
    if date:
        rows = tuple(r for r in rows if r[0] <= date) or rows[:1]
    return ExchangeRate(rows[-1][1], rows[-1][0])


def month_rate(month: str) -> ExchangeRate:
    """Fiyat ayının (YYYY-AA) kuru: o ayın son bülteni; ayda bülten yoksa öncesindeki son bülten (stale=True)."""
    rate = usd_rate(f"{month}-31")
    return ExchangeRate(rate.value, rate.date, stale=not rate.date.startswith(month))
