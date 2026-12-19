"""Piyasa kalibrasyonu (market_v1): resmî ÇŞB fiyat düzeyindeki motoru piyasa m² fiyatına çeken kalite katsayısı.

Hedef: `data/inputs/fiyat/piyasa_referans.csv`, kalite başına KDV dahil TL/m² (brüt kapalı alan, fiyat ayı 2026-10).
Katsayı `training/train_market.py`'de 626 kohort projesinde bulunur: motorun KDV dahil TL/m² medyanını hedefe eşitleyen
doğrudan maliyet çarpanı. Merdivende "piyasa kalibrasyonu" basamağıdır; yapım dönemi artışı, genel gider, kâr ve KDV
onun üstüne gelir. Öğrenen model değildir ve .ckpt'ye girmez; servis models/market_v1.json'u doğrudan okur.

Varsayılan kapalıdır (`estimate(..., market_calibration=False)`). Tarihsel referans bandı (cost_band_v6) bu katsayıyla
büyütülmez: bant YapıRadar bedellerinin dağılımıdır, piyasa hedefiyle ilgisi yoktur.
Hedef 16 internet yayınının ortancasıdır; bant_katsayi yayınların %25–%75 dilimidir (piyasa bandı).
(market_v2, teklif ve değerleme raporlarından öğrenen deneysel model, 19 Aralık'ta kaldırıldı: documents/arsiv/market_v2/.)
"""

import csv
import json
from functools import lru_cache
from pathlib import Path

from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import MARKET

VERSION = MARKET.version
TARGETS_FILE = "piyasa_referans.csv"
SOURCES_FILE = "piyasa_kaynaklari.csv"  # yayıncı başına kalite değerleri (KDV hariç, brüt, TL/m²)
SOURCE_COLUMNS = {"ekonomik": "ekonomik", "standart": "standart", "lüks": "luks"}
# Brüt / net oranı: satılabilir net alan ≈ brüt / 1,35 (bodrum otoparkı, çekirdek, holler, duvarlar). Yayınlardaki
# 1,30–1,40 aralığının ortası (ör. Sermimar: 100 m² net daire için 130–140 m² brüt); yalnız gösterim içindir.
GROSS_TO_NET = 1.35


def load_sources(path: Path | None = None) -> dict[str, list[dict]]:
    """Kalite → [{yayinci, url, tl_m2}] (yalnız o kalite için değer veren yayıncılar)."""
    path = path or get_settings().prices_dir / SOURCES_FILE
    with open(path, encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp, delimiter=";"))
    return {q: [{"yayinci": r["yayinci"], "url": r["url"], "tl_m2": float(r[c])} for r in rows if r[c]]
            for q, c in SOURCE_COLUMNS.items()}  # fmt: skip


def load_targets(path: Path | None = None) -> dict[str, dict]:
    """Kalite → hedef satırı (hedef_tl_m2 sayıya çevrilir)."""
    path = path or get_settings().prices_dir / TARGETS_FILE
    with open(path, encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp, delimiter=";"))
    return {r["kalite"]: {**r, "hedef_tl_m2": float(r["hedef_tl_m2"])} for r in rows}


@lru_cache
def _read(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_market() -> dict | None:
    """market_v1.json (yoksa None)."""
    path = get_settings().market_model
    return _read(str(path), path.stat().st_mtime) if path.exists() else None


def factor_for(quality: str) -> dict | None:
    """Kalitenin katsayısı ve dayanağı; model dosyası ya da kalite yoksa None."""
    model = load_market()
    row = (model or {}).get("kalite", {}).get(quality)
    if row is None:
        return None
    return {"surum": model["version"], "kalite": quality, "katsayi": row["katsayi"],
            "hedef_tl_m2": row["hedef_tl_m2"], "motor_medyan_tl_m2": row["motor_medyan_tl_m2"],
            "kapsam": model["kapsam"], "kaynak": row["kaynak"], "n_proje": model["n_proje"],
            "kaynak_ortanca_tl_m2": row.get("kaynak_ortanca_tl_m2"), "kaynak_aralik_tl_m2": row.get("kaynak_aralik_tl_m2"),
            "kaynaklar": row.get("kaynaklar"), "brut_net": model.get("brut_net"),
            "kaynak_ceyrek_tl_m2": row.get("kaynak_ceyrek_tl_m2"), "bant_katsayi": row.get("bant_katsayi")}  # fmt: skip
