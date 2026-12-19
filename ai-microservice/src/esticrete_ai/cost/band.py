"""Maliyet referans bandı, cost_band_v6: log(oran) üzerinde Lasso (ortak çekirdek `loglinear.py`).

oran = YapıRadar referansı ÷ motorun doğrudan maliyet tahmini (`esticrete_ai.cost.reference`). Model bir projenin
oranını girdilerinden tahmin eder; %80 bant, modelin görmediği illerdeki artıkların %10 ve %90 dilimidir (süre ve
tamamlama aralıklarıyla aynı yol). Bölge girmez: maliyet ulusaldır. v3'te bant herkese aynı iki sayıydı.
Dürüst sınır: bedel gerçekleşen maliyet değil, çoğu "alan × birim bedel" kestirimidir; bant saçılma bilgisidir.
"""

import numpy as np
import pandas as pd

from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.tasks import COST_BAND

VERSION = COST_BAND.version
BAND_FILE = COST_BAND.file
LEVEL = "0.8"  # %80 bant: artıkların %10 ve %90 dilimi
FEATURES = ("log_alan", "log_kat", "log_blok", "log_m2_daire")


def band_features(area, floors, units, blocks) -> pd.DataFrame:
    """Kapalı alan, zemin üstü kat, daire ve blok sayısından özellik tablosu (eğitim ve kullanım aynı fonksiyon)."""
    area, floors, units, blocks = (
        np.asarray(v, dtype=float).reshape(-1) for v in (area, floors, units, blocks)
    )
    return pd.DataFrame({"log_alan": np.log(area), "log_kat": np.log(floors),
                         "log_blok": np.log(np.maximum(blocks, 1)), "log_m2_daire": np.log(area / units)})  # fmt: skip


def ratio_band(
    model: LogLinearModel, area: float, floors: float, units: float, blocks: float
) -> tuple[float, float, float]:
    """Bu projenin oran bandı: (alt, merkez, üst)."""
    center = float(model.predict_log(band_features(area, floors, units, blocks))[0])
    low, high = model.residual_quantiles[LEVEL]
    return float(np.exp(center + low)), float(np.exp(center)), float(np.exp(center + high))
