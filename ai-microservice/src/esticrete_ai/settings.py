"""Servis ayarları: yollar tek yerde, ortam değişkeniyle değiştirilebilir.

data/ düzeni (2026-12-05): inputs/ sistemin okuduğu her şey (eğitim verisi, katalog, fiyat, endeks),
outputs/ sistemin ürettikleri (raporlar, tahminler, çizimler).
Ham kaynaklar repo dışı genel çalışma alanındadır (documents/data/input); ayrıntı data/README.md.
"""

import os
from dataclasses import dataclass
from pathlib import Path

SERVICE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    models_dir: Path

    @property
    def duration_model(self) -> Path:
        return self.models_dir / "duration_v4.json"

    @property
    def completion_model(self) -> Path:
        return self.models_dir / "completion_v2.json"

    # --- data/inputs: sistemin okuduğu her şey; önce eğitim verisi (modeller buradan öğrenir) ---
    @property
    def inputs_dir(self) -> Path:
        return self.data_dir / "inputs"

    @property
    def projects_csv(self) -> Path:
        """YapıRadar tek tablosu: projeler, özellikler, bedel, kohort / şüpheli işaretleri, bant sütunları."""
        return self.inputs_dir / "yapiradar_projeler.csv"

    @property
    def features_csv(self) -> Path:
        return self.projects_csv  # özellikler aynı tabloda, `ozellikler` sütununda ("|" ayraçlı)

    @property
    def turkel_csv(self) -> Path:
        return self.inputs_dir / "turkel2016_binalar.csv"

    @property
    def synthetic_csv(self) -> Path:
        return self.inputs_dir / "sentetik_beton_demir.csv"

    @property
    def nlp_dir(self) -> Path:
        return self.inputs_dir / "nlp"

    @property
    def zoning_set(self) -> Path:
        return self.inputs_dir / "imar_etiketli.jsonl"

    @property
    def drawings_dir(self) -> Path:
        return self.inputs_dir / "cizim"

    # --- data/inputs: sistemin çalışırken okuduğu tablolar ---
    @property
    def catalog_dir(self) -> Path:
        return self.inputs_dir / "katalog"

    @property
    def prices_dir(self) -> Path:
        return self.inputs_dir / "fiyat"

    @property
    def index_dir(self) -> Path:
        return self.inputs_dir / "endeks"

    @property
    def provinces_csv(self) -> Path:
        return self.inputs_dir / "il_ilce.csv"

    # --- data/outputs: sistemin ürettiği sonuçlar (raporlar, tahminler, çizimler) ---
    @property
    def outputs_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def reports_dir(self) -> Path:
        return self.outputs_dir / "raporlar"

    @property
    def estimates_dir(self) -> Path:
        return self.outputs_dir / "tahminler"

    @property
    def drawings_out_dir(self) -> Path:
        return self.outputs_dir / "cizim"


def get_settings() -> Settings:
    """Yollar `ESTICRETE_DATA_DIR` ve `ESTICRETE_MODELS_DIR` ile değiştirilebilir."""
    data_dir = os.environ.get("ESTICRETE_DATA_DIR")
    models_dir = os.environ.get("ESTICRETE_MODELS_DIR")
    return Settings(
        data_dir=Path(data_dir) if data_dir else SERVICE_ROOT / "data",
        models_dir=Path(models_dir) if models_dir else SERVICE_ROOT / "models",
    )
