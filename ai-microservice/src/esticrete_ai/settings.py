"""Servis ayarları: yollar tek yerde, ortam değişkeniyle değiştirilebilir."""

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

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def derived_dir(self) -> Path:
        return self.data_dir / "derived"

    @property
    def catalog_dir(self) -> Path:
        return self.data_dir / "catalog"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def projects_csv(self) -> Path:
        return self.raw_dir / "yapiradar" / "projeler.csv"

    @property
    def features_csv(self) -> Path:
        return self.raw_dir / "yapiradar" / "ozellikler.csv"


def get_settings() -> Settings:
    """Yollar `ESTICRETE_DATA_DIR` ve `ESTICRETE_MODELS_DIR` ile değiştirilebilir."""
    data_dir = os.environ.get("ESTICRETE_DATA_DIR")
    models_dir = os.environ.get("ESTICRETE_MODELS_DIR")
    return Settings(
        data_dir=Path(data_dir) if data_dir else SERVICE_ROOT / "data",
        models_dir=Path(models_dir) if models_dir else SERVICE_ROOT / "models",
    )
