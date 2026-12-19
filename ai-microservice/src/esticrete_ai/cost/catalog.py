"""Katalog dosyalarını (kalem_liste, kalem_parametre, kalem_poz) bir kez okur."""

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from esticrete_ai.cost.formula import compile_expression
from esticrete_ai.settings import get_settings

LEVELS = ("ekonomik", "standart", "lüks")


def _number(text: str) -> float | int:
    text = text.strip()
    if text == "inf":
        return math.inf
    return int(text) if text.lstrip("-").isdigit() else float(text)


def _optional(text: str) -> float | None:
    return float(text) if text not in ("", None) else None


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    group: str
    unit: str
    formula: object
    condition: object | None
    formula_text: str
    condition_text: str
    ratio: tuple[float | None, float | None, float | None]
    range_text: str
    levels: tuple[str, ...]
    quality_text: str
    source: str
    confidence: str
    heading: str
    parent: str

    def quality_description(self, quality: str) -> str:
        parts = [p.strip() for p in self.quality_text.split("|")]
        return parts[LEVELS.index(quality)] if len(parts) == 3 else self.quality_text

    @property
    def quality_independent(self) -> bool:
        return self.quality_text.startswith("aynı") or "fark kanıtı yok" in self.quality_text


@dataclass(frozen=True)
class Catalog:
    items: tuple[Item, ...]
    params: dict[str, dict[str, float]]
    mapping: dict[str, list[dict]]

    def group(self, name: str) -> dict[str, float]:
        return self.params.get(name, {})

    @property
    def slopes(self) -> dict[str, float]:
        """Beton ve demir kat + bodrum perde eğimleri; parametre tablosundan (`quantity_v2`: Türkel 2016 + Ayyarkın 2023)."""
        a = self.group("varsayim")
        return {
            "beton_egim": a["beton_kat_egimi"],
            "demir_egim": a["demir_kat_egimi"] / 1000,
            "beton_perde": a.get("beton_perde_egimi", 0.0),
            "demir_perde": a.get("demir_perde_egimi", 0.0) / 1000,
        }

    def item(self, item_id: str) -> Item:
        return next(i for i in self.items if i.id == item_id)


def split_condition(text: str) -> tuple[str, str]:
    """`kosul` hücresi: ifade ve isteğe bağlı açıklama (`ifade  # açıklama`); yalnız açıklama da olabilir."""
    expression, _, note = text.partition("#")
    return expression.strip(), note.strip()


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def normalize_unit(unit: str | None) -> str:
    aliases = {
        "m³": "m3",
        "m²": "m2",
        "metreküp": "m3",
        "metrekare": "m2",
        "m": "mt",
        "tk": "takım",
        "ad": "adet",
    }
    unit = (unit or "").strip().lower()
    return aliases.get(unit, unit)


@lru_cache
def load_catalog(directory: Path | None = None) -> Catalog:
    directory = directory or get_settings().catalog_dir
    items = []
    for r in _rows(directory / "kalem_liste.csv"):
        condition, _ = split_condition(r["kosul"])
        items.append(
            Item(
                id=r["kalem_id"],
                name=r["ad"],
                group=r["grup"],
                unit=r["birim"],
                formula=compile_expression(r["formul"], r["kalem_id"]),
                condition=compile_expression(condition, r["kalem_id"]) if condition else None,
                formula_text=r["formul"],
                condition_text=condition,
                ratio=(_optional(r["oran_medyan"]), _optional(r["oran_q10"]), _optional(r["oran_q90"])),
                range_text=r["aralik"].strip(),
                levels=tuple(r["seviye_varsayilan"].split("|")),
                quality_text=r["kalite_tanimi"],
                source=r["kaynak"],
                confidence=r["guven"],
                heading=r["ana_baslik"],
                parent=r["ust_kalem"],
            )
        )
    params: dict[str, dict[str, float]] = {}
    for r in _rows(directory / "kalem_parametre.csv"):
        params.setdefault(r["grup"], {})[r["ad"]] = _number(r["deger"])
    mapping: dict[str, list[dict]] = {}
    for r in _rows(directory / "kalem_poz.csv"):
        mapping.setdefault(r["kalem_id"], []).append(
            {
                "poz_no": r["poz_no"],
                "unit": normalize_unit(r["poz_birim"]),
                "factor": float(r["carpan"]),
                "role": r["rol"],
                "quality": (r.get("kalite") or "").strip(),
                "coverage": (r.get("kapsam") or "tam").strip(),
            }
        )
    return Catalog(items=tuple(items), params=params, mapping=mapping)
