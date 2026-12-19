"""Çizim kataloğu: katman / mahal / blok sözlüğü, çizim varsayımları, plan alternatifleri, mevzuat eşikleri (data/catalog)."""

import csv
import re
from functools import lru_cache

from esticrete_ai.settings import get_settings

_TR = str.maketrans("İIıŞşĞğÜüÖöÇç", "IIISSGGUUOOCC")


def norm(text: str | None) -> str:
    """Büyük harf, Türkçe karaktersiz, tek boşluk (sözlük desenleri bu biçimde yazılır)."""
    return re.sub(r"\s+", " ", (text or "").translate(_TR).upper()).strip()


def _rows(name: str) -> list[dict]:
    with (get_settings().catalog_dir / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


@lru_cache
def dictionary() -> dict[str, list[tuple[str, re.Pattern]]]:
    """cizim_sozluk.csv: tür (katman, mahal, blok) → [(değer, desen)]; ilk eşleşen desen kazanır."""
    out: dict[str, list] = {"katman": [], "mahal": [], "blok": []}
    for r in _rows("cizim_sozluk.csv"):
        out[r["tur"]].append((r["deger"], re.compile(r["desen"])))
    return out


def classify(name: str, kind: str, candidates=None) -> str | None:
    for value, pattern in dictionary()[kind]:
        if (candidates is None or value in candidates) and pattern.search(norm(name)):
            return value
    return None


@lru_cache
def parameters() -> dict[str, float]:
    """cizim_parametre.csv: duvar ve döşeme kalınlığı, pencere / kapı varsayılan ölçüleri."""
    return {r["ad"]: float(r["deger"]) for r in _rows("cizim_parametre.csv")}


@lru_cache
def thresholds() -> dict[str, float]:
    """Mevzuat eşikleri (kalem_parametre.csv, grup esik): maliyet motoruyla aynı kaynak."""
    return {r["ad"]: float(r["deger"]) for r in _rows("kalem_parametre.csv") if r["grup"] == "esik"}


@lru_cache
def alternatives() -> dict[str, dict]:
    """cizim_alternatif.csv: harf → modül, katta daire, ad, açıklama."""
    return {r["alternatif"]: r for r in _rows("cizim_alternatif.csv")}


@lru_cache
def provinces() -> dict[str, str]:
    """Normalize il adı → il adı (pafta yazısındaki "İL: ANKARA")."""
    with (get_settings().provinces_csv).open(encoding="utf-8-sig") as f:
        return {norm(r["il"]): r["il"] for r in csv.DictReader(f, delimiter=";")}
