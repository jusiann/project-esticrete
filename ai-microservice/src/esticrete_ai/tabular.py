"""Genel tablo kodlayıcı: herhangi bir tabloyu `EsticreteRegressor`'ın doğrusal tarifine uygun sayı
tablosuna çevirir.

Kurallar (öğrenilen her şey JSON'a yazılır, pickle yok):
- Sayı sütunu olduğu gibi geçer; boş hücreyi sonraki adım eğitim medyanıyla doldurur. Mantıksal (bool) sütun
  0 / 1.
- Değerlerinin hepsi sayıya çevrilebilen metin sütunu sayı sayılır ("12", "3.5").
- Diğer metin ve kategori sütunları one-hot: her kategori bir 0 / 1 sütunu (`sütun=değer`). Boş ya da
  eğitimde görülmemiş değer bütün sütunlarda 0 olur.
- Farklı değer sayısı `max_categories`'i aşan metin sütunu (ad, adres, kimlik gibi) ve tarih sütunu açık
  hatayla reddedilir: modele anlamsız yüzlerce sütun girmesin; tarih sayıya çevrilmeli (ör. yıl, çeyrek).
- Tamamen boş sütun kullanılmaz (`dropped` listesinde).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_CATEGORIES = 30


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str  # "numeric" | "category"
    categories: tuple[str, ...] = ()

    def outputs(self) -> list[str]:
        if self.kind == "numeric":
            return [self.name]
        return [f"{self.name}={c}" for c in self.categories]


def _as_numeric(col: pd.Series) -> pd.Series | None:
    """Sayı sütunu ya da her dolu değeri sayıya çevrilebilen sütun → float; değilse None."""
    if pd.api.types.is_bool_dtype(col):
        return col.astype(float)
    if pd.api.types.is_numeric_dtype(col):
        return col.astype(float)
    converted = pd.to_numeric(col, errors="coerce")
    if converted.notna().sum() == col.notna().sum():
        return converted.astype(float)
    return None


def _labels(col: pd.Series) -> pd.Series:
    return col.map(lambda v: None if pd.isna(v) else str(v))


@dataclass(frozen=True)
class TableEncoder:
    columns: tuple[ColumnSpec, ...]
    dropped: tuple[str, ...] = ()

    @classmethod
    def fit(cls, x: pd.DataFrame, max_categories: int = MAX_CATEGORIES) -> "TableEncoder":
        specs, dropped = [], []
        for name in x.columns:
            col = x[name]
            if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_timedelta64_dtype(col):
                raise ValueError(f"{name!r}: tarih sütunu; sayıya çevirin (ör. yıl, çeyrek)")
            if col.notna().sum() == 0:
                dropped.append(str(name))
                continue
            if _as_numeric(col) is not None:
                specs.append(ColumnSpec(str(name), "numeric"))
                continue
            counts = _labels(col).value_counts()
            if len(counts) > max_categories:
                raise ValueError(
                    f"{name!r}: {len(counts)} farklı metin değeri (sınır {max_categories}); "
                    "ad, adres ya da kimlik gibi görünüyor, sütunu çıkarın ya da gruplayın"
                )
            order = sorted(counts.index, key=lambda c: (-counts[c], c))  # sık olan önce, eşitlikte ada göre
            specs.append(ColumnSpec(str(name), "category", tuple(order)))
        if not specs:
            raise ValueError("kullanılabilir sütun yok")
        return cls(tuple(specs), tuple(dropped))

    @property
    def output_names(self) -> list[str]:
        return [n for spec in self.columns for n in spec.outputs()]

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = pd.DataFrame(x).reset_index(drop=True)
        x.columns = [str(c) for c in x.columns]
        missing = [spec.name for spec in self.columns if spec.name not in x.columns]
        if missing:
            raise KeyError("eksik sütun: " + ", ".join(missing))
        out = {}
        for spec in self.columns:
            col = x[spec.name]
            if spec.kind == "numeric":
                values = _as_numeric(col)
                if values is None:
                    raise ValueError(f"{spec.name!r}: eğitimde sayıydı, burada sayıya çevrilemeyen değer var")
                out[spec.name] = values.to_numpy()
            else:
                labels = _labels(col)
                for cat, out_name in zip(spec.categories, spec.outputs(), strict=True):
                    out[out_name] = (labels == cat).to_numpy(dtype=float)
        return pd.DataFrame(out, columns=self.output_names)

    def to_dict(self) -> dict:
        return {
            "columns": [
                {"name": s.name, "kind": s.kind, "categories": list(s.categories)} for s in self.columns
            ],
            "dropped": list(self.dropped),
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "TableEncoder":
        specs = tuple(ColumnSpec(c["name"], c["kind"], tuple(c["categories"])) for c in raw["columns"])
        return cls(specs, tuple(raw.get("dropped", ())))


LOG_PREFIX = "log_"  # bu önekle başlayan sütun zaten log kabul edilir; ikinci log alınmaz
MAX_INTERACTION_BASE = 25  # etkileşim adayı en çok bu kadar sütunla (k(k-1)/2 çarpım)


@dataclass(frozen=True)
class FeatureRecipe:
    """Kodlanmış tabloya tarif adımları: seçilen sayı sütunlarının logu, sonra ikili çarpımlar (etkileşim).

    Log yalnız eğitimde her dolu değeri pozitif, ikiden çok farklı değeri olan sayı sütunlarına alınır;
    adı `log_` ile başlayan sütun zaten log kabul edilir, tekrar log alınmaz (`log(log_alan)` olmasın);
    tahminde pozitif olmayan değer boş sayılır (eğitim medyanıyla dolar). Çarpımda boş hücre eğitim
    medyanıyla doldurulur; ana sütunlar boş kalır (doldurmayı sonraki adım yapar)."""

    log_columns: tuple[str, ...] = ()
    interactions: bool = False
    base: tuple[str, ...] = ()  # log adımından sonraki sütunlar (çarpımların girdisi)
    medians: tuple[float, ...] = ()

    @staticmethod
    def log_candidates(encoder: "TableEncoder", encoded: pd.DataFrame) -> tuple[str, ...]:
        out = []
        for spec in encoder.columns:
            if spec.name.startswith(LOG_PREFIX):
                continue
            col = encoded[spec.name] if spec.kind == "numeric" else None
            if col is not None and col.notna().any() and (col.dropna() > 0).all() and col.nunique() > 2:
                out.append(spec.name)
        return tuple(out)

    @classmethod
    def fit(cls, encoded: pd.DataFrame, log_columns=(), interactions: bool = False) -> "FeatureRecipe":
        logged = cls(tuple(log_columns))._logged(encoded)
        if not interactions:
            return cls(tuple(log_columns))
        medians = tuple(float(v) if pd.notna(v) else 0.0 for v in logged.median())
        return cls(tuple(log_columns), True, tuple(logged.columns), medians)

    def _logged(self, encoded: pd.DataFrame) -> pd.DataFrame:
        out = encoded.copy()
        for name in self.log_columns:
            values = out[name].where(out[name] > 0)
            out[name] = np.log(values)
        return out.rename(columns={n: f"log({n})" for n in self.log_columns})

    def apply(self, encoded: pd.DataFrame) -> pd.DataFrame:
        out = self._logged(encoded)
        if not self.interactions:
            return out
        filled = out[list(self.base)].fillna(dict(zip(self.base, self.medians, strict=True))).to_numpy()
        products = {
            f"{a}*{b}": filled[:, i] * filled[:, j]
            for i, a in enumerate(self.base)
            for j, b in enumerate(self.base)
            if i < j
        }
        return pd.concat([out, pd.DataFrame(products, index=out.index)], axis=1)

    def to_dict(self) -> dict:
        return {"log_columns": list(self.log_columns), "interactions": self.interactions,
                "base": list(self.base), "medians": list(self.medians)}  # fmt: skip

    @classmethod
    def from_dict(cls, raw: dict) -> "FeatureRecipe":
        return cls(tuple(raw["log_columns"]), bool(raw["interactions"]), tuple(raw["base"]),
                   tuple(raw["medians"]))  # fmt: skip


def describe(encoder: TableEncoder) -> dict:
    """Kısa özet (model kartı ve config için)."""
    kinds = [s.kind for s in encoder.columns]
    return {
        "numeric": kinds.count("numeric"),
        "category": kinds.count("category"),
        "encoded_features": len(encoder.output_names),
        "dropped": list(encoder.dropped),
    }


__all__ = [
    "LOG_PREFIX",
    "MAX_CATEGORIES",
    "MAX_INTERACTION_BASE",
    "ColumnSpec",
    "FeatureRecipe",
    "TableEncoder",
    "describe",
]
