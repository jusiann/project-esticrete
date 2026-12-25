"""İstek ve yanıt şemaları. JSON alan adları camelCase (C# tarafının varsayılanı)."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from esticrete_ai.api.base import ApiModel
from esticrete_ai.api.zoning_schemas import BuildingLimits, Suggestion, ZoningInput

__all__ = ["ApiModel"]


class Region(StrEnum):
    MARMARA = "Marmara"
    EGE = "Ege"
    AKDENIZ = "Akdeniz"
    IC_ANADOLU = "İç Anadolu"
    KARADENIZ = "Karadeniz"
    DOGU_ANADOLU = "Doğu Anadolu"
    GUNEYDOGU_ANADOLU = "Güneydoğu Anadolu"


class Ownership(StrEnum):
    PRIVATE = "private"
    PUBLIC = "public"


AmenityName = Annotated[str, StringConstraints(max_length=100)]


class DurationRequest(ApiModel):
    gross_area_m2: float = Field(gt=0, le=5_000_000, description="Toplam kapalı (inşaat) alanı, m²")
    region: Region = Field(description="Coğrafi bölge; yalnız boş daire ya da blok sayısını tamamlamak için")
    start_quarter: int | None = Field(
        default=None, ge=1, le=4, description="İnşaatın başlayacağı çeyrek (1–4); yalnız bitiş çeyreği için"
    )
    start_year: int | None = Field(
        default=None, ge=2000, le=2100, description="Verilirse (startQuarter ile) bitiş çeyreği hesaplanır"
    )
    unit_count: int | None = Field(
        default=None, gt=0, le=20_000, description="Daire sayısı; boşsa tamamlama modelinden doldurulur"
    )
    block_count: int | None = Field(
        default=None, gt=0, le=200, description="Blok sayısı; boşsa tamamlama modelinden doldurulur"
    )
    ownership: Ownership = Ownership.PRIVATE
    amenities: list[AmenityName] = Field(
        default_factory=list,
        max_length=50,
        description="Proje özellikleri (serbest liste); modele yalnız farklı özelliklerin sayısı girer",
    )

    @model_validator(mode="after")
    def _end_needs_quarter(self):
        if self.start_year is not None and self.start_quarter is None:
            raise ValueError("startYear verildiyse startQuarter de gerekir")
        return self


class Interval(ApiModel):
    low: int
    high: int


class QuarterDate(ApiModel):
    year: int
    quarter: int


class EffectItem(ApiModel):
    key: str = Field(description="area, units, blocks, ownership ya da amenities")
    label: str = Field(description="Kullanıcıya gösterilecek ad")
    quarters: float = Field(
        description="Referans süreden çeyrek farkı; kalemlerin toplamı tahmin − referansa eşit"
    )
    factor: float = Field(description="Süreyi kaç kat değiştirdiği (modelin log ölçekteki kesin katkısından)")


class DurationExplanation(ApiModel):
    base_quarters: float = Field(description="Referans süre: bütün girdileri eğitim ortalamasında olan proje")
    unrounded_quarters: float = Field(description="Yuvarlanmamış tahmin; referans + kalemlerin toplamı")
    effects: list[EffectItem] = Field(description="Girdilerin süreye etkisi, |etki| büyükten küçüğe")


class DurationResponse(ApiModel):
    duration_quarters: int = Field(description="Tahmini inşaat süresi (çeyrek)")
    duration_months: int
    interval_50: Interval = Field(description="%50 tahmin aralığı (çeyrek)")
    interval_80: Interval = Field(description="%80 tahmin aralığı (çeyrek)")
    estimated_end: QuarterDate | None = Field(default=None, description="startYear verildiyse tahmini bitiş")
    estimated_end_80: "QuarterRange | None" = Field(default=None, description="%80 aralığın bitiş çeyrekleri")
    assumed_fields: list[str] = Field(description="Boş bırakıldığı için tipik değerle doldurulan girdiler")
    explanation: DurationExplanation | None = Field(
        default=None, description="Tahminin girdi bazında dökümü (doğrusal modelde analitik)"
    )
    model_version: str


class QuarterRange(ApiModel):
    start: QuarterDate
    end: QuarterDate


class CompletionRequest(ApiModel):
    gross_area_m2: float = Field(gt=0, le=5_000_000, description="Toplam kapalı (inşaat) alanı, m² (zorunlu)")
    region: Region = Field(description="Coğrafi bölge")
    unit_count: int | None = Field(default=None, gt=0, le=20_000)
    land_area_m2: float | None = Field(default=None, gt=0, le=10_000_000)
    block_count: int | None = Field(default=None, gt=0, le=200)
    floor_count: int | None = Field(default=None, gt=0, le=100)
    zoning: ZoningInput | None = Field(
        default=None, description="Verilirse kat tahmini imarın en çok katını aşamaz"
    )


class ValueInterval(ApiModel):
    low: float
    high: float


class FieldCompletion(ApiModel):
    field: str = Field(description="unitCount, landAreaM2, blockCount ya da floorCount")
    value: float = Field(description="Tahmin; kullanıcıya onay sorusu olarak sunulmalı")
    interval_50: ValueInterval
    interval_80: ValueInterval
    method: str = Field(description="Kullanılan model: yazılan alanlarla ya da yalnız kapalı alan ve bölge")
    capped_by_zoning: bool = False


class CompletionResponse(ApiModel):
    completions: list[FieldCompletion] = Field(
        description="Yalnız istekte boş bırakılan alanlar; her biri yalnız verilen alanlarla tahmin edilir"
    )
    model_version: str


class ParseRequest(ApiModel):
    text: str = Field(min_length=1, max_length=20_000, description="Kullanıcının serbest metni")


class ParsedProject(ApiModel):
    """Metinden bulunan proje alanları; bulunmayan alan boş (null)."""

    province: str | None = None
    unit_count: int | None = None
    gross_area_m2: float | None = None
    floor_count: int | None = None
    block_count: int | None = None
    land_area_m2: float | None = None
    start_year: int | None = None
    ownership: str | None = Field(default=None, description="Kamu ya da Özel")
    unit_type: str | None = Field(default=None, description="Örn. 3+1")
    quality: str | None = Field(default=None, description="ekonomik, standart, lüks")
    heating_type: str | None = None
    heating_distribution: str | None = None
    features: list[str] = Field(default_factory=list)


class ParsedZoning(ApiModel):
    """Metinden bulunan imar bilgisi (alan adları ZoningInput ile aynı; parsel alanı ParsedProject.landAreaM2)."""

    taks: float | None = None
    kaks: float | None = None
    hmax_m: float | None = None
    max_floors: int | None = Field(default=None, description="Planın kat adedi (yençok); proje katı değildir")
    layout: str | None = Field(default=None, description="ayrik, blok, bitisik, ikiz")
    ada: str | None = Field(default=None, description="Ada numarası")
    parsel: str | None = Field(default=None, description="Parsel numarası")


class ParseResponse(ApiModel):
    slots: ParsedProject = Field(description="Bulunan proje alanları")
    questions: list[str] = Field(
        description="Metinde belirsiz ya da çelişkili geçen, kullanıcıya sorulacak alanlar (ParsedProject alan adları)"
    )
    missing: list[str] = Field(
        description="Tahmin için gereken ama metinde bulunmayan temel alanlar (ParsedProject alan adları)"
    )
    formal_text: bool = Field(description="Metin resmî ilan / ihale biçiminde; yalnız açık ifadeler alındı")
    zoning: ParsedZoning = Field(default_factory=ParsedZoning, description="Metindeki parsel ve imar bilgisi")
    building_limits: BuildingLimits | None = Field(
        default=None, description="İmar bilgisi varsa yapı sınırları"
    )
    zoning_warnings: list[str] = Field(
        default_factory=list, description="Metindeki proje değerleri imar sınırını aşıyorsa"
    )
    suggestions: list[Suggestion] = Field(
        default_factory=list, description="Metinde yazılmayan alanlar için imardan çıkan değerler"
    )


class ModelEffect(ApiModel):
    feature: str
    coefficient: float


class ModelInfo(ApiModel):
    model_version: str
    trained_on: str | None
    training_rows: int | None
    cohort: str | None = None
    method: str
    effects: list[ModelEffect] = Field(description="Ölçekli katsayılar, büyükten küçüğe")


class CompletionTargetInfo(ApiModel):
    field: str = Field(description="floorCount, unitCount, landAreaM2 ya da blockCount")
    scenario: str = Field(description="full: yazılan alanlarla; areaOnly: yalnız kapalı alan ve bölge")
    training_rows: int
    effects: list[ModelEffect] = Field(description="Ölçekli katsayılar, büyükten küçüğe")


class CompletionModelInfo(ApiModel):
    model_version: str
    trained_on: str | None
    method: str
    models: list[CompletionTargetInfo]


class Health(ApiModel):
    status: str
    service_version: str
    duration_model_loaded: bool
    completion_model_loaded: bool


DurationResponse.model_rebuild()
