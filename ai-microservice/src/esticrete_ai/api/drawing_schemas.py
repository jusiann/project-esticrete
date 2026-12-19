"""Çizim uçlarının şemaları: DXF ölçümü ve plan alternatifleri (camelCase, tipli)."""

from typing import Annotated

from pydantic import Field, StringConstraints

from esticrete_ai.api.base import ApiModel
from esticrete_ai.api.cost_schemas import CostProject, Quality
from esticrete_ai.api.schemas import AmenityName, Ownership, Region
from esticrete_ai.api.zoning_schemas import ZoningInput


class DxfFile(ApiModel):
    name: Annotated[str, StringConstraints(max_length=200)] = Field(
        description="Dosya adı (pafta türü addan da okunur)"
    )
    content_base64: str = Field(max_length=40_000_000, description="DXF içeriği, base64 (DWG okunmaz)")


class DrawingReadRequest(ApiModel):
    files: list[DxfFile] = Field(
        min_length=1, max_length=30, description="Kat planları ve vaziyet (aynı proje)"
    )
    layer_roles: dict[
        Annotated[str, StringConstraints(max_length=100)], Annotated[str, StringConstraints(max_length=20)]
    ] = Field(
        default_factory=dict,
        max_length=100,
        description="Tanınmayan katman → rol (ör. D-01 → DUVAR, R → MAHAL)",
    )
    quality: Quality = Quality.STANDART
    price_month: str = Field(default="2026-10", pattern=r"^20\d\d-(0[1-9]|1[0-2])$")


class Point(ApiModel):
    x: float
    y: float


class RoomGeometry(ApiModel):
    name: str
    cls: str = Field(description="Mahal sınıfı (salon, yatak, banyo, ortak_hol, …; tanınmayan: diger)")
    unit: int | None = Field(description="Bağlı olduğu daire (0'dan); ortak alanda boş")
    area_m2: float
    outline: list[list[float]] = Field(description="Köşeler [x, y] (m); mahal yalnız yazıdan okunduysa boş")


class UnitInfo(ApiModel):
    no: int
    type: str = Field(description="Örn. 3+1 (yatak odası sayısı + 1)")
    net_m2: float
    gross_m2: float
    balcony_m2: float
    at: list[float]


class OpeningGeometry(ApiModel):
    x: float
    y: float
    width: float
    angle: int
    kind: str | None = None


class PlanGeometry(ApiModel):
    kind: str = Field(description="zemin, normal, bodrum")
    area_m2: float
    perimeter_m: float
    outline: list[list[float]]
    rooms: list[RoomGeometry]
    units: list[list[list[float]]]
    unit_info: list[UnitInfo]
    windows: list[OpeningGeometry]
    doors: list[OpeningGeometry]
    window_m2: float
    door_counts: dict[str, int]
    classes: dict[str, int]
    stairs: int
    elevators: int
    columns: int
    inner_wall_m: float
    repeat: int


class SiteGeometry(ApiModel):
    parcel: list[list[float]]
    parcel_m2: float
    footprints: list[list[list[float]]]
    parking: list[list[list[float]]]
    parking_count: int


class DrawingMeasured(ApiModel):
    gross_area_m2: float
    unit_count: int
    floor_count: int
    basement_floors: int
    block_count: int
    footprint_m2: float = Field(description="Blok başına taban alanı (bodrum ya da zemin kontur)")
    facade_m2: float
    window_m2: float
    window_count: int
    inner_wall_m: float
    screed_m2: float
    ceramic_m2: float
    parquet_m2: float
    plaster_m2: float
    bathrooms: int
    toilets: int
    rooms: int
    doors: dict[str, int]
    elevators: int
    stairs: int
    shelter_m2: float
    balcony_m2: float
    closed_parking_m2: float
    open_parking: int | None
    land_area_m2: float | None
    floor_height_m: float
    unit_type: str | None
    unit_types: dict[str, int]
    net_unit_m2: float


class Finding(ApiModel):
    item: str = Field(description="Kalem kodu (I12, T05, K07, O07) ya da —")
    name: str
    drawn: float
    required: float
    unit: str
    note: str


class DrawingCost(ApiModel):
    direct_mid_tl: float = Field(
        description="Doğrudan maliyet nokta tahmini (ölçülen geometri ve şekil katsayısıyla)"
    )
    tl_per_m2: float
    band_low_tl: float | None
    band_high_tl: float | None


class DrawingReadResponse(ApiModel):
    measured: DrawingMeasured | None = Field(description="Ölçülebilen kat planı yoksa boş")
    plans: dict[str, PlanGeometry]
    site: SiteGeometry | None
    findings: list[Finding] = Field(description="Mevzuat ön kontrolü (resmî denetim değil)")
    cost_request: CostProject | None = Field(
        description="Ölçüden /v1/cost/estimate isteği (şekil katsayısı hariç)"
    )
    cost: DrawingCost | None
    warnings: list[str]


class AlternativesRequest(ApiModel):
    floor_count: int = Field(ge=1, le=40, description="Zemin üstü kat")
    basement_floors: int = Field(default=1, ge=0, le=6)
    block_count: int = Field(default=1, ge=1, le=50)
    unit_count: int | None = Field(
        default=None, ge=2, le=5000, description="Verilirse katta daireye uyan düzenler; yoksa hepsi"
    )
    land_area_m2: float | None = Field(
        default=None, gt=0, le=1_000_000, description="Arsa (blok başına bölünür); vaziyet ve otopark"
    )
    region: Region
    province: Annotated[str, StringConstraints(max_length=40)] | None = Field(
        default=None, description="Pafta yazısı için il adı"
    )
    quality: Quality = Quality.STANDART
    zoning: ZoningInput | None = Field(
        default=None, description="Verilirse her alternatif imar sınırıyla denetlenir"
    )
    letters: list[Annotated[str, StringConstraints(pattern=r"^[A-I]$")]] | None = Field(
        default=None, max_length=9
    )
    floor_height_m: float = Field(default=3.0, ge=2.6, le=4.5)
    ownership: Ownership = Ownership.PRIVATE
    amenities: list[AmenityName] = Field(default_factory=list, max_length=50)
    price_month: str = Field(default="2026-10", pattern=r"^20\d\d-(0[1-9]|1[0-2])$")
    include_plans: bool = Field(default=True, description="Kat planı ve vaziyet geometrisi (çizim için)")


class AlternativeDuration(ApiModel):
    quarters: int
    interval_50: list[int]
    interval_80: list[int]


class Alternative(ApiModel):
    letter: str
    name: str
    description: str | None = None
    per_floor: int | None = None
    measured: DrawingMeasured | None = None
    findings: list[Finding] = Field(default_factory=list)
    cost: DrawingCost | None = None
    duration: AlternativeDuration | None = None
    zoning_fits: bool | None = Field(default=None, description="İmar verildiyse: uyarı yoksa true")
    zoning_warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    plans: dict[str, PlanGeometry] | None = None
    site: SiteGeometry | None = None
    typical: str | None = None
    error: str | None = Field(default=None, description="Düzen çizilemediyse nedeni")


class AlternativesResponse(ApiModel):
    per_floor: int | None = Field(description="Katta daire (daire ÷ kat ÷ blok, 2–4)")
    per_floor_raw: float | None
    alternatives: list[Alternative]
