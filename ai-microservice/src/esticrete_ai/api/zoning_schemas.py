"""Parsel ve imar şemaları (camelCase JSON). Hesap: esticrete_ai.zoning (Planlı Alanlar İmar Yönetmeliği)."""

from enum import StrEnum

from pydantic import Field

from esticrete_ai.api.base import ApiModel
from esticrete_ai.zoning import Zoning


class Layout(StrEnum):
    AYRIK = "ayrik"
    BLOK = "blok"
    BITISIK = "bitisik"
    IKIZ = "ikiz"


class ZoningInput(ApiModel):
    """İmar durumu belgesindeki değerler (TKGM / belediye sorgusu C# API'de yapılır; burada yalnız değerler)."""

    parcel_area_m2: float | None = Field(
        default=None, gt=0, le=10_000_000, description="Net imar parseli alanı, m²"
    )
    taks: float | None = Field(default=None, gt=0, le=1, description="Taban alanı katsayısı (0,40 = %40)")
    kaks: float | None = Field(default=None, gt=0, le=25, description="Kat alanları katsayısı (emsal)")
    hmax_m: float | None = Field(
        default=None, ge=2.5, le=400, description="Planın izin verdiği bina yüksekliği, m"
    )
    max_floors: int | None = Field(default=None, ge=1, le=100, description="Planın kat adedi (yençok)")
    layout: Layout | None = Field(default=None, description="Yapı nizamı")

    def zoning(self) -> Zoning:
        return Zoning(parcel_m2=self.parcel_area_m2, taks=self.taks, kaks=self.kaks, hmax_m=self.hmax_m,
                      max_floors=self.max_floors, layout=self.layout.value if self.layout else None)  # fmt: skip

    def engine_fields(self) -> dict:
        p = {"taks": self.taks, "kaks": self.kaks, "hmax_m": self.hmax_m, "imar_kat": self.max_floors,
             "nizam": self.layout.value if self.layout else None, "parsel_m2": self.parcel_area_m2}  # fmt: skip
        return {k: v for k, v in p.items() if v is not None}


class BuildingLimits(ApiModel):
    max_floors: int | None = Field(
        description="İmarın izin verdiği en çok kat (plan kat adedi ya da Hmax); yasal sınır yoksa boş"
    )
    floor_limit_kind: str | None = Field(
        description="'yasal' (plan kat adedi ya da Hmax); yasal sınır yoksa boş"
    )
    floors_full_footprint: int | None = Field(
        description="KAKS / TAKS: her kat tabanı tam kullanırsa kat sayısı (yasal sınır değil)"
    )
    taks_upper_bound: float | None = Field(description="TAKS verilmediyse yönetmeliğin üst sınırı (m.5/6)")
    max_footprint_m2: float | None = Field(description="TAKS × parsel")
    max_footprint_per_block_m2: float | None
    floor_area_m2: float | None = Field(
        description="Emsale esas alan: KAKS × parsel (ya da TAKS × kat × parsel)"
    )
    max_extra_area_m2: float | None = Field(
        description="Emsal dışı alanların üst sınırı: emsale esas alanın %30'u"
    )
    approx_max_total_area_m2: float | None = Field(
        description="Emsale esas + %30 emsal dışı (istisnalar hariç, yaklaşık)"
    )
    basis: dict[str, str] = Field(
        description="Alan adı (maxFloors, floorAreaM2 …) → dayanağı (yönetmelik maddesi ya da hesap)"
    )
    assumptions: list[str]

    @classmethod
    def from_engine(cls, d: dict) -> "BuildingLimits":
        return cls(
            max_floors=d.get("kat_en_cok"), floor_limit_kind=d.get("kat_siniri_turu"),
            floors_full_footprint=d.get("kat_tam_taban"), taks_upper_bound=d.get("taks_ust_siniri"),
            max_footprint_m2=d.get("taban_en_cok_m2"), max_footprint_per_block_m2=d.get("taban_blok_basi_en_cok_m2"),
            floor_area_m2=d.get("emsal_alani_m2"), max_extra_area_m2=d.get("emsal_disi_en_cok_m2"),
            approx_max_total_area_m2=d.get("toplam_alan_yaklasik_en_cok_m2"), basis={BASIS_NAMES.get(k, k): v for k, v in d.get("dayanak", {}).items()},
            assumptions=d.get("varsayimlar", []),
        )  # fmt: skip


BASIS_NAMES = {
    "kat_en_cok": "maxFloors", "kat_tam_taban": "floorsFullFootprint", "taks_ust_siniri": "taksUpperBound",
    "taban_en_cok_m2": "maxFootprintM2", "emsal_alani_m2": "floorAreaM2", "emsal_disi_en_cok_m2": "maxExtraAreaM2",
}  # fmt: skip
SUGGESTION_NAMES = {
    "kat_sayisi": "floorCount",
    "kapali_alan_m2": "grossAreaM2",
    "taban_alani_m2": "footprintPerBlockM2",
}


class Suggestion(ApiModel):
    field: str = Field(description="Önerilen alan: floorCount, grossAreaM2, footprintPerBlockM2")
    value: float
    reason: str


def suggestion_list(d: dict) -> list[Suggestion]:
    return [
        Suggestion(field=SUGGESTION_NAMES.get(k, k), value=v["deger"], reason=v["neden"])
        for k, v in d.items()
    ]


class ParcelRequest(ZoningInput):
    block_count: int = Field(default=1, ge=1, le=200)
    floor_count: int | None = Field(
        default=None, ge=1, le=100, description="Projenin kat sayısı (denetim için)"
    )
    gross_area_m2: float | None = Field(
        default=None, gt=0, le=5_000_000, description="Projenin kapalı alanı (denetim için)"
    )
    footprint_per_block_m2: float | None = Field(default=None, gt=0)
    building_height_m: float | None = Field(default=None, gt=0, le=400)

    def project(self) -> dict:
        p = {"kat_sayisi": self.floor_count, "kapali_alan_m2": self.gross_area_m2, "blok_sayisi": self.block_count,
             "taban_alani_m2": self.footprint_per_block_m2, "bina_yuksekligi_m": self.building_height_m}  # fmt: skip
        return {k: v for k, v in p.items() if v is not None}


class ParcelResponse(ApiModel):
    limits: BuildingLimits
    warnings: list[str] = Field(
        description="Proje değerleri imar sınırını aşıyorsa (ret değil; imar durumu belgesi esastır)"
    )
    suggestions: list[Suggestion] = Field(
        description="Yazılmayan proje alanları için imardan çıkan değerler (onay sorusu)"
    )
