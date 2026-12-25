"""Maliyet uçlarının istek ve yanıt şemaları (camelCase JSON)."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from esticrete_ai.api.schemas import (
    ApiModel,
    DurationResponse,
    FieldCompletion,
    Region,
)
from esticrete_ai.api.zoning_schemas import ZoningInput
from esticrete_ai.regions import region_of


class Quality(StrEnum):
    EKONOMIK = "ekonomik"
    STANDART = "standart"
    LUKS = "lüks"


class DrawingMeasures(ApiModel):
    """Çizim okuyucunun ölçtüğü değerler. Kullanıcıdan istenmez; yalnız /v1/drawing/read yanıtındaki costRequest'te
    dolar. Boşsa motor kuralla türetir (daire tipi alandan, yükseklik kat × 3,0 m, taban alan ÷ kat, kapalı otopark
    bodrum tabanından)."""

    unit_type: str | None = Field(
        default=None, pattern=r"^\d\+[01]$", description="Baskın daire tipi, örn. 3+1"
    )
    building_height_m: float | None = Field(default=None, gt=0, le=400)
    footprint_per_block_m2: float | None = Field(default=None, gt=0)
    closed_parking_m2: float | None = Field(
        default=None, ge=0, description="Kapalı otopark alanı (kapalı alanın içinde)"
    )


class CostProject(ApiModel):
    """Maliyetin proje girdileri: kullanıcının yazdığı yedi alan (il yalnız süre ve tamamlama için /v1/estimate'te),
    tahmin edilen arsa ve isteğe bağlı çizim ölçüleri. Isıtma tipi, ısı dağıtımı ve kalıp sistemi girdi değildir:
    ısıtma yönetmelik eşiğinden (2.000 m² ve üstü merkezi), dağıtım kaliteden (lüks yerden), kalıp klasik (karkas)."""

    gross_area_m2: float = Field(
        gt=0, le=5_000_000, description="Toplam kapalı (inşaat) alanı, bodrum dahil, m²"
    )
    floor_count: int = Field(ge=1, le=80, description="Zemin üstü kat sayısı")
    unit_count: int = Field(ge=1, le=20_000, description="Daire sayısı")
    block_count: int = Field(default=1, ge=1, le=200)
    basement_floors: int = Field(default=1, ge=0, le=8, description="Bodrum kat sayısı")
    quality: Quality = Quality.STANDART
    features: list[Annotated[str, StringConstraints(max_length=100)]] = Field(
        default_factory=list, max_length=50, description="Proje özellikleri (Yüzme Havuzu, Kapalı Otopark …)"
    )
    land_area_m2: float | None = Field(
        default=None, gt=0,
        description="Arsa (parsel) alanı; kullanıcı girdisi değil: parsel sorgusundan, çizimden ya da tamamlama "
        "modelinden gelir. Yalnız peyzaj ve yağmur suyu deposu kalemlerinde kullanılır",
    )  # fmt: skip
    measured: DrawingMeasures | None = Field(
        default=None, description="Çizimden ölçülen değerler (kullanıcı girmez)"
    )

    def engine_input(self) -> dict:
        p = {
            "kapali_alan_m2": self.gross_area_m2, "kat_sayisi": self.floor_count, "daire_sayisi": self.unit_count,
            "blok_sayisi": self.block_count, "bodrum_kat": self.basement_floors, "arsa_m2": self.land_area_m2,
            "kalite": self.quality.value, "ozellikler": self.features,
        }  # fmt: skip
        if self.measured:
            m = self.measured
            p.update({"daire_tipi": m.unit_type, "bina_yuksekligi_m": m.building_height_m,
                      "taban_alani_m2": m.footprint_per_block_m2, "kapali_otopark_m2": m.closed_parking_m2})  # fmt: skip
        return {k: v for k, v in p.items() if v is not None}


class CostSettings(ApiModel):
    """Hesap ayarları: miktarı değil fiyatı ve toplamı etkiler."""

    price_month: str = Field(
        default="2026-10", pattern=r"^20\d\d-(0[1-9]|1[0-2])$", description="Fiyatların taşınacağı ay"
    )
    user_prices: dict[
        Annotated[str, StringConstraints(max_length=10)], Annotated[float, Field(gt=0, le=1e9)]
    ] = Field(
        default_factory=dict, max_length=100, description="Kalem kodu → kullanıcının birim fiyatı (TL, > 0)"
    )
    overhead_profit: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description="Genel gider + yüklenici kârı oranı; varsayılan 0,25 (tebliğdeki %15 + %10)",
    )
    contingency: float = Field(default=0.0, ge=0, le=1, description="Beklenmedik giderler oranı")
    vat_rate: float = Field(
        default=0.20,
        ge=0,
        le=0.5,
        description="KDV oranı (varsayılan %20); 0 ise KDV satırı yok. Ana rakam KDV hariç",
    )
    market_factor: float = Field(
        default=1.0,
        ge=0.5,
        le=3.0,
        description="Kullanıcı piyasa katsayısı: resmî ÇŞB fiyat düzeyinden firmanın piyasa düzeyine çarpan (1,0 = resmî)",
    )
    market_calibration: bool | Literal["v1"] = Field(
        default=True,
        description="Açık (varsayılan): piyasa yayınlarının m² ortancasına göre katsayı ve piyasa bandı. false: resmî ÇŞB fiyat düzeyi ve tarihsel referans bandı.",
    )
    include_items: bool = Field(default=True, description="Kalem kalem ayrıntıyı döndür")
    include_admin: bool = Field(
        default=True,
        description="Proje, ruhsat ve yapı denetim giderlerini (resmî yapı yaklaşık maliyetinden) toplama ekle",
    )
    municipal_fee_tl_m2: float | None = Field(
        default=None, ge=0, le=100_000, description="Belediye harç ve ücretleri TL/m² (boşsa katalog ödeneği)"
    )
    municipal_fee_tl: float | None = Field(
        default=None,
        ge=0,
        le=1e11,
        description="Belediye harç ve ücretleri toplam TL (belediye tarifesinden); verilirse municipalFeeTlM2'nin yerine geçer",
    )
    project_fee_tl: float | None = Field(
        default=None,
        ge=0,
        le=1e11,
        description="Proje bedelleri toplam TL (mimari, statik, mekanik, elektrik teklifleri); boşsa YYM × oran ile tahmin",
    )


class CostRequest(CostProject, CostSettings):
    construction_start: str | None = Field(
        default=None,
        pattern=r"^20\d\d-(0[1-9]|1[0-2])$",
        description="Yapım dönemi fiyat artışı için başlangıç ayı (YYYY-AA); constructionMonths ile birlikte",
    )
    construction_months: int | None = Field(default=None, ge=1, le=120, description="Yapım süresi (ay)")

    @model_validator(mode="after")
    def _construction_pair(self):
        if (self.construction_start is None) != (self.construction_months is None):
            raise ValueError("constructionStart ve constructionMonths birlikte verilmeli")
        return self

    def construction(self) -> tuple[str, int] | None:
        return (self.construction_start, self.construction_months) if self.construction_start else None


class Range(ApiModel):
    low: float | None
    mid: float | None
    high: float | None


class CostItem(ApiModel):
    item_id: str
    name: str
    heading: str
    unit: str
    active: bool
    quantity: Range
    unit_price_tl: float | None
    amount_tl: Range
    price_source: str | None
    price_class: str | None
    confidence: str
    group: str = Field(description="Kaba yapı, İnce işler, Tesisat ya da Özellik")
    labor_share: float | None = Field(description="Orta tutarda işçilik payı (0–1)")
    combined_share: float | None = Field(
        description="Malzeme / işçilik diye ayrılamayan (anahtar teslim) pay"
    )
    split_source: str | None = Field(
        description="Payın kaynağı: csb2026, turkel2016 + tuik2026, piyasa2026 …"
    )
    amount_usd: float | None = Field(
        default=None, description="Orta tutarın USD karşılığı (fiyat ayının TCMB kuru)"
    )
    phase: str | None = Field(
        default=None, description="Ana aşama: Temel ve altyapı, Kaba yapı, İnce işler, Tesisat, Özellik"
    )
    price_policy: str | None = Field(
        default=None, description="Fiyatın hangi katmandan, hangi gerekçeyle geldiği"
    )
    csb_reference_price_tl: float | None = Field(
        default=None,
        description="Kalemin ÇŞB poz paketi fiyatı (fiyat ayına taşınmış); kullanılmasa da gösterilir",
    )
    csb_ratio: float | None = Field(default=None, description="ÇŞB paketi / kullanılan birim fiyat")
    csb_coverage: str | None = Field(default=None, description="ÇŞB paketinin kapsamı: tam ya da eksik")
    csb_poz: list[str] | None = Field(default=None, description="Paketteki ÇŞB poz numaraları")
    phase_shares: dict[str, float] | None = Field(
        default=None,
        description="Tutarın aşamalara dağılımı (beton, demir, kalıp temel ile kaba arasında bölünür)",
    )


class CostSplit(ApiModel):
    material_tl: float | None
    labor_tl: float | None
    combined_tl: float | None = Field(
        description="Kaynağı malzeme / işçilik ayırmayan fiyatlarla gelen tutar"
    )


class GroupTotal(ApiModel):
    group: str
    amount_tl: float | None
    split: CostSplit


class ReferenceBand(ApiModel):
    version: str = Field(
        description="Bant sürümü (cost_band_v6: oranı projenin girdilerinden tahmin eden Lasso)"
    )
    method: str
    direct_cost_tl: Range = Field(
        description="Doğrudan maliyet için Türk referans bandı (mid = nokta tahmin)"
    )
    total_cost_tl: Range
    ratio_low: float = Field(description="Bu projede bandın alt ucu / nokta tahmin (%10)")
    ratio_mid: float = Field(
        description="Modelin bu proje için tahmin ettiği oran (YapıRadar referansı / nokta tahmin)"
    )
    ratio_high: float = Field(description="Bu projede bandın üst ucu / nokta tahmin (%90)")
    coverage_unseen_provinces: float = Field(
        description="Görülmemiş illerdeki projelerde bandın ölçülen kapsaması (hedef 0,80)"
    )
    projects: int = Field(description="Kalibrasyon projesi sayısı")


class HeadingTotal(ApiModel):
    heading: str
    amount_tl: float


class LadderStep(ApiModel):
    key: str = Field(description="dogrudan, piyasa, genel_gider_kar, beklenmedik, kdv")
    label: str
    rate: float | None = Field(description="Katmanın oranı (doğrudanda boş)")
    added_usd: float
    total_usd: float
    total_usd_per_m2: float
    added_tl: float
    total_tl: float


class GroupUsd(ApiModel):
    group: str
    amount_usd: float
    material_usd: float
    labor_usd: float
    combined_usd: float
    usd_per_m2: float


class PhaseUsd(ApiModel):
    phase: str
    amount_usd: float
    usd_per_m2: float
    share: float = Field(description="Doğrudan maliyetteki payı (0–1)")
    material_usd: float = Field(description="Kesin malzeme (kaynağı ayıran fiyatlardan)")
    labor_usd: float = Field(description="Kesin işçilik")
    combined_usd: float = Field(description="Malzeme / işçilik diye ayrılamayan anahtar teslim tutar")
    estimated_labor_share: float = Field(
        description="Tahmini işçilik payı: birleşik tutar aynı grubun ayrılmış kalemlerindeki oranla dağıtılır"
    )


class UsdView(ApiModel):
    exchange_rate: float = Field(description="TL / USD, TCMB döviz satış (fiyat ayının son bülteni)")
    rate_date: str
    rate_source: str
    usd_per_m2: float = Field(description="KDV hariç toplam (genel gider + kâr dahil) USD/m²: ana gösterge")
    direct_usd_per_m2: float = Field(description="Doğrudan yapım maliyeti USD/m²")
    direct_cost_usd: Range
    total_cost_usd: Range
    total_with_vat_usd: Range = Field(description="KDV oranı 0 ise total_cost_usd ile aynı")
    ladder: list[LadderStep] = Field(description="Maliyet merdiveni: doğrudan → katmanlar → toplam")
    groups: list[GroupUsd] = Field(description="Kaba yapı, İnce işler, Tesisat, Özellik (doğrudan, USD)")
    phases: list[PhaseUsd] = Field(
        description="Aşamalar: Temel ve altyapı, Kaba yapı, İnce işler, Tesisat, Özellik (doğrudan, USD)"
    )
    estimated_labor_share: float = Field(
        description="Doğrudan maliyette tahmini işçilik payı (birleşik dağıtılmış)"
    )


class Escalation(ApiModel):
    start: str
    end: str
    months: int
    factor: float = Field(
        description="Orta yol (TCMB Enflasyon Raporu): yapım ayları endeks ortalaması / fiyat ayı endeksi"
    )
    factor_low: float = Field(description="Alt yol: TÜİK İME sönümlü projeksiyon")
    factor_high: float = Field(description="Üst yol: TCMB Piyasa Katılımcıları Anketi")
    source: str
    mid_month: str
    labor_share: float
    combined_share: float


class AdminItem(ApiModel):
    key: str
    name: str
    amount_tl: float
    confidence: str
    basis: str


class AdminCosts(ApiModel):
    building_class: str = Field(description="Tebliğ sınıfı (teblig2026)")
    official_cost_tl: float = Field(description="Resmî yapı yaklaşık maliyeti: alan × sınıf birim maliyeti")
    items: list[AdminItem]
    total_tl: float


class MarketSource(ApiModel):
    publisher: str
    url: str
    value_tl_m2: float = Field(
        description="Yayının bu kalite için verdiği aralığın orta noktası (KDV hariç, brüt)"
    )


class MarketCalibration(ApiModel):
    version: str
    quality: str
    factor: float = Field(description="Doğrudan maliyete uygulanan katsayı")
    target_tl_m2: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Kalitenin piyasa hedefi (KDV dahil TL/m², brüt kapalı alan)",
    )
    engine_median_tl_m2: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Kalibrasyon kümesinde motorun katsayısız medyanı (aynı kapsam)",
    )
    scope: str
    source: str
    projects: int
    source_median_tl_m2: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Yayın değerlerinin ortancası (KDV hariç, brüt TL/m²)",
    )
    source_range_tl_m2: list[float] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Yayın değerlerinin en düşüğü ve en yükseği (kaynak aralığı, istatistiksel aralık değil)",
    )
    gross_to_net: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Brüt / satılabilir net alan oranı (gösterim)",
    )
    source_quartiles_tl_m2: list[float] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Yayın değerlerinin %25 ve %75 dilimi (KDV hariç, brüt TL/m²)",
    )
    band_factors: list[float] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Piyasa bandının alt ve üst katsayısı (katsayı × çeyrek / ortanca)",
    )
    band_tl: list[float] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Piyasa bandı: KDV hariç, idari dahil toplamın alt ve üst ucu (yayınlar arası dağılım, güven aralığı değil)",
    )
    project_tl_m2_gross: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Bu projenin kalibre toplamı / brüt alan (KDV hariç, idari dahil)",
    )
    project_tl_m2_net: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Aynı tutar satılabilir net m² başına (brüt × oran)",
    )
    sources: list[MarketSource] | None = Field(
        default=None, exclude_if=lambda v: v is None, description="Kaliteye değer veren yayınlar"
    )


class CostResponse(ApiModel):
    direct_cost_tl: Range = Field(
        description="Doğrudan maliyet (KDV, kâr ve genel gider hariç). mid: nokta tahmin. low / high: kalem sınırlarının toplamı, "
        "yani bütün kalemlerin aynı anda en düşük / en yüksek olduğu uç durum; olasılık aralığı DEĞİLDİR. referenceBand tarihsel dağılımdır."
    )
    total_cost_tl: Range = Field(
        description="Ek katmanlarla (genel gider + kâr, beklenmedik) toplam; low / high yine uç durum (directCostTl gibi)"
    )
    reference_band: ReferenceBand | None = Field(
        description="Tarihsel referans (2019–21), %10–%90. Piyasa bandı (market.bandTl) varken ya da bant dosyası yoksa boş"
    )
    tl_per_m2: float | None = Field(description="KDV hariç toplam (genel gider + kâr dahil) TL/m²")
    price_month: str
    priced_share: float = Field(description="Aktif kalemlerden doğrulanmış fiyatlı olanların payı")
    allowance_share: float = Field(description="Ödenekle (doğrulanmamış fiyat) toplama giren kalemlerin payı")
    headings: list[HeadingTotal]
    split: CostSplit = Field(description="Doğrudan maliyetin (orta) malzeme / işçilik / birleşik kırılımı")
    groups: list[GroupTotal] = Field(
        description="Kaba yapı, İnce işler, Tesisat, Özellik toplamları ve kırılımları"
    )
    scope: str = Field(description="Tutarın kapsamı (KDV, kâr / genel gider dahil mi)")
    escalation: Escalation | None = Field(default=None, description="Yapım dönemi fiyat artışı (istenmişse)")
    market: MarketCalibration | None = Field(
        default=None, description="Piyasa kalibrasyonu (istenmiş ve dosyası varsa)"
    )
    admin: AdminCosts | None = Field(
        default=None, description="Proje, ruhsat ve yapı denetim giderleri (istenmişse)"
    )
    usd: UsdView = Field(
        description="Bütün tutarların USD karşılığı ve maliyet merdiveni (ekranın ana para birimi)"
    )
    items: list[CostItem] | None
    warnings: list[str]


class ExplainRequest(CostProject):
    item_id: str = Field(description="Kalem kodu, örn. K01")


class ExplainResponse(ApiModel):
    item_id: str
    name: str
    unit: str
    active: bool
    condition: str | None
    condition_met: bool | None
    quality_levels: list[str]
    formula: str
    variables: dict
    quantity: Range
    range_rule: str
    source: str
    confidence: str


class EstimateRequest(CostSettings):
    """Uygulamanın ana isteği: kullanıcının sekiz girdisi (kapalı alan, il, kat, daire, blok, bodrum, kalite, özellikler)
    ve hesap ayarları. Boş kat, daire ve blok ile arsa tamamlama modeliyle dolar (imar verildiyse arsa parselden);
    aynı değerler süreye ve maliyete girer. Mülkiyet sorulmaz, özel kabul edilir."""

    gross_area_m2: float = Field(
        gt=0, le=5_000_000, description="Toplam kapalı (inşaat) alanı, bodrum dahil, m²"
    )
    province: Annotated[str, StringConstraints(min_length=2, max_length=40)] = Field(
        description="İl; bölgeye çevrilir (yalnız eksik alanları tamamlamak için). Maliyet ve süre ulusaldır"
    )
    floor_count: int | None = Field(default=None, ge=1, le=80, description="Zemin üstü kat; boşsa tamamlanır")
    unit_count: int | None = Field(
        default=None, ge=1, le=20_000, description="Daire sayısı; boşsa tamamlanır"
    )
    block_count: int | None = Field(default=None, ge=1, le=200, description="Blok sayısı; boşsa tamamlanır")
    basement_floors: int = Field(default=1, ge=0, le=8, description="Bodrum kat sayısı")
    quality: Quality = Quality.STANDART
    features: list[Annotated[str, StringConstraints(max_length=100)]] = Field(
        default_factory=list, max_length=50,
        description="Proje özellikleri: maliyette kalem açar, süre modeline farklı özelliklerin sayısı girer",
    )  # fmt: skip
    start_year: int | None = Field(default=None, ge=2000, le=2100)
    start_quarter: int | None = Field(default=None, ge=1, le=4)
    escalate: bool = Field(
        default=True,
        description="startYear verildiyse yapım dönemi fiyat artışını (süre tahminiyle, TCMB beklentisi) merdivene ekle",
    )
    zoning: ZoningInput | None = Field(
        default=None,
        description="Verilirse kat tahmini imarın en çok katını aşamaz; parsel alanı arsa olarak kullanılır",
    )

    @model_validator(mode="after")
    def _checks(self):
        if self.start_year is not None and self.start_quarter is None:
            raise ValueError("startYear verildiyse startQuarter de gerekir")
        if region_of(self.province) is None:
            raise ValueError(f"bilinmeyen il: {self.province!r}")
        return self

    @property
    def region(self) -> Region:
        return Region(region_of(self.province))


class EstimateResponse(ApiModel):
    completions: list[FieldCompletion] = Field(
        description="Boş bırakılıp tamamlanan alanlar (süre ve maliyete bu değerler girdi)"
    )
    duration: DurationResponse
    cost: CostResponse
    model_versions: list[str] = Field(description="Kullanılan model sürümleri")
