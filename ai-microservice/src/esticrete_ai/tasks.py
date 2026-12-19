"""Öğrenen ürün modellerinin ve görevlerinin kaydı: sürüm adı, dosya, hedef, grup sütunu ve .ckpt görev
adı tek yerde.

Kayıt yalnız tanımdır (ağır içe aktarma yok; `settings` de buradan okur). Servis model dosyalarını yine
`settings` üzerinden yükler; eğitim betikleri sürüm adını, paketleme (`training/pack_checkpoint.py`) görev
listesini buradan alır.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProductModel:
    """Ürünün bir model dosyası (models/<version>.json + model kartı <version>.md); `.ckpt` yalnız
    dağıtım paketidir (`products.pack`)."""

    version: str
    title: str  # train_all çıktısındaki başlık
    train_script: str  # training/ altındaki eğitim betiği
    ext: str = "json"

    @property
    def file(self) -> str:
        return f"{self.version}.{self.ext}"

    @property
    def card(self) -> str:
        return f"{self.version}.md"


QUANTITY = ProductModel("quantity_v2", "Beton ve demir miktarı", "train_quantity.py")
DURATION = ProductModel("duration_v4", "Süre", "train_duration.py")
COMPLETION = ProductModel("completion_v4", "Tamamlama: kat, daire, arsa, blok", "train_completion.py")
COST_BAND = ProductModel("cost_band_v6", "Türk referans bandı", "train_cost_band.py")
# Piyasa kalibrasyonu: öğrenen model değil (yayın ortancasına eşitleme), .ckpt dışında.
MARKET = ProductModel("market_v1", "Piyasa kalibrasyonu", "train_market.py")

CKPT_NAME = (
    "esticrete-regressor-v1"  # servisin okuduğu paket: models/engine/<ad>-<tarih>.ckpt (`products.py`)
)
ENGINE_DIR = "engine"  # paketin klasörü (models/ altında)

# Eğitim sırası önemli: tamamlama banttan önce (kayıtsız kat ve daire banda tamamlama modelinden girer).
PRODUCT_MODELS = (QUANTITY, DURATION, COMPLETION, COST_BAND)

GROUP = "province"  # il gruplu doğrulama: test illeri eğitimde yok

# Tamamlama alanları ve modelleri: servis içi ad → .ckpt görev adındaki kısa ad
COMPLETION_FIELDS = {
    "floor_count": "kat",
    "unit_count": "daire",
    "land_area_m2": "arsa",
    "block_count": "blok",
}
COMPLETION_VARIANTS = {"full": "tam", "area_only": "yalniz_alan"}
# completion_v4: bütün hücreler Lasso (Adil, 9 Ara; ürün modellerinde Random Forest ve topluluk yok). Seçimli
# Lasso (ham ya da ikili çarpım, alpha; zaten log olan sütuna tekrar log alınmaz; 3 tekrarlı iç doğrulama,
# rule "min") v2'den kötü olan hücrede sabit Lasso (v2 tarifi: alpha 0,01, ham özellikler) kalır;
# ölçüm: genel-regresor/tamamlama-tarif.md.
COMPLETION_FIXED = {
    ("floor_count", "full"),
    ("floor_count", "area_only"),
    ("unit_count", "area_only"),
    ("block_count", "area_only"),
}
QUANTITY_UNITS = {"beton": "m³/m²", "demir": "kg/m²"}
COHORT = "626 kesilmesiz kohort"


@dataclass(frozen=True)
class Task:
    """Bir öğrenen görev: tek hedef, tek model. `ckpt_info` .ckpt'ye yazılan açıklamadır."""

    name: str  # .ckpt görev adı
    model: ProductModel
    target: str  # hedef sütun (servis içi ad ya da tablo sütunu)
    group: str | None  # gruplu doğrulama sütunu; miktarda None (Türkel projesi dışarıda)
    label: str  # .ckpt'deki hedef açıklaması
    train: str | None = None  # eğitim kümesinin kısa tanımı
    field: str | None = None  # tamamlama: hangi alan
    variant: str | None = None  # tamamlama: full / area_only
    recipe: str = (
        "lasso"  # ortak regresörde tarif: "lasso" sabit (ürünün alpha'sı) ya da "linear" seçimli Lasso
    )

    @property
    def ckpt_info(self) -> dict:
        info = {"target": self.label, "source": self.model.version}
        if self.train:
            info["train"] = self.train
        if self.variant:
            info["variant"] = self.variant
        return info


TASKS: tuple[Task, ...] = (
    Task("sure", DURATION, "duration_quarters", GROUP, "süre (çeyrek)", COHORT),
    Task("bant", COST_BAND, "oran", GROUP, "oran (YapıRadar referansı ÷ motorun doğrudan maliyeti)", COHORT),
    *(
        Task(
            f"tamamlama_{short}_{kind}",
            COMPLETION,
            field,
            GROUP,
            short,
            field=field,
            variant=variant,
            recipe="lasso" if (field, variant) in COMPLETION_FIXED else "linear",
        )  # fmt: skip
        for field, short in COMPLETION_FIELDS.items()
        for variant, kind in COMPLETION_VARIANTS.items()
    ),
    *(
        Task(
            f"miktar_{name}", QUANTITY, name, None, f"{name} ({unit})", "Türkel 2016 + Ayyarkın 2023 sentetik"
        )
        for name, unit in QUANTITY_UNITS.items()
    ),
)
TASKS_BY_NAME = {t.name: t for t in TASKS}


def completion_task(field: str, variant: str) -> Task:
    return TASKS_BY_NAME[f"tamamlama_{COMPLETION_FIELDS[field]}_{COMPLETION_VARIANTS[variant]}"]
