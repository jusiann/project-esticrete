"""Miktar motoru: proje girdisinden türetilen değişkenlerle 65 katalog kaleminin miktarı (alt / orta / üst).

Kullanıcı girdisi (API): kapali_alan_m2, kat_sayisi, daire_sayisi (zorunlu); blok_sayisi, bodrum_kat, kalite,
ozellikler. Tahmin ya da ölçü: arsa_m2 (parsel / tamamlama), daire_tipi, bina_yuksekligi_m, taban_alani_m2,
kapali_otopark_m2 (yalnız çizimden). Motorun iç ayarları (API'de yok, kuralla seçilir): isitma_tipi, isitma_dagitim,
kalip_sistemi (klasik | tunel), parametre_override, kalem_ac, kalem_kapat.
"""

import ast
import math
import re

from esticrete_ai.cost.catalog import LEVELS, Catalog, Item, load_catalog


# --- Girdi denetimi: hesabı imkânsız kılan girdi `InputError`, olağandışı ama mümkün girdi uyarı üretir ---
class InputError(ValueError):
    """Miktar hesabı için girdi yetersiz ya da geçersiz."""


QUALITY_ALIASES = {"luks": "lüks", "lux": "lüks", "orta": "standart", "ekonomi": "ekonomik"}
REQUIRED = ("kat_sayisi", "daire_sayisi")
LIMITS = {"kat_sayisi": (1, 80), "daire_sayisi": (1, 20000), "blok_sayisi": (1, 200), "bodrum_kat": (0, 8)}
# Uyarı eşikleri (m²): bunların dışı hatalı girdi işareti olabilir
AREA_PER_UNIT = (35, 600)
FOOTPRINT_PER_BLOCK = (60, 8000)
HEIGHT_PER_FLOOR = (2.4, 5.0)  # m; bina yüksekliği / kat bunun dışındaysa yükseklik kullanılmaz


# NLP ve YapıRadar özellik adları (nlp/parser.py FEATURES) → kalem kataloğunun koşullarındaki adlar. "Açık / Kapalı
# Otopark" kapalı otopark sayılır: YapıRadar ikisini tek başlıkta topluyor, maliyet tarafı kapalıyı arar.
FEATURE_ALIASES = {
    "Açık / Kapalı Otopark": "Kapalı Otopark",
    "Çevre Düzenlemesi / Peyzaj": "Peyzaj",
    "Çocuk Oyun Alanları": "Çocuk Oyun Alanı",
}


# Güvenlik kulübesi (I15 ortak WC): NLP "Güvenlik" ve "Güvenlik Sistemleri"ni ayırır, uygulama tek seçenek ("Güvenlik
# Sistemleri") gösterir; ikisi de sitede güvenlik birimi sayılır (2026-12-05).
SECURITY = {"Güvenlik", "Güvenlik Sistemleri"}


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _normalized_quality(project: dict) -> str:
    quality = str(project.get("kalite") or "standart").strip().lower()
    return QUALITY_ALIASES.get(quality, quality)


def _errors(project: dict, quality: str) -> list[str]:
    errors = []
    area = project.get("kapali_alan_m2")
    if area is None or area <= 0:
        errors.append("kapali_alan_m2 > 0 olmalı")
    for name, (low, high) in LIMITS.items():
        value = project.get(name)
        if value is None:
            if name in REQUIRED:
                errors.append(f"{name} zorunlu")
            continue
        if value != int(value) or not low <= value <= high:
            errors.append(f"{name} {low}–{high} arasında tam sayı olmalı: {value!r}")
    if quality not in LEVELS:
        errors.append(f"kalite ekonomik / standart / lüks olmalı: {project.get('kalite')!r}")
    return errors


def _warnings(project: dict) -> list[str]:
    area, blocks = project["kapali_alan_m2"], project.get("blok_sayisi", 1)
    warnings = []
    per_unit = area / project["daire_sayisi"]
    if per_unit < AREA_PER_UNIT[0]:
        warnings.append(
            f"daire başına brüt alan {per_unit:.0f} m²: çok küçük, alan ya da daire sayısı hatalı olabilir"
        )
    elif per_unit > AREA_PER_UNIT[1]:
        warnings.append(
            f"daire başına brüt alan {per_unit:.0f} m²: çok büyük, alan ya da daire sayısı hatalı olabilir"
        )
    floors_total = project["kat_sayisi"] + project.get("bodrum_kat", 1)
    footprint = area / floors_total / blocks
    if footprint < FOOTPRINT_PER_BLOCK[0]:
        warnings.append(
            f"blok başına kat alanı {footprint:.0f} m²: çok küçük, kat ya da blok sayısı hatalı olabilir"
        )
    elif footprint > FOOTPRINT_PER_BLOCK[1]:
        warnings.append(
            f"blok başına kat alanı {footprint:.0f} m²: çok büyük, kat ya da blok sayısı hatalı olabilir"
        )
    height = project.get("bina_yuksekligi_m")
    if height and not HEIGHT_PER_FLOOR[0] <= height / project["kat_sayisi"] <= HEIGHT_PER_FLOOR[1]:
        warnings.append(
            f"bina yüksekliği {height:g} m ile {project['kat_sayisi']} kat uyuşmuyor (kat başına 2,4–5,0 m beklenir); yükseklik kullanılmadı"
        )
    features = {FEATURE_ALIASES.get(f, f) for f in project.get("ozellikler") or []}
    if (
        "Kapalı Otopark" in features
        and not project.get("kapali_otopark_m2")
        and project.get("bodrum_kat", 1) == 0
    ):
        warnings.append(
            "kapalı otopark seçildi ama bodrum kat yok: otopark alanı bodrumda sayıldığı için alanı 0 alındı"
        )
    land = project.get("arsa_m2")
    if land and footprint * blocks > land:
        warnings.append("toplam taban alanı arsadan büyük (TAKS > 1): arsa, alan ya da kat sayısı tutarsız")
    return warnings


def validate_project(project: dict) -> tuple[dict, list[str]]:
    """Girdiyi denetler ve temizler; (temiz girdi, uyarılar) döner.

    Boş değerler atılır, kalite küçük harfe çevrilip takma adlardan çözülür, sayaçlar tam sayıya çevrilir.
    Fizibilite motoru boş daire, NaN blok ya da büyük harfli kalitede çöküyor, 1 m² / daire gibi değerleri
    sessizce kabul ediyordu.
    """
    cleaned = {k: v for k, v in project.items() if not _missing(v)}
    quality = _normalized_quality(cleaned)
    errors = _errors(cleaned, quality)
    if errors:
        raise InputError("; ".join(errors))
    cleaned["kalite"] = quality
    for name in LIMITS:
        if name in cleaned:
            cleaned[name] = int(cleaned[name])
    return cleaned, _warnings(cleaned)


# Kaliteye göre asma tavan oranı (standart değer parametre tablosundan) ve net alanla yatak odası bantları
CEILING_SHARE = {"ekonomik": 0.05, "lüks": 0.50}
NET_TO_GROSS = 0.80
BEDROOM_BANDS = ((55, 1), (85, 2), (125, 3))
NON_LEVEL_ITEMS = {"T15", "T16"}  # ısıtma dağıtımı kalite seviyesinden değil girdiden açılır
COUNT_UNITS = ("adet", "takım")


# --- Türetilmiş değişkenler ve miktarlar ---
def _assumption(overrides: dict, assumptions: dict, name: str) -> float:
    return overrides.get(name, assumptions[name])


def _heights(floors: float, overrides: dict, assumptions: dict) -> tuple[float, float]:
    h = _assumption(overrides, assumptions, "kat_yuksekligi_m")
    basement = _assumption(overrides, assumptions, "bodrum_kat")
    return round(floors * h, 6), round((floors + basement) * h, 6)


def raft_thickness(floors_total: float, assumptions: dict) -> float | None:
    """Radye kalınlığı (m) = 0,56 + 0,0355 × toplam kat (Türkel 2016 65 bina, kendi ölçümümüz); parametre yoksa None."""
    a, b = assumptions.get("temel_kalinlik_sabit_m"), assumptions.get("temel_kalinlik_kat_egimi_m")
    return None if a is None or b is None else a + b * floors_total


def _raft(floors_total: float, assumptions: dict) -> float:
    return raft_thickness(floors_total, assumptions) or 0.0


def parking_spaces(area: float, units: float) -> int:
    if not units:
        return 0
    per_unit = area / units
    share = 1 / 3 if per_unit < 80 else 1 / 2 if per_unit < 120 else 1 if per_unit < 180 else 2
    return math.ceil(units * share)


def derive(project: dict, catalog: Catalog | None = None) -> dict:
    """Formüllerin kullandığı değişkenler (geometri, yükseklik, mevzuat bayrakları, kalite).

    Sık kullanılan adlar: A kapalı alan (m²), kat zemin üstü kat, kat_adedi kat + bodrum, blok, daire, bodrum,
    taban toplam taban alanı, cevre blokların çevresi, cephe cephe alanı, ic_siva iç sıva alanı, tavan_m2 tavan alanı,
    bina_h bina yüksekliği, yapi_h yapı yüksekliği, yuksek / cok_yuksek yönetmelik bayrakları, dpb blok başına daire.
    """
    catalog = catalog or load_catalog()
    assumptions, thresholds = catalog.group("varsayim"), catalog.group("esik")
    area, floors, units = (
        project.get("kapali_alan_m2"),
        project.get("kat_sayisi"),
        project.get("daire_sayisi"),
    )
    if not area or area <= 0 or not floors or floors < 1:
        raise InputError(f"kapalı alan > 0 ve kat sayısı ≥ 1 olmalı (alan {area}, kat {floors})")
    blocks = max(1, int(project.get("blok_sayisi") or 1))
    overrides = dict(project.get("parametre_override") or {})
    if "bodrum_kat" in project:
        overrides["bodrum_kat"] = project["bodrum_kat"]
    height = project.get("bina_yuksekligi_m")
    if height and HEIGHT_PER_FLOOR[0] <= height / floors <= HEIGHT_PER_FLOOR[1]:
        overrides["kat_yuksekligi_m"] = height / floors

    def assumed(name: str) -> float:
        return _assumption(overrides, assumptions, name)

    basement = assumed("bodrum_kat")

    footprint_total = (
        float(project["taban_alani_m2"]) * blocks
        if project.get("taban_alani_m2")
        else area / (floors + basement)
    )
    perimeter_block = 4 * math.sqrt(footprint_total / blocks) * assumed("sekil_katsayisi")
    facade = blocks * perimeter_block * floors * assumed("kat_yuksekligi_m")
    building_h, structure_h = _heights(floors, overrides, assumptions)
    high = building_h > thresholds["yuksek_bina_m"] or structure_h > thresholds["yuksek_yapi_m"]
    very_high = building_h > thresholds["cok_yuksek_bina_m"] or structure_h > thresholds["cok_yuksek_yapi_m"]

    features = {FEATURE_ALIASES.get(f, f) for f in project.get("ozellikler") or []}
    # Kapalı otopark kapalı alanın içinde, bodrum katlarında sayılır (Adil, 2026-12-05): ayrı yapı maliyeti eklenmez,
    # alanı yalnız yönetmelik kalemlerinin (sprinkler eşiği) girdisidir. Çizim ölçtüyse ölçü kullanılır.
    closed_parking = project.get("kapali_otopark_m2") or (
        footprint_total * basement if "Kapalı Otopark" in features else 0
    )
    heating = project.get("isitma_tipi") or (
        "merkezi" if area >= thresholds["merkezi_isitma_m2"] else "kombi"
    )
    quality = project["kalite"]
    unit_type = str(project.get("daire_tipi") or "")
    if "+" in unit_type:
        bedrooms = int(unit_type.split("+")[0])
    else:
        net = area / units * NET_TO_GROSS if units else 100.0
        bedrooms = next((b for limit, b in BEDROOM_BANDS if net < limit), 4)

    return {
        "A": area, "kat": floors, "blok": blocks, "daire": units, "bodrum": basement,
        "taban": footprint_total, "cevre": blocks * perimeter_block, "cephe": facade,
        "perde_yuzey": (blocks * perimeter_block * basement * assumed("kat_yuksekligi_m")) / area,
        "ic_siva": area * assumed("ic_siva_m2_per_m2"), "tavan_m2": area * assumed("ic_tavan_m2_per_m2"),
        "fayans_m2": area * assumed("duvar_fayans_m2_per_m2"), "pencere_orani": assumed("pencere_orani"),
        "derinlik": basement * assumed("kat_yuksekligi_m") + _raft(floors + basement, assumptions) if basement > 0 else assumed("kazi_derinligi_bodrumsuz_m"),
        "kat_yuksekligi": assumed("kat_yuksekligi_m"), "kisi_per_daire": assumed("kisi_per_daire"),
        "bina_h": building_h, "yapi_h": structure_h, "kat_adedi": floors + basement,
        "yuksek": high, "cok_yuksek": very_high,
        "otopark": parking_spaces(area, units), "arsa": project.get("arsa_m2") or 0,
        "kapali_otopark_m2": closed_parking, "isitma_tipi": heating, "kalite": quality,
        "kalip_sistemi": "tunel" if project.get("kalip_sistemi") == "tunel" else "klasik",
        "isitma_dagitim": project.get("isitma_dagitim") or ("yerden" if quality == "lüks" else "radyator"),
        "tavan_orani": CEILING_SHARE.get(quality, assumed("asma_tavan_orani")),
        "ozellik": features, "sosyal_tesis": int("Sosyal tesis" in features), "guvenlik": int(bool(SECURITY & features)),
        "dpb": units / blocks, "yatak": bedrooms, "wc": int(bedrooms + 1 >= 4),
        "banyo": 1 + int("Ebeveyn Banyosu" in features),
        "assumptions": {name: assumed(name) for name in assumptions},
    }  # fmt: skip


def _names(derived: dict, catalog: Catalog) -> dict:
    names = {k: v for k, v in derived.items() if k != "assumptions"}
    names.update(derived["assumptions"])
    names.update({f"esik_{k}": v for k, v in catalog.group("esik").items()})
    names.update(catalog.slopes)
    return names


def _range(item: Item, middle: float) -> tuple[float, float]:
    text = item.range_text
    if text.startswith("YapıRadar"):
        median, low, high = item.ratio
        return middle * low / median, middle * high / median
    m = re.match(r"[−-](\d+)\s*/\s*\+(\d+)\s*%", text)
    if m:
        return middle * (1 - int(m.group(1)) / 100), middle * (1 + int(m.group(2)) / 100)
    return middle, middle


def compute_quantities(project: dict, catalog: Catalog | None = None) -> list[dict]:
    catalog = catalog or load_catalog()
    project, _ = validate_project(project)
    derived = derive(project, catalog)
    force_on, force_off = set(project.get("kalem_ac") or []), set(project.get("kalem_kapat") or [])
    base_names = _names(derived, catalog)
    out = []
    for item in catalog.items:
        names = {**base_names, "oran": item.ratio[0]}
        level_ok = item.id in NON_LEVEL_ITEMS or derived["kalite"] in item.levels
        condition_ok = item.condition is None or bool(item.condition(names))
        active = ((condition_ok and level_ok) or item.id in force_on) and item.id not in force_off
        middle = float(item.formula(names)) if active else 0.0
        low, high = _range(item, middle)
        if item.unit in COUNT_UNITS:
            low, high = math.floor(low), math.ceil(high)
        out.append(
            {
                "kalem_id": item.id, "ad": item.name, "grup": item.group, "birim": item.unit, "aktif": bool(active),
                "alt": low, "orta": middle, "ust": high,
                "kaynak": item.source, "guven": item.confidence,
                "kalite_tanimi": item.quality_description(derived["kalite"]),
                "ana_baslik": item.heading, "ust_kalem": item.parent,
            }
        )  # fmt: skip
    return out


def explain(project: dict, item_id: str, catalog: Catalog | None = None) -> dict:
    """Tek kalemin hesap izi: koşul, formül, formülün kullandığı değişkenler ve sonuç."""
    catalog = catalog or load_catalog()
    project, _ = validate_project(project)
    try:
        item = catalog.item(item_id)
    except StopIteration:
        raise InputError(f"bilinmeyen kalem: {item_id}") from None
    derived = derive(project, catalog)
    names = {**_names(derived, catalog), "oran": item.ratio[0]}
    used = sorted(
        {
            n.id
            for text in (item.formula_text, item.condition_text)
            if text
            for n in ast.walk(ast.parse(text, mode="eval"))
            if isinstance(n, ast.Name) and n.id in names
        }
    )
    result = next(q for q in compute_quantities(project, catalog) if q["kalem_id"] == item_id)

    def plain(v):
        return sorted(v) if isinstance(v, set) else v

    return {
        "kalem_id": item.id,
        "ad": item.name,
        "birim": item.unit,
        "kosul": item.condition_text or None,
        "kosul_saglandi": None if item.condition is None else bool(item.condition(names)),
        "kalite_seviyeleri": list(item.levels),
        "formul": item.formula_text,
        "degiskenler": {n: plain(names[n]) for n in used},
        "miktar": {"alt": result["alt"], "orta": result["orta"], "ust": result["ust"]},
        "aktif": result["aktif"],
        "aralik_kurali": item.range_text,
        "kaynak": item.source,
        "guven": item.confidence,
    }
