"""Birim fiyat: fiyat listesi okuma, üç katmanlı kaynak sırası ve TÜİK endeksiyle fiyat ayına taşıma.

Kaynak sırası (ilk bulunan kazanır): kullanıcı fiyatı > ÇŞB poz paketi (yalnız kaliteden bağımsız, tam eşlenmiş kalem)
> sistem fiyat modeli (`fiyat_model.csv`; güven düzeyi `sinif` alanında kalır). Fiyat ulusaldır: il ya da bölge
anahtarı yoktur.

Fiyat politikası (Adil, 2 Aralık 2026, "B"): kaliteden bağımsız kalemler (kaba yapı, sıva, yalıtım, asansör …) ÇŞB poz
paketinden; kaliteye bağlı kalemler (ince işler) piyasa gözlemine dayanan sistem fiyat modelinden, çünkü ÇŞB pozu kamu
şartnamesinin tek kalitesini temsil eder. Kaliteye bağlı kalemde ÇŞB paketi varsa (`csb_reference`) kullanılmaz, referans
olarak çıktıya yazılır (fiyat ve ÇŞB / kullanılan oranı).
"""

import csv
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from esticrete_ai.cost.catalog import LEVELS, Catalog, load_catalog, normalize_unit
from esticrete_ai.cost.quantities import InputError
from esticrete_ai.settings import get_settings

POZ = re.compile(r"^\d{2}\.\d{3}\.\d{4}$")
INDEX_WINDOW = 12  # endeks dışına projeksiyonda son kaç ayın artışı kullanılır
MAX_HORIZON = 12  # fiyat ayı son TÜİK verisinden en çok bu kadar ay ileri olabilir

PriceList = dict[tuple[str, str], dict]  # (poz_no ya da kalem kodu, kalite) → fiyat satırı


# --- Fiyat listesi ---
def _scale(text: str) -> dict:
    parts = text.split(":")
    if len(parts) != 4 or parts[0] != "durak":
        raise ValueError(text)
    scale = {"ref": int(parts[1]), "min": int(parts[2]), "coef": [float(x) for x in parts[3].split(",")]}
    if len(scale["coef"]) != 3 or abs(scale_factor(scale, scale["ref"]) - 1) > 0.01:
        raise ValueError(text)
    return scale


def scale_factor(scale: dict, stops: int) -> float:
    """Durak sayısına bağlı fiyat çarpanı (asansör); en az durağın altında doğrusal uzatma."""
    a, b, c = scale["coef"]
    m = scale["min"]
    if stops >= m:
        return a * stops * stops + b * stops + c
    return a * m * m + b * m + c + (2 * a * m + b) * (stops - m)


def _number(text) -> float | None:
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        return None


def _problem(row: dict, price: float | None, unit: str, key: str, quality: str, units: dict, seen: dict):
    """Satır geçersizse nedenini söyler, geçerliyse None. İlk bulunan neden döner."""
    checks = [
        (not (POZ.match(key) or key in units["item"]), f"poz / kalem kodu tanınmadı: {key!r}"),
        (price is None or price <= 0, f"fiyat yok ya da pozitif değil: {row.get('birim_fiyat')!r}"),
        (not unit, "birim boş"),
        (
            key in units["item"] and unit != units["item"][key],
            f"birim uyuşmuyor: kalem {units['item'].get(key)}, listede {unit}",
        ),
        (
            key in units["poz"] and unit != units["poz"][key],
            f"birim uyuşmuyor: poz {units['poz'].get(key)}, listede {unit}",
        ),
        (bool(quality) and quality not in LEVELS, f"kalite tanımsız: {quality!r}"),
        (not str(row.get("yil", "")).strip().isdigit(), "yıl yok"),
        ((key, quality) in seen, f"tekrar eden satır: {key} / {quality or 'genel'}"),
    ]
    return next((message for bad, message in checks if bad), None)


def _entry(row: dict, price: float, scale: dict | None) -> dict:
    def ratio(column: str) -> float:
        value = (row.get(column) or "").strip()
        return float(value.replace(",", ".")) / price if value else 1.0

    return {
        "fiyat": price,
        "baz_ay": f"{int(row['yil'])}-{int(row.get('ay') or 1):02d}",
        "kaynak": (row.get("kaynak") or "").strip(),
        "alt_oran": min(1.0, ratio("alt")),
        "ust_oran": max(1.0, ratio("ust")),
        "olcek": scale,
        "sinif": (row.get("sinif") or "").strip() or None,
    }


def read_price_list(path: Path, catalog: Catalog | None = None) -> tuple[PriceList, list[str]]:
    """Fiyat listesi CSV'si (`;`): poz_no (ÇŞB pozu ya da kalem kodu), birim, birim_fiyat, yil, ay, kalite, kaynak, alt,
    ust, olcek, sinif. Geçersiz satırlar nedenleriyle birlikte reddedilir."""
    catalog = catalog or load_catalog()
    prices: PriceList = {}
    units = {
        "item": {i.id: normalize_unit(i.unit) for i in catalog.items},
        "poz": {p["poz_no"]: p["unit"] for ps in catalog.mapping.values() for p in ps},
    }
    errors = []
    with path.open(encoding="utf-8-sig") as f:
        for line, row in enumerate(csv.DictReader(f, delimiter=";"), start=2):
            key = (row.get("poz_no") or "").strip()
            price, quality = _number(row.get("birim_fiyat", "")), (row.get("kalite") or "").strip().lower()
            reason = _problem(row, price, normalize_unit(row.get("birim")), key, quality, units, prices)
            scale = None
            if not reason and (text := (row.get("olcek") or "").strip()):
                try:
                    scale = _scale(text)
                except ValueError:
                    reason = f"ölçek biçimi tanınmadı: {text!r}"
            if reason:
                errors.append(f"satır {line}: {reason}")
            else:
                prices[(key, quality)] = _entry(row, price, scale)
    return prices, errors


@lru_cache
def default_price_list() -> tuple[PriceList, tuple[str, ...]]:
    """Sistemin fiyat listesi: katalog fiyat modeli (tez + TÜİK, piyasa, ödenek) + varsa ÇŞB 2026 Ekim pozları."""
    settings = get_settings()
    prices, errors = read_price_list(settings.prices_dir / "fiyat_model.csv")
    csb = settings.prices_dir / "csb_fiyat_2026_10.csv"
    if csb.is_file():
        more, more_errors = read_price_list(csb)
        prices.update(more)
        errors += more_errors
    else:
        errors.append("ÇŞB fiyat listesi yok; yalnız katalog fiyat modeli kullanıldı")
    return prices, tuple(errors)


def user_prices(path: Path) -> tuple[dict[str, float], list[str]]:
    """Kullanıcının kalem kodlu fiyat listesi: listedeki kalemlerin fiyatı sistem fiyatını ezer."""
    ids = {i.id for i in load_catalog().items}
    prices, errors = read_price_list(path)
    own = {}
    for (key, _quality), value in prices.items():
        if key in ids:
            own[key] = value["fiyat"]
        else:
            errors.append(f"{key}: kullanıcı listesinde yalnız kalem kodu (örn. K01) kullanılır")
    return own, errors


def _find(prices: PriceList, key: str, quality: str) -> dict | None:
    return prices.get((key, quality)) or prices.get((key, ""))


def _package(pozlar: list[dict], prices: PriceList, quality: str) -> dict | None:
    """ÇŞB poz paketi: kalite için tanımlı pozlar, yoksa kaliteden bağımsız pozlar. Bir parça eksikse kısmi fiyat yok."""
    own = [p for p in pozlar if quality and p["quality"] == quality]
    package = [p for p in own or [p for p in pozlar if not p["quality"]] if p["role"] == "paket"]
    found = [(p, _find(prices, p["poz_no"], quality)) for p in package]
    if not package or not all(s for _, s in found):
        return None
    return {
        "fiyat": sum(p["factor"] * s["fiyat"] for p, s in found),
        "baz_ay": min(s["baz_ay"] for _, s in found),
        "alt_oran": min(s["alt_oran"] for _, s in found),
        "ust_oran": max(s["ust_oran"] for _, s in found),
        "kaynak": " + ".join(sorted({s["kaynak"] for _, s in found})),
        "yol": "poz paketi",
        "olcek": next((s["olcek"] for _, s in found if s.get("olcek")), None),
        "sinif": sorted({s["sinif"] or "" for _, s in found})[0] or None,
        "kapsam": "tam" if all(p["coverage"] == "tam" for p in package) else "eksik",
    }


POLICY_CSB = "ÇŞB poz paketi (kaliteden bağımsız kalem)"
POLICY_CSB_ALLOWANCE = "ÇŞB poz paketi (kaliteye bağlı kalem; piyasa fiyatı ödenek sınıfında, doğrulanmamış)"
POLICY_CSB_FLOOR = "ÇŞB poz paketi (kaliteye bağlı kalem; piyasa fiyatı ÇŞB'nin %70 altında)"
POLICY_MARKET = "sistem fiyat modeli: kaliteye bağlı kalem, piyasa / tez"
POLICY_FALLBACK = "sistem fiyat modeli: ÇŞB paketi yok ya da eksik kapsamlı"
POLICY_USER = "kullanıcı fiyatı"
CSB_FLOOR_RATIO = 0.70  # kaliteye bağlı kalemde piyasa / ÇŞB < 0,70 ve paket tam kapsamlıysa ÇŞB seçilir


def csb_reference(
    item_id: str, prices: PriceList, quality: str = "", catalog: Catalog | None = None
) -> dict | None:
    """Kalemin ÇŞB poz paketi (fiyat seçiminde kullanılsın ya da kullanılmasın): fiyat, baz ay, kapsam, pozlar."""
    catalog = catalog or load_catalog()
    pozlar = catalog.mapping.get(item_id, [])
    package = _package(pozlar, prices, quality)
    if not package:
        return None
    own = [p for p in pozlar if quality and p["quality"] == quality] or [
        p for p in pozlar if not p["quality"]
    ]
    return dict(package, pozlar=[p["poz_no"] for p in own if p["role"] == "paket"])


def price_policy(
    item_id: str, path: str | None, catalog: Catalog | None = None, policy: str | None = None
) -> str:
    """Kalemin fiyatının hangi gerekçeyle hangi katmandan geldiği (fiyat politikası B)."""
    if policy:
        return policy
    catalog = catalog or load_catalog()
    if path == "ozel":
        return POLICY_USER
    if path == "poz paketi":
        return POLICY_CSB if catalog.item(item_id).quality_independent else POLICY_CSB_ALLOWANCE
    return POLICY_FALLBACK if catalog.item(item_id).quality_independent else POLICY_MARKET


def unit_price(
    item_id: str,
    prices: PriceList,
    quality: str = "",
    own: dict | None = None,
    catalog: Catalog | None = None,
) -> dict | None:
    """Kalemin birim fiyatı (kaynak sırası modül başlığında). Hiçbir katmanda yoksa None."""
    if own and item_id in own:
        return {"fiyat": float(own[item_id]), "baz_ay": None, "kaynak": "kullanıcı (kalem bazlı)", "yol": "ozel", "sinif": "kullanıcı"}  # fmt: skip
    catalog = catalog or load_catalog()
    package = _package(catalog.mapping.get(item_id, []), prices, quality)
    direct = _find(prices, item_id, quality)
    if package and package["kapsam"] == "tam":
        if catalog.item(item_id).quality_independent:
            return package
        # 2026-12-05: kaliteye bağlı kalemde piyasa ödenek sınıfındaysa (doğrulanmamış) tam kapsamlı ÇŞB paketi
        if direct and str(direct.get("sinif") or "").startswith("4"):
            return dict(package, politika=POLICY_CSB_ALLOWANCE)
        # 2026-12-09: kaliteye bağlı kalemde piyasa fiyatı ÇŞB'nin %70 altındaysa tam kapsamlı ÇŞB paketi (A)
        if direct and package["fiyat"] > 0:
            comparable = move_price(direct["fiyat"], direct["baz_ay"], package["baz_ay"])
            if comparable / package["fiyat"] < CSB_FLOOR_RATIO:
                return dict(package, politika=POLICY_CSB_FLOOR)
    return dict(direct, yol="kalem") if direct else None


# --- Fiyatın zamanı (TÜİK konut maliyet endeksi) ---
# Projeksiyon (kendi ölçümümüz, experiments/endeks_projeksiyon.py, 2017–2026 geriye dönük sınama):
# - aylık artış son 12 ayın geometrik ortalamasıyla başlar ve her ay φ = 0,94 ile sönümlenir; sönümsüz projeksiyon
#   12–24 ay ufkunda dezenflasyon döneminde %30–55 fazla tahmin ediyordu (MAPE 24 ay: toplam 38,3 → 26,5).
# - işçilik endeksi yıllık artışının %80–90'ını Ocak'ta (asgari ücret) yapar: işçilik basamaklı projekte edilir
#   (Ocak'ta son Ocak sıçraması, diğer aylarda son 12 ayın Ocak dışı artışı; ikisi de sönümlü).
INDEX_COLUMNS = {"toplam": "konut_toplam", "malzeme": "konut_malzeme", "iscilik": "konut_iscilik"}
DAMPING = 0.94
MAX_ESCALATION_HORIZON = 36  # yapım dönemi katmanı için son TÜİK verisinden en çok bu kadar ay ileri


def month_index(month: str) -> int:
    year, m = map(int, month.split("-"))
    return year * 12 + m - 1


def month_name(index: int) -> str:
    return f"{index // 12}-{index % 12 + 1:02d}"


@lru_cache
def cost_index(column: str = "konut_toplam") -> pd.Series:
    data = pd.read_csv(get_settings().index_dir / "tuik_ime_aylik.csv", sep=";")
    return data.set_index("tarih")[column]


@lru_cache
def _projection(column: str) -> tuple[float, float | None]:
    """(aylık başlangıç artışı, Ocak sıçraması ya da None); işçilikte Ocak dışı artış ve son Ocak sıçraması."""
    s = cost_index(column)
    if column != INDEX_COLUMNS["iscilik"]:
        return (s.iloc[-1] / s.iloc[-1 - INDEX_WINDOW]) ** (1 / INDEX_WINDOW) - 1, None
    last = s.iloc[-INDEX_WINDOW:]
    jan = next(i for i in reversed(last.index) if i.endswith("-01"))
    jump = s[jan] / s.iloc[s.index.get_loc(jan) - 1] - 1
    rest = (s.iloc[-1] / s.iloc[-1 - INDEX_WINDOW] / (1 + jump)) ** (1 / (INDEX_WINDOW - 1)) - 1
    return rest, jump


def index_value(
    month: str, monthly_growth: float | None = None, column: str = "konut_toplam"
) -> tuple[float, bool]:
    """Ayın endeks değeri; endeksin sonundan sonrası sönümlü projeksiyon (ikinci değer: projeksiyon mu)."""
    s = cost_index(column)
    if month in s.index:
        return float(s[month]), False
    rate, jump = _projection(column)
    rate = rate if monthly_growth is None else monthly_growth
    value, last = float(s.iloc[-1]), month_index(s.index[-1])
    for k in range(1, month_index(month) - last + 1):
        step = jump if jump is not None and (last + k) % 12 == 0 else rate
        value *= 1 + step * DAMPING ** (k - 1)
    return value, True


# --- Yapım dönemi senaryoları (TCMB beklentileri) ---
# Endeksin sonundan sonra üç yol: "alt" = TÜİK sönümlü projeksiyon (yukarıda), "orta" = TCMB Enflasyon Raporu yıl sonu
# tahmin / ara hedefleri (tcmb2026er), "ust" = TCMB Piyasa Katılımcıları Anketi beklentileri (tcmb2026pka). Yıllık TÜFE
# oranı inşaat maliyet endeksine uygulanır (varsayım: endeks yıllık TÜFE ile birlikte hareket eder). İçinde bulunulan yıl
# Aralık hedefine kalan aylara eşit yayılarak bağlanır. İşçilik yıllık artışının JANUARY_SHARE kadarı Ocak'ta (kendi ölçümümüz:
# TÜİK konut işçilik 2016–2026 Ocak payı medyanı 0,83).
SCENARIO_FILE = "tcmb_enflasyon_beklenti.csv"
SCENARIOS = ("alt", "orta", "ust")
JANUARY_SHARE = 0.83


@lru_cache
def _scenario_rates() -> dict:
    path = get_settings().index_dir / SCENARIO_FILE
    rates: dict[str, dict[int, float]] = {}
    if path.exists():
        for r in pd.read_csv(path, sep=";").itertuples():
            rates.setdefault(r.senaryo, {})[int(r.yil)] = float(r.tufe_yillik)
    return rates


def _annual(rates: dict[int, float], year: int) -> float:
    known = [y for y in rates if y <= year]
    return rates[max(known)] if known else rates[min(rates)]


@lru_cache
def _scenario_path(column: str, scenario: str, months: int = 48) -> dict[int, float]:
    """Endeksin son ayından sonraki ayların senaryo değerleri (ay indeksi → endeks)."""
    s = cost_index(column)
    rates = _scenario_rates()[scenario]
    last = month_index(s.index[-1])
    value = float(s.iloc[-1])
    out = {}
    labor = column == INDEX_COLUMNS["iscilik"]
    for m in range(last + 1, last + months + 1):
        year, month = m // 12, m % 12 + 1
        r = _annual(rates, year)
        if year == last // 12:  # içinde bulunulan yıl: Aralık hedefine kalan aylarla bağlan
            dec_prev = float(s[f"{year - 1}-12"])
            target = dec_prev * (1 + r)
            remaining = 12 - (last % 12 + 1)
            step = (target / float(s.iloc[-1])) ** (1 / remaining) if remaining else 1.0
        elif labor:
            step = (1 + r) ** (JANUARY_SHARE if month == 1 else (1 - JANUARY_SHARE) / 11)
        else:
            step = (1 + r) ** (1 / 12)
        value *= step
        out[m] = value
    return out


def scenario_index(month: str, column: str, scenario: str) -> float:
    s = cost_index(column)
    if scenario == "alt" or month in s.index or scenario not in _scenario_rates():
        return index_value(month, column=column)[0]
    return _scenario_path(column, scenario)[month_index(month)]


def scenario_ratio(base_month: str, target_month: str, shares: tuple[float, float], scenario: str) -> float:
    def ratio(key: str) -> float:
        c = INDEX_COLUMNS[key]
        return scenario_index(target_month, c, scenario) / scenario_index(base_month, c, scenario)

    labor, combined = shares
    return labor * ratio("iscilik") + combined * ratio("toplam") + (1 - labor - combined) * ratio("malzeme")


def check_price_month(month: str, horizon: int = MAX_HORIZON) -> None:
    """Fiyat ayı endeksin dışındaysa açık hata (500 değil)."""
    s = cost_index()
    if month_index(month) < month_index(s.index[0]):
        raise InputError(f"fiyat ayı {month}: TÜİK endeksi {s.index[0]} ayında başlıyor")
    if month_index(month) - month_index(s.index[-1]) > horizon:
        raise InputError(
            f"ay {month}: son TÜİK verisinden ({s.index[-1]}) en çok {horizon} ay ileri olabilir"
        )


def index_ratio(base_month: str, target_month: str, shares: tuple[float, float] | None = None) -> float:
    """Hedef ay / taban ay endeks oranı. shares = (işçilik payı, birleşik payı) verilirse malzeme ve işçilik kendi
    endeksleriyle, birleşik pay toplam endeksle taşınır; verilmezse toplam endeks."""

    def ratio(key: str) -> float:
        c = INDEX_COLUMNS[key]
        return index_value(target_month, column=c)[0] / index_value(base_month, column=c)[0]

    if not shares:
        return ratio("toplam")
    labor, combined = shares
    return labor * ratio("iscilik") + combined * ratio("toplam") + (1 - labor - combined) * ratio("malzeme")


def move_price(
    price: float, base_month: str | None, target_month: str, shares: tuple[float, float] | None = None
) -> float:
    """Fiyatı endeksle hedef aya taşır; kullanıcı fiyatında (taban ay yok) ya da aynı ayda değişmez."""
    if base_month is None or base_month == target_month:
        return price
    return price * index_ratio(base_month, target_month, shares)
