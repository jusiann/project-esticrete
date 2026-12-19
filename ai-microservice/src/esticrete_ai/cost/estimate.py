"""Maliyet: miktar × birim fiyat, ortak mekanik çakışma düşümü, maliyet merdiveni ve referans bandı.

Akış (`estimate`): girdi denetimi → miktarlar (`quantities.py`) → her aktif kalem için fiyat seçimi ve fiyat ayına taşıma
(`prices.py`) → çakışma düşümü → malzeme / işçilik ayrımı → aşamalar → merdiven → referans bandı (`band.py`).

Merdiven (`_ladder`): doğrudan yapım maliyeti (malzeme + işçilik + makine) → (kullanıcı piyasa katsayısı, varsayılan 1,0)
→ isteğe bağlı yapım dönemi fiyat artışı → genel gider + yüklenici kârı (varsayılan %25: tebliğdeki %15 + %10, teblig2026)
→ beklenmedik gider → isteğe bağlı idari giderler (`admin=True`: proje, ruhsat, yapı denetimi; `admin.py`) → KDV hariç
toplam → KDV (varsayılan %20) → KDV dahil toplam. Ana rakam KDV hariç toplamdır (tebliğ birim maliyetleriyle aynı kapsam).
Arsa, finansman, çevre düzenlemesi ve bina dışı altyapı kapsam dışıdır. Piyasa katsayısı resmî ÇŞB fiyat düzeyi ile firmanın
kendi düzeyi arasındaki farkı kullanıcının girmesi içindir. İsteğe bağlı piyasa kalibrasyonu (`market_calibration=True`,
market_v1, 16 internet yayınının m² ortancası) ondan önce uygulanır. Varsayılan kapalı. Tarihsel referans
bandı kalibrasyon katsayısıyla büyütülmez. Maliyet ulusaldır (il etkisi yok).

Para birimi: hesap TL'de (ÇŞB rayiçleri, TÜİK endeksi); her tutar fiyat ayının TCMB kuruyla USD'ye çevrilir (`usd`).

Aşamalar (`_phases`): Temel ve altyapı, Kaba yapı (karkas, duvar, çatı), İnce işler, Tesisat, Özellik. Hafriyat, grobeton ve
temel su yalıtımı tümüyle temeldir; beton, demir ve kalıbın temel payı radye hacminden gelir: taban alanı × radye kalınlığı,
kalınlık = 0,56 + 0,0355 × toplam kat (Türkel 2016'daki 65 binada kendi ölçümümüz). Demirin temel payı betonunkiyle aynı
alınır (ortalama donatı yoğunluğu varsayımı); kalıbın temel payı radye kenar kalıbıdır (çevre × kalınlık). Beton ve demirin
m² başına miktarı quantity_v2'den gelir (`training/train_quantity.py`, kat adedi + bodrum çevre perde yüzeyi, doğrusal regresyon).

Malzeme / işçilik: her kalemin orta tutarı `catalog/kalem_iscilik_payi.csv`'deki paya göre malzeme, işçilik ve birleşik
(kaynağı ayırmayan anahtar teslim fiyat) diye bölünür; pay fiyatın geldiği yola (ÇŞB poz paketi ya da sistem fiyatı) göre
seçilir (ÇŞB montaj bedeli, Türkel 2016 Çizelge 3.6 + TÜİK alt endeksleri, piyasa bileşenleri). Kesin kırılım `kirilim`;
birleşik tutar aynı gruptaki ayrılmış kalemlerin işçilik payıyla dağıtılınca `kirilim_tahmini`.

Referans bandı (cost_band_v6, `band.py`): süre modeliyle aynı 626 YapıRadar konut projesinde (2019–2021) referans / nokta
tahmin oranını projenin girdilerinden (alan, kat, blok, daire başına alan) tahmin eden Lasso (ortak çekirdek `loglinear.py`);
bant, modelin görmediği illerdeki artıkların %10 ve %90 dilimi (`training/train_cost_band.py`). Bant ana rakamı değiştirmez.
Dürüst sınır: bedel gerçekleşen maliyet değildir, çoğu "alan × birim bedel" kestirimidir; bant doğruluk kanıtı değil,
saçılma bilgisidir.
"""

import csv
import math
from functools import lru_cache

from esticrete_ai.cost.admin import admin_costs
from esticrete_ai.cost.band import ratio_band
from esticrete_ai.cost.catalog import Catalog, load_catalog
from esticrete_ai.cost.currency import SOURCE as RATE_SOURCE
from esticrete_ai.cost.currency import month_rate
from esticrete_ai.cost.market import factor_for
from esticrete_ai.cost.prices import (
    MAX_ESCALATION_HORIZON,
    MAX_HORIZON,
    SCENARIOS,
    PriceList,
    check_price_month,
    cost_index,
    csb_reference,
    default_price_list,
    month_index,
    month_name,
    move_price,
    price_policy,
    scale_factor,
    scenario_ratio,
    unit_price,
)
from esticrete_ai.cost.quantities import (
    InputError,
    compute_quantities,
    derive,
    raft_thickness,
    validate_project,
)
from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.settings import get_settings

BANDS = ("alt", "orta", "ust")
DEFAULT_PRICE_MONTH = "2026-10"
DEFAULT_OVERHEAD_PROFIT = (
    0.25  # tebliğdeki %15 genel gider + %10 yüklenici kârı (teblig2026); kalibrasyondaki ÷ 1,25 ile aynı
)
DEFAULT_VAT = (
    0.20  # genel KDV oranı (Adil kararı 2026-12-01: kaynak gösterilmez); ana rakam KDV hariç, KDV ayrı satır
)
FIRE_ITEMS = (
    "T09",
)  # T20 ortak mekanik zarfının içinde kalan yangın kalemi (T10 sprinkler ayrı: 2026-12-09)


def _money(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


def _price_items(rows, derived, quality, prices, price_month, own_prices, catalog) -> dict:
    """Aktif her kalemin birim fiyatını seçer, fiyat ayına taşır ve alt / orta / üst tutarı (satıra) yazar."""
    stops = int(round(derived["kat_adedi"]))
    direct = dict.fromkeys(BANDS, 0.0)
    for row in rows:
        row.update(birim_fiyat=None, fiyat_kaynagi=None, fiyat_sinifi=None, tutar=dict.fromkeys(BANDS),
                   fiyat_politikasi=None, csb_referans=None)  # fmt: skip
        found = unit_price(row["kalem_id"], prices, quality, own_prices, catalog) if row["aktif"] else None
        if not found:
            continue
        shares = _shares(row["kalem_id"], quality, found.get("yol"))
        price = move_price(found["fiyat"], found["baz_ay"], price_month, shares)
        if found.get("olcek"):
            price *= scale_factor(found["olcek"], stops)
        amount = {
            "alt": row["alt"] * price * found.get("alt_oran", 1.0),
            "orta": row["orta"] * price,
            "ust": row["ust"] * price * found.get("ust_oran", 1.0),
        }
        row.update(
            birim_fiyat=price,
            fiyat_kaynagi=found["kaynak"],
            fiyat_sinifi=found.get("sinif"),
            tutar=amount,
            fiyat_yolu=found.get("yol"),
            fiyat_politikasi=price_policy(row["kalem_id"], found.get("yol"), catalog, found.get("politika")),
        )
        ref = csb_reference(row["kalem_id"], prices, quality, catalog)
        if ref:
            ref_price = move_price(
                ref["fiyat"], ref["baz_ay"], price_month, _shares(row["kalem_id"], quality, "poz paketi")
            )
            if found.get("olcek"):
                ref_price *= scale_factor(found["olcek"], stops)
            row["csb_referans"] = {"fiyat": ref_price, "kapsam": ref["kapsam"], "pozlar": ref["pozlar"],
                                   "oran": ref_price / price if price else None,
                                   "kullanildi": found.get("yol") == "poz paketi"}  # fmt: skip
        for band in BANDS:
            direct[band] += amount[band]
    return direct


HEAT_METER_POZ = "25.250.4000"  # ÇŞB ısı ölçer (ısı sayacı, kalorimetre), birim + montaj


@lru_cache
def _boilers() -> tuple[tuple[int, str], ...]:
    """(kW, poz) ÇŞB çelik kaynaklı sıcak su kazanları, küçükten büyüğe (`catalog/kazan_kapasite.csv`)."""
    with open(get_settings().catalog_dir / "kazan_kapasite.csv", encoding="utf-8") as f:
        return tuple(sorted((int(r["kw"]), r["poz_no"]) for r in csv.DictReader(f, delimiter=";")))


def _central_heating(rows, derived, quality, prices, price_month, own_prices, direct, warnings) -> None:
    """Merkezi ısıtmada T01 = blok başına kazan (ÇŞB, gücü karşılayan en küçük poz) + daire başına ısı sayacı (ÇŞB).
    Kazan gücü = blok başına daire × kazan_kw_per_daire (varsayım, üst sınır). Kullanıcı T01 fiyatı verdiyse dokunulmaz."""
    row = next((r for r in rows if r["kalem_id"] == "T01" and r["aktif"]), None)
    if not row or derived["isitma_tipi"] != "merkezi" or (own_prices and "T01" in own_prices):
        return
    blocks, units = derived["blok"], derived["daire"]
    need = derived["dpb"] * derived["assumptions"]["kazan_kw_per_daire"]
    largest = _boilers()[-1][0]
    count = max(1, math.ceil(need / largest))  # kaskad: eşit güçte kazanlar
    kw, poz = next(b for b in _boilers() if b[0] >= need / count)
    shares = _shares("T01", quality, "poz paketi")

    def moved(key: str) -> dict:
        found = prices[(key, "")]
        return dict(found, fiyat=move_price(found["fiyat"], found["baz_ay"], price_month, shares))

    boiler, meter = moved(poz), moved(HEAT_METER_POZ)
    old = dict(row["tutar"])
    mid = blocks * count * boiler["fiyat"] + units * meter["fiyat"]
    unit_mid = mid / row["orta"]
    row["tutar"] = {"alt": mid * boiler["alt_oran"], "orta": mid, "ust": mid * boiler["ust_oran"]}
    row.update(birim_fiyat=unit_mid, fiyat_kaynagi=boiler["kaynak"], fiyat_sinifi=boiler["sinif"],
               fiyat_yolu="poz paketi", fiyat_politikasi="ÇŞB poz: merkezi kazan + ısı sayacı",
               csb_referans={"fiyat": unit_mid, "kapsam": "tam", "pozlar": [poz, HEAT_METER_POZ],
                             "oran": 1.0, "kullanildi": True},
               merkezi_isitma={"kazan_poz": poz, "kazan_kw": kw, "kazan_adet_blok": count, "gereken_kw_blok": need,
                               "kazan_birim": boiler["fiyat"], "sayac_poz": HEAT_METER_POZ, "sayac_birim": meter["fiyat"]})  # fmt: skip
    for band in BANDS:
        direct[band] += row["tutar"][band] - (old[band] or 0)
    warnings.append(
        f"merkezi ısıtma (T01): blok başına {count} × {kw} kW kazan (ÇŞB {poz}; gereken {need:.0f} kW, daire başına "
        f"{derived['assumptions']['kazan_kw_per_daire']:g} kW varsayımı) + daire başına ısı sayacı (ÇŞB {HEAT_METER_POZ})"
    )


def _remove_fire_overlap(rows: list[dict], direct: dict, warnings: list[str]) -> None:
    """T20 ortak mekanik zarfı yangın dolabı / tesisatını (T09) içerir; toplam = max(zarf, T09). T10 (sprinkler,
    4 ödenek sınıfı) düşülmez: Türkel 65 binada 51,5 m geçişinde mek_ortak farkı ≈ +12 TL/m² olduğundan birebir
    düşüm kulelerde T20'yi %93 siliyor ve kapalı otopark sprinkler'ını sıfırlıyordu. Her bant kendi içinde düşülür."""
    envelope = next((r for r in rows if r["kalem_id"] == "T20" and r["birim_fiyat"] is not None), None)
    if not envelope:
        return
    fire = [r for r in rows if r["kalem_id"] in FIRE_ITEMS and r["birim_fiyat"] is not None]
    cut = {b: min(envelope["tutar"][b], sum(r["tutar"][b] for r in fire)) for b in BANDS}
    if not any(v > 0 for v in cut.values()):
        return
    for band in BANDS:
        envelope["tutar"][band] -= cut[band]
        direct[band] -= cut[band]
    envelope["cakisma_dusumu_bant"] = cut
    warnings.append(
        f"ortak mekanik (T20) yangın kalemleriyle ({', '.join(r['kalem_id'] for r in fire)}) çakışan {_money(cut['orta'])} TL düşüldü"
    )


def _warnings(
    rows: list[dict], derived: dict, direct: dict, price_month: str, own_prices: dict | None
) -> list[str]:
    catalog_ids = {r["kalem_id"] for r in rows}
    warnings = [
        f"kullanıcı fiyatındaki bilinmeyen kalem kodu yok sayıldı: {k}"
        for k in sorted(set(own_prices or {}) - catalog_ids)
    ]
    missing = [r["kalem_id"] for r in rows if r["aktif"] and r["birim_fiyat"] is None]
    if missing:
        warnings.append(f"fiyatı olmayan {len(missing)} kalem toplama girmedi: {', '.join(missing)}")
    allowance = [
        r for r in rows if (r["fiyat_sinifi"] or "").startswith("4") and (r["tutar"]["orta"] or 0) > 0
    ]
    if allowance:
        share = 100 * sum(r["tutar"]["orta"] for r in allowance) / direct["orta"]
        warnings.append(
            f"{len(allowance)} kalem ödenekle toplamda (fiyatı doğrulanamadı; −%50 / +%100 bantlı; toplamdaki payı %{share:.0f}): "
            + ", ".join(r["kalem_id"] for r in allowance)
        )
    priced = {
        r["kalem_id"]
        for r in rows
        if r["aktif"] and r["birim_fiyat"] is not None and (r["tutar"]["orta"] or 0) > 0
    }
    if "O05" in priced:
        warnings.append("kapalı otopark (O05) ödenek fiyatıyla (yapı fiyatı düzeyinde) toplamda; otopark alanı kapalı alana da dahilse çift sayım olabilir")  # fmt: skip
    horizon = month_index(price_month) - month_index(cost_index().index[-1])
    if horizon > 0:
        warnings.append(f"fiyat {horizon} ay ileri projeksiyonla taşındı (son TÜİK verisinden sonra)")
    return warnings


SPLIT_FILE = "kalem_iscilik_payi.csv"
SPLIT_KEYS = ("malzeme", "iscilik", "birlesik")


@lru_cache
def load_split() -> dict:
    """(kalem, kalite, fiyat yolu) → (işçilik payı, birleşik payı, kaynak). Dosya yoksa boş: her şey birleşik sayılır."""
    path = get_settings().catalog_dir / SPLIT_FILE
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {
            (r["kalem_id"], r["kalite"], r["yol"]): (
                float(r["iscilik_payi"]),
                float(r["birlesik_payi"]),
                r["kaynak"],
            )
            for r in csv.DictReader(f, delimiter=";")
        }


def _shares(item_id: str, quality: str, path: str | None) -> tuple[float, float] | None:
    """Kalemin (işçilik, birleşik) payı; fiyatı malzeme ve işçilik endeksleriyle ayrı taşımak için."""
    s = load_split()
    found = s.get((item_id, quality, path)) or s.get((item_id, "", path))
    return found[:2] if found else None


def _escalation(price_month: str, construction: tuple[str, int], split: dict, warnings: list[str]) -> dict:
    """Yapım dönemi fiyat artışı: harcama yapım süresine düzgün yayılır (varsayım); her ayın endeksi fiyat ayına oranlanır,
    malzeme / işçilik / birleşik payları doğrudan maliyetin kırılımından. Katsayı = ayların ortalaması. Üç yol: orta (TCMB
    Enflasyon Raporu) merdivene girer, alt (TÜİK sönümlü) ve üst (Piyasa Katılımcıları Anketi) bant olarak döner."""
    start, months = construction
    first = month_index(start)
    last = first + max(1, int(months)) - 1
    check_price_month(month_name(last), MAX_ESCALATION_HORIZON)
    total = sum(split.values()) or 1.0
    shares = (split["iscilik"] / total, split["birlesik"] / total)
    factors = {}
    for sc in SCENARIOS:
        ratios = [scenario_ratio(price_month, month_name(m), shares, sc) for m in range(first, last + 1)]
        factors[sc] = float(sum(ratios) / len(ratios))
    horizon = last - month_index(cost_index().index[-1])
    if horizon > MAX_HORIZON:
        warnings.append(
            f"yapım dönemi {horizon} ay ileri; orta yol TCMB Enflasyon Raporu, bant alt TÜİK projeksiyonu – üst "
            "Piyasa Katılımcıları Anketi"
        )
    return {"baslangic": start, "bitis": month_name(last), "ay": last - first + 1, "katsayi": factors["orta"],
            "katsayi_alt": factors["alt"], "katsayi_ust": factors["ust"],
            "orta_ay": month_name((first + last) // 2), "iscilik_payi": float(shares[0]),
            "birlesik_payi": float(shares[1]),
            "kaynak": "orta: TCMB Enflasyon Raporu 2026-IV (tcmb2026er); üst: TCMB Piyasa Katılımcıları Anketi Kasım 2026 "
                      "(tcmb2026pka); alt: TÜİK İME sönümlü projeksiyon (tuik2026)"}  # fmt: skip


def _split_items(rows: list[dict], quality: str) -> dict:
    """Aktif ve fiyatlı her kalemin orta tutarını malzeme / işçilik / birleşik diye böler; toplamı döner."""
    shares = load_split()
    total = dict.fromkeys(SPLIT_KEYS, 0.0)
    for row in rows:
        amount = row["tutar"]["orta"]
        if amount is None:
            row.update(iscilik_payi=None, birlesik_payi=None, pay_kaynagi=None, kirilim=None)
            continue
        path = row.get("fiyat_yolu")
        labor, combined, source = (
            shares.get((row["kalem_id"], quality, path))
            or shares.get((row["kalem_id"], "", path))
            or (0.0, 1.0, "kullanıcı fiyatı" if path == "ozel" else "kırılım yok")
        )
        part = {
            "malzeme": amount * (1 - labor - combined),
            "iscilik": amount * labor,
            "birlesik": amount * combined,
        }
        row.update(iscilik_payi=labor, birlesik_payi=combined, pay_kaynagi=source, kirilim=part)
        for k in SPLIT_KEYS:
            total[k] += part[k]
    return total


def _group_totals(rows: list[dict]) -> dict:
    """Grup (Kaba yapı, İnce işler, Tesisat, Özellik) başına orta tutar ve malzeme / işçilik / birleşik."""
    groups: dict[str, dict] = {}
    for row in rows:
        if row.get("kirilim") is None:
            continue
        g = groups.setdefault(row["grup"], {"orta": 0.0, **dict.fromkeys(SPLIT_KEYS, 0.0)})
        g["orta"] += row["tutar"]["orta"]
        for k in SPLIT_KEYS:
            g[k] += row["kirilim"][k]
    return groups


@lru_cache
def load_band() -> LogLinearModel | None:
    """Bant modeli ürün paketinden (`products.latest`); paket ya da görev yoksa None."""
    from esticrete_ai import (
        products,
    )  # paket tamamlama modelini de yükler; maliyet modülü yalınken yüklenmesin

    path = products.latest(get_settings().models_dir)
    return products.load_band(path) if path else None


def _with_admin(band: dict | None, extra: float) -> dict | None:
    """Bant yapım maliyeti içindir; idari giderler (resmî formüllü, sabit) iki uca da eklenir."""
    if band and extra:
        band = {**band, "toplam": {k: v + extra for k, v in band["toplam"].items()}}
    return band


def band_for(direct_mid: float, project: dict, factor: float = 1.0) -> dict | None:
    """Nokta tahmine bu projenin referans bandını uygular (doğrudan ve ek katmanlı toplam). Bant dosyası yoksa None.

    project: motor girdisi (kapali_alan_m2, kat_sayisi, daire_sayisi, blok_sayisi)."""
    model = load_band()
    if model is None:
        return None
    low, mid, high = ratio_band(model, project["kapali_alan_m2"], project["kat_sayisi"], project["daire_sayisi"],
                                project.get("blok_sayisi") or 1)  # fmt: skip
    meta = model.metadata
    return {
        "dogrudan": {"alt": direct_mid * low, "ust": direct_mid * high},
        "toplam": {"alt": direct_mid * low * factor, "ust": direct_mid * high * factor},
        "oran": {"q10": low, "q50": mid, "q90": high},
        "kapsama_gorulmemis_il": meta["validation"]["coverage"],
        "n_proje": meta["n_train"],
        "surum": meta["version"],
        "yontem": meta["method"],
    }


PHASES = ("Temel ve altyapı", "Kaba yapı", "İnce işler", "Tesisat", "Özellik")
FOUNDATION_ITEMS = ("G02", "K05", "K06")  # hafriyat, grobeton, temel ve bodrum su yalıtımı
GROUP_PHASE = {
    "Kaba yapı": "Kaba yapı",
    "İnce işler": "İnce işler",
    "Tesisat": "Tesisat",
    "Özellik": "Özellik",
}


def _foundation_shares(rows: list[dict], derived: dict) -> dict[str, float]:
    """K01, K02, G01'in temel payı (0–1). Katalogda radye parametresi yoksa boş (her şey kaba yapıda kalır)."""
    t = raft_thickness(derived["kat_adedi"], derived["assumptions"])
    if t is None:
        return {}
    qty = {r["kalem_id"]: r["orta"] for r in rows if r["aktif"]}
    shares = {}
    if qty.get("K01"):
        shares["K01"] = min(1.0, derived["taban"] * t / qty["K01"])
        shares["K02"] = shares["K01"]
    if qty.get("G01"):
        shares["G01"] = min(1.0, derived["cevre"] * t / qty["G01"])
    return shares


def _estimated_split(rows: list[dict], groups: dict) -> dict:
    """Birleşik tutarı aynı grubun ayrılmış kalemlerindeki işçilik oranıyla dağıtır; satıra `kirilim_tahmini` yazar."""
    ratio = {
        g: float(v["iscilik"] / (v["malzeme"] + v["iscilik"]) if v["malzeme"] + v["iscilik"] > 0 else 0.0)
        for g, v in groups.items()
    }
    total = {"malzeme": 0.0, "iscilik": 0.0}
    for row in rows:
        part = row.get("kirilim")
        if part is None:
            row["kirilim_tahmini"] = None
            continue
        r = ratio.get(row["grup"], 0.0)
        est = {
            "malzeme": part["malzeme"] + part["birlesik"] * (1 - r),
            "iscilik": part["iscilik"] + part["birlesik"] * r,
        }
        row["kirilim_tahmini"] = est
        for k in total:
            total[k] += est[k]
    return {**total, "gruba_gore_iscilik_orani": ratio}


def _phases(rows: list[dict], derived: dict) -> dict:
    """Aşama toplamları (orta tutar) ve kesin / tahmini kırılım; satıra `asama` (ana aşama) ve `asama_paylari` yazar."""
    shares = _foundation_shares(rows, derived)
    keys = ("orta", "malzeme", "iscilik", "birlesik", "malzeme_tahmini", "iscilik_tahmini")
    out = {p: dict.fromkeys(keys, 0.0) for p in PHASES}
    for row in rows:
        own = GROUP_PHASE.get(row["grup"], "Kaba yapı")
        if row["kalem_id"] in FOUNDATION_ITEMS:
            split = {"Temel ve altyapı": 1.0}
        elif row["kalem_id"] in shares:
            t = shares[row["kalem_id"]]
            split = {"Temel ve altyapı": t, own: 1 - t}
        else:
            split = {own: 1.0}
        row["asama"] = max(split, key=split.get)
        row["asama_paylari"] = split
        if row.get("kirilim") is None:
            continue
        values = {"orta": row["tutar"]["orta"], **row["kirilim"],
                  "malzeme_tahmini": row["kirilim_tahmini"]["malzeme"], "iscilik_tahmini": row["kirilim_tahmini"]["iscilik"]}  # fmt: skip
        for phase, w in split.items():
            for k in keys:
                out[phase][k] += values[k] * w
    return out


def _ladder(
    direct: float,
    area: float,
    market: float,
    overhead: float,
    contingency: float,
    vat: float,
    escalation: float = 1.0,
    admin: float = 0.0,
    calibration: float = 1.0,
) -> list[dict]:
    """Maliyet merdiveni (orta tutar): her basamak bir öncekinin üstüne eklenen katman ve birikimli toplam."""
    steps, running = [], 0.0

    def add(key: str, label: str, amount: float, rate: float | None = None) -> None:
        nonlocal running
        running += amount
        steps.append({"anahtar": key, "ad": label, "oran": rate, "ek_tl": amount, "toplam_tl": running,
                      "toplam_tl_m2": running / area})  # fmt: skip

    add("dogrudan", "Doğrudan yapım (malzeme + işçilik + makine)", direct)
    if calibration != 1.0:
        add(
            "piyasa_kalibrasyonu",
            "Piyasa kalibrasyonu (kaliteye göre)",
            direct * (calibration - 1),
            calibration,
        )
    if market != 1.0:
        add("piyasa", "Kullanıcı piyasa katsayısı", direct * calibration * (market - 1), market)
    if escalation != 1.0:
        add(
            "yapim_donemi",
            "Yapım dönemi fiyat artışı (TCMB beklentisi)",
            running * (escalation - 1),
            escalation,
        )
    add("genel_gider_kar", "Genel gider + yüklenici kârı", running * overhead, overhead)
    if contingency:
        add("beklenmedik", "Beklenmedik gider", running * contingency, contingency)
    if admin:
        add("idari", "Proje, ruhsat ve yapı denetim", admin)
    if vat:
        add("kdv", "KDV", running * vat, vat)
    return steps


def _usd(
    direct: dict, total: dict, vat: float, ladder: list[dict], rows: list[dict], area: float, rate
) -> dict:
    """TL tutarların fiyat ayının TCMB kuruyla USD karşılığı (kalem tutarları satıra `tutar_usd` olarak yazılır)."""
    k = rate.value
    for row in rows:
        mid = row["tutar"]["orta"] if row.get("tutar") else None
        row["tutar_usd"] = None if mid is None else mid / k
    return {
        "kur": k, "kur_tarihi": rate.date, "kur_kaynagi": RATE_SOURCE,
        "dogrudan": {b: v / k for b, v in direct.items()},
        "toplam": {b: v / k for b, v in total.items()},
        "kdv_dahil": {b: v * (1 + vat) / k for b, v in total.items()},
        "usd_m2": total["orta"] / area / k,
        "dogrudan_usd_m2": direct["orta"] / area / k,
        "merdiven": [{**s, "ek_usd": s["ek_tl"] / k, "toplam_usd": s["toplam_tl"] / k,
                      "toplam_usd_m2": s["toplam_tl_m2"] / k} for s in ladder],
    }  # fmt: skip


def estimate(
    project: dict,
    prices: PriceList | None = None,
    price_month: str = DEFAULT_PRICE_MONTH,
    own_prices: dict | None = None,
    overhead_profit: float = DEFAULT_OVERHEAD_PROFIT,
    contingency: float = 0.0,
    catalog: Catalog | None = None,
    reference_band: bool = True,
    vat: float = DEFAULT_VAT,
    market_factor: float = 1.0,
    construction: tuple[str, int] | None = None,
    admin: bool = False,
    municipal_tl_m2: float | None = None,
    project_rate: float | None = None,
    project_fee_tl: float | None = None,
    municipal_fee_tl: float | None = None,
    market_calibration: bool | str = False,
) -> dict:
    catalog = catalog or load_catalog()
    project, warnings = validate_project(project)
    check_price_month(price_month)
    prices = prices if prices is not None else default_price_list()[0]
    derived = derive(project, catalog)

    rows = compute_quantities(project, catalog)
    direct = _price_items(rows, derived, project["kalite"], prices, price_month, own_prices, catalog)
    _central_heating(rows, derived, project["kalite"], prices, price_month, own_prices, direct, warnings)
    _remove_fire_overlap(rows, direct, warnings)
    warnings += _warnings(rows, derived, direct, price_month, own_prices)
    split = _split_items(rows, project["kalite"])
    groups = _group_totals(rows)
    estimated = _estimated_split(rows, groups)
    phases = _phases(rows, derived)

    escalation = _escalation(price_month, construction, split, warnings) if construction else None
    esc = escalation["katsayi"] if escalation else 1.0
    area = float(project["kapali_alan_m2"])
    idari = admin_costs(area, float(project["kat_sayisi"]), construction[1] if construction else None, catalog,
                        municipal_tl_m2, project_rate, project_fee_tl, municipal_fee_tl) if admin else None  # fmt: skip
    extra = idari["toplam"] if idari else 0.0
    if market_calibration not in (False, True, "v1"):
        raise InputError("market_calibration: False, True veya v1")
    band_factor = market_factor * esc * (1 + overhead_profit) * (1 + contingency)
    calibration = factor_for(project["kalite"]) if market_calibration else None
    if market_calibration and calibration is None:
        warnings.append(
            "piyasa kalibrasyonu istendi ama market_v1 dosyası yok; resmî ÇŞB fiyat düzeyi kullanıldı"
        )
    cal = calibration["katsayi"] if calibration else 1.0
    factor = cal * band_factor
    build_total = {b: v * factor for b, v in direct.items()}
    total = {b: v + extra for b, v in build_total.items()}
    if calibration:
        calibration["proje_tl_m2_brut"] = total["orta"] / area  # KDV hariç, idari dahil
        calibration["proje_tl_m2_net"] = calibration["proje_tl_m2_brut"] * (
            calibration.get("brut_net") or 1.0
        )
        if calibration.get("bant_katsayi"):  # piyasa bandı: yayınların %25–%75 dilimi, nokta tahmini üzerinde
            lo, hi = calibration["bant_katsayi"]
            calibration["bant_tl"] = [direct["orta"] * k * band_factor + extra for k in (lo, hi)]
        warnings.append(
            f"piyasa kalibrasyonu ({calibration['surum']}) uygulandı: {project['kalite']} × {cal:.3f}, hedef "
            f"{calibration['hedef_tl_m2']:,.0f} TL/m² KDV dahil ({calibration['kaynak']}); referans bandı kalibre "
            "edilmemiş motor düzeyindedir"
        )
    if market_factor != 1.0:
        warnings.append(
            f"kullanıcı piyasa katsayısı {market_factor:g} uygulandı (resmî ÇŞB fiyat düzeyinin üstüne / altına)"
        )
    ladder = _ladder(direct["orta"], area, market_factor, overhead_profit, contingency, vat, esc, extra, cal)
    rate = month_rate(price_month)
    if rate.stale:
        warnings.append(f"{price_month} için TCMB kuru yok; {rate.date} bülteni kullanıldı")
    active = [r for r in rows if r["aktif"]]
    allowance = [r for r in active if (r["fiyat_sinifi"] or "").startswith("4")]
    priced = [r for r in active if r["birim_fiyat"] is not None]
    return {
        "kalemler": rows,
        "maliyet": {
            "dogrudan": direct,
            "toplam": total,
            "tl_m2": total["orta"] / area,
            "dogrudan_tl_m2": direct["orta"] / area,
            "kdv_dahil": {b: v * (1 + vat) for b, v in total.items()},
            "merdiven": ladder,
            "turk_bandi": _with_admin(band_for(direct["orta"], project, band_factor), extra)
            if reference_band
            else None,
            "yapim_toplam": build_total,
            "idari": idari,
            "kapsam_orani": (len(priced) - len(allowance)) / len(active) if active else 0.0,
            "odenek_orani": len(allowance) / len(active) if active else 0.0,
            "fiyat_ayi": price_month,
            "yapim_donemi": escalation,
            "piyasa": calibration,
            "kirilim": split,
            "kirilim_tahmini": estimated,
            "gruplar": groups,
            "asamalar": phases,
            "kapsam": "KDV hariç yapım maliyeti: doğrudan (malzeme + işçilik + makine) + genel gider ve yüklenici kârı"
            + (" + piyasa kalibrasyonu" if calibration else "")
            + (" + yapım dönemi fiyat artışı" if escalation else "")
            + (" + proje, ruhsat ve yapı denetim" if idari else "")
            + (" + beklenmedik gider" if contingency else "")
            + "; arsa, "
            + ("" if idari else "proje / ruhsat / harç, ")
            + "finansman, çevre düzenlemesi ve bina dışı altyapı hariç (tebliğ kapsamı)",
            "usd": _usd(direct, total, vat, ladder, rows, area, rate),
        },
        "uyarilar": warnings,
    }
