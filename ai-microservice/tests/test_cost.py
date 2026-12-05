import itertools
import sys
from pathlib import Path

import pytest

from esticrete_ai.cost.formula import FormulaError, compile_expression
from esticrete_ai.settings import get_settings

LEGACY = Path(__file__).resolve().parents[2] / "documents" / "ml" / "core"
has_catalog = (get_settings().catalog_dir / "kalem_liste.csv").exists()
needs_catalog = pytest.mark.skipif(not has_catalog, reason="katalog yerel veride (repo dışı)")
PROJECT = {
    "il": "Ankara", "kapali_alan_m2": 5600, "daire_sayisi": 40, "blok_sayisi": 2, "kat_sayisi": 7, "bodrum_kat": 1,
    "arsa_m2": 3000, "ozellikler": ["Sosyal tesis", "Güvenlik", "Doğalgaz", "Peyzaj"],
}  # fmt: skip


def test_formula_evaluator_allows_catalog_syntax():
    f = compile_expression(
        "A * (x + 0.5 * (k - 4 if k > 4 else 0)) + ceil(max(1, 2.2)) + ('Havuz' in ozellik)"
    )
    assert f({"A": 10, "x": 1, "k": 6, "ozellik": {"Havuz"}}) == 10 * 2 + 3 + 1


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('x')",
        "().__class__",
        "open('a')",
        "[x for x in y]",
        "lambda: 1",
        "a[0]",
        "eval('1')",
    ],
)
def test_formula_evaluator_rejects_unsafe(source):
    with pytest.raises(FormulaError):
        compile_expression(source)


@needs_catalog
def test_validation_errors_and_warnings():
    from esticrete_ai.cost.quantities import InputError, validate_project

    with pytest.raises(InputError, match="daire_sayisi zorunlu"):
        validate_project({"kapali_alan_m2": 5000, "kat_sayisi": 5, "daire_sayisi": None})
    with pytest.raises(InputError, match="kalite"):
        validate_project({"kapali_alan_m2": 5000, "kat_sayisi": 5, "daire_sayisi": 40, "kalite": "süper"})
    clean, warnings = validate_project(
        {
            "kapali_alan_m2": 5000,
            "kat_sayisi": 5,
            "daire_sayisi": 4000,
            "blok_sayisi": float("nan"),
            "kalite": "LÜKS",
        }
    )
    assert clean["kalite"] == "lüks" and "blok_sayisi" not in clean
    assert any("daire başına" in w for w in warnings)


@needs_catalog
def test_invariants_over_grid():
    from esticrete_ai.cost.estimate import estimate

    for floors, units, blocks, basement in itertools.product((2, 6, 12, 30), (10, 80), (1, 3), (0, 2)):
        project = dict(
            PROJECT,
            kat_sayisi=floors,
            daire_sayisi=units,
            blok_sayisi=blocks,
            bodrum_kat=basement,
            kapali_alan_m2=units * 125,
        )
        totals = []
        for quality in ("ekonomik", "standart", "lüks"):
            result = estimate(dict(project, kalite=quality))
            items = {item["kalem_id"]: item for item in result["kalemler"]}
            for item in result["kalemler"]:
                assert 0 <= item["alt"] <= item["orta"] <= item["ust"]
                if item["tutar"]["orta"] is not None and "cakisma_dusumu_bant" not in item:
                    assert 0 <= item["tutar"]["alt"] <= item["tutar"]["orta"] <= item["tutar"]["ust"]
            t20 = items["T20"]
            if "cakisma_dusumu_bant" in t20:  # her bantta ayrı: T20 + T09 + T10 = max(zarf, T09 + T10)
                fire = [items[k] for k in ("T09", "T10") if items[k]["tutar"]["orta"] is not None]
                combined = {}
                for b in ("alt", "orta", "ust"):
                    raw = t20["tutar"][b] + t20["cakisma_dusumu_bant"][b]
                    fire_b = sum(f["tutar"][b] for f in fire)
                    combined[b] = t20["tutar"][b] + fire_b
                    assert combined[b] == pytest.approx(max(raw, fire_b))
                assert combined["alt"] <= combined["orta"] <= combined["ust"]
            totals.append(result["maliyet"]["dogrudan"]["orta"])
        assert totals[0] <= totals[1] <= totals[2]


@needs_catalog
@pytest.mark.skipif(not LEGACY.exists(), reason="fizibilite çekirdeği yok")
def test_matches_legacy_engine():
    from esticrete_ai.cost.estimate import estimate

    sys.path.insert(0, str(LEGACY))
    import fiyat
    import maliyet
    import motor

    prices, _ = fiyat.varsayilan_liste()
    for quality in ("ekonomik", "standart", "lüks"):
        p = dict(PROJECT, kalite=quality)
        old = maliyet.hesapla(motor.hesapla(p), p, prices, "2026-10")
        new = estimate(
            dict(p, parametre_override={"sap_orani": 0.72}, kalip_sistemi="tunel"),
            price_month="2026-10",
            reference_band=False,
        )  # fizibilite katsayısı; fizibilite kalıbı her yapıda tünel kalıp sayıyordu
        # yalnız orta: alt / üst bantta fizibilitenin T20 çakışma hatası 2026-11-18'de düzeltildi
        # T04 ve T11: eski motor eksik kapsamlı ÇŞB paketini ödenekten önce seçiyordu; üç katmanlı yeni sırada
        # (24 Kasım 2026) bu iki kalem fiyat modeline düşer, bilerek farklıdır
        # G01: 30 Kasım 2026'dan beri ÇŞB pozu klasik (plywood) kalıp; miktar tünel seçiminde aynı, fiyat bilerek farklı
        changed = {"T04", "T11", "G01"}
        # 2 Aralık 2026: ölçüme dayalı katsayılar (iç sıva, tavan, pencere, seramik / parke / iç kapı planlardan, tünelde
        # kâgir duvar Türkel'den, kazı derinliği radyeden); bu kalemlerin miktarı fizibiliteden bilerek farklı
        remeasured = {"G06", "I10a", "K03b", "K04", "I09", "I01", "I02", "I03", "G02"}
        # 3 Aralık 2026: dış duvar / sıva / boyada pencere boşluğu düşülür, karkas iç duvar planlardan, çatıya saçak
        # (PAİY 42/1), korkuluk basamak kuralından (PAİY 31/2), klima oda sayısından
        remeasured |= {"K03a", "G05", "I10b", "G03", "I13", "T17"}
        # 5 Aralık 2026: ödenek yerine ÇŞB paketi (mermer denizlik), sentetik veriyle beton / demir eğimi
        remeasured |= {"I19", "K01", "K02"}
        changed = changed | remeasured
        # 3 Aralık 2026: merkezi ısıtmada T01 kazan + ısı sayacı ÇŞB pozlarıyla; I11 bina giriş kapısına ödenek fiyatı
        changed |= {"T01", "I11"}

        def amount(row: dict) -> float:
            return (row.get("tutar") or {}).get("orta") or 0.0

        kept = [(a, b) for a, b in zip(old["kalemler"], new["kalemler"], strict=True) if a["kalem_id"] not in remeasured]
        assert [b["orta"] for a, b in kept] == pytest.approx([a["orta"] for a, b in kept], rel=1e-12)  # miktarlar aynı
        same = [
            (a, b)
            for a, b in zip(old["kalemler"], new["kalemler"], strict=True)
            if a["kalem_id"] not in changed
        ]
        # 2 Aralık 2026: fiyat malzeme ve işçilik endeksleriyle ayrı taşınıyor (eski motor toplam endeksi kullanıyordu);
        # taban ayı fiyat ayından farklı kalemlerde (tez katmanı, 2026-01) fark %1'in altında, bilerek farklı
        # 5 Aralık 2026: TÜİK 2026-08 ve 2026-09 eklendi; tez katmanı Ekim'e artık gerçek Eylül'den taşınıyor (eski motor
        # Temmuz'dan öngörüyordu), fark ≈ %1,3
        assert [amount(b) for a, b in same] == pytest.approx([amount(a) for a, b in same], rel=1.5e-2)

        def total(e: dict, changed: set = changed) -> float:
            return e["maliyet"]["dogrudan"]["orta"] - sum(
                amount(k) for k in e["kalemler"] if k["kalem_id"] in changed
            )

        assert total(new) == pytest.approx(total(old), rel=1e-2)


@needs_catalog
def test_formwork_system_and_labor_split():
    from esticrete_ai.cost.estimate import estimate

    classic = estimate(PROJECT, reference_band=False)
    tunnel = estimate(dict(PROJECT, kalip_sistemi="tunel"), reference_band=False)
    g01 = lambda e: next(k for k in e["kalemler"] if k["kalem_id"] == "G01")  # noqa: E731
    assert g01(classic)["orta"] == pytest.approx(5600 * 2.08)  # Türkmen vd. 2006, klasik karkas
    assert g01(tunnel)["orta"] == pytest.approx(5600 * 2.546)  # Türkel 2016, tünel kalıp
    m = classic["maliyet"]
    assert sum(m["kirilim"].values()) == pytest.approx(m["dogrudan"]["orta"])
    assert sum(g["orta"] for g in m["gruplar"].values()) == pytest.approx(m["dogrudan"]["orta"])
    for k in classic["kalemler"]:
        if k.get("kirilim"):
            assert 0 <= k["iscilik_payi"] <= 1 and 0 <= k["birlesik_payi"] <= 1 - k["iscilik_payi"]
    assert g01(classic)["pay_kaynagi"] == "turkel2016 + tuik2026" and g01(classic)["iscilik_payi"] > 0.8


@needs_catalog
def test_explain_shows_formula_and_variables():
    from esticrete_ai.cost.quantities import explain

    sap = explain(PROJECT, "I16")
    assert sap["degiskenler"]["sap_orani"] == 0.825  # Türkel 2016 medyanı
    e = explain(PROJECT, "K01")
    assert (
        e["formul"].startswith("A *") and e["degiskenler"]["A"] == 5600 and e["degiskenler"]["kat_adedi"] == 8
    )
    assert e["miktar"]["orta"] == pytest.approx(5600 * (0.3116 + 0.00264 * 4))


def test_reference_band_scales_point_estimate(tmp_path, monkeypatch):
    """v4: oran Lasso'dan (burada sabit 0,9), bant = oran × artık dilimleri; projeye göre değişir."""
    import math

    from esticrete_ai.cost import estimate as bands
    from esticrete_ai.cost.band import BAND_FILE, FEATURES
    from esticrete_ai.loglinear import LogLinearModel

    n = len(FEATURES)
    LogLinearModel(features=FEATURES, fill_values=(0.0,) * n, means=(0.0,) * n, scales=(1.0,) * n,
                   coefficients=(0.0, 0.0, 0.0, 0.1), intercept=math.log(0.9) - 0.1 * math.log(100),
                   residual_quantiles={"0.5": (-0.1, 0.1), "0.8": (-0.3, 0.3)},
                   metadata={"version": "t", "method": "test", "n_train": 10, "validation": {"coverage": 0.8}},
                   ).save(tmp_path / BAND_FILE)  # fmt: skip
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    bands.load_band.cache_clear()
    try:
        project = {"kapali_alan_m2": 10000, "kat_sayisi": 10, "daire_sayisi": 100, "blok_sayisi": 1}  # 100 m²/daire
        band = bands.band_for(100.0, project, factor=1.25)
        assert band["oran"]["q50"] == pytest.approx(0.9)
        assert band["dogrudan"]["alt"] == pytest.approx(90 * math.exp(-0.3))
        assert band["toplam"]["ust"] == pytest.approx(90 * math.exp(0.3) * 1.25)
        big = bands.band_for(100.0, dict(project, daire_sayisi=50))  # 200 m²/daire: oran yükselir
        assert big["oran"]["q50"] > band["oran"]["q50"]
    finally:
        bands.load_band.cache_clear()


@needs_catalog
def test_cost_ladder_and_usd():
    """Merdiven: doğrudan × 1,25 (tebliğdeki genel gider + kâr) = KDV hariç toplam; KDV ve piyasa katsayısı isteğe bağlı.
    USD tutarları fiyat ayının TCMB kuruyla TL'den çevrilir; kalem USD'leri doğrudan USD'ye toplanır."""
    from esticrete_ai.cost.currency import month_rate
    from esticrete_ai.cost.estimate import estimate

    m = estimate(PROJECT)["maliyet"]
    direct = m["dogrudan"]["orta"]
    assert m["toplam"]["orta"] == pytest.approx(direct * 1.25)
    assert [s["anahtar"] for s in m["merdiven"]] == ["dogrudan", "genel_gider_kar", "kdv"]
    assert m["merdiven"][1]["toplam_tl"] == pytest.approx(m["toplam"]["orta"])  # ana rakam KDV hariç
    assert m["kdv_dahil"]["orta"] == pytest.approx(m["toplam"]["orta"] * 1.2)
    assert [s["anahtar"] for s in estimate(PROJECT, vat=0)["maliyet"]["merdiven"]] == ["dogrudan", "genel_gider_kar"]

    rate = month_rate("2026-10").value
    usd = m["usd"]
    assert usd["kur"] == rate and usd["toplam"]["orta"] == pytest.approx(m["toplam"]["orta"] / rate)
    assert usd["usd_m2"] == pytest.approx(m["tl_m2"] / rate)

    full = estimate(PROJECT, vat=0.2, market_factor=1.5)
    f = full["maliyet"]
    assert [s["anahtar"] for s in f["merdiven"]] == ["dogrudan", "piyasa", "genel_gider_kar", "kdv"]
    assert f["merdiven"][-1]["toplam_tl"] == pytest.approx(direct * 1.5 * 1.25 * 1.2)
    assert f["kdv_dahil"]["orta"] == pytest.approx(f["merdiven"][-1]["toplam_tl"])
    assert any("piyasa katsayısı" in w for w in full["uyarilar"])
    item_usd = sum(r["tutar_usd"] or 0 for r in full["kalemler"])
    assert item_usd == pytest.approx(f["usd"]["dogrudan"]["orta"])


@needs_catalog
def test_cost_phases_and_estimated_split():
    """Aşamalar doğrudan maliyeti eksiksiz böler; temel payı var ve beton / demir / kalıp temel ile kaba arasında bölünür.
    Tahmini kırılım birleşiği dağıtır: malzeme + işçilik = doğrudan."""
    from esticrete_ai.cost.estimate import PHASES, estimate, raft_thickness

    result = estimate(PROJECT)
    m = result["maliyet"]
    direct = m["dogrudan"]["orta"]
    phases = m["asamalar"]
    assert list(phases) == list(PHASES)
    assert sum(v["orta"] for v in phases.values()) == pytest.approx(direct)
    assert 0.02 < phases["Temel ve altyapı"]["orta"] / direct < 0.20
    k01 = next(r for r in result["kalemler"] if r["kalem_id"] == "K01")
    assert set(k01["asama_paylari"]) == {"Temel ve altyapı", "Kaba yapı"} and k01["asama"] == "Kaba yapı"
    est = m["kirilim_tahmini"]
    assert est["malzeme"] + est["iscilik"] == pytest.approx(direct)
    assert 0.2 < est["iscilik"] / direct < 0.6
    assert raft_thickness(11, {"temel_kalinlik_sabit_m": 0.56, "temel_kalinlik_kat_egimi_m": 0.0355}) == pytest.approx(0.9505)


@needs_catalog
def test_remeasured_coefficients_match_turkel():
    """Türkel 2016'daki 65 tünel kalıp binada iç sıva, iç boya ve kâgir duvar miktarı ölçülenle medyanda örtüşür."""
    import numpy as np
    import pandas as pd

    from esticrete_ai.cost.quantities import compute_quantities

    d = pd.read_csv(get_settings().raw_dir / "literature" / "turkel2016_binalar.csv", sep=";")
    ratios = {"siva": [], "duvar": []}
    for r in d.itertuples():
        q = {x["kalem_id"]: x["orta"] for x in compute_quantities({
            "kapali_alan_m2": r.alan_m2, "kat_sayisi": int(r.kat_toplam - r.bodrum), "bodrum_kat": int(r.bodrum),
            "daire_sayisi": int(r.daire), "kalip_sistemi": "tunel"})}  # fmt: skip
        ratios["siva"].append(q["G06"] / (r.m_duvar_alci_m2 + r.m_duvar_kara_m2 + r.m_tavan_alci_m2))
        ratios["duvar"].append((q["K03a"] + q["K03b"]) / r.m_duvar_m2)
    for k, v in ratios.items():
        assert 0.95 < float(np.median(v)) < 1.05, k


@needs_catalog
def test_component_indexing_and_escalation():
    """Fiyat malzeme / işçilik endeksleriyle ayrı taşınır; yapım dönemi katmanı merdivene girer ve sönümlü projeksiyonla
    makul aralıkta kalır."""
    from esticrete_ai.cost.estimate import estimate
    from esticrete_ai.cost.prices import index_ratio, index_value
    from esticrete_ai.cost.quantities import InputError

    labor = index_ratio("2025-06", "2026-06", (1.0, 0.0))
    material = index_ratio("2025-06", "2026-06", (0.0, 0.0))
    mixed = index_ratio("2025-06", "2026-06", (0.5, 0.0))
    assert mixed == pytest.approx((labor + material) / 2)
    # işçilik basamaklı: projeksiyonda Ocak sıçraması Aralık → Ocak arasında
    dec, jan = index_value("2026-12", column="konut_iscilik")[0], index_value("2027-01", column="konut_iscilik")[0]
    nov = index_value("2026-11", column="konut_iscilik")[0]
    assert jan / dec - 1 > 5 * (dec / nov - 1)

    base = estimate(PROJECT, price_month="2026-10", reference_band=False)
    esc = estimate(PROJECT, price_month="2026-10", reference_band=False, construction=("2027-01", 24))
    e = esc["maliyet"]["yapim_donemi"]
    assert e["bitis"] == "2028-12" and 1.05 < e["katsayi"] < 1.6
    assert esc["maliyet"]["toplam"]["orta"] == pytest.approx(base["maliyet"]["toplam"]["orta"] * e["katsayi"])
    assert [s["anahtar"] for s in esc["maliyet"]["merdiven"]][:3] == ["dogrudan", "yapim_donemi", "genel_gider_kar"]
    assert e["katsayi_alt"] < e["katsayi"] < e["katsayi_ust"]
    with pytest.raises(InputError):
        estimate(PROJECT, price_month="2026-10", construction=("2028-01", 60))


@needs_catalog
def test_central_heating_priced_with_boiler_and_meters():
    from esticrete_ai.cost.estimate import estimate

    big = estimate(dict(PROJECT, kapali_alan_m2=10500, kat_sayisi=10, daire_sayisi=80, blok_sayisi=2, kalite="standart"))
    t01 = next(r for r in big["kalemler"] if r["kalem_id"] == "T01")
    heat = t01["merkezi_isitma"]
    assert heat["kazan_kw"] >= heat["gereken_kw_blok"] / heat["kazan_adet_blok"]
    expected = 2 * heat["kazan_adet_blok"] * heat["kazan_birim"] + 80 * heat["sayac_birim"]
    assert t01["tutar"]["orta"] == pytest.approx(expected)
    small = estimate(dict(PROJECT, kapali_alan_m2=1500, kat_sayisi=5, daire_sayisi=10, blok_sayisi=1, kalite="standart"))
    assert "merkezi_isitma" not in next(r for r in small["kalemler"] if r["kalem_id"] == "T01")  # kombi


@needs_catalog
def test_closed_parking_counts_inside_gross_area():
    """Kapalı otopark kapalı alanın içinde (bodrumda): ayrı yapı maliyeti yok, alan yalnız sprinkler eşiğine girer."""
    from esticrete_ai.cost.estimate import estimate

    base = {"kapali_alan_m2": 10500, "kat_sayisi": 10, "daire_sayisi": 80, "blok_sayisi": 2, "bodrum_kat": 1}
    plain = estimate(base, reference_band=False)
    park = estimate(dict(base, ozellikler=["Kapalı Otopark"]), reference_band=False)
    row = lambda e, i: next(k for k in e["kalemler"] if k["kalem_id"] == i)  # noqa: E731
    assert not row(park, "O05")["aktif"]
    assert row(park, "T10")["aktif"] and row(park, "T10")["orta"] == pytest.approx(10500 / 11)  # taban × 1 bodrum
    assert park["maliyet"]["dogrudan"]["orta"] < plain["maliyet"]["dogrudan"]["orta"] * 1.05
    no_basement = estimate(dict(base, bodrum_kat=0, ozellikler=["Kapalı Otopark"]), reference_band=False)
    assert any("bodrum kat yok" in w for w in no_basement["uyarilar"])


def test_catalog_matches_quantity_model():
    """Katalogdaki beton / demir katsayıları quantity_v1 eğitiminin çıktısıyla aynı (model dosyası yerelde varsa)."""
    import json

    from esticrete_ai.cost.catalog import load_catalog
    from esticrete_ai.settings import get_settings

    path = get_settings().models_dir / "quantity_v1.json"
    if not path.exists():
        pytest.skip("models/quantity_v1.json yok (training/train_quantity.py)")
    m = json.loads(path.read_text(encoding="utf-8"))["targets"]
    a = load_catalog().group("varsayim")
    assert a["beton_m3_per_m2"] == pytest.approx(m["beton"]["at_4_floors"], abs=1e-4)
    assert a["beton_kat_egimi"] == pytest.approx(m["beton"]["slope"], abs=1e-5)
    assert a["demir_kg_per_m2"] == pytest.approx(m["demir"]["at_4_floors"], abs=0.01)
    assert a["demir_kat_egimi"] == pytest.approx(m["demir"]["slope"], abs=1e-3)
