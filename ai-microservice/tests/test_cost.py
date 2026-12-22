import itertools
import sys
from pathlib import Path

import pytest

from esticrete_ai.cost.formula import FormulaError, compile_expression
from esticrete_ai.settings import get_settings

LEGACY = Path(__file__).resolve().parents[2] / "documents" / "ml" / "core"
has_catalog = (get_settings().catalog_dir / "kalem_liste.csv").exists()
needs_catalog = pytest.mark.skipif(not has_catalog, reason="katalog yerel veride (repo dışı)")
needs_provinces = pytest.mark.skipif(
    not (get_settings().inputs_dir / "il_ilce.csv").exists(), reason="il-ilçe tablosu yerel veride (repo dışı)"
)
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
    from esticrete_ai.cost.estimate import FIRE_ITEMS, estimate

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
            if "cakisma_dusumu_bant" in t20:  # her bantta ayrı: T20 + FIRE_ITEMS = max(zarf, FIRE_ITEMS)
                fire = [items[k] for k in FIRE_ITEMS if items[k]["tutar"]["orta"] is not None]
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
        # 9 Aralık 2026: tam kapsamlı kaliteye bağlı kalemde piyasa / ÇŞB < 0,70 ise ÇŞB paketi (T01 kombi, T04 eko,
        # I17 eko, T17); quantity_v2 bodrum çevre perdesi (K01, K02 zaten değişenler içinde)
        changed |= {"I17"}
        # 10 Aralık 2026 (E4): yüksek yapı kaynaklı kalemler (O01 yapi_h>51,5 + ses kabini, T06 durak ölçeği,
        # yeni kalemler T21 basınçlandırma, T22 yangın pompası, T23 adresli santral, G07 kule vinç)
        e4_new = {"T21", "T22", "T23", "G07"}
        changed |= {"O01", "T06"} | e4_new

        def amount(row: dict) -> float:
            return (row.get("tutar") or {}).get("orta") or 0.0

        new_by_id = {k["kalem_id"]: k for k in new["kalemler"]}
        assert set(new_by_id) - {k["kalem_id"] for k in old["kalemler"]} == e4_new
        pairs = [(a, new_by_id[a["kalem_id"]]) for a in old["kalemler"]]
        kept = [(a, b) for a, b in pairs if a["kalem_id"] not in remeasured]
        assert [b["orta"] for a, b in kept] == pytest.approx(
            [a["orta"] for a, b in kept], rel=1e-12
        )  # miktarlar aynı
        same = [(a, b) for a, b in pairs if a["kalem_id"] not in changed]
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
        e["formul"].startswith("A *")
        and e["degiskenler"]["A"] == 5600
        and e["degiskenler"]["kat_adedi"] == 8
        and e["degiskenler"]["perde_yuzey"] > 0
    )
    assert e["miktar"]["orta"] == pytest.approx(
        5600 * (0.3150 + 0.00190 * 4 + 0.1961 * e["degiskenler"]["perde_yuzey"])
    )


def test_reference_band_scales_point_estimate(tmp_path, monkeypatch):
    """v4: oran Lasso'dan (burada sabit 0,9), bant = oran × artık dilimleri; projeye göre değişir."""
    import math

    from esticrete_ai import products
    from esticrete_ai.cost import estimate as bands
    from esticrete_ai.cost.band import BAND_FILE, FEATURES
    from esticrete_ai.loglinear import LogLinearModel

    n = len(FEATURES)
    LogLinearModel(features=FEATURES, fill_values=(0.0,) * n, means=(0.0,) * n, scales=(1.0,) * n,
                   coefficients=(0.0, 0.0, 0.0, 0.1), intercept=math.log(0.9) - 0.1 * math.log(100),
                   residual_quantiles={"0.5": (-0.1, 0.1), "0.8": (-0.3, 0.3)},
                   metadata={"version": "t", "method": "test", "n_train": 10, "validation": {"coverage": 0.8}},
                   ).save(tmp_path / BAND_FILE)  # fmt: skip
    products.pack(tmp_path)  # servis bandı paketten okur
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    bands.load_band.cache_clear()
    try:
        project = {
            "kapali_alan_m2": 10000,
            "kat_sayisi": 10,
            "daire_sayisi": 100,
            "blok_sayisi": 1,
        }  # 100 m²/daire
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
    assert [s["anahtar"] for s in estimate(PROJECT, vat=0)["maliyet"]["merdiven"]] == [
        "dogrudan",
        "genel_gider_kar",
    ]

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


def _market_file(path: Path, factor: float = 1.6) -> None:
    import json

    from esticrete_ai.tasks import MARKET

    row = {"katsayi": factor, "hedef_tl_m2": 50000.0, "motor_medyan_tl_m2": 31000, "kaynak": "test"}
    model = {"version": MARKET.version, "kapsam": "test", "n_proje": 3, "kalite": {"standart": row}}
    (path / MARKET.file).write_text(json.dumps(model), encoding="utf-8")


def test_market_targets_and_factor_lookup(tmp_path, monkeypatch):
    """market_v1: hedef dosyası okunur; katsayı kaliteye göre bulunur, dosya ya da kalite yoksa None."""
    from esticrete_ai.cost.market import factor_for, load_targets

    target = tmp_path / "piyasa_referans.csv"
    target.write_text("kalite;hedef_tl_m2;kdv;alan;fiyat_ayi;kaynak\nstandart;50000;dahil;brüt;2026-10;test\n",
                      encoding="utf-8")  # fmt: skip
    assert load_targets(target)["standart"]["hedef_tl_m2"] == 50000.0
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    assert factor_for("standart") is None
    _market_file(tmp_path)
    assert factor_for("standart")["katsayi"] == 1.6
    assert factor_for("lüks") is None


@needs_catalog
def test_admin_user_fees_override_estimates():
    """Proje bedeli ve belediye harcı kullanıcı tutarı girilirse o tutar kullanılır ve "kullanıcı" işaretlenir;
    girilmezse formülle tahmin edilir; yapı denetim her durumda yönetmelik formülüyle hesaplanır."""
    from esticrete_ai.cost.estimate import estimate

    base = estimate(PROJECT, admin=True)["maliyet"]["idari"]
    user = estimate(PROJECT, admin=True, project_fee_tl=5_000_000, municipal_fee_tl=750_000)["maliyet"][
        "idari"
    ]
    b, u = ({i["anahtar"]: i for i in x["kalemler"]} for x in (base, user))
    assert u["proje"]["tutar"] == 5_000_000 and u["proje"]["guven"] == "kullanıcı"
    assert u["belediye"]["tutar"] == 750_000 and u["belediye"]["guven"] == "kullanıcı"
    assert b["proje"]["guven"].startswith("düşük") and b["belediye"]["guven"].startswith("düşük")
    assert u["yapi_denetim"]["tutar"] == pytest.approx(b["yapi_denetim"]["tutar"])
    assert user["toplam"] == pytest.approx(5_750_000 + b["yapi_denetim"]["tutar"])


def test_market_sources_table(tmp_path):
    """piyasa_kaynaklari.csv: kalite başına yalnız değer veren yayıncılar."""
    from esticrete_ai.cost.market import load_sources

    path = tmp_path / "piyasa_kaynaklari.csv"
    path.write_text("yayinci;url;erisim;ekonomik;standart;luks;etiketler;not\nA;https://a;2026;20000;30000;\n"
                    "B;https://b;2026;;28000;46000;;\n", encoding="utf-8")  # fmt: skip
    src = load_sources(path)
    assert [s["yayinci"] for s in src["ekonomik"]] == ["A"]
    assert [s["tl_m2"] for s in src["standart"]] == [30000.0, 28000.0] and src["lüks"][0]["yayinci"] == "B"


@needs_catalog
def test_market_calibration_reports_gross_and_net(tmp_path, monkeypatch):
    """Kalibrasyon açıkken proje m² değeri brüt (toplam / alan) ve net (brüt × oran) olarak döner."""
    import json

    from esticrete_ai.cost import estimate as engine
    from esticrete_ai.tasks import MARKET

    row = {"katsayi": 1.2, "hedef_tl_m2": 36000.0, "motor_medyan_tl_m2": 31000, "kaynak": "test",
           "kaynak_ortanca_tl_m2": 30000.0, "kaynak_aralik_tl_m2": [21000.0, 40000.0],
           "kaynaklar": [{"yayinci": "A", "url": "https://a", "tl_m2": 30000.0}]}  # fmt: skip
    model = {
        "version": MARKET.version,
        "kapsam": "test",
        "n_proje": 3,
        "brut_net": 1.35,
        "kalite": {"standart": row},
    }
    (tmp_path / MARKET.file).write_text(json.dumps(model), encoding="utf-8")
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    m = engine.estimate(dict(PROJECT, kalite="standart"), market_calibration=True)["maliyet"]
    p = m["piyasa"]
    assert p["proje_tl_m2_brut"] == pytest.approx(m["toplam"]["orta"] / PROJECT["kapali_alan_m2"])
    assert p["proje_tl_m2_net"] == pytest.approx(p["proje_tl_m2_brut"] * 1.35)
    assert p["kaynak_aralik_tl_m2"] == [21000.0, 40000.0] and p["kaynaklar"][0]["yayinci"] == "A"


@needs_catalog
def test_market_band_brackets_calibrated_point(tmp_path, monkeypatch):
    """Piyasa bandı nokta tahminini çevreler: alt = doğrudan × bant altı, üst = doğrudan × bant üstü (idari aynı)."""
    import json

    from esticrete_ai.cost import estimate as engine
    from esticrete_ai.tasks import MARKET

    row = {"katsayi": 1.2, "hedef_tl_m2": 36000.0, "motor_medyan_tl_m2": 31000, "kaynak": "test",
           "kaynak_ortanca_tl_m2": 30000.0, "kaynak_ceyrek_tl_m2": [25000.0, 33000.0], "bant_katsayi": [1.0, 1.32]}  # fmt: skip
    model = {
        "version": MARKET.version,
        "kapsam": "test",
        "n_proje": 3,
        "brut_net": 1.35,
        "kalite": {"standart": row},
    }
    (tmp_path / MARKET.file).write_text(json.dumps(model), encoding="utf-8")
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    m = engine.estimate(dict(PROJECT, kalite="standart"), market_calibration=True)["maliyet"]
    lo, hi = m["piyasa"]["bant_tl"]
    admin = m["idari"]["toplam"] if m["idari"] else 0.0
    build = m["toplam"]["orta"] - admin
    assert lo == pytest.approx(build / 1.2 * 1.0 + admin) and hi == pytest.approx(build / 1.2 * 1.32 + admin)
    assert lo < m["toplam"]["orta"] < hi
    off = engine.estimate(dict(PROJECT, kalite="standart"))["maliyet"]
    assert off["piyasa"] is None


@needs_catalog
def test_market_calibration_is_optional_and_keeps_band(tmp_path, monkeypatch):
    """Kalibrasyon varsayılan kapalı; açıkken doğrudan maliyet katsayıyla çarpılır (merdivende ayrı basamak), tarihsel
    referans bandı büyümez, kullanıcı katsayısıyla çarpılır. Dosya yoksa uyarı verir ve resmî düzeyde kalır."""
    from esticrete_ai.cost import estimate as engine

    project = dict(PROJECT, kalite="standart")
    base = engine.estimate(project, vat=0.2)
    monkeypatch.setattr(
        engine, "band_for", lambda direct, p, factor=1.0: {"toplam": {"alt": factor, "ust": factor}}
    )
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    missing = engine.estimate(project, vat=0.2, market_calibration=True)
    assert missing["maliyet"]["piyasa"] is None and any(
        "market_v1 dosyası yok" in w for w in missing["uyarilar"]
    )
    _market_file(tmp_path)
    off = engine.estimate(project, vat=0.2)
    on = engine.estimate(project, vat=0.2, market_calibration=True, market_factor=1.1)
    direct = base["maliyet"]["dogrudan"]["orta"]
    m = on["maliyet"]
    assert off["maliyet"]["toplam"]["orta"] == pytest.approx(base["maliyet"]["toplam"]["orta"])
    assert m["toplam"]["orta"] == pytest.approx(direct * 1.6 * 1.1 * 1.25)
    assert [s["anahtar"] for s in m["merdiven"]][:3] == ["dogrudan", "piyasa_kalibrasyonu", "piyasa"]
    assert m["merdiven"][-1]["toplam_tl"] == pytest.approx(m["kdv_dahil"]["orta"])
    assert m["turk_bandi"]["toplam"]["alt"] == pytest.approx(1.1 * 1.25)  # bant: kalibrasyonsuz çarpan
    assert m["piyasa"]["katsayi"] == 1.6 and "piyasa kalibrasyonu" in m["kapsam"]
    assert any("piyasa kalibrasyonu (market_v1)" in w for w in on["uyarilar"])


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
    assert raft_thickness(
        11, {"temel_kalinlik_sabit_m": 0.56, "temel_kalinlik_kat_egimi_m": 0.0355}
    ) == pytest.approx(0.9505)


@needs_catalog
def test_remeasured_coefficients_match_turkel():
    """Türkel 2016'daki 65 tünel kalıp binada iç sıva, iç boya ve kâgir duvar miktarı ölçülenle medyanda örtüşür."""
    import numpy as np
    import pandas as pd

    from esticrete_ai.cost.quantities import compute_quantities

    d = pd.read_csv(get_settings().turkel_csv, sep=";")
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
    dec, jan = (
        index_value("2026-12", column="konut_iscilik")[0],
        index_value("2027-01", column="konut_iscilik")[0],
    )
    nov = index_value("2026-11", column="konut_iscilik")[0]
    assert jan / dec - 1 > 5 * (dec / nov - 1)

    base = estimate(PROJECT, price_month="2026-10", reference_band=False)
    esc = estimate(PROJECT, price_month="2026-10", reference_band=False, construction=("2027-01", 24))
    e = esc["maliyet"]["yapim_donemi"]
    assert e["bitis"] == "2028-12" and 1.05 < e["katsayi"] < 1.6
    assert esc["maliyet"]["toplam"]["orta"] == pytest.approx(base["maliyet"]["toplam"]["orta"] * e["katsayi"])
    assert [s["anahtar"] for s in esc["maliyet"]["merdiven"]][:3] == [
        "dogrudan",
        "yapim_donemi",
        "genel_gider_kar",
    ]
    assert e["katsayi_alt"] < e["katsayi"] < e["katsayi_ust"]
    with pytest.raises(InputError):
        estimate(PROJECT, price_month="2026-10", construction=("2028-01", 60))


@needs_catalog
def test_central_heating_priced_with_boiler_and_meters():
    from esticrete_ai.cost.estimate import estimate

    big = estimate(
        dict(PROJECT, kapali_alan_m2=10500, kat_sayisi=10, daire_sayisi=80, blok_sayisi=2, kalite="standart")
    )
    t01 = next(r for r in big["kalemler"] if r["kalem_id"] == "T01")
    heat = t01["merkezi_isitma"]
    assert heat["kazan_kw"] >= heat["gereken_kw_blok"] / heat["kazan_adet_blok"]
    expected = 2 * heat["kazan_adet_blok"] * heat["kazan_birim"] + 80 * heat["sayac_birim"]
    assert t01["tutar"]["orta"] == pytest.approx(expected)
    small = estimate(
        dict(PROJECT, kapali_alan_m2=1500, kat_sayisi=5, daire_sayisi=10, blok_sayisi=1, kalite="standart")
    )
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
    assert row(park, "T10")["aktif"] and row(park, "T10")["orta"] == pytest.approx(
        10500 / 11
    )  # taban × 1 bodrum
    assert park["maliyet"]["dogrudan"]["orta"] == pytest.approx(
        plain["maliyet"]["dogrudan"]["orta"] + row(park, "T10")["tutar"]["orta"]
    )
    assert park["maliyet"]["dogrudan"]["orta"] < plain["maliyet"]["dogrudan"]["orta"] * 1.05
    no_basement = estimate(dict(base, bodrum_kat=0, ozellikler=["Kapalı Otopark"]), reference_band=False)
    assert any("bodrum kat yok" in w for w in no_basement["uyarilar"])


def test_catalog_matches_quantity_model():
    """Katalogdaki beton / demir katsayıları quantity_v2 eğitiminin çıktısıyla aynı (model dosyası yerelde varsa)."""
    import json

    from esticrete_ai.cost.catalog import load_catalog
    from esticrete_ai.settings import get_settings

    path = get_settings().quantity_model
    if not path.exists():
        pytest.skip("models/quantity_v2.json yok (training/train_quantity.py)")
    m = json.loads(path.read_text(encoding="utf-8"))["targets"]
    a = load_catalog().group("varsayim")
    assert a["beton_m3_per_m2"] == pytest.approx(m["beton"]["at_4_floors"], abs=1e-4)
    assert a["beton_kat_egimi"] == pytest.approx(m["beton"]["slope"], abs=1e-5)
    assert a["beton_perde_egimi"] == pytest.approx(m["beton"]["perde_slope"], abs=1e-4)
    assert a["demir_kg_per_m2"] == pytest.approx(m["demir"]["at_4_floors"], abs=0.01)
    assert a["demir_kat_egimi"] == pytest.approx(m["demir"]["slope"], abs=1e-3)
    assert a["demir_perde_egimi"] == pytest.approx(m["demir"]["perde_slope"], abs=1e-2)


@needs_catalog
def test_quality_dependent_csb_floor_policy():
    """Kaliteye bağlı, tam kapsamlı ÇŞB paketi olan kalemlerde piyasa / ÇŞB < 0,70 ise ÇŞB paketi seçilir;
    eksik kapsamlılar (I17 standart, T08) ve piyasa > ÇŞB kalemleri piyasa fiyatında kalır."""
    from esticrete_ai.cost.catalog import load_catalog
    from esticrete_ai.cost.prices import POLICY_CSB_FLOOR, default_price_list, unit_price

    catalog, prices = load_catalog(), default_price_list()[0]
    for item_id, quality in (
        ("T01", "ekonomik"),
        ("T01", "standart"),
        ("T04", "ekonomik"),
        ("I17", "ekonomik"),
        ("T17", "standart"),
        ("T17", "lüks"),
    ):
        got = unit_price(item_id, prices, quality, catalog=catalog)
        assert got["yol"] == "poz paketi" and got["politika"] == POLICY_CSB_FLOOR, (item_id, quality)

    for item_id, quality in (
        ("I17", "standart"),
        ("T08", "standart"),
        ("G02", "standart"),
        ("I01", "standart"),
        ("I02", "standart"),
        ("I05", "standart"),
        ("I06", "standart"),
        ("I08", "standart"),
        ("I10a", "standart"),
        ("I18", "standart"),
    ):
        got = unit_price(item_id, prices, quality, catalog=catalog)
        assert got["yol"] == "kalem", (item_id, quality)


@needs_catalog
def test_central_heating_sets_csb_reference():
    """Merkezi ısıtmada T01 ÇŞB kazan + ısı sayacı pozlarını kullanır; csb_referans güncel poz ve oran 1,0 taşır."""
    from esticrete_ai.cost.estimate import HEAT_METER_POZ, estimate

    big = estimate(
        dict(PROJECT, kapali_alan_m2=10500, kat_sayisi=10, daire_sayisi=80, blok_sayisi=2, kalite="standart"),
        reference_band=False,
    )
    t01 = next(r for r in big["kalemler"] if r["kalem_id"] == "T01")
    ref = t01["csb_referans"]
    assert ref["kullanildi"] is True
    assert ref["kapsam"] == "tam"
    assert ref["oran"] == pytest.approx(1.0)
    assert ref["fiyat"] == pytest.approx(t01["birim_fiyat"])
    assert ref["pozlar"] == [t01["merkezi_isitma"]["kazan_poz"], HEAT_METER_POZ]


@needs_catalog
def test_quantity_v2_basement_wall_no_double_counting():
    """quantity_v2: bodrumsuz çok katlı taban quantity_v1'in altındadır (v1'in gömülü ortalama bodrumu ayrışır),
    bodrum arttıkça beton/demir monoton artar ve Türkel 65 binada (temel + bodrum dahil) tahmin / gerçek ≈ 1,00."""
    import numpy as np
    import pandas as pd

    from esticrete_ai.cost.quantities import compute_quantities, derive

    # 1) Bodrumsuz çok katlı binalar quantity_v1'in altında (v1'in gömülü ortalama bodrumu çift sayılmaz)
    for area, floors, units, blocks in ((21000, 10, 108, 3), (40000, 20, 260, 4)):
        p0 = {
            "kapali_alan_m2": area,
            "kat_sayisi": floors,
            "daire_sayisi": units,
            "blok_sayisi": blocks,
            "bodrum_kat": 0,
            "kalite": "standart",
        }
        assert derive(p0)["perde_yuzey"] == 0.0
        q0 = {x["kalem_id"]: x["orta"] for x in compute_quantities(p0)}
        v1_beton = area * (0.3118 + 0.00263 * max(0, floors - 4))
        v1_demir = area * (32.01 + 0.578 * max(0, floors - 4)) / 1000
        assert q0["K01"] < v1_beton and q0["K02"] < v1_demir

    # 2) Aynı binada bodrum 0 → 1 → 2 → 3 arttıkça m² başına beton ve demir monoton artar
    per_m2 = []
    for b in (0, 1, 2, 3):
        pb = {
            "kapali_alan_m2": 12000,
            "kat_sayisi": 8,
            "daire_sayisi": 96,
            "blok_sayisi": 2,
            "bodrum_kat": b,
            "kalite": "standart",
        }
        qb = {x["kalem_id"]: x["orta"] for x in compute_quantities(pb)}
        per_m2.append((qb["K01"] / 12000, qb["K02"] / 12000))
    assert [x[0] for x in per_m2] == sorted(x[0] for x in per_m2) and per_m2[0][0] < per_m2[-1][0]
    assert [x[1] for x in per_m2] == sorted(x[1] for x in per_m2) and per_m2[0][1] < per_m2[-1][1]

    # 3) Türkel 65 bina (temel + bodrum dahil gerçek metraj): tahmin / gerçek ortalama ve medyan ≈ 1,00
    turkel_path = get_settings().turkel_csv
    if turkel_path.exists():
        d = pd.read_csv(turkel_path, sep=";")
        b_ratios, s_ratios = [], []
        for r in d.itertuples():
            q = {
                x["kalem_id"]: x["orta"]
                for x in compute_quantities(
                    {
                        "kapali_alan_m2": r.alan_m2,
                        "kat_sayisi": int(r.kat_toplam - r.bodrum),
                        "bodrum_kat": int(r.bodrum),
                        "daire_sayisi": int(r.daire),
                        "kalip_sistemi": "tunel",
                    }
                )
            }
            b_ratios.append(q["K01"] / r.m_beton_m3)
            s_ratios.append((q["K02"] * 1000) / r.m_demir_kg)
        assert 0.96 < float(np.mean(b_ratios)) < 1.04 and 0.96 < float(np.median(b_ratios)) < 1.04
        assert 0.96 < float(np.mean(s_ratios)) < 1.04 and 0.96 < float(np.median(s_ratios)) < 1.04


@needs_catalog
def test_fire_overlap_deducts_only_t09_not_t10():
    """_remove_fire_overlap yalnız T09'u T20'den düşer; T10 (sprinkler) düşülmez (kulede T20 çökmez)."""
    from esticrete_ai.cost.estimate import FIRE_ITEMS, estimate

    assert FIRE_ITEMS == ("T09",)
    tower = {
        "kapali_alan_m2": 40000,
        "kat_sayisi": 20,
        "bodrum_kat": 3,
        "blok_sayisi": 4,
        "daire_sayisi": 260,
        "kalite": "standart",
        "ozellikler": ["Kapalı Otopark"],
    }
    res = estimate(tower, price_month="2026-10", reference_band=False)
    items = {r["kalem_id"]: r for r in res["kalemler"]}
    assert items["T09"]["aktif"] and items["T10"]["aktif"]
    assert items["T20"]["cakisma_dusumu_bant"]["orta"] == pytest.approx(items["T09"]["tutar"]["orta"])
    assert items["T20"]["tutar"]["orta"] / 40000 > 700.0  # T10 düşülmedi; T20 ~717 TL/m² kalır


@needs_catalog
def test_high_rise_e4_items_and_thresholds():
    """E4 yüksek yapı kaynaklı kalemleri: eşikler, miktarlar, T06 durak ölçeklemesi, G01 varsayılanı."""
    from esticrete_ai.cost.estimate import estimate

    def run(floors: int, basement: int = 2, blocks: int = 3, area: float = 30000, features=None):
        p = {
            "kapali_alan_m2": area,
            "kat_sayisi": floors,
            "bodrum_kat": basement,
            "blok_sayisi": blocks,
            "daire_sayisi": 160,
            "kalite": "standart",
            "ozellikler": features or [],
        }
        res = estimate(p, price_month="2026-10", reference_band=False)
        return {r["kalem_id"]: r for r in res["kalemler"]}

    # 6 kat + 2 bodrum → bina_h=18m, yapi_h=24m (yüksek bina değil: ≤ 21,5 m ve ≤ 30,5 m)
    low = run(6, basement=2, blocks=3)
    for k in ("O01", "T21", "T22", "T23", "G07"):
        assert not low[k]["aktif"], k

    # 10 kat + 2 bodrum → bina_h=30m > 21,5, yapi_h=36m > 30,5 (yüksek ama ≤ 51,5 m)
    mid = run(10, basement=2, blocks=3)
    assert mid["T22"]["aktif"] and mid["T22"]["orta"] == pytest.approx(1.0)  # proje başına 1 takım
    assert mid["G07"]["aktif"] and mid["G07"]["orta"] == pytest.approx(30000.0)
    assert mid["G07"]["fiyat_sinifi"] == "1 tez + TÜİK"
    for k in ("O01", "T21", "T23"):
        assert not mid[k]["aktif"], k

    # T22 proje başına 1 takım: 1 blok ile 3 blok aynı adet (1)
    mid_1b = run(10, basement=2, blocks=1)
    assert mid_1b["T22"]["aktif"] and mid_1b["T22"]["orta"] == pytest.approx(1.0)
    assert mid_1b["T22"]["birim_fiyat"] == pytest.approx(266110.59 + 444390.41, rel=1e-4)

    # 16 kat + 2 bodrum → bina_h=48m ≤ 51,5, yapi_h=54m > 51,5 m (BYKHY yapı yüksekliği eşiği!)
    tall = run(16, basement=2, blocks=3)
    for k in ("O01", "T21", "T22", "T23", "G07"):
        assert tall[k]["aktif"], k
    assert tall["O01"]["orta"] == pytest.approx(3.0)  # blok başına 1 (250 kVA + ses kabini)
    assert tall["O01"]["birim_fiyat"] == pytest.approx(1446944.81 + 198851.74, rel=1e-4)
    assert tall["T21"]["orta"] == pytest.approx(3.0)  # blok başına 2 merdiven + 1 asansör fanı
    assert tall["T21"]["birim_fiyat"] == pytest.approx(2 * 143755.59 + 138786.75, rel=1e-4)
    assert tall["T22"]["orta"] == pytest.approx(1.0)  # proje başına 1 takım
    assert tall["T23"]["orta"] == pytest.approx(3.0)  # blok başına 1 adresli santral
    assert tall["T23"]["birim_fiyat"] == pytest.approx(178515.61, rel=1e-4)

    # T06 yük asansörü durak ölçeklemesi: 10 durakta (10k+0b, kat >= 10 PAİY 34/5) tam 35.710.1559 − 35.710.1109,
    # durak arttıkça monoton artar (10 < 15 < 24 durak)
    s10 = run(10, basement=0)["T06"]  # 10 durak
    s15 = run(13, basement=2)["T06"]  # 15 durak
    s24 = run(22, basement=2)["T06"]  # 24 durak
    assert s10["aktif"] and s15["aktif"] and s24["aktif"]
    assert s10["birim_fiyat"] == pytest.approx(3017673.78 - 2137128.47, rel=1e-3)
    assert s10["birim_fiyat"] < s15["birim_fiyat"] < s24["birim_fiyat"]

    # G01 varsayılanı değişmedi (klasik 2,08 m²/m²)
    assert tall["G01"]["orta"] == pytest.approx(30000 * 2.08)
