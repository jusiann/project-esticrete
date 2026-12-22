import pytest
from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.nlp.normalize import normalize
from esticrete_ai.nlp.parser import parse
from esticrete_ai.nlp.zoning import extract
from esticrete_ai.zoning import Zoning, ZoningError, check, limits, suggestions
from tests.test_cost import needs_provinces


def test_limits_follow_regulation():
    lim = limits(Zoning(parcel_m2=2000, taks=0.35, kaks=1.2, hmax_m=15.5), height=3.0)
    assert lim["taban_en_cok_m2"] == 700 and lim["emsal_alani_m2"] == 2400
    assert lim["emsal_disi_en_cok_m2"] == 720 and lim["toplam_alan_yaklasik_en_cok_m2"] == 3120  # m.5/8: %30
    assert lim["kat_en_cok"] == 5 and lim["kat_siniri_turu"] == "yasal"  # Hmax 15,5 / 3 m
    assert lim["kat_tam_taban"] == 3  # KAKS / TAKS sınır değil, bilgi


def test_plan_floor_count_beats_height_and_full_footprint_is_fallback():
    assert limits(Zoning(parcel_m2=1000, kaks=2.0, hmax_m=30, max_floors=6), height=3.0)["kat_en_cok"] == 6
    lim = limits(Zoning(parcel_m2=1000, taks=0.3, kaks=0.9), height=3.0)
    assert "kat_en_cok" not in lim and lim["kat_tam_taban"] == 3  # KAKS / TAKS yasal sınır değil
    z = Zoning(parcel_m2=1000, taks=0.3, kaks=0.9)
    assert check({"kat_sayisi": 5, "kapali_alan_m2": 900, "taban_alani_m2": 180}, lim, z) == []
    assert "yasal sınır değil" in suggestions({}, lim)["kat_sayisi"]["neden"]


def test_taks_above_60_percent_without_kaks_is_capped():
    lim = limits(Zoning(parcel_m2=1000, taks=0.9, max_floors=3), height=3.0)
    assert lim["emsal_alani_m2"] == 1000 * 0.6 * 3 and any("%60" in v for v in lim["varsayimlar"])


def test_hmax_uses_real_floor_height_when_known():
    assert limits(Zoning(parcel_m2=1000, hmax_m=14), height=3.0)["kat_en_cok"] == 4
    assert limits(Zoning(parcel_m2=1000, hmax_m=14), height=2.8)["kat_en_cok"] == 5


def test_missing_taks_uses_regulation_upper_bound():
    lim = limits(Zoning(parcel_m2=1000, kaks=1.5, max_floors=5), height=3.0)
    assert lim["taks_ust_siniri"] == 0.40 and lim["taban_en_cok_m2"] == 400  # m.5/6
    lim = limits(Zoning(parcel_m2=1000, max_floors=4), height=3.0)
    assert lim["taks_ust_siniri"] == 0.60 and lim["emsal_alani_m2"] == 1000 * 0.6 * 4  # m.5/6 ve m.21/4
    assert "taks_ust_siniri" not in limits(Zoning(parcel_m2=1000, kaks=1.5, layout="bitisik"), height=3.0)


def test_check_and_suggestions():
    z = Zoning(parcel_m2=1000, taks=0.4, kaks=1.2, max_floors=3)
    lim = limits(z, height=3.0)
    warnings = check({"kat_sayisi": 5, "kapali_alan_m2": 2000, "taban_alani_m2": 500}, lim, z)
    assert len(warnings) == 3 and "en çok 3 kat" in warnings[0]
    assert check({"kat_sayisi": 3, "kapali_alan_m2": 1500}, lim, z) == []
    s = suggestions({}, lim)
    assert (
        s["kat_sayisi"]["deger"] == 3
        and s["kapali_alan_m2"]["deger"] == 1200
        and s["taban_alani_m2"]["deger"] == 400
    )
    assert lim["kat_en_cok"] == 3
    with pytest.raises(ZoningError):
        limits(Zoning(parcel_m2=1000, taks=1.4))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Kaks:1.50, Taks: 0,40 Hmaks: 15 kat", {"taks": 0.4, "kaks": 1.5, "imar_kat": 15}),
        (
            "TAKS: 0.40, KAKS: 1,40 ve Ayrık Nizam 3 Kat izne sahip",
            {"taks": 0.4, "kaks": 1.4, "imar_kat": 3, "nizam": "ayrik"},
        ),
        ("Emsal:2 ve Ayrık Nizam Zemin+5 Kat izne sahip", {"kaks": 2.0, "imar_kat": 6, "nizam": "ayrik"}),
        ("taks %35 kaks 1,05 ayrık ikiz nizam", {"taks": 0.35, "kaks": 1.05, "nizam": "ikiz"}),
        ("Hmax=21.50 bitişik nizam, E=2.40", {"kaks": 2.4, "hmax_m": 21.5, "nizam": "bitisik"}),
        (
            "13675 ada 3 parsel, Emsal 1,5, Yençok: 8 kat",
            {"kaks": 1.5, "imar_kat": 8, "ada": "13675", "parsel": "3"},
        ),
        ("emsal harici alanlarla beraber toplam 67.272 m2", {}),
        ("Projemiz 12 kat 96 daire", {}),
    ],
)
def test_extract_zoning(text, expected):
    assert extract(normalize(text))[0] == expected


@needs_provinces
def test_zoning_floor_limit_is_not_project_floor():
    r = parse("Aksaray 1610 ada 8 parsel 668 m2 arsa, TAKS: 0.40, KAKS: 1,40 ve Ayrık Nizam 3 Kat izne sahip")
    assert "kat" not in r.slots and r.zoning["imar_kat"] == 3 and r.slots["arsa_m2"] == 668
    assert parse("5 blok B+Z+5, 119 konut, Emsal 1,5, Yençok: 8 kat").slots["kat"] == 6


@needs_provinces
def test_parcel_and_parse_endpoints():
    with TestClient(app) as c:
        body = {"parcelAreaM2": 2000, "taks": 0.35, "kaks": 1.2, "hmaxM": 15.5, "floorCount": 7}
        r = c.post("/v1/parcel/limits", json=body).json()
        assert r["limits"]["floorAreaM2"] == 2400 and r["limits"]["maxFloors"] == 5
        assert r["warnings"] and r["limits"]["basis"]["floorAreaM2"].startswith("PAİY")
        assert c.post("/v1/parcel/limits", json={**body, "kaks": 40}).status_code == 422
        p = c.post(
            "/v1/nlp/parse", json={"text": "Ankarada 2000 m2 arsam var taks 0.35 emsal 1.2 hmax 15.5 m"}
        ).json()
        assert p["zoning"]["kaks"] == 1.2 and p["buildingLimits"]["maxFloors"] == 5
        assert {s["field"] for s in p["suggestions"]} >= {"floorCount", "grossAreaM2"}
