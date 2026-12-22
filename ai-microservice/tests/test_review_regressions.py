"""2026-11-18 bağımsız incelemesinde bulunan hataların regresyon testleri."""

import time

import pytest
from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.nlp.parser import parse
from tests.test_api import BODY, COMPLETION_BODY, client  # noqa: F401 (fikstür)
from tests.test_cost import needs_catalog, needs_provinces


@needs_provinces
def test_unit_sum_regex_is_not_exponential():
    start = time.perf_counter()
    parse("12 + " * 400)
    parse("1" * 20000)
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize(
    "text, slots, zoning",
    [
        ("Kocaeli 1.000 m2 arsa, en fazla 4 kat imar, 6 kat yapacağız", {"kat": 6}, {"imar_kat": 4}),
        ("TAKS 0,35 KAKS 1,05 ve en fazla 4 kat", {}, {"imar_kat": 4}),
        ("İzmir'e 5 km mesafede 1000 m2 arsa, 20 daire", {"daire_sayisi": 20}, {}),
        ("Hmax 12, 600 m2 arsa, 5 kat", {"kat": 5}, {"hmax_m": 12.0}),
        ("yençok: 8 kat, emsal 1,5", {}, {"imar_kat": 8, "kaks": 1.5}),
    ],
)
@needs_provinces
def test_zoning_and_project_floors_are_not_swapped(text, slots, zoning):
    r = parse(text)
    for k, v in slots.items():
        assert r.slots.get(k) == v
    if not slots:
        assert "kat" not in r.slots
    for k, v in zoning.items():
        assert r.zoning.get(k) == v
    assert set(r.zoning) - {"taks", "kaks", "ada", "parsel"} == set(zoning) - {"taks", "kaks"}


@pytest.mark.parametrize(
    "text", ["Marmara bölgesinde 40 daire", "Akdeniz bölgesinde 40 daire", "güney cephe 30 daire",
             "körfez manzaralı 30 daire", "burda 20 daire", "denizi gören 30 daire"]
)  # fmt: skip
@needs_provinces
def test_common_words_are_not_provinces(text):
    assert "il" not in parse(text).slots


@needs_provinces
def test_english_thousands_and_negation():
    r = parse("10,000 m2 inşaat alanı, 1,500 m2 arsa, havuz ve otopark yok")
    assert r.slots["kapali_alan_m2"] == 10000 and r.slots["arsa_m2"] == 1500 and "ozellikler" not in r.slots
    assert "ozellikler" not in parse("havuz yapılmayacak").slots
    assert parse("taks 0,40").zoning["taks"] == 0.4


def test_bad_numbers_are_422_not_500(client):  # noqa: F811
    assert client.post("/v1/duration/predict", json={**BODY, "unitCount": 1e30}).status_code == 422
    assert client.post("/v1/duration/predict", json={**BODY, "amenities": ["a"] * 200}).status_code == 422
    nan = '{"grossAreaM2": NaN, "region": "Ege", "startQuarter": 2}'
    r = client.post("/v1/duration/predict", content=nan, headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    r = client.post("/v1/completion/project", json={**COMPLETION_BODY, "zoning": {"taks": 1.5}})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)  # OpenAPI'deki 422 biçimi


def test_intervals_never_invert_and_duplicates_do_not_inflate(client):  # noqa: F811
    for body in ({**BODY, "grossAreaM2": 1}, {**BODY, "grossAreaM2": 5_000_000}):
        b = client.post("/v1/duration/predict", json=body).json()
        for key in ("interval50", "interval80"):
            assert b[key]["low"] <= b["durationQuarters"] <= b[key]["high"]
    one = client.post("/v1/duration/predict", json={**BODY, "amenities": ["Fitness"]}).json()
    many = client.post(
        "/v1/duration/predict", json={**BODY, "amenities": ["Fitness", "fitness ", "FITNESS"] * 10}
    ).json()
    assert one["durationQuarters"] == many["durationQuarters"]


@needs_catalog
def test_cost_bad_inputs_are_422():
    base = {
        "grossAreaM2": 5600,
        "floorCount": 7,
        "unitCount": 40,
        "includeItems": False,
    }
    with TestClient(app) as c:
        for extra in ({"priceMonth": "2001-01"}, {"priceMonth": "2099-12"}, {"userPrices": {"K01": -5}},
                      {"userPrices": {"K01": 1e308}}):  # fmt: skip
            r = c.post("/v1/cost/estimate", json={**base, **extra})
            assert r.status_code == 422, extra
        r = c.post("/v1/cost/estimate", json={**base, "userPrices": {"ZZ9": 5}}).json()
        assert any("ZZ9" in w for w in r["warnings"])
