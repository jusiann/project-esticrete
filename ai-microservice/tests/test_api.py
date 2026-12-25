import functools
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from esticrete_ai import products
from esticrete_ai.api.app import app
from esticrete_ai.completion.model import train_completion_model
from esticrete_ai.duration.model import train_duration_model
from esticrete_ai.tasks import COMPLETION
from tests.test_cost import needs_catalog

BODY = {"grossAreaM2": 12000, "region": "Ege", "startQuarter": 2, "unitCount": 96, "blockCount": 3}
COMPLETION_BODY = {"grossAreaM2": 12000, "region": "Ege", "unitCount": 96, "blockCount": 3}


@functools.cache
def model_dir() -> Path:
    """Test modelleri oturumda bir kez eğitilir (tamamlamada otomatik seçim pahalı); testler yalnız okur."""
    out = Path(tempfile.mkdtemp(prefix="esticrete-api-"))
    rng = np.random.default_rng(7)
    n = 300
    area = np.exp(rng.normal(8.5, 0.8, n))
    blocks = rng.integers(1, 5, n).astype(float)
    projects = pd.DataFrame(
        {
            "project_id": np.arange(n),
            "gross_area_m2": area,
            "unit_count": np.round(area / 120),
            "land_area_m2": area / 1.5,
            "block_count": blocks,
            "region": rng.choice(["Marmara", "Ege", "Karadeniz"], n),
            "province": rng.integers(0, 20, n).astype(str),
            "start_quarter": rng.integers(1, 5, n),
            "ownership": "private",
            "floor_count": np.clip(np.round(area / blocks / 900 + rng.normal(0, 1, n)), 1, None),
            "duration_quarters": np.clip(
                np.round(np.exp(0.4 * np.log(area) - 1.6 + rng.normal(0, 0.4, n))), 1, None
            ),
        }
    )
    amenities = pd.DataFrame({"project_id": [0], "feature": ["Fitness"]})
    train_duration_model(projects, amenities, metadata={"version": "test_v0"}).save(out / "duration_v5.json")
    completion = train_completion_model(projects, metadata={"version": "completion_test"})
    completion.save(out / COMPLETION.file)
    products.pack(out)  # servis yalnız paketi okur
    return out


@pytest.fixture
def client(monkeypatch):
    tmp_path = model_dir()
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path))
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert (
        body["status"] == "ok"
        and body["durationModelLoaded"] is True
        and body["completionModelLoaded"] is True
    )


def test_predict_returns_ordered_intervals(client):
    r = client.post("/v1/duration/predict", json=BODY)
    assert r.status_code == 200
    b = r.json()
    assert (
        b["interval80"]["low"] <= b["interval50"]["low"] <= b["durationQuarters"] <= b["interval50"]["high"]
    )
    assert b["interval50"]["high"] <= b["interval80"]["high"]
    assert b["durationMonths"] == b["durationQuarters"] * 3
    assert b["estimatedEnd"] is None and b["assumedFields"] == [] and b["modelVersion"] == "test_v0"


def test_predict_explains_the_estimate(client):
    """Katkı dökümü tahminle tutarlı: referans + kalemler = yuvarlanmamış tahmin; kalem işareti log etkisiyle aynı."""
    b = client.post("/v1/duration/predict", json={**BODY, "amenities": ["Fitness", "Otopark"]}).json()
    e = b["explanation"]
    assert e["baseQuarters"] + sum(x["quarters"] for x in e["effects"]) == pytest.approx(
        e["unroundedQuarters"]
    )
    assert b["durationQuarters"] == max(1, round(e["unroundedQuarters"]))
    assert {x["key"] for x in e["effects"]} == {"area", "units", "blocks", "ownership", "amenities"}
    assert all((x["quarters"] > 0) == (x["factor"] > 1) for x in e["effects"] if abs(x["quarters"]) > 1e-9)
    magnitudes = [abs(x["quarters"]) for x in e["effects"]]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_predict_with_start_year_gives_end_quarter(client):
    b = client.post("/v1/duration/predict", json={**BODY, "startYear": 2027, "startQuarter": 4}).json()
    index = 2027 * 4 + 3 + b["durationQuarters"]
    assert b["estimatedEnd"] == {"year": index // 4, "quarter": index % 4 + 1}
    assert set(b["estimatedEnd80"]) == {"start", "end"}


def test_missing_optional_fields_are_reported(client):
    b = client.post(
        "/v1/duration/predict", json={"grossAreaM2": 5000, "region": "Marmara", "startQuarter": 1}
    ).json()
    assert b["assumedFields"] == ["unitCount", "blockCount"]


@pytest.mark.parametrize(
    "patch",
    [{"grossAreaM2": 0}, {"region": "Trakya"}, {"startQuarter": 5}, {"unitCount": -3}, {"bilinmeyenAlan": 1}],
)
def test_invalid_input_is_rejected(client, patch):
    assert client.post("/v1/duration/predict", json={**BODY, **patch}).status_code == 422


def test_model_info(client):
    b = client.get("/v1/duration/model").json()
    assert b["modelVersion"] == "test_v0" and b["trainingRows"] == 300 and len(b["effects"]) > 0


def test_predict_without_model_returns_503(tmp_path, monkeypatch):
    monkeypatch.setenv("ESTICRETE_MODELS_DIR", str(tmp_path / "bos"))
    with TestClient(app) as c:
        assert c.get("/health").json()["durationModelLoaded"] is False
        assert c.post("/v1/duration/predict", json=BODY).status_code == 503
        assert c.post("/v1/completion/project", json=COMPLETION_BODY).status_code == 503


def completions(client, body):
    r = client.post("/v1/completion/project", json=body)
    assert r.status_code == 200
    return {x["field"]: x for x in r.json()["completions"]}


def test_completion_fills_only_missing_fields_with_ordered_intervals(client):
    got = completions(client, COMPLETION_BODY)
    assert set(got) == {"floorCount", "landAreaM2"}
    for x in got.values():
        assert (
            x["interval80"]["low"]
            <= x["interval50"]["low"]
            <= x["value"]
            <= x["interval50"]["high"]
            <= x["interval80"]["high"]
        )
        assert x["method"] == "Lasso (yazılan alanlarla)"
    single_block = completions(client, {**COMPLETION_BODY, "blockCount": 1})
    assert single_block["floorCount"]["value"] > got["floorCount"]["value"]


def test_completion_with_area_only_uses_small_model(client):
    got = completions(client, {"grossAreaM2": 11000, "region": "Ege"})
    assert set(got) == {"floorCount", "unitCount", "landAreaM2", "blockCount"}
    assert all(x["method"] == "Lasso (yalnız kapalı alan ve bölge)" for x in got.values())
    assert 70 <= got["unitCount"]["value"] <= 130


def test_completion_floors_capped_by_zoning(client):
    free = completions(client, COMPLETION_BODY)["floorCount"]
    capped = completions(client, {**COMPLETION_BODY, "zoning": {"maxFloors": 1}})["floorCount"]
    assert capped["value"] == 1 and capped["interval80"]["high"] <= 1
    assert capped["cappedByZoning"] is (free["value"] > 1)
    assert (
        client.post("/v1/completion/project", json={**COMPLETION_BODY, "zoning": {"taks": 1.5}}).status_code
        == 422
    )
    assert (
        client.post("/v1/completion/project", json={**COMPLETION_BODY, "startQuarter": 2}).status_code == 422
    )


def test_completion_model_info(client):
    b = client.get("/v1/completion/model").json()
    assert b["modelVersion"] == "completion_test" and len(b["models"]) == 8
    assert {m["scenario"] for m in b["models"]} == {"full", "areaOnly"}


def test_duration_has_no_location_and_end_needs_quarter(client):
    assert client.post("/v1/duration/predict", json={**BODY, "province": "Ankara"}).status_code == 422
    no_quarter = {k: v for k, v in BODY.items() if k != "startQuarter"}
    assert client.post("/v1/duration/predict", json=no_quarter).status_code == 200  # çeyrek yalnız bitiş için
    assert client.post("/v1/duration/predict", json={**no_quarter, "startYear": 2027}).status_code == 422


@needs_catalog
def test_estimate_links_completion_duration_and_cost(client):
    r = client.post("/v1/estimate", json={"grossAreaM2": 12000, "province": "İzmir", "includeItems": False})
    assert r.status_code == 200
    b = r.json()
    filled = {x["field"]: x["value"] for x in b["completions"]}
    assert set(filled) == {"floorCount", "unitCount", "landAreaM2", "blockCount"}
    assert b["duration"]["assumedFields"] == list(filled) and b["duration"]["durationQuarters"] >= 1
    same = client.post(
        "/v1/cost/estimate", json={"grossAreaM2": 12000, "includeItems": False, **filled}
    ).json()
    assert b["cost"]["directCostTl"] == same["directCostTl"]  # maliyete tamamlanan değerler aynen girdi
    alone = client.post("/v1/duration/predict", json={"grossAreaM2": 12000, "region": "Ege",
                                                      "unitCount": filled["unitCount"], "blockCount": filled["blockCount"]}).json()  # fmt: skip
    assert b["duration"]["durationQuarters"] == alone["durationQuarters"]
    assert b["duration"]["explanation"] == alone["explanation"]  # tek istekte de aynı döküm
    assert (
        client.post(
            "/v1/estimate", json={"grossAreaM2": 12000, "province": "İzmir", "startYear": 2027}
        ).status_code
        == 422
    )


@needs_catalog
def test_estimate_takes_only_user_inputs(client):
    """Kullanıcı girdisi sekiz alan; tahmine dayalı alanlar (daire tipi, ısıtma, kalıp, arsa, mülkiyet …) istenmez."""
    base = {"grossAreaM2": 12000, "province": "İzmir", "floorCount": 8, "unitCount": 96, "blockCount": 3,
            "basementFloors": 1, "quality": "standart", "features": ["Yüzme Havuzu"], "includeItems": False}  # fmt: skip
    assert client.post("/v1/estimate", json=base).status_code == 200
    for extra in ({"unitType": "3+1"}, {"heatingType": "kombi"}, {"formworkSystem": "tunel"}, {"landAreaM2": 5000},
                  {"ownership": "public"}, {"amenities": ["Fitness"]}, {"region": "Ege"}, {"buildingHeightM": 30}):  # fmt: skip
        assert client.post("/v1/estimate", json={**base, **extra}).status_code == 422, extra
    assert client.post("/v1/estimate", json={**base, "province": "Atlantis"}).status_code == 422
    b = client.post("/v1/estimate", json={**base, "zoning": {"parcelAreaM2": 5000}}).json()
    assert "landAreaM2" not in {x["field"] for x in b["completions"]}  # arsa parselden geldi, tahmin edilmedi


# Maliyet uçları (2026-12-05'te test_cost.py'den taşındı: maliyet paketi API'siz sınanır)
@needs_catalog
def test_cost_api():
    body = {"grossAreaM2": 5600, "floorCount": 7, "unitCount": 40, "blockCount": 2}
    with TestClient(app) as client:
        r = client.post("/v1/cost/estimate", json=body).json()
        assert r["directCostTl"]["low"] <= r["directCostTl"]["mid"] <= r["directCostTl"]["high"]
        assert len(r["items"]) == 65 and r["headings"]
        band = client.post(
            "/v1/cost/estimate", json={**body, "marketCalibration": False, "includeItems": False}
        ).json()["referenceBand"]
        if band is not None:  # bant dosyası yerel (repo dışı)
            assert band["version"] == "cost_band_v6"
            assert band["directCostTl"]["low"] < band["directCostTl"]["mid"] < band["directCostTl"]["high"]
            assert band["ratioLow"] < band["ratioMid"] < band["ratioHigh"]
            assert 0.6 <= band["coverageUnseenProvinces"] <= 0.95
        own = client.post(
            "/v1/cost/estimate", json={**body, "userPrices": {"K01": 1.0}, "includeItems": False}
        ).json()
        assert own["directCostTl"]["mid"] < r["directCostTl"]["mid"] and own["items"] is None
        official = client.post(
            "/v1/cost/estimate", json={**body, "marketCalibration": False, "includeItems": False}
        ).json()
        assert official["market"] is None
        if r["market"] is not None:  # market_v1 dosyası yerel (repo dışı); piyasa kalibrasyonu varsayılan açık
            assert r["market"]["version"] == "market_v1" and r["market"]["factor"] > 1
            assert r["totalCostTl"]["mid"] > official["totalCostTl"]["mid"]
            low, high = r["market"]["bandTl"]
            assert low < r["totalCostTl"]["mid"] < high and r["referenceBand"] is None
        assert client.post("/v1/cost/estimate", json={**body, "unitType": "3-1"}).status_code == 422
        assert (
            client.post("/v1/cost/estimate", json={**body, "province": "Ankara"}).status_code == 422
        )  # maliyet ulusal
        assert client.post("/v1/cost/explain", json={**body, "itemId": "K01"}).json()["active"] is True
        assert client.post("/v1/cost/explain", json={**body, "itemId": "XX"}).status_code == 422


@needs_catalog
def test_cost_api_usd_view():
    body = {"grossAreaM2": 5600, "floorCount": 7, "unitCount": 40, "blockCount": 2}
    with TestClient(app) as client:
        r = client.post("/v1/cost/estimate", json=body).json()
    u = r["usd"]
    assert u["exchangeRate"] > 0 and u["usdPerM2"] > u["directUsdPerM2"] > 0
    calibrated = ["piyasa_kalibrasyonu"] if r["market"] else []
    assert [s["key"] for s in u["ladder"]] == ["dogrudan", *calibrated, "genel_gider_kar", "idari", "kdv"]
    a = r["admin"]
    assert a["buildingClass"] == "III-B" and a["officialCostTl"] == pytest.approx(5600 * 21050, rel=1e-3)
    sup = next(i for i in a["items"] if i["key"] == "yapi_denetim")
    assert sup["amountTl"] == pytest.approx(5600 * 19392 * 0.0158, rel=1e-3)  # 2 yıl varsayılan, %1,58
    assert u["totalWithVatUsd"]["mid"] > u["totalCostUsd"]["mid"]
    assert {g["group"] for g in u["groups"]} >= {"Kaba yapı", "İnce işler", "Tesisat"}
    assert [p["phase"] for p in u["phases"]][0] == "Temel ve altyapı"
    assert sum(p["share"] for p in u["phases"]) == pytest.approx(1.0, abs=0.01)
    assert 0 < u["estimatedLaborShare"] < 1
    assert next(i for i in r["items"] if i["itemId"] == "G02")["phase"] == "Temel ve altyapı"
