"""Çizim: geometri, çiz → oku gidiş dönüşü, okuyucunun yedek yolları, API uçları (katalog yerel veride; yoksa atlanır)."""

import base64

import pytest
from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.drawing.geometry import area, inside, union_outline
from esticrete_ai.settings import get_settings
from tests.test_cost import needs_catalog

needs_drawing = pytest.mark.skipif(
    not (get_settings().catalog_dir / "cizim_sozluk.csv").exists(),
    reason="çizim kataloğu yerel veride (repo dışı)",
)


def test_union_outline_of_t_shape():
    pts = union_outline([(0, 0, 10, 4), (3, 4, 7, 8)])
    assert area(pts) == 56 and len(pts) == 8 and inside((5, 6), pts) and not inside((1, 6), pts)


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    from esticrete_ai.drawing.generator import generate

    folder, row, sheets = generate("test", "A", 5, 1, 3.0, "Ankara", 1200, tmp_path_factory.mktemp("cizim"))
    return folder, row, sheets


@needs_drawing
def test_draw_then_read_gives_same_rooms_and_counts(drawn):
    from esticrete_ai.drawing.measure import measure_project
    from esticrete_ai.drawing.modules import rect_area

    folder, row, sheets = drawn
    s = measure_project(sorted(folder.glob("*.dxf")))
    q = s["quantities"]
    assert (
        q["floor_count"] == 5
        and q["basement_floors"] == 1
        and q["unit_count"] == 2 * 5
        and q["land_area_m2"] == pytest.approx(1200)
    )
    normal = next(p for p in s["plans"] if p["kind"] == "normal")
    got = sorted((m["name"], m["area"]) for m in normal["rooms"])
    want = sorted((r[0], rect_area(r)) for r in sheets["normal_kat.dxf"])
    assert len(got) == len(want) and all(
        a[0] == b[0] and a[1] == pytest.approx(b[1], abs=0.01) for a, b in zip(got, want, strict=True)
    )
    assert all(m["cls"] != "diger" for m in normal["rooms"]) and q["elevators_per_block"] == 1


@needs_drawing
def test_reader_finds_units_without_unit_layer(drawn, tmp_path):
    import ezdxf

    from esticrete_ai.drawing.measure import measure_project

    doc = ezdxf.readfile(drawn[0] / "normal_kat.dxf")
    for e in list(doc.modelspace().query('*[layer=="DAIRE"]')):
        doc.modelspace().delete_entity(e)
    doc.saveas(tmp_path / "normal_kat.dxf")
    plan = measure_project([tmp_path / "normal_kat.dxf"])["plans"][0]
    assert plan["unit_count"] == 2 and plan["unit_source"] == "mahal bağlantısı"
    assert any("daire sınırı yok" in w for w in plan["warnings"])


@needs_catalog
@needs_drawing
def test_alternatives_endpoint_checks_zoning_and_links_cost_and_duration():
    body = {"floorCount": 6, "basementFloors": 1, "unitCount": 24, "landAreaM2": 1400, "region": "Ege", "includePlans": False,
            "zoning": {"parcelAreaM2": 1400, "taks": 0.4, "kaks": 2.0, "maxFloors": 6}}  # fmt: skip
    with TestClient(app) as c:
        r = c.post("/v1/drawing/alternatives", json=body)
        assert r.status_code == 200
        b = r.json()
        assert b["perFloor"] == 4 and [a["letter"] for a in b["alternatives"]] == ["C", "F", "I"]
        small, large = b["alternatives"][0], b["alternatives"][-1]
        assert small["zoningFits"] is True and large["zoningFits"] is False and large["zoningWarnings"]
        assert small["measured"]["unitCount"] == 24 and small["plans"] is None
        assert small["cost"]["directMidTl"] < large["cost"]["directMidTl"]
        same = c.post(
            "/v1/cost/estimate",
            json={"grossAreaM2": small["measured"]["grossAreaM2"], "floorCount": 6, "unitCount": 24},
        ).json()
        assert (
            same["directCostTl"]["mid"] != small["cost"]["directMidTl"]
        )  # çizim geometrisi (taban, çevre) maliyete girer
        assert c.post("/v1/drawing/alternatives", json={**body, "floorCount": 0}).status_code == 422


@needs_catalog
@needs_drawing
def test_read_endpoint_measures_uploaded_dxf(drawn):
    folder = drawn[0]
    files = [
        {"name": p.name, "contentBase64": base64.b64encode(p.read_bytes()).decode()}
        for p in sorted(folder.glob("*.dxf"))
    ]
    with TestClient(app) as c:
        b = c.post("/v1/drawing/read", json={"files": files}).json()
        assert (
            b["measured"]["unitCount"] == 10
            and b["costRequest"]["floorCount"] == 5
            and b["cost"]["directMidTl"] > 0
        )
        assert {k.split("-")[0] for k in b["plans"]} == {"zemin", "normal", "bodrum"} and b["site"][
            "parcelM2"
        ] == pytest.approx(1200)
        bad = [{"name": "x.dxf", "contentBase64": base64.b64encode(b"DXF degil").decode()}]
        assert c.post("/v1/drawing/read", json={"files": bad}).status_code == 422
        assert (
            c.post(
                "/v1/drawing/read", json={"files": [{"name": "x.dxf", "contentBase64": "%%%"}]}
            ).status_code
            == 422
        )
