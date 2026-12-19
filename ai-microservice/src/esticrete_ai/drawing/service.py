"""Çizim işleri servise: yüklenen DXF'lerin ölçümü ve plan alternatifleri (çiz → oku → imar → süre ve maliyet).

Alternatifler tek blok için çizilir (arsa blok başına); ölçüler blok sayısıyla çarpılır. Her alternatif çizim okuyucuyla ölçülür,
ölçülen değerler imar sınırlarıyla denetlenir ve maliyet ile süre modeline aynı değerlerle girer.
"""

import tempfile
from pathlib import Path

from esticrete_ai.cost.estimate import estimate
from esticrete_ai.drawing.catalog import alternatives as alternative_rows
from esticrete_ai.drawing.check import cost_inputs, findings
from esticrete_ai.drawing.generator import floors_per_unit_count, generate
from esticrete_ai.drawing.measure import measure_project
from esticrete_ai.zoning import Zoning, ZoningError
from esticrete_ai.zoning import check as zoning_check
from esticrete_ai.zoning import limits as zoning_limits


def _r(v, n=2):
    return round(float(v), n)


def _pts(poly):
    return [[_r(x), _r(y)] for x, y in poly]


def plan_geometry(p: dict) -> dict:
    """Bir kat planının çizilecek geometrisi (metre) ve özet sayıları."""
    return {
        "kind": p["kind"], "areaM2": _r(p["area_m2"]), "perimeterM": _r(p["perimeter_m"]), "outline": _pts(p["outline"]),
        "rooms": [{"name": m["name"], "cls": m["cls"], "unit": m["unit"], "areaM2": _r(m["area"]), "outline": _pts(m["pts"]) if m["pts"] else []}
                  for m in p["rooms"]],
        "units": [_pts(u) for u in p["units"]],
        "unitInfo": [{"no": u["no"], "type": u["type"], "netM2": _r(u["net_m2"]), "grossM2": _r(u["gross_m2"]), "balconyM2": _r(u["balcony_m2"]),
                      "at": [_r(u["point"][0]), _r(u["point"][1])]} for u in p["unit_summary"]],
        "windows": [{"x": _r(w["point"][0]), "y": _r(w["point"][1]), "width": _r(w["width"]), "angle": round(w["angle"])} for w in p["windows"]],
        "doors": [{"x": _r(d["point"][0]), "y": _r(d["point"][1]), "width": _r(d["width"]), "angle": round(d["angle"]), "kind": d["kind"]}
                  for d in p["door_list"]],
        "windowM2": _r(p["window_m2"]), "doorCounts": p["doors"], "classes": p["classes"], "stairs": p["stairs"], "elevators": p["elevators"],
        "columns": p["columns"], "innerWallM": _r(p["inner_wall_m"] or 0), "repeat": p["info"].get("repeat", 1),
    }  # fmt: skip


def site_geometry(p: dict) -> dict:
    return {"parcel": _pts(p["parcel"]) if p["parcel"] else [], "parcelM2": _r(p["parcel_m2"] or 0),
            "footprints": [_pts(n) for n in p["footprints"]], "parking": [_pts(n) for n in p["parking_spaces"]], "parkingCount": p["parking"]}  # fmt: skip


def summary(q: dict, plans: list[dict]) -> dict:
    # planlar tek bloğun katlarıdır; net alan tüm bloklar için toplanır (daire sayısı ve brüt alan da toplamdır)
    net = q["block_count"] * sum(
        u["net_m2"] * p["n"] for p in plans if p.get("unit_summary") and "n" in p for u in p["unit_summary"]
    )
    return {
        "grossAreaM2": _r(q["gross_area_m2"]), "unitCount": q["unit_count"], "floorCount": q["floor_count"], "basementFloors": q["basement_floors"],
        "blockCount": q["block_count"], "footprintM2": _r(q["footprint_block_m2"] or 0), "facadeM2": _r(q["facade_m2"]), "windowM2": _r(q["window_m2"]),
        "windowCount": q["window_count"], "innerWallM": _r(q["inner_wall_m"]), "screedM2": _r(q["screed_m2"]), "ceramicM2": _r(q["ceramic_m2"]),
        "parquetM2": _r(q["parquet_m2"]), "plasterM2": _r(q["plaster_m2"]), "bathrooms": q["bathrooms"], "toilets": q["toilets"], "rooms": q["rooms"],
        "doors": q["doors"], "elevators": q["elevators_per_block"], "stairs": q["stairs_per_block"], "shelterM2": _r(q["shelter_m2"]),
        "balconyM2": _r(q["balcony_m2"]), "closedParkingM2": _r(q["closed_parking_m2"]), "openParking": q.get("open_parking"),
        "landAreaM2": _r(q["land_area_m2"]) if q.get("land_area_m2") else None, "floorHeightM": _r(q["floor_height_m"]),
        "unitType": q["unit_type"], "unitTypes": q["unit_types"], "netUnitM2": _r(net),
    }  # fmt: skip


def _scaled(q: dict, blocks: int) -> dict:
    """Tek blok ölçüsünü blok sayısına çıkarır (blok başına değerler aynı kalır)."""
    if blocks == 1:
        return q
    per_block = {"floor_count", "basement_floors", "floor_height_m", "footprint_block_m2", "elevators_per_block", "stairs_per_block",
                 "columns_per_floor", "unit_type", "perimeter_block_m", "features", "province", "land_area_m2", "open_parking"}  # fmt: skip
    out = {}
    for k, v in q.items():
        if k in per_block or v is None:
            out[k] = v
        elif k == "doors":
            out[k] = {t: n * blocks for t, n in v.items()}
        elif k == "unit_types":
            out[k] = {t: n * blocks for t, n in v.items()}
        elif isinstance(v, int | float):
            out[k] = v * blocks
        else:
            out[k] = v
    out["block_count"] = blocks
    for k in ("land_area_m2", "open_parking"):
        if q.get(k) is not None:
            out[k] = q[k] * blocks
    return out


def cost_of(inputs: dict, price_month: str = "2026-10") -> dict:
    """Ölçüden maliyet: doğrudan maliyet orta değeri, TL/m², Türk referans bandı (yuvarlanmış)."""
    m = estimate(inputs, price_month=price_month)["maliyet"]
    band = m["turk_bandi"]
    return {"directMidTl": round(m["dogrudan"]["orta"], -4), "tlPerM2": round(m["dogrudan_tl_m2"], -2),
            "bandLowTl": round(band["dogrudan"]["alt"], -4) if band else None, "bandHighTl": round(band["dogrudan"]["ust"], -4) if band else None}  # fmt: skip


def read_drawings(paths, layer_roles=None, quality="standart", price_month="2026-10") -> dict:
    s = measure_project(paths, layer_roles)
    q = s["quantities"]
    plans = [p for p in s["plans"] if p["kind"] != "vaziyet" and not p.get("unmeasured")]
    if not plans:
        return {
            "measured": None,
            "plans": {},
            "site": None,
            "findings": [],
            "costInputs": None,
            "cost": None,
            "warnings": s["warnings"],
        }
    inputs = cost_inputs(q, quality)
    site = next((p for p in s["plans"] if p["kind"] == "vaziyet"), None)
    return {"measured": summary(q, s["plans"]), "plans": {f"{p['kind']}-{i}": plan_geometry(p) for i, p in enumerate(plans)},
            "site": site_geometry(site) if site else None, "findings": findings(q, inputs), "costInputs": inputs,
            "cost": cost_of(inputs, price_month), "warnings": s["warnings"]}  # fmt: skip


def plan_alternatives(
    floors: int,
    basement: int,
    blocks: int,
    units: int | None,
    land_m2: float | None,
    province: str,
    region: str,
    quality: str,
    zoning: Zoning | None,
    duration_model,
    letters=None,
    floor_h: float = 3.0,
    amenities=(),
    ownership: str = "private",
    price_month: str = "2026-10",
) -> dict:
    """Plan alternatifleri: daire sayısı verildiyse katta daireye uyan düzenler, verilmediyse hepsi (ya da letters)."""
    if units:
        per_floor, raw, chosen = floors_per_unit_count(units, floors, blocks)
    else:
        per_floor, raw, chosen = None, None, list(alternative_rows())
    if letters:
        chosen = [a for a in chosen if a in letters] or list(letters)
    land_block = land_m2 / blocks if land_m2 else None
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for letter in chosen:
            notes = []
            try:
                folder, row, _ = generate(
                    "plan", letter, floors, basement, floor_h, province, land_block, tmp
                )
            except ValueError as e:
                if not land_block:
                    out.append({"letter": letter, "name": alternative_rows()[letter]["ad"], "error": str(e)})
                    continue
                notes.append(f"vaziyet çizilmedi: {e}")
                folder, row, _ = generate("plan", letter, floors, basement, floor_h, province, None, tmp)
            s = measure_project(sorted(folder.glob("*.dxf")))
            q = _scaled(s["quantities"], blocks)
            inputs = cost_inputs(q, quality)
            if land_m2:
                inputs["arsa_m2"] = land_m2
            dur = duration_model.predict_one(gross_area_m2=q["gross_area_m2"], unit_count=q["unit_count"], block_count=blocks,
                                             region=region, ownership=ownership, amenities=tuple(amenities)) if duration_model else None  # fmt: skip
            zoning_warnings, fits = [], None
            if zoning is not None and not zoning.empty():
                try:
                    lim = zoning_limits(zoning, blocks=blocks, height=floor_h)
                    # emsal karşılaştırması zemin üstü alanla (bodrum katlar çoğunlukla emsal dışı; PAİY m.5/5)
                    above = blocks * sum(
                        p["area_m2"] * p["n"]
                        for p in s["plans"]
                        if p["kind"] in ("zemin", "normal") and "n" in p
                    )
                    zoning_warnings = zoning_check({"kat_sayisi": floors, "kapali_alan_m2": above, "taban_alani_m2": q["footprint_block_m2"],
                                                    "blok_sayisi": blocks, "bina_yuksekligi_m": floor_h * floors}, lim, zoning)  # fmt: skip
                    fits = not zoning_warnings
                except ZoningError as e:
                    zoning_warnings = [f"imar: {e}"]
            plans = {p["kind"]: p for p in s["plans"]}
            typical = plans.get("normal") or plans.get("zemin")
            out.append({
                "letter": letter, "name": row["ad"], "description": row["aciklama"], "perFloor": int(row["daire_kat"]),
                "measured": summary(q, s["plans"]), "findings": findings(q, inputs), "costInputs": inputs,
                "cost": cost_of(inputs, price_month),
                "duration": None if dur is None else {"quarters": dur.quarters, "interval50": list(dur.interval_50), "interval80": list(dur.interval_80)},
                "zoningFits": fits, "zoningWarnings": zoning_warnings, "notes": notes,
                "plans": {k: plan_geometry(v) for k, v in plans.items() if k in ("zemin", "normal", "bodrum")},
                "site": site_geometry(plans["vaziyet"]) if "vaziyet" in plans else None, "typical": typical["kind"] if typical else None,
            })  # fmt: skip
    return {"perFloor": per_floor, "perFloorRaw": None if raw is None else round(raw, 2), "alternatives": out}


def save_uploads(files: list[tuple[str, bytes]], folder: Path) -> list[Path]:
    paths = []
    for i, (name, content) in enumerate(files):
        safe = Path(name).name or f"plan_{i}.dxf"
        path = folder / f"{i:02d}_{safe}"
        path.write_bytes(content)
        paths.append(path)
    return paths
