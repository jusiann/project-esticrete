"""Plan ölçümü: okunan çizimden mahal, daire, pencere, kapı, iç duvar; projede katları birleştirip metraj ve motor girdisi.

Mahal sınıfları ve blok türleri cizim_sozluk.csv'den. Ana yol: sözlükteki katman, blok ve daire sınırı. Yedekler (her biri uyarı
yazar): pencere bloğu yoksa dış duvardaki kasa dikdörtgeni, kapı bloğu yoksa kanat yayı, daire sınırı yoksa mahallerin kapı ve
açıklıkla bağlanması, mahal sınırı yoksa alan yazısı.
"""

import math
import re
from collections import Counter
from pathlib import Path

from esticrete_ai.drawing.catalog import classify, dictionary, norm, parameters, provinces
from esticrete_ai.drawing.geometry import (
    area,
    centroid,
    inside,
    interior_point,
    is_thin_rectangle,
    outline_distance,
    perimeter,
)
from esticrete_ai.drawing.reader import area_label, read, split_plans

TITLE = {"tekrar": r"TEKRAR\s*[:=]?\s*(\d+)|\(\s*(\d+)\s*ADET\s*\)", "kat_h": r"KAT\s*YUK(?:SEKLIGI|\.)?\s*[:=]?\s*([\d.,]+)",
         "plan": r"PAFTA\s*:?\s*(.+)", "il": r"\bIL\s*:\s*([A-Z ]+)", "blok": r"BLOK\s*:?\s*([A-Z0-9]+)",
         "ada": r"ADA\s*:?\s*(\d+)", "parsel": r"PARSEL\s*:?\s*(\d+)"}  # fmt: skip
KINDS = [("vaziyet", r"VAZIYET|SITE PLAN"), ("bodrum", r"BODRUM|BASEMENT"), ("cati", r"CATI|ROOF"), ("zemin", r"ZEMIN|GROUND"),
         ("normal", r"NORMAL|TIP|TYPICAL|KAT PLANI")]  # fmt: skip
COMMON = {"ortak_hol", "merdiven", "asansor", "saft", "teknik", "siginak", "otopark"}
PARQUET = {"salon", "yatak", "hol"}
CERAMIC = {"banyo", "wc", "mutfak", "balkon", "depo", "ortak_hol"}
NO_SCREED = {"asansor", "saft", "merdiven"}
NO_PLASTER = {"asansor", "saft", "balkon", "otopark"}


def _number(text: str) -> float:
    return float(text.replace(",", "."))


def title_info(raw: dict) -> dict:
    """Pafta yazılarından plan türü, adı, tekrar sayısı, kat yüksekliği, blok, ada / parsel, il."""
    found: dict = {}
    sheet = [t for t in raw["texts"] if t[0] == "PAFTA"] or raw["texts"]
    for _, text, _ in sheet:
        for line in text.split("\n"):
            s = norm(line)
            for name, pattern in TITLE.items():
                m = re.search(pattern, s)
                if m and name not in found:
                    found[name] = next(g for g in m.groups() if g).strip()
            if (
                "plan" not in found
                and re.search(r"\bPLAN(I)?\b", s)
                and not s.startswith(("PROJE", "PROJECT"))
            ):
                found["plan_baslik"] = (
                    found.get("plan_baslik") or line.strip()
                )  # "PAFTA:" etiketi olmadan "… KAT PLANI" başlığı
    if "plan" not in found and "plan_baslik" in found:
        found["plan"] = found["plan_baslik"]
    kind = next((t for t, d in KINDS if re.search(d, norm(found.get("plan", "")))), None) or next(
        (t for t, d in KINDS if re.search(d, norm(Path(raw["file"]).stem.replace("_", " ")))), None
    )
    out = {"kind": kind or "normal", "title": found.get("plan") or raw["file"], "block": found.get("blok")}
    if "tekrar" in found:
        out["repeat"] = int(found["tekrar"])
    else:
        m = re.search(
            r"(\d+)\s*\.?\s*-\s*(\d+)", norm(found.get("plan", ""))
        )  # "1-6. NORMAL KAT", "2.-5. KATLAR"
        if m:
            out["repeat"] = int(m.group(2)) - int(m.group(1)) + 1
    if "kat_h" in found:
        h = _number(found["kat_h"])
        out["floor_h"] = h / 100 if h > 10 else h
    for name in ("ada", "parsel"):
        if name in found:
            out[name] = found[name]
    if "il" in found:
        out["province"] = provinces().get(found["il"])
    return out


def rooms(raw: dict, outline) -> tuple[list[dict], list[str]]:
    """Mahaller: kapalı mahal çizgisi + içindeki ad (ve alan) yazısı; mahal çizgisi yoksa yalnız yazıdan."""
    named, area_only = [], []
    for _, text, p in [t for t in raw["texts"] if t[0] in ("YAZI", "MAHAL")]:
        lines = [s for s in text.split("\n") if s.strip()]
        name = next((s for s in lines if area_label(s) is None), None)
        a = next((area_label(s) for s in lines if area_label(s) is not None), None)
        if name:
            named.append([name.strip(), p, a])
        elif a is not None:
            area_only.append((a, p))
    for y in named:  # ad ve alan ayrı TEXT ise: 1,5 m içindeki en yakın alan yazısı
        if y[2] is None and area_only:
            a, p = min(area_only, key=lambda q: math.dist(q[1], y[1]))
            if math.dist(p, y[1]) < 1.5:
                y[2] = a
    out, warnings = [], []
    polys = [n for r, _, n in raw["polygons"] if r == "MAHAL"]
    if polys:
        for n in polys:
            labels = sorted(
                (y for y in named if inside(y[1], n)), key=lambda y: classify(y[0], "mahal") is None
            )
            name = labels[0][0] if labels else "?"
            a = area(n)
            if not labels:
                warnings.append(f"adı okunamayan mahal ({a:.2f} m²)".replace(".", ","))
            elif labels[0][2] and abs(labels[0][2] - a) > 0.02 * a + 0.05:
                warnings.append(
                    f"{name}: yazılı alan {labels[0][2]:.2f} m², çizgi alanı {a:.2f} m²".replace(".", ",")
                )
            out.append(
                {
                    "name": name,
                    "area": a,
                    "perimeter": perimeter(n),
                    "pts": n,
                    "point": interior_point(n),
                    "source": "çizgi",
                }
            )
        for m in (
            out
        ):  # delikli mahal: tamamen içinde kalan başka mahal (asansör, şaft) alandan düşülür, çevresi eklenir
            for q in out:
                if q is not m and q["area"] < m["area"] and all(inside(v, m["pts"]) for v in q["pts"]):
                    m["area"] -= q["area"]
                    m["perimeter"] += q["perimeter"]
        stray = [y for y in named if y[2] and not any(inside(y[1], n) for n in polys)]
        if stray:
            warnings.append(
                f"{len(stray)} mahal yazısı hiçbir kapalı mahal çizgisinin içinde değil (açık çizgi?): "
                + ", ".join(y[0] for y in stray[:5])
            )
    else:
        for name, p, a in named:
            if a is None:
                warnings.append(f"{name}: alanı yazılmamış, okunamadı")
                continue
            out.append(
                {"name": name, "area": a, "perimeter": None, "pts": None, "point": p, "source": "yazı"}
            )
        if out:
            warnings.append(
                f"mahal sınırı çizilmemiş: {len(out)} mahal alanı yazıdan okundu, çevreleri kare oda varsayımıyla (4√alan)"
            )
    for m in out:
        m["cls"] = classify(m["name"], "mahal") or "diger"
        m["inside"] = outline is None or inside(m["point"], outline)
    return out, warnings


def measure_plan(raw: dict) -> dict:
    """Bir kat planının ölçüsü (vaziyet planı ayrı: measure_site)."""
    P = parameters()
    blocks = dictionary()["blok"]
    info = title_info(raw)
    warnings = list(raw["warnings"])
    if info["kind"] == "vaziyet":
        return measure_site(raw, info, warnings)
    outlines = [n for r, _, n in raw["polygons"] if r == "KONTUR"] or [
        n for r, _, n in raw["polygons"] if r == "DUVAR"
    ]
    outline = max(outlines, key=area) if outlines else None
    if outline is None:
        warnings.append("kat sınırı (kontur) bulunamadı: plan ölçülemedi")
        return {"kind": info["kind"], "info": info, "warnings": warnings, "unmeasured": True}
    if not any(r == "KONTUR" for r, _, _ in raw["polygons"]):
        warnings.append("kontur katmanı yok: DUVAR katmanındaki en büyük kapalı çizgi kat sınırı sayıldı")
    mah, w = rooms(raw, outline)
    warnings += w
    units = [n for r, _, n in raw["polygons"] if r == "DAIRE"]
    for m in mah:
        m["unit"] = next((i for i, n in enumerate(units) if inside(m["point"], n)), None)
        if (
            m["cls"] == "balkon" and m["unit"] is None and units
        ):  # balkon daire sınırının dışında: en yakın daireye
            m["unit"] = min(range(len(units)), key=lambda i: outline_distance(m["point"], units[i]))
        if m["cls"] == "hol" and m["unit"] is None and (units or info["kind"] == "bodrum"):
            m["cls"] = "ortak_hol"
    window_kinds = ("balkon_kapisi", "pencere")
    door_kinds = tuple(d for d, _ in blocks if d.startswith("kapi"))
    windows, doors, door_list = [], Counter(), []
    for role, name, p, angle, width in raw["inserts"]:
        if role == "PENCERE" or (role == "?" and classify(name, "blok", window_kinds)):
            m = re.search(r"(\d{2,3})\s*[X×]\s*(\d{2,3})", norm(name))
            w_, h_ = (int(m.group(1)) / 100, int(m.group(2)) / 100) if m else (width, P["pencere_h"])
            windows.append({"name": name, "kind": classify(name, "blok", window_kinds) or "pencere", "width": w_, "height": h_,
                            "point": p, "angle": angle, "source": "blok adı" if m else "blok genişliği"})  # fmt: skip
        elif role == "KAPI" or (role == "?" and classify(name, "blok", door_kinds)):
            kind = classify(name, "blok", door_kinds) or "kapi_oda"
            nums = re.findall(r"(\d{2,3})", norm(name))
            doors[kind] += 1
            door_list.append(
                {
                    "name": name,
                    "kind": kind,
                    "width": int(nums[-1]) / 100 if nums else P["kapi_en"],
                    "point": p,
                    "angle": angle,
                }
            )
    if not windows:
        windows, w = _windows_from_frames(raw, outline)
        warnings += w
    if not door_list:
        door_list, w = _doors_from_arcs(raw)
        warnings += w
        for q in door_list:
            doors[q["kind"]] += 1
    if any(p["source"] not in ("blok adı", "çizgi (blok yok)") for p in windows):
        warnings.append(
            f"{sum(p['source'] != 'blok adı' for p in windows)} pencerenin yüksekliği adında yok: {P['pencere_h']:g} m varsayıldı"
        )
    A, L = area(outline), perimeter(outline)
    inner = [m for m in mah if m["inside"]]
    wall_t = P["dis_duvar_m"]
    if inner and all(m["perimeter"] for m in inner):
        # mahal çevreleri iç duvarı iki yüzünden, dış duvarı bir yüzünden sayar → (Σ çevre − iç kontur çevresi) / 2
        inner_wall, inner_wall_source = (
            max(0.0, (sum(m["perimeter"] for m in inner) - (L - 8 * wall_t)) / 2),
            "mahal çevreleri",
        )
    else:  # kontur dışındaki çizgiler (balkon, çıkma) iç duvara girmez

        def on_or_inside(q):
            return inside(q, outline) or outline_distance(q, outline) < 0.02

        total = sum(math.dist(a, b) for r, a, b in raw["lines"]
                    if r == "DUVAR" and on_or_inside(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)))  # fmt: skip
        inner_wall = max(0.0, (total - L - (L - 8 * wall_t)) / 2) if total else None
        inner_wall_source = "duvar çizgileri" if total else "ölçülemedi"
    for m in mah:
        if m["perimeter"] is None:
            m["perimeter"] = 4 * math.sqrt(m["area"])
    classes = Counter(m["cls"] for m in inner)
    groups = [] if units else _group_units(mah, door_list)
    if groups:
        for i, g in enumerate(groups):
            for m in g:
                m["unit"] = i
        warnings.append(
            f"daire sınırı yok: {len(groups)} daire mahallerin kapı ve açıklıkla bağlanmasından bulundu"
        )
    if units:
        unit_count, unit_source = len(units), "daire sınırı"
    elif groups:
        unit_count, unit_source = len(groups), "mahal bağlantısı"
    elif doors["kapi_daire"]:
        unit_count, unit_source = doors["kapi_daire"], "daire giriş kapısı"
    else:
        unit_count, unit_source = classes["mutfak"], "mutfak sayısı"
    beds = Counter(m["unit"] for m in mah if m["cls"] == "yatak" and m["unit"] is not None)
    if units:
        types = Counter(f"{beds[i]}+1" for i in range(len(units)))
    elif groups:
        types = Counter(f"{sum(m['cls'] == 'yatak' for m in g)}+1" for g in groups)
    else:
        types = (
            Counter({f"{round(classes['yatak'] / unit_count)}+1": unit_count}) if unit_count else Counter()
        )
    columns = [n for r, _, n in raw["polygons"] if r == "KOLON"]
    return {"kind": info["kind"], "info": info, "outline": outline, "area_m2": A, "perimeter_m": L, "rooms": mah, "units": units,
            "unit_count": unit_count, "unit_source": unit_source, "unit_types": dict(types), "unit_summary": unit_summary(mah, units),
            "windows": windows, "window_m2": sum(p["width"] * p["height"] for p in windows), "doors": dict(doors), "door_list": door_list,
            "door_opening_m2": sum(q["width"] * P["kapi_h"] for q in door_list), "inner_wall_m": inner_wall,
            "inner_wall_source": inner_wall_source, "wall_footprint_m2": A - sum(m["area"] for m in inner), "columns": len(columns),
            "column_m2": sum(area(n) for n in columns), "classes": dict(classes), "stairs": classes["merdiven"],
            "elevators": classes["asansor"], "wall_lines": [(a, b) for r, a, b in raw["lines"] if r == "DUVAR"], "warnings": warnings}  # fmt: skip


def _windows_from_frames(raw: dict, outline) -> tuple[list[dict], list[str]]:
    """Pencere bloğu yoksa: dış duvar üzerindeki ince dikdörtgen (kasa) pencere sayılır; en = uzun kenar."""
    h = parameters()["pencere_h"]
    out = []
    for r, _, n in raw["polygons"]:
        if r in ("?", "PENCERE") and is_thin_rectangle(n) and outline_distance(centroid(n), outline) <= 0.5:
            sides = sorted(math.dist(n[i - 1], n[i]) for i in range(4))
            out.append({"name": "çizgi", "kind": "pencere", "width": sides[3], "height": h, "point": centroid(n), "angle": 0.0,
                        "source": "çizgi (blok yok)"})  # fmt: skip
    msg = f"pencere bloğu yok: {len(out)} pencere dış duvardaki kasa dikdörtgeninden sayıldı, yüksekliği {h:g} m varsayıldı"
    return out, [msg] if out else []


def _doors_from_arcs(raw: dict) -> tuple[list[dict], list[str]]:
    """Kapı bloğu yoksa: kanat yayı (yarıçap 0,6–1,3 m, yaklaşık çeyrek daire) bir oda kapısı; en = yarıçap."""
    out = []
    for r, c, radius, a0, a1 in raw.get("arcs", []):
        if r in ("?", "KAPI") and 0.6 <= radius <= 1.3 and 60 <= (a1 - a0) % 360 <= 120:
            out.append({"name": "yay", "kind": "kapi_oda", "width": radius, "point": c, "angle": a0})
    msg = f"kapı bloğu yok: {len(out)} kapı kanat yayından sayıldı (türü ayırt edilemez, oda kapısı sayıldı)"
    return out, [msg] if out else []


def _group_units(mah: list[dict], doors: list[dict]) -> list[list[dict]]:
    """Daire sınırı yoksa: aralarında duvar olmayan (≤ 5 cm) ya da bir kapının iki yanındaki (≤ 35 cm) mahaller aynı dairedendir;
    ortak alanlar ve daire giriş kapıları bağlamaz. İçinde mutfak ya da yatak odası olan her bileşen bir daire."""
    m = [x for x in mah if x.get("pts") and x["cls"] not in COMMON and x["inside"]]
    if len(m) < 2:
        return []

    def gap(a, b):
        return min(outline_distance(p, b["pts"]) for p in a["pts"])

    parent = list(range(len(m)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(m)):
        for j in range(i + 1, len(m)):
            if min(gap(m[i], m[j]), gap(m[j], m[i])) <= 0.05:
                parent[root(i)] = root(j)
    for q in doors:
        if q["kind"] == "kapi_daire":
            continue
        side = [
            i
            for i, x in enumerate(m)
            if outline_distance(q["point"], x["pts"]) <= 0.35 or inside(q["point"], x["pts"])
        ]
        for i in side[1:]:
            parent[root(i)] = root(side[0])
    comps: dict[int, list] = {}
    for i, x in enumerate(m):
        comps.setdefault(root(i), []).append(x)
    return [g for g in comps.values() if any(x["cls"] in ("mutfak", "yatak") for x in g)]


def unit_summary(mah: list[dict], units) -> list[dict]:
    """Daire başına: tip (yatak odası + 1), net alan (balkon hariç), balkon, daire sınırı alanı (iç duvarlar dahil)."""
    out = []
    for i, n in enumerate(units):
        m = [x for x in mah if x["unit"] == i]
        out.append({"no": i + 1, "type": f"{sum(x['cls'] == 'yatak' for x in m)}+1", "net_m2": sum(x["area"] for x in m if x["cls"] != "balkon"),
                    "balcony_m2": sum(x["area"] for x in m if x["cls"] == "balkon"), "gross_m2": area(n), "point": interior_point(n)})  # fmt: skip
    return out


def measure_site(raw: dict, info: dict, warnings: list[str]) -> dict:
    def polys(role):
        return [n for r, _, n in raw["polygons"] if r == role]

    parcel = max(polys("ARSA"), key=area, default=None)
    if parcel is None:
        warnings.append("parsel sınırı (ARSA katmanı) bulunamadı")
    footprints = polys("OTURUM")
    return {"kind": "vaziyet", "info": info, "parcel": parcel, "parcel_m2": area(parcel) if parcel else None, "footprints": footprints,
            "blocks": len(footprints) or None, "parking": len(polys("OTOPARK")), "landscape_m2": sum(area(n) for n in polys("PEYZAJ")),
            "pool": polys("HAVUZ"), "play": polys("OYUN"), "landscape": polys("PEYZAJ"), "parking_spaces": polys("OTOPARK"),
            "warnings": warnings}  # fmt: skip


def measure_project(paths, layer_roles: dict[str, str] | None = None) -> dict:
    """Bir projenin bütün paftaları (kat planları + vaziyet) → katları birleştirilmiş ölçü (quantities), planlar, uyarılar."""
    P = parameters()
    plans = [measure_plan(r) for path in paths for r in split_plans(read(path, layer_roles))]
    site = next((p for p in plans if p["kind"] == "vaziyet"), None)
    floors = [p for p in plans if p["kind"] != "vaziyet" and not p.get("unmeasured")]
    warnings = [f"{p['info']['title']}: {u}" for p in plans for u in p["warnings"]]
    blocks = (site or {}).get("blocks") or 1
    if site and site["blocks"] and site["blocks"] > 1 and not any(p["info"].get("block") for p in floors):
        warnings.append(
            f"vaziyette {blocks} blok var, kat planlarında blok adı yok: bloklar aynı plan sayıldı"
        )
    for p in floors:
        if "repeat" not in p["info"]:
            warnings.append(f"{p['info']['title']}: tekrar sayısı yazılmamış, 1 sayıldı")
        p["n"] = p["info"].get("repeat", 1) * blocks
    heights = [p["info"]["floor_h"] for p in floors if "floor_h" in p["info"]]
    h0 = Counter(heights).most_common(1)[0][0] if heights else 3.0
    if not heights:
        warnings.append("kat yüksekliği paftada yazılmamış: 3,00 m varsayıldı")
    elif len(set(heights)) > 1:
        warnings.append("planlarda farklı kat yükseklikleri var (" + ", ".join(sorted({f"{x:.2f}".replace(".", ",") for x in heights}))
                        + " m): cephe ve iç yüzeyler plan başına kendi yüksekliğiyle")  # fmt: skip
    for p in floors:
        p["h"] = p["info"].get("floor_h", h0)
    seen = {}
    for p in floors:  # aynı plan iki dosyada (kopya): uyar
        key = (p["kind"], round(p["area_m2"], 1), len(p["rooms"]), len(p["windows"]))
        if key in seen:
            warnings.append(
                f"{p['info']['title']} ile {seen[key]} aynı görünüyor (alan, mahal, pencere): kopya mı? İkisi de sayıldı"
            )
        seen.setdefault(key, p["info"]["title"])
    above = [p for p in floors if p["kind"] in ("zemin", "normal")]
    below = [p for p in floors if p["kind"] == "bodrum"]
    h = sum(p["h"] * p["n"] for p in above) / max(1, sum(p["n"] for p in above)) if above else h0

    def net_h(p):
        return p["h"] - P["doseme_m"]

    def total(f, ps=floors):
        return sum(f(p) * p["n"] for p in ps)

    def rooms_of(p, cls=None, exclude=()):
        return [
            m
            for m in p["rooms"]
            if (m["inside"] or m["cls"] == "balkon")
            and (cls is None or m["cls"] in cls)
            and m["cls"] not in exclude
        ]

    def area_of(p, cls=None, exclude=()):
        return sum(m["area"] for m in rooms_of(p, cls, exclude))

    doors = sorted({t for p in floors for t in p["doors"]})
    q = {
        "floor_count": sum(p["n"] for p in above) // blocks, "basement_floors": sum(p["n"] for p in below) // blocks,
        "block_count": blocks, "gross_area_m2": total(lambda p: p["area_m2"]), "unit_count": int(total(lambda p: p["unit_count"])),
        "floor_height_m": h,
        "footprint_block_m2": max((p["area_m2"] for p in below + [x for x in above if x["kind"] == "zemin"] or above), default=None),
        "facade_m2": total(lambda p: p["perimeter_m"] * p["h"], above), "window_m2": total(lambda p: p["window_m2"]),
        "window_above_m2": total(lambda p: p["window_m2"], above), "window_count": total(lambda p: len(p["windows"])),
        "inner_wall_m": total(lambda p: p["inner_wall_m"] or 0),
        # iç duvar: uzunluk × net yükseklik − kapı boşlukları
        "inner_wall_m2": total(lambda p: max(0.0, (p["inner_wall_m"] or 0) * net_h(p) - p["door_opening_m2"])),
        "screed_m2": total(lambda p: area_of(p, exclude=NO_SCREED)), "ceramic_m2": total(lambda p: area_of(p, CERAMIC)),
        "parquet_m2": total(lambda p: area_of(p, PARQUET)), "ceiling_m2": total(lambda p: area_of(p, exclude=NO_PLASTER)),
        # iç sıva: duvar yüzleri (çevre × net yükseklik) + tavan − pencere (iç yüz) − kapı boşlukları (iki yüz)
        "plaster_m2": total(lambda p: max(0.0, sum(m["perimeter"] * net_h(p) + m["area"] for m in rooms_of(p, exclude=NO_PLASTER))
                                          - p["window_m2"] - 2 * p["door_opening_m2"])),
        "wall_tile_m2": total(lambda p: sum(m["perimeter"] * min(P["fayans_h"], net_h(p)) for m in rooms_of(p, {"banyo", "wc"}))),
        "bathrooms": total(lambda p: len(rooms_of(p, {"banyo"}))), "toilets": total(lambda p: len(rooms_of(p, {"wc"}))),
        "rooms": total(lambda p: len(rooms_of(p, {"salon", "yatak"}))),
        # bina giriş kapısı bloğu başına bir kez (zemini de kapsayan tip kat tekrar sayısıyla çarpılmaz)
        "doors": {t: (max(p["doors"].get(t, 0) for p in floors) * blocks if t == "kapi_bina" else total(lambda p, t=t: p["doors"].get(t, 0)))
                  for t in doors},
        "elevators_per_block": max((p["elevators"] for p in above), default=0), "stairs_per_block": max((p["stairs"] for p in above), default=0),
        "shelter_m2": total(lambda p: area_of(p, {"siginak"})), "closed_parking_m2": total(lambda p: area_of(p, {"otopark"})),
        "balcony_m2": total(lambda p: area_of(p, {"balkon"})), "columns_per_floor": max((p["columns"] for p in above), default=0),
    }  # fmt: skip
    types = Counter()
    for p in floors:
        for t, n in p["unit_types"].items():
            types[t] += n * p["n"]
    q["unit_type"] = types.most_common(1)[0][0] if types else None  # maliyet tek tip alır; dağılım ayrı
    q["unit_types"] = dict(types.most_common())
    q["perimeter_block_m"] = next(
        (p["perimeter_m"] for p in sorted(below + above, key=lambda x: -x["area_m2"])), None
    )
    features = []
    if site:
        q["land_area_m2"], q["open_parking"] = site["parcel_m2"], site["parking"]
        features += (
            ["Yüzme Havuzu"] * bool(site["pool"])
            + ["Çocuk Oyun Alanı"] * bool(site["play"])
            + ["Peyzaj"] * bool(site["landscape"])
        )
    if q["closed_parking_m2"]:
        features.append("Kapalı Otopark")
    q["features"] = features
    q["province"] = next((p["info"]["province"] for p in plans if p["info"].get("province")), None)
    return {"quantities": q, "plans": plans, "warnings": warnings}
