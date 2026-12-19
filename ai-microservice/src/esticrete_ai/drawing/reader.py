"""DXF okuyucu: model alanındaki varlıkları katman rolleriyle (cizim_sozluk.csv) okur, birimi metreye çevirir.

DWG okunmaz (AutoCAD'de "Farklı kaydet → DXF"). Yedek yollar, gerçek çizimlerde görülen bozulmalar için (bozuk çizim seti,
experiments/drawing_measure.py): katman ayrımı yoksa roller geometriden ve mahal yazılarından çıkarılır; birim başlıkta yanlış ya
da yoksa mahal alan yazılarından ve bina ölçeğinden bulunur; tek dosyada yan yana çizilmiş katlar ayrılır. Her yedek uyarı yazar.
"""

import math
import re
from collections import Counter
from pathlib import Path

from esticrete_ai.drawing.catalog import classify, norm
from esticrete_ai.drawing.geometry import area, centroid, inside, is_thin_rectangle

INSUNITS = {1: 0.0254, 2: 0.3048, 4: 0.001, 5: 0.01, 6: 1.0}  # $INSUNITS → metre
CANDIDATE_UNITS = {1.0: "metre", 0.01: "cm", 0.001: "mm", 0.0254: "inç"}
AREA_LABEL = re.compile(
    r"(\d[\d.]*,\d+|\d+\.\d+|\d+)\s*M\s*(?:2|²|\^2)|\bA\s*=\s*(\d[\d.]*,\d+|\d+\.\d+|\d+)"
)


def area_label(text: str) -> float | None:
    """Mahal yazısındaki alan ("12,40 m²", "A=12.4")."""
    m = AREA_LABEL.search(norm(text))
    if not m:
        return None
    g = m.group(1) or m.group(2)
    return float(g.replace(".", "").replace(",", ".") if "," in g else g)


def _opening(role: str, name: str) -> bool:
    """Pencere / kapı bloğu mu: katmanı PENCERE / KAPI ya da (katmanı tanınmayan) blok adı pencere / kapı deseni."""
    return role in ("PENCERE", "KAPI") or (role == "?" and classify(name, "blok") is not None)


def _walk(entities, role_of, parent=None, depth=0):
    """Model alanını gezer; pencere / kapı dışındaki blokları açar (iç içe blok). Blok içinde "0" katmanı bloğun katmanını alır."""
    for e in entities:
        layer = e.dxf.layer
        if layer == "0" and parent:
            layer = parent
        if e.dxftype() == "INSERT" and not _opening(role_of(layer), e.dxf.name):
            if role_of(layer) != "YOK" and depth < 8:
                try:
                    yield from _walk(e.virtual_entities(), role_of, layer, depth + 1)
                except Exception:  # noqa: BLE001 (bozuk blok tanımı: atlanır)
                    pass
            continue
        yield e, layer


def _block_width(doc, name: str) -> float:
    try:
        xs = []
        for e in doc.blocks.get(name):
            if e.dxftype() == "LINE":
                xs += [e.dxf.start.x, e.dxf.end.x]
            elif e.dxftype() == "LWPOLYLINE":
                xs += [p[0] for p in e.get_points("xy")]
        return max(xs) - min(xs) if xs else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def read(path, layer_roles: dict[str, str] | None = None) -> dict:
    """Ham okuma: rollü çokgen, çizgi, yazı, blok ve yay listeleri (metre), birim, uyarılar."""
    import ezdxf

    doc = ezdxf.readfile(path)
    warnings = []
    header_units = doc.header.get("$INSUNITS", 0)
    roles: dict[str, str] = {}

    def role_of(name: str) -> str:
        if name not in roles:
            roles[name] = (layer_roles or {}).get(name) or classify(name, "katman") or "?"
        return roles[name]

    for layer in doc.layers:
        role_of(layer.dxf.name)
    polys, lines, texts, inserts, arcs, bulged = [], [], [], [], [], set()
    counts = Counter()
    for e, layer in _walk(doc.modelspace(), role_of):
        kind, role = e.dxftype(), role_of(layer)
        counts[role] += 1
        if kind == "LWPOLYLINE":
            pts = [
                (v.x, v.y) for v in e.vertices_in_wcs()
            ]  # OCS → WCS (aynalı blok patlatılınca extrusion −Z olur)
            if any(abs(p[0]) > 1e-9 for p in e.get_points("b")):
                bulged.add(layer)
            polys.append((role, layer, pts, bool(e.closed)))
        elif kind == "POLYLINE" and e.is_2d_polyline:
            ocs = e.ocs()
            polys.append(
                (
                    role,
                    layer,
                    [(v.x, v.y) for v in (ocs.to_wcs(x.dxf.location) for x in e.vertices)],
                    bool(e.is_closed),
                )
            )
        elif kind == "LINE":
            lines.append((role, (e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)))
        elif kind in ("TEXT", "MTEXT"):
            text = e.dxf.text if kind == "TEXT" else e.plain_text()
            aligned = kind == "TEXT" and (e.dxf.halign or e.dxf.valign) and e.dxf.hasattr("align_point")
            p = (
                e.ocs().to_wcs(e.dxf.align_point if aligned else e.dxf.insert)
                if kind == "TEXT"
                else e.dxf.insert
            )
            texts.append((role, text, (p.x, p.y)))
        elif kind == "ARC":
            c = e.ocs().to_wcs(e.dxf.center)
            arcs.append((role, (c.x, c.y), e.dxf.radius, e.dxf.start_angle, e.dxf.end_angle))
        elif kind == "INSERT":
            width = _block_width(doc, e.dxf.name)
            inserts.append(
                (
                    role,
                    e.dxf.name,
                    (e.dxf.insert.x, e.dxf.insert.y),
                    e.dxf.rotation,
                    width * abs(e.dxf.xscale),
                )
            )
    warnings += [f"{layer}: yaylı (bulge) çizgi düz kenarla okundu" for layer in sorted(bulged)]
    k, w = choose_unit(header_units, polys, texts)
    warnings += w

    def scale(p):
        return (float(p[0]) * k, float(p[1]) * k)

    lines = [
        (r, scale(a), scale(b)) for r, a, b in lines
    ]  # LINE varlıkları; açık çoklu çizgi parçaları aşağıda (zaten ölçekli)
    closed_polys, open_count = [], 0
    for role, layer, pts, closed in polys:
        pts = [scale(p) for p in pts]
        if len(pts) > 3 and math.dist(pts[0], pts[-1]) < 0.005:  # uçları 5 mm'den yakın: kapalı sayılır
            pts, closed = pts[:-1], True
            if math.dist(pts[0], pts[-1]) < 1e-9:
                pts = pts[:-1]
        if closed and len(pts) >= 3:
            closed_polys.append((role, layer, pts))
        else:
            lines += [(role, pts[i - 1], pts[i]) for i in range(1, len(pts))]
            if role in ("MAHAL", "KONTUR", "DAIRE") and len(pts) > 2:
                open_count += 1
    if open_count:
        warnings.append(
            f"{open_count} açık çizgi mahal / kontur / daire katmanında: kapalı sayılmadı (uçlar 5 mm'den uzak)"
        )
    unique, seen, repeated = [], set(), 0
    for role, layer, pts in closed_polys:  # üst üste çizilmiş aynı çokgen bir kez sayılır
        key = (role, round(area(pts), 2), tuple(round(x, 2) for x in centroid(pts)))
        if key in seen:
            repeated += 1
            continue
        seen.add(key)
        unique.append((role, layer, pts))
    if repeated:
        warnings.append(f"{repeated} çokgen üst üste iki kez çizilmiş: bir kez sayıldı")
    texts = [(r, t, scale(p)) for r, t, p in texts]
    inserts = [(r, name, scale(p), float(angle), float(width) * k) for r, name, p, angle, width in inserts]
    arcs = [(r, scale(c), radius * k, a0, a1) for r, c, radius, a0, a1 in arcs]
    unknown = counts["?"] / max(1, sum(counts.values()))
    if unknown > 0.5 and not any(r in ("KONTUR", "DUVAR", "MAHAL") for r, _, _ in unique):
        unique, lines, texts = _infer_roles(unique, lines, texts)
        warnings.append(
            "katman ayrımı yok: kat sınırı, mahal, daire ve duvar rolleri geometriden ve mahal yazılarından çıkarıldı (2026-10-30)"
        )
    if unknown > 0.5 and not any(r in ("KONTUR", "DUVAR", "MAHAL") for r, _, _ in unique):
        names = sorted(a for a, v in roles.items() if v == "?")
        warnings.append(f"varlıkların %{100 * unknown:.0f}'i tanınmayan katmanlarda ({', '.join(names[:6])}): "
                        "--katman \"KATMAN=ROL\" ile eşleyin")  # fmt: skip
    return {"file": Path(path).name, "unit_m": k, "layers": roles, "counts": dict(counts), "polygons": unique, "lines": lines,
            "texts": texts, "inserts": inserts, "arcs": arcs, "warnings": warnings}  # fmt: skip


def _infer_roles(polygons, lines, texts):
    """Katman ayrımı olmayan çizim: mahal yazısı YAZI, pafta satırları PAFTA; en büyük kapalı çizgi KONTUR; içinde tek mahal adı
    olan kapalı çizgi MAHAL, birden çok mahal adı olan DAIRE; adsız kapalı çizgi ve çizgiler DUVAR (ince dikdörtgen pencere adayı)."""
    title = re.compile(r"PAFTA|PROJE|PROJECT|OLCEK|SCALE|TEKRAR|KAT\s*YUK|KAYNAK|BLOK\s*:")
    new_texts = [
        (("PAFTA" if title.search(norm(t)) else "YAZI") if r == "?" else r, t, p) for r, t, p in texts
    ]
    names = [p for r, t, p in new_texts if r == "YAZI" and not norm(t).startswith(("DAIRE", "UNIT", "APART"))
             and any(classify(s, "mahal") or area_label(s) for s in t.split("\n"))]  # fmt: skip
    unknown = [(r, layer, pts) for r, layer, pts in polygons if r == "?"]
    largest = max(unknown, key=lambda v: area(v[2]), default=None)
    out = []
    for r, layer, pts in polygons:
        if r == "?":
            n = sum(1 for p in names if inside(p, pts))
            r = (
                "KONTUR"
                if largest is not None and pts is largest[2]
                else "MAHAL"
                if n == 1
                else "DAIRE"
                if n >= 2
                else "DUVAR"
            )
            if r == "DUVAR" and is_thin_rectangle(pts):
                r = "?"  # pencere kasası adayı: ölçümde pencere yedeğine bırakılır
        out.append((r, layer, pts))
    return out, [("DUVAR" if r == "?" else r, a, b) for r, a, b in lines], new_texts


def choose_unit(header_units, polys, texts) -> tuple[float, list[str]]:
    """Birim: başlık ($INSUNITS) önce; iki sağlama: mahal alan yazıları çokgen alanlarıyla hangi birimde tutuyor ve en büyük kapalı
    çizginin boyu bina ölçeğinde mi (5–300 m). Başlık yanlışsa düzeltilip uyarılır."""
    warnings = []
    closed = [pts for _, _, pts, c in polys if c and len(pts) >= 3]
    size = max(
        (
            max(max(p[0] for p in n) - min(p[0] for p in n), max(p[1] for p in n) - min(p[1] for p in n))
            for n in closed
        ),
        default=0,
    )
    labels = [a for _, t, _ in texts for s in t.split("\n") for a in [area_label(s)] if a]
    areas = [area(n) for n in closed]

    def matches(k):
        return sum(any(abs(a - x * k * k) <= 0.03 * a + 0.02 for x in areas) for a in labels)

    k0 = INSUNITS.get(header_units)
    score = {k: matches(k) for k in CANDIDATE_UNITS} if labels and areas else {}

    def building_scale(k):
        return 5 <= size * k <= 300

    if k0 is not None:
        best = max(score, key=score.get) if score else k0
        if score and score[best] >= 3 and score[best] > 2 * score.get(k0, 0) and building_scale(best):
            warnings.append(f"başlıkta birim {CANDIDATE_UNITS.get(k0, k0)} ($INSUNITS = {header_units}) yazıyor, ama mahal alan "
                            f"yazıları {CANDIDATE_UNITS[best]} biriminde tutuyor: {CANDIDATE_UNITS[best]} kullanıldı")  # fmt: skip
            return best, warnings
        if size and not (2 <= size * k0 <= 1500) and any(building_scale(k) for k in CANDIDATE_UNITS):
            k = next(k for k in CANDIDATE_UNITS if building_scale(k))
            warnings.append(f"başlıkta birim {CANDIDATE_UNITS.get(k0, k0)} yazıyor, ama çizim boyu {size * k0:,.1f} m çıkıyor: "
                            f"{CANDIDATE_UNITS[k]} kullanıldı (bina ölçeği)")  # fmt: skip
            return k, warnings
        return k0, warnings
    if score and max(score.values()) >= 3:
        k = max(score, key=score.get)
        warnings.append(
            f"çizim birimi yazılmamış ($INSUNITS = {header_units}); mahal alan yazılarından {CANDIDATE_UNITS[k]} bulundu"
        )
        return k, warnings
    # yazı yok: en büyük kapalı çizginin boyunu tipik kat planı ölçeğine (~30 m) en yakın getiren birim
    k = min((1.0, 0.01, 0.001), key=lambda k: abs(math.log(max(size * k, 1e-9) / 30))) if size else 1.0
    warnings.append(f"çizim birimi yazılmamış ($INSUNITS = {header_units}); ölçekten {CANDIDATE_UNITS[k]} varsayıldı "
                    "(alan yazısı yok, doğrulanamadı)")  # fmt: skip
    return k, warnings


def split_plans(raw: dict) -> list[dict]:
    """Tek dosyada yan yana çizilmiş birden çok kat planı: benzer büyüklükte birden çok kontur varsa her biri ayrı plan; varlıklar
    konturun 3 m genişletilmiş kutusuna, kutu dışındaki yazılar (plan başlığı, pafta) en yakın plana."""
    outlines = [n for r, _, n in raw["polygons"] if r == "KONTUR"] or [
        n for r, _, n in raw["polygons"] if r == "DUVAR"
    ]
    if not outlines:
        return [raw]
    largest = max(area(n) for n in outlines)
    cand = [n for n in outlines if area(n) >= 0.4 * largest]
    cand = [
        n for n in cand if not any(m is not n and area(m) > area(n) and inside(centroid(n), m) for m in cand)
    ]
    if len(cand) < 2:
        return [raw]
    boxes = [
        (
            min(x for x, _ in n) - 3,
            min(y for _, y in n) - 3,
            max(x for x, _ in n) + 3,
            max(y for _, y in n) + 3,
        )
        for n in cand
    ]

    def which(p):
        return next((i for i, b in enumerate(boxes) if b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]), None)

    def gap(p, b):
        return math.hypot(max(b[0] - p[0], 0, p[0] - b[2]), max(b[1] - p[1], 0, p[1] - b[3]))

    parts = [{**raw, "file": f"{raw['file']} #{i + 1}", "polygons": [], "lines": [], "texts": [], "inserts": [],
              "warnings": list(raw["warnings"])} for i in range(len(cand))]  # fmt: skip
    for v in raw["polygons"]:
        if (i := which(centroid(v[2]))) is not None:
            parts[i]["polygons"].append(v)
    for v in raw["lines"]:
        if (i := which(((v[1][0] + v[2][0]) / 2, (v[1][1] + v[2][1]) / 2))) is not None:
            parts[i]["lines"].append(v)
    for v in raw["inserts"]:
        if (i := which(v[2])) is not None:
            parts[i]["inserts"].append(v)
    for v in raw["texts"]:
        i = which(v[2])
        parts[i if i is not None else min(range(len(boxes)), key=lambda j: gap(v[2], boxes[j]))][
            "texts"
        ].append(v)
    for q in parts:
        q["warnings"].append(f"dosyada {len(cand)} kat planı yan yana: ayrı planlar olarak okundu")
    return parts
