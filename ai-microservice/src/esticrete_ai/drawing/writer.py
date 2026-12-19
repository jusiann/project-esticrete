"""DXF yazıcı: katmanlı kat planı (duvar yüzleri, tarama, mahal, daire sınırı, pencere / kapı blokları, pafta) ve vaziyet.

Ölçüler cm, çizim birimi cm ($INSUNITS = 5). Katman adları Türkçe (okuyucunun sözlüğüyle eşleşir). Akslar, ölçü ve mobilya gürültü
olarak çizilir (okuyucu bunları yok sayar).
"""

from collections import defaultdict

from esticrete_ai.drawing.geometry import inside
from esticrete_ai.drawing.modules import OPENING_WIDTH, WALL_IN, WALL_OUT, opening_width, rect_area

LAYERS = {"DUVAR": "DUVAR", "TARAMA": "DUVAR_TARAMA", "MAHAL": "MAHAL", "YAZI": "MAHAL_YAZI", "DAIRE": "DAIRE", "PENCERE": "PENCERE",
          "KAPI": "KAPI", "KOLON": "KOLON", "AKS": "AKS", "OLCU": "OLCU", "MOBILYA": "MOBILYA", "PAFTA": "PAFTA",
          "MERDIVEN": "MERDIVEN", "ASANSOR": "ASANSOR", "ARSA": "ARSA_SINIRI", "OTURUM": "BINA_OTURUMU", "OTOPARK": "OTOPARK",
          "PEYZAJ": "PEYZAJ", "YOL": "YOL", "HAVUZ": "HAVUZ", "OYUN": "OYUN_ALANI", "KONTUR": "KONTUR", "ACIKLIK": "ACIKLIK"}  # fmt: skip
COLORS = {"DUVAR": 7, "TARAMA": 8, "KONTUR": 1, "MAHAL": 3, "YAZI": 2, "DAIRE": 6, "PENCERE": 4, "KAPI": 30, "KOLON": 7, "AKS": 9,
          "OLCU": 140, "MOBILYA": 252, "PAFTA": 7, "MERDIVEN": 8, "ASANSOR": 8, "ARSA": 1, "OTURUM": 5, "OTOPARK": 9, "PEYZAJ": 3,
          "HAVUZ": 5, "OYUN": 40, "YOL": 8, "ACIKLIK": 30}  # fmt: skip
WINDOWS = [
    ("PENCERE_60x60", 60),
    ("PENCERE_60x40", 60),
    ("PENCERE_120x150", 120),
    ("PENCERE_160x150", 160),
    ("BALKON_KAPISI_90x220", 90),
]
DOORS = [("KAPI_ODA_90", 90), ("KAPI_DAIRE_100", 100), ("KAPI_YANGIN_100", 100), ("KAPI_BINA_150", 150), ("KAPI_DEPO_80", 80),
         ("KAPI_SIGINAK_100", 100)]  # fmt: skip


class Drawing:
    """ezdxf belgesi; bloklar çizim biriminde, ad ölçüyü cm olarak taşır (PENCERE_120x150 = en 120, boy 150)."""

    def __init__(self):
        import ezdxf

        self.doc = ezdxf.new("R2018", setup=True)
        self.doc.header["$INSUNITS"] = 5
        self.msp = self.doc.modelspace()
        for role, name in LAYERS.items():
            if name not in self.doc.layers:
                self.doc.layers.add(name, color=COLORS.get(role, 7))
        for name, w in WINDOWS:
            b = self.doc.blocks.new(name)
            b.add_lwpolyline([(0, 0), (w, 0), (w, WALL_OUT), (0, WALL_OUT)], close=True)
            b.add_line((0, WALL_OUT / 2), (w, WALL_OUT / 2))
        for name, w in DOORS:
            b = self.doc.blocks.new(name)
            b.add_line((0, 0), (0, w))
            b.add_arc((0, 0), w, 0, 90)
        for w in sorted(set(OPENING_WIDTH.values())):
            self.doc.blocks.new(f"GECIT_{w}")  # boş blok: açıklığın yeri (duvar çizgisi kesilir)

    def box(self, x0, y0, x1, y1, role):
        self.msp.add_lwpolyline(
            [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs={"layer": LAYERS[role]}
        )

    def polygon(self, pts, role):
        self.msp.add_lwpolyline(list(pts), close=True, dxfattribs={"layer": LAYERS[role]})

    def line(self, a, b, role):
        self.msp.add_line(a, b, dxfattribs={"layer": LAYERS[role]})

    def text(self, value, x, y, role="YAZI", h=18):
        from ezdxf.enums import TextEntityAlignment

        t = self.msp.add_text(value, height=h, dxfattribs={"layer": LAYERS[role]})
        t.set_placement((x, y), align=TextEntityAlignment.MIDDLE_CENTER)

    def block(self, name, x, y, angle, role):
        self.msp.add_blockref(name, (x, y), dxfattribs={"layer": LAYERS[role], "rotation": angle})

    def hatch(self, outer, holes):
        h = self.msp.add_hatch(color=8, dxfattribs={"layer": LAYERS["TARAMA"]})
        h.set_pattern_fill("ANSI31", scale=10)
        h.paths.add_polyline_path(list(outer), is_closed=True, flags=1)
        for d in holes:
            h.paths.add_polyline_path(list(d), is_closed=True, flags=16)

    def dimension(self, a, b, offset):
        d = self.msp.add_linear_dim(
            base=(a[0], a[1] - offset), p1=a, p2=b, dimstyle="EZDXF", dxfattribs={"layer": LAYERS["OLCU"]}
        )
        d.render()

    def title_block(self, x, y, lines):
        from ezdxf.enums import TextEntityAlignment

        self.box(x, y, x + 900, y + 60 * len(lines) + 60, "PAFTA")
        for i, s in enumerate(lines):
            t = self.msp.add_text(s, height=22, dxfattribs={"layer": LAYERS["PAFTA"]})
            t.set_placement((x + 30, y + 60 * (len(lines) - i)), align=TextEntityAlignment.MIDDLE_LEFT)

    def save(self, path):
        self.doc.saveas(path)


def _gap(name, x, y, angle, rooms, W, H, outline=None):
    """Kapı / geçit / pencere bloğunun duvardaki boşluğu: (yön, yüz1, yüz2, lo, hi); yön "h" yatay duvar."""
    w = opening_width(name)
    angle = round(angle) % 360
    horizontal = angle in (0, 180)
    t = x if horizontal else y
    lo = t if angle in (0, 90) else t - w
    hi = lo + w
    face = y if horizontal else x
    sign = {0: -1, 180: 1, 90: 1, 270: -1}[angle]  # kanadın tersi: duvar o yönde
    if name.startswith(("PENCERE", "BALKON_KAPISI")):
        return (
            "h" if horizontal else "v",
            face,
            face - sign * WALL_OUT,
            lo,
            hi,
        )  # pencere bloğu dış yüzde, içe dış duvar kadar
    cand = [0, H] if horizontal else [0, W]
    cand += [v[1] if horizontal else v[0] for v in outline or ()]
    for _, x0, y0, x1, y1 in rooms:
        a, b = (x0, x1) if horizontal else (y0, y1)
        if a < hi and lo < b:
            cand += [y0, y1] if horizontal else [x0, x1]
    other = [v for v in cand if 0 < (v - face) * sign <= WALL_OUT + 1]
    return (
        "h" if horizontal else "v",
        face,
        min(other, key=lambda v: abs(v - face)) if other else face + sign * WALL_IN,
        lo,
        hi,
    )


def _cut(a, b, cuts):
    """[a, b] aralığından kesilecek aralıklar çıkarılır."""
    out, t = [], a
    for lo, hi in sorted(cuts):
        if hi <= t or lo >= b:
            continue
        if lo > t:
            out.append((t, lo))
        t = max(t, hi)
    return out + ([(t, b)] if t < b else [])


def floor_plan(d: Drawing, W, H, rooms, units, windows, doors, columns, openings=(), outline=None):
    """Kat planı: kontur (KONTUR), duvar yüzleri (kapı ve geçit yerinde kesik, uçlarda söve), tarama, mahaller ve yazıları, merdiven
    ve asansör sembolü, daire sınırları, pencere / kapı / geçit blokları, kolonlar, akslar ve ölçü."""
    polygon = outline
    outline = outline or [(0, 0), (W, 0), (W, H), (0, H)]
    d.polygon(outline, "KONTUR")
    cuts, holes = defaultdict(list), []
    for name, x, y, angle in list(doors) + list(openings) + list(windows):
        kind, f1, f2, lo, hi = _gap(name, x, y, angle, rooms, W, H, polygon)

        def R(u, v, kind=kind):
            return (u, v) if kind == "h" else (v, u)

        holes.append([R(lo, f1), R(hi, f1), R(hi, f2), R(lo, f2)])
        if name.startswith(("PENCERE", "BALKON_KAPISI")):
            continue
        for f in (f1, f2):
            cuts[(kind, round(f, 3))].append((lo, hi))
        for t in (lo, hi):
            d.line(R(t, f1), R(t, f2), "DUVAR")
    edges = [("h", a[1], min(a[0], b[0]), max(a[0], b[0])) if a[1] == b[1] else ("v", a[0], min(a[1], b[1]), max(a[1], b[1]))
             for a, b in zip(outline, outline[1:] + outline[:1], strict=True)]  # fmt: skip
    for _, x0, y0, x1, y1 in rooms:
        edges += [("h", y0, x0, x1), ("h", y1, x0, x1), ("v", x0, y0, y1), ("v", x1, y0, y1)]
    for kind, f, a, b in edges:
        for lo, hi in _cut(a, b, cuts[(kind, round(f, 3))]):
            d.line((lo, f) if kind == "h" else (f, lo), (hi, f) if kind == "h" else (f, hi), "DUVAR")
    inner = [m for m in rooms if inside(((m[1] + m[3]) / 2, (m[2] + m[4]) / 2), outline)]
    d.hatch(outline, [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)] for _, x0, y0, x1, y1 in inner] + holes)
    for name, x, y, angle in openings:
        d.block(name, x, y, angle, "ACIKLIK")
    for r in rooms:
        name, x0, y0, x1, y1 = r
        d.box(x0, y0, x1, y1, "MAHAL")
        d.text(name, (x0 + x1) / 2, (y0 + y1) / 2 + 14, h=16)
        d.text(f"{rect_area(r):.2f} m²".replace(".", ","), (x0 + x1) / 2, (y0 + y1) / 2 - 14, h=13)
        if name in ("MERDİVEN", "Y.MERDİVEN"):  # iki kollu merdiven: iki uçta 1,20 m sahanlık
            landing = min(120, (y1 - y0) / 4)
            for i in range(9):
                yy = y0 + landing + i * (y1 - y0 - 2 * landing) / 8
                d.line((x0 + 20, yy), (x1 - 20, yy), "MERDIVEN")
            d.line(((x0 + x1) / 2, y0 + landing), ((x0 + x1) / 2, y1 - landing), "MERDIVEN")
        if name == "ASANSÖR":
            d.line((x0 + 20, y0 + 20), (x1 - 20, y1 - 20), "ASANSOR")
            d.line((x0 + 20, y1 - 20), (x1 - 20, y0 + 20), "ASANSOR")
    for name, x0, y0, x1, y1 in units:
        d.box(x0, y0, x1, y1, "DAIRE")
        d.text(name, x0 + 120, y1 - 40, h=20)
    for name, x, y, angle in windows:
        d.block(name, x, y, angle, "PENCERE")
    for name, x, y, angle in doors:
        d.block(name, x, y, angle, "KAPI")
    for x, y in columns:
        d.box(x, y, x + 40, y + 40, "KOLON")
    for i, x in enumerate(range(0, W + 1, W // 4)):
        d.line((x, -300), (x, H + 300), "AKS")
        d.msp.add_circle((x, H + 350), 50, dxfattribs={"layer": LAYERS["AKS"]})
        d.text(str(i + 1), x, H + 350, role="AKS", h=30)
    d.dimension((0, 0), (W, 0), 450)
    for _, x0, y0, _, _ in rooms[:3]:
        d.box(x0 + 40, y0 + 40, x0 + 200, y0 + 120, "MOBILYA")
