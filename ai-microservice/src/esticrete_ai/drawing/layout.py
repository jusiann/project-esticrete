"""Kat düzenleri (cm): katta 2 ve 4 daire (çekirdeğin iki yanı / dört köşe), katta 3 daire (T düzeni), bodrum ve otopark katı.

Çekirdek: ön cephede servis sırası [giriş yuvası | asansörler | şaft], ortada kat holü, arka cephede merdiven(ler). Giriş yuvası
zeminde RÜZGARLIK (bina kapısı), katlarda ÇÖP ODASI, bodrumda SU DEPOSU. Asansör, ikinci kaçış merdiveni, yangın kapısı ve sığınak
mevzuat kuralıyla (generator.py). Dönüş: W, H, mahaller, daireler, pencereler, kapılar, geçitler, kat sınırı (dikdörtgende None).
Bu bir mimari tasarım aracı değildir: taşıyıcı sistem, çekme mesafesi ve cephe tasarımı yoktur; düzenler eksene paralel dikdörtgendir.
"""

from esticrete_ai.drawing import modules as M
from esticrete_ai.drawing.geometry import union_outline
from esticrete_ai.drawing.modules import WALL_OUT as D
from esticrete_ai.drawing.modules import WALL_SEP as A

BOILER_M2 = 20.0  # kazan dairesi taban alanı (m²): çizim varsayımı
STORE_W, STORE_W_NARROW, CORRIDOR_W = (
    130,
    110,
    150,
)  # daire deposu en az genişliği (yer yetmezse dar), bodrum koridoru (cm)
CAR_W, CAR_L, AISLE = 250, 500, 600  # kapalı otopark: araç yeri ve manevra yolu (cm)
STAIR_W, SERVICE_W, STAIR_L, SHAFT_MIN = 300, 240, 540, 120  # T düzen çekirdeği (cm)
WET_WINDOW = ("BANYO", "WC", "EBEVEYN BANYO")  # küçük pencere alan mahaller
CORE_NAMES = ("MERDİVEN", "Y.MERDİVEN", "KAT HOLÜ", "GİRİŞ HOLÜ", "BODRUM HOLÜ", "ÇÖP ODASI", "RÜZGARLIK", "SU DEPOSU", "ASANSÖR",
              "ŞAFT", "ELEKTRİK ODASI")  # fmt: skip


def _windows(rooms, W, H, cx0, cx1):
    """Dış duvara değen her mahale bir pencere: salon ön / arka cephede balkon kapısı + geniş pencere, ıslak hacim küçük pencere."""
    out, balcony_door = [], set()
    for name, x0, y0, x1, y1 in rooms:
        if name in ("BALKON", "TERAS") or cx0 <= x0 and x1 <= cx1:
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w = 60 if name in WET_WINDOW else 160 if name == "SALON" else 120
        block = "PENCERE_60x60" if name in WET_WINDOW else f"PENCERE_{w}x150"
        for side, ok in (
            ("on", y0 <= D + 1),
            ("arka", y1 >= H - D - 1),
            ("sol", x0 <= D + 1),
            ("sag", x1 >= W - D - 1),
        ):
            if not ok:
                continue
            out.append({"on": (block, cx - w / 2, 0, 0), "arka": (block, cx + w / 2, H, 180), "sol": (block, 0, cy + w / 2, 270),
                        "sag": (block, W, cy - w / 2, 90)}[side])  # fmt: skip
            if name == "SALON" and side in ("on", "arka") and (x0, y0) not in balcony_door:
                balcony_door.add((x0, y0))
                bx = x0 + 60
                out.append(
                    ("BALKON_KAPISI_90x220", bx, 0, 0)
                    if side == "on"
                    else ("BALKON_KAPISI_90x220", bx + 90, H, 180)
                )
            break
    return out


def _windows_polygon(rooms, parts, special=()):
    """Çokgen konturda pencere: mahal kenarının dış yüzünün ötesi hiçbir parçanın içinde değilse o kenar dış cephedir."""

    def outside(x, y):
        return not any(k[0] < x < k[2] and k[1] < y < k[3] for k in parts)

    out = []
    for name, x0, y0, x1, y1 in rooms:
        if name in ("BALKON", "TERAS") or (name in CORE_NAMES and name not in special):
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w = 60 if name in WET_WINDOW else 160 if name == "SALON" else 120
        block = "PENCERE_60x60" if name in WET_WINDOW else f"PENCERE_{w}x150"
        for side, point in (
            ("on", (cx, y0 - D - 2)),
            ("arka", (cx, y1 + D + 2)),
            ("sol", (x0 - D - 2, cy)),
            ("sag", (x1 + D + 2, cy)),
        ):
            if not outside(*point):
                continue
            out.append({"on": (block, cx - w / 2, y0 - D, 0), "arka": (block, cx + w / 2, y1 + D, 180),
                        "sol": (block, x0 - D, cy + w / 2, 270), "sag": (block, x1 + D, cy - w / 2, 90)}[side])  # fmt: skip
            if name == "SALON" and side in ("on", "arka"):
                out.append(
                    ("BALKON_KAPISI_90x220", x0 + 60, y0 - D, 0)
                    if side == "on"
                    else ("BALKON_KAPISI_90x220", x0 + 150, y1 + D, 180)
                )
            break
    return out


def _number_stores(rooms):
    """Daire depoları soldan sağa, arka sıradan öne numaralanır."""
    order = sorted((r for r in rooms if r[0] == "DEPO #"), key=lambda r: (-r[2], r[1]))
    no = {id(r): i + 1 for i, r in enumerate(order)}
    return [(f"DEPO {no[id(r)]}", *r[1:]) if r[0] == "DEPO #" else r for r in rooms]


def _basement(W, H, Wm, xa, xb, core, fire, shelter_m2, stores, boiler):
    """Bodrum: çekirdeğin iki yanında bodrum holüne açılan koridor(lar); koridorların iki yanı oda sıraları. Sığınak gereken alan
    kadar (sol yanın ön sırasından), kazan dairesi (merkezi ısıtmada) sağ yanın arka sırasında, kalan yere daire başına depo."""
    hall = next(r for r in core if r[0] == "BODRUM HOLÜ")
    if stores == 0 and shelter_m2 == 0 and not boiler:
        return _parking_floor(W, H, Wm, xa, xb, core, hall, fire)
    hy0, hy1 = hall[2], hall[4]
    corr_y = (
        [(hy1 - CORRIDOR_W, hy1)]
        if hy1 - hy0 < 700
        else [(hy0 + 20, hy0 + 20 + CORRIDOR_W), (hy1 - 20 - CORRIDOR_W, hy1 - 20)]
    )
    bounds = [D] + [v for k0, k1 in corr_y for v in (k0 - 10, k1 + 10)] + [H - D]
    row_y = [(bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2) if bounds[i + 1] - bounds[i] >= 150]
    sides = [(True, xa), (False, xb)]

    def xu(left, x0, u0, u1):
        return (x0 + u0, x0 + u1) if left else (x0 + Wm - u1, x0 + Wm - u0)

    corridors = [("KORİDOR", x0, k0, x0 + Wm, k1) for _, x0 in sides for k0, k1 in corr_y]
    rows = [{"left": left, "x0": x0, "y": y, "u": 0.0} for left, x0 in sides for y in row_y]
    taken = []

    def take(
        row, name, w, narrow=STORE_W
    ):  # sıranın dış ucundan w kadar yer (narrow'dan kısa kalan şerit odaya katılır)
        w = Wm - row["u"] if Wm - row["u"] - w < narrow else w
        x0, x1 = xu(row["left"], row["x0"], row["u"], row["u"] + w)
        taken.append((name, x0, row["y"][0], x1, row["y"][1]))
        row["u"] += w + 10

    left = shelter_m2 * 1e4
    single = next((q for q in rows if Wm * (q["y"][1] - q["y"][0]) >= left), None) if left > 0 else None
    if single:
        take(single, "SIĞINAK", max(150, left / (single["y"][1] - single["y"][0])))
        left = 0
    for row in rows:
        if left <= 0:
            break
        depth = row["y"][1] - row["y"][0]
        w = max(150, min(Wm - row["u"], left / depth))
        take(row, "SIĞINAK", w)
        left -= w * depth
    room = (
        sorted((q for q in rows if Wm - q["u"] >= 300), key=lambda q: (q["left"], -rows.index(q)))
        if boiler
        else []
    )
    if room:
        take(room[0], "KAZAN DAİRESİ", max(300, BOILER_M2 * 1e4 / (room[0]["y"][1] - room[0]["y"][0])))
    elif boiler:
        fire += 1
    for w_store in (STORE_W, STORE_W_NARROW):  # 1,30 m ile her daireye depo çıkmıyorsa 1,10 m
        free = [q for q in rows if Wm - q["u"] >= w_store]
        fits = [int((Wm - q["u"] + 10) // (w_store + 10)) for q in free]
        if sum(fits) >= stores:
            break
    share = [0] * len(free)
    for _ in range(min(stores, sum(fits))):
        i = max(
            (j for j in range(len(free)) if share[j] < fits[j]),
            key=lambda j: (Wm - free[j]["u"]) / (share[j] + 1),
        )
        share[i] += 1
    for q, k in zip(free, share, strict=True):
        if not k:
            take(q, "DEPO", Wm - q["u"])
            continue
        w = (Wm - q["u"] - 10 * (k - 1)) / k
        for _ in range(k):
            take(q, "DEPO #", w, w_store)
    taken = _number_stores(taken)
    rooms = taken + corridors + core

    def near(r):
        return next(k for k in corridors if M.shared_walls(r, k) and M.door_place(r, k, 100))

    doors = M.room_doors(
        [r for r in taken if r[0].startswith("DEPO")] + corridors, "KAPI_DEPO_80", 80, ("DEPO",)
    )
    doors += [("KAPI_SIGINAK_100", *M.door_place(r, near(r), 100)) for r in taken if r[0] == "SIĞINAK"]
    doors += [("KAPI_YANGIN_100", *M.door_place(r, near(r), 100)) for r in taken if r[0] == "KAZAN DAİRESİ"]
    doors += M.fire_doors(rooms, hall, fire, service=True)
    tank = next(r for r in core if r[0] == "SU DEPOSU")
    doors += [("KAPI_ODA_90", *M.door_place(r, tank, 90)) for r in core if r[0] == "ELEKTRİK ODASI"]
    openings = (
        ([] if fire else [M.opening(core[0], hall)])
        + M.elevator_openings(rooms, hall)
        + [M.opening(k, hall) for k in corridors]
    )
    windows = [("PENCERE_60x40", x, 0, 0) for x in (xa + 60, xb + Wm - 120)]
    return W, H, rooms, [], windows, doors, openings


def _parking_floor(W, H, Wm, xa, xb, core, hall, fire):
    """Alt bodrum: çekirdeğin iki yanı kapalı otopark, bodrum holüne yangın kapısıyla bağlı (rampa çizilmez)."""
    lots = [("OTOPARK", x0, D, x0 + Wm, H - D) for x0 in (xa, xb)]
    rooms = lots + core
    doors = [("KAPI_YANGIN_100", *M.door_place(r, hall, 100, center=True)) for r in lots]
    doors += M.fire_doors(rooms, hall, fire, service=True)
    tank = next(r for r in core if r[0] == "SU DEPOSU")
    doors += [("KAPI_ODA_90", *M.door_place(r, tank, 90)) for r in core if r[0] == "ELEKTRİK ODASI"]
    openings = ([] if fire else [M.opening(core[0], hall)]) + M.elevator_openings(rooms, hall)
    return W, H, rooms, [], [], doors, openings


def parking_spaces(m, core_x=None):
    """Kapalı otopark mahalinde araç yerleri: derinlik 16 m'ye yetiyorsa iki sıra (ortada 6 m manevra), 11 m'ye yetiyorsa tek."""
    _, x0, y0, x1, y1 = m

    def arrange(long, short):
        rows = (
            [(0, CAR_L), (short - CAR_L, short)]
            if short >= 2 * CAR_L + AISLE
            else [(short - CAR_L, short)]
            if short >= CAR_L + AISLE
            else []
        )
        n = int((long - 120) // CAR_W)
        return [(i * CAR_W, (i + 1) * CAR_W, a, b) for a, b in rows for i in range(n)]

    horizontal, vertical = arrange(x1 - x0, y1 - y0), arrange(y1 - y0, x1 - x0)
    from_left = core_x is None or abs(core_x - x1) < abs(core_x - x0)
    if len(horizontal) >= len(vertical):
        return [
            ((x0 + u0, y0 + d0, x0 + u1, y0 + d1) if from_left else (x1 - u1, y0 + d0, x1 - u0, y0 + d1))
            for u0, u1, d0, d1 in horizontal
        ]
    return [(x0 + d0, y0 + u0, x0 + d1, y0 + u1) for u0, u1, d0, d1 in vertical]


def floor(
    module,
    count,
    elevators,
    fire,
    basement=False,
    shelter_m2=0.0,
    second_stair=False,
    ground=False,
    core_w=None,
    stores=0,
    boiler=False,
):
    """Katta 2 daire (çekirdeğin iki yanı) ya da 4 daire (dört köşe, antreler ortada); katta 3 daire floor_t."""
    if count == 3:
        return floor_t(module, elevators, fire, basement, shelter_m2, second_stair, ground, stores, boiler)
    Wm, Hm = max(r[3] for r in module), max(r[4] for r in module)
    four = count == 4
    # çekirdek: katta 2 dairede ikinci merdivenle 9 m, yoksa 6 m; katta 4 dairede 6 m (yangın kapıları sığmazsa generator genişletir)
    C = max((core_w or 600) if four else 900 if second_stair else 600, 250 * elevators + 110 + 200)
    W = D + Wm + A + C + A + Wm + D
    H = D + Hm + D if count == 2 else D + Hm + A + Hm + D
    cx0, cx1 = D + Wm + A, D + Wm + A + C
    xa, xb = D, cx1 + A
    places = [(xa, D, None, None), (xb, D, Wm, None)]
    if four:
        places += [(xa, H - D - Hm, None, Hm), (xb, H - D - Hm, Wm, Hm)]
    entry = next(r for r in module if r[0] == "ANTRE")
    s_depth = entry[2] - 10 if four else 250  # katta 4 dairede servis sırası ve merdiven antrelere kadar uzar
    st_depth = entry[2] - 10 if four else 430
    sy = H - D - st_depth
    if second_stair:
        mid = cx0 + (C - 10) // 2
        stairs = [("MERDİVEN", cx0, sy, mid, H - D), ("Y.MERDİVEN", mid + 10, sy, cx1, H - D)]
    else:
        stairs = [("MERDİVEN", cx0, sy, cx1, H - D)]
    hall_name = "BODRUM HOLÜ" if basement else "GİRİŞ HOLÜ" if ground else "KAT HOLÜ"
    slot_name = "SU DEPOSU" if basement else "RÜZGARLIK" if ground else "ÇÖP ODASI"
    s1 = D + s_depth
    slot_w = C - 250 * elevators - 110
    core = stairs + [(hall_name, cx0, s1 + 10, cx1, sy - 10), (slot_name, cx0, D, cx0 + slot_w, s1)]
    ex0 = cx0 + slot_w + 10
    ey0 = (
        s1 - 250 if s_depth > 400 else D
    )  # asansör ve şaft hol tarafında 2,50 m; önde kalan yer elektrik odası
    core += [("ASANSÖR", ex0 + 250 * i, ey0, ex0 + 250 * i + 240, s1) for i in range(elevators)]
    core.append(("ŞAFT", ex0 + 250 * elevators, ey0, cx1, s1))
    if ey0 > D:
        core.append(("ELEKTRİK ODASI", ex0, D, cx1, ey0 - 10))
    if basement:
        return _basement(W, H, Wm, xa, xb, core, fire, shelter_m2, stores, boiler) + (None,)
    rooms, units, doors, openings = [], [], [], []
    hall = next(r for r in core if r[0] == hall_name)
    for i, (dx, dy, mx, my) in enumerate(places):
        unit = M.move(module, dx, dy, mirror_x=mx, mirror_y=my)
        rooms += unit
        units.append((f"DAİRE {i + 1}", dx, dy, dx + Wm, dy + Hm))
        living = next(r for r in unit if r[0] == "SALON")
        depth, name = (
            (250, "TERAS") if ground else (150, "BALKON")
        )  # zeminde 2,50 m teras, katlarda 1,50 m balkon
        rooms.append(
            (name, living[1], -10 - depth, living[3], -10)
            if living[2] <= D + 1
            else (name, living[1], H + 10, living[3], H + 10 + depth)
        )
        doors += M.room_doors(unit) + [M.entrance_door(unit, hall)]
        openings += M.unit_openings(unit)
    rooms += core
    slot = next(r for r in core if r[0] == slot_name)
    doors += M.fire_doors(core, hall, fire, service=True)
    openings += ([] if fire else [M.opening(core[0], hall)]) + M.elevator_openings(core, hall)
    windows = _windows(rooms, W, H, cx0, cx1)
    exits = stairs[1:] if ground else []  # zeminde ikinci merdivenin arka duvarında dış kapı, pencere yok
    windows += [("PENCERE_120x150", (m[1] + m[3]) / 2 + 60, H, 180) for m in stairs if m not in exits]
    doors += [("KAPI_ODA_90", *M.door_place(r, slot, 90)) for r in core if r[0] == "ELEKTRİK ODASI"]
    if ground:  # bina kapısı rüzgarlığın ön duvarında (kanat dışa), ikinci merdivenin dış kapısı arka cephede, rüzgarlık iç kapısı
        doors += [("KAPI_BINA_150", (slot[1] + slot[3]) / 2 + 75, 0, 180)]
        doors += [("KAPI_BINA_150", (m[1] + m[3]) / 2 - 75, H, 0) for m in exits]
        doors.append(("KAPI_ODA_90", *M.door_place(slot, hall, 90, center=True)))
    return W, H, rooms, units, windows, doors, openings, None


def _fill(rows, shelter_m2, stores, boiler):
    """T düzen bodrum sıraları: sığınak (önce tek parça), kazan dairesi, daire başına depo, artan yer ortak depo.
    Sıra: {"x0", "x1", "y0", "y1", "rev"}; rev=True sıra sağ uçtan dolar."""
    taken = []

    def free(q):
        return q["x1"] - q["x0"] - q["u"]

    def take(q, name, w, narrow=STORE_W):
        left = free(q)
        w = left if left - w < narrow else w
        x0, x1 = (
            (q["x1"] - q["u"] - w, q["x1"] - q["u"]) if q["rev"] else (q["x0"] + q["u"], q["x0"] + q["u"] + w)
        )
        taken.append((name, x0, q["y0"], x1, q["y1"]))
        q["u"] += w + 10

    for q in rows:
        q["u"] = 0.0
    left = shelter_m2 * 1e4
    single = next((q for q in rows if free(q) * (q["y1"] - q["y0"]) >= left), None) if left else None
    if single:
        take(single, "SIĞINAK", max(150, left / (single["y1"] - single["y0"])))
        left = 0
    for q in sorted(rows, key=lambda q: -(q["y1"] - q["y0"]) * free(q)):
        if left <= 0:
            break
        w = max(150, min(free(q), left / (q["y1"] - q["y0"])))
        take(q, "SIĞINAK", w)
        left -= w * (q["y1"] - q["y0"])
    room = [q for q in rows if free(q) >= 300] if boiler else []
    if room:
        take(room[-1], "KAZAN DAİRESİ", max(300, BOILER_M2 * 1e4 / (room[-1]["y1"] - room[-1]["y0"])))
    for w_store in (STORE_W, STORE_W_NARROW):
        full = [q for q in rows if free(q) >= w_store]
        fits = [int((free(q) + 10) // (w_store + 10)) for q in full]
        if sum(fits) >= stores:
            break
    share = [0] * len(full)
    for _ in range(min(stores, sum(fits))):
        i = max(
            (j for j in range(len(full)) if share[j] < fits[j]), key=lambda j: free(full[j]) / (share[j] + 1)
        )
        share[i] += 1
    for q, k in zip(full, share, strict=True):
        if not k:
            take(q, "DEPO", free(q))
            continue
        w = (free(q) - 10 * (k - 1)) / k
        for _ in range(k):
            take(q, "DEPO #", w, w_store)
    return _number_stores(taken), bool(boiler and not room)


def floor_t(
    module,
    elevators,
    fire,
    basement=False,
    shelter_m2=0.0,
    second_stair=False,
    ground=False,
    stores=0,
    boiler=False,
):
    """Katta 3 daire, T düzeni: önde iki daire yan yana (ikincisi aynalı), arkasında çekirdek (sol sütun merdiven(ler), orta kat
    holü, sağ sütun giriş yuvası, asansörler, şaft), en arkada üçüncü daire. Çekirdeğin iki yanı girinti (ışık). Bina girişi sağ
    girintiden; ikinci kaçış merdiveni zeminde sol girintiye çıkar. Bodrum aynı T: ön bantta koridor, arka bantta koridor."""
    Wm, Hm = max(r[3] for r in module), max(r[4] for r in module)
    entry = next(r for r in module if r[0] == "ANTRE")
    pad = min(
        entry[1], Wm - 470
    )  # çekirdek iki ön antrenin üstünde (antre daralınca yanlardaki odaların arkasına da uzanır)
    cx0, cx1 = D + pad, D + 2 * Wm + A - pad
    y0 = D + Hm + A
    n_stair = 2 if second_stair else 1
    depth = max(n_stair * STAIR_L + (n_stair - 1) * 10, 260 + 250 * elevators + SHAFT_MIN)
    y1 = y0 + depth
    hx0, hx1 = cx0 + STAIR_W + 10, cx1 - SERVICE_W - 10
    if min(D + Wm, hx1) - hx0 < 100 or hx1 - (D + Wm + A) < 100:
        raise ValueError("T düzeni: kat holü ön antrelere yetmiyor")
    dx, dy = hx1 - Wm, y1 + A  # arka daire: antresinin sağ kenarı holün sağ kenarında
    W, H = 2 * Wm + A + 2 * D, dy + Hm + D
    ox = -min(0, dx - D)  # arka daire sola taşarsa her şey sağa kayar
    hall_name = "BODRUM HOLÜ" if basement else "GİRİŞ HOLÜ" if ground else "KAT HOLÜ"
    slot_name = "SU DEPOSU" if basement else "RÜZGARLIK" if ground else "ÇÖP ODASI"
    stairs = [("MERDİVEN", cx0, y0, cx0 + STAIR_W, y0 + STAIR_L)]
    if second_stair:
        stairs.append(("Y.MERDİVEN", cx0, y0 + STAIR_L + 10, cx0 + STAIR_W, y0 + 2 * STAIR_L + 10))
    sx0 = cx1 - SERVICE_W
    core = stairs + [(hall_name, hx0, y0, hx1, y1), (slot_name, sx0, y0, cx1, y0 + 250)]
    core += [("ASANSÖR", sx0, y0 + 260 + 250 * i, cx1, y0 + 260 + 250 * i + 240) for i in range(elevators)]
    core.append(("ŞAFT", sx0, y0 + 260 + 250 * elevators, cx1, y1))
    if stairs[-1][4] < y1 - 10:  # merdiven sütununda kalan yer
        core.append(("ŞAFT", cx0, stairs[-1][4] + 10, cx0 + STAIR_W, y1))
    parts = [(0, 0, W, D + Hm + D), (cx0 - D, y0 - D, cx1 + D, y1 + D), (dx - D, dy - D, dx + Wm + D, H)]
    places = [(D, D, None, None), (D + Wm + A, D, Wm, None), (dx, dy, None, Hm)]

    def shift(r):
        return (r[0], r[1] + ox, r[2], r[3] + ox, r[4])

    def outline():
        return union_outline([(k[0] + ox, k[1], k[2] + ox, k[3]) for k in parts])

    if (
        basement and stores == 0 and shelter_m2 == 0 and not boiler
    ):  # alt bodrum: ön bant ve arka daire bandı kapalı otopark
        lots = [("OTOPARK", D, D, D + 2 * Wm + A, D + Hm), ("OTOPARK", dx, dy, dx + Wm, H - D)]
        rooms = [shift(r) for r in lots + core]
        cr = rooms[len(lots) :]
        hall = next(r for r in cr if r[0] == hall_name)
        doors = [("KAPI_YANGIN_100", *M.door_place(r, hall, 100, center=True)) for r in rooms[: len(lots)]]
        doors += M.fire_doors(cr, hall, fire, service=True)
        openings = ([] if fire else [M.opening(cr[0], hall)]) + M.elevator_openings(cr, hall)
        return W + ox, H, rooms, [], [], doors, openings, outline()
    if basement:
        corr = [("KORİDOR", D, D + (Hm - 150) // 2, D + 2 * Wm + A, D + (Hm - 150) // 2 + 150)]
        ky1 = corr[0][4]
        corr += [("KORİDOR", hx0, ky1 + 10, hx1, D + Hm), ("KORİDOR", dx, dy, dx + Wm, dy + 150)]
        rows = [{"x0": D, "x1": D + 2 * Wm + A, "y0": D, "y1": corr[0][2] - 10, "rev": False},
                {"x0": D, "x1": hx0 - 10, "y0": ky1 + 10, "y1": D + Hm, "rev": False},
                {"x0": hx1 + 10, "x1": D + 2 * Wm + A, "y0": ky1 + 10, "y1": D + Hm, "rev": True},
                {"x0": dx, "x1": dx + Wm, "y0": dy + 160, "y1": H - D, "rev": False}]  # fmt: skip
        taken, boiler_to_core = _fill(rows, shelter_m2, stores, boiler)
        if boiler_to_core:
            fire += 1
        rooms = [shift(r) for r in taken + corr + core]
        corr, cr = rooms[len(taken) : len(taken) + len(corr)], rooms[len(taken) + len(corr) :]
        hall = next(r for r in cr if r[0] == hall_name)

        def near(r):
            return next(k for k in corr if M.shared_walls(r, k) and M.door_place(r, k, 100))

        doors = M.room_doors(
            [r for r in rooms if r[0].startswith("DEPO")] + corr, "KAPI_DEPO_80", 80, ("DEPO",)
        )
        doors += [("KAPI_SIGINAK_100", *M.door_place(r, near(r), 100)) for r in rooms if r[0] == "SIĞINAK"]
        doors += [
            ("KAPI_YANGIN_100", *M.door_place(r, near(r), 100)) for r in rooms if r[0] == "KAZAN DAİRESİ"
        ]
        doors += M.fire_doors(cr, hall, fire, service=True)
        openings = ([] if fire else [M.opening(cr[0], hall)]) + M.elevator_openings(cr, hall)
        openings += [M.opening(corr[1], hall), M.opening(corr[2], hall), M.opening(corr[1], corr[0])]
        windows = [("PENCERE_60x40", x + ox, 0, 0) for x in (D + 60, D + 2 * Wm + A - 120)]
        return W + ox, H, rooms, [], windows, doors, openings, outline()
    rooms, units, doors, openings = [], [], [], []
    for i, (ddx, ddy, mx, my) in enumerate(places):
        rooms += [shift(r) for r in M.move(module, ddx, ddy, mirror_x=mx, mirror_y=my)]
        units.append((f"DAİRE {i + 1}", ddx + ox, ddy, ddx + ox + Wm, ddy + Hm))
    cr = [shift(r) for r in core]
    hall = next(r for r in cr if r[0] == hall_name)
    slot = next(r for r in cr if r[0] == slot_name)
    for i in range(3):
        unit = rooms[i * len(module) : (i + 1) * len(module)]
        doors += M.room_doors(unit) + [M.entrance_door(unit, hall)]
        openings += M.unit_openings(unit)
        living = next(r for r in unit if r[0] == "SALON")
        depth_b, name = (250, "TERAS") if ground else (150, "BALKON")
        rooms.append(
            (name, living[1], -10 - depth_b, living[3], -10)
            if i < 2
            else (name, living[1], H + 10, living[3], H + 10 + depth_b)
        )
    rooms += cr
    doors += M.fire_doors(cr, hall, fire, service=True)
    openings += ([] if fire else [M.opening(cr[0], hall)]) + M.elevator_openings(cr, hall)
    parts = [(k[0] + ox, k[1], k[2] + ox, k[3]) for k in parts]
    exits = [m for m in cr if m[0] == "Y.MERDİVEN"] if ground else []
    windows = _windows_polygon(
        [m for m in rooms if m not in exits], parts, special=("MERDİVEN", "Y.MERDİVEN")
    )
    if ground:
        doors += [("KAPI_BINA_150", slot[3] + D, (slot[2] + slot[4]) / 2 + 75, 270)]
        doors += [("KAPI_BINA_150", m[1] - D, (m[2] + m[4]) / 2 - 75, 90) for m in exits]
        doors.append(("KAPI_ODA_90", *M.door_place(slot, hall, 90, center=True)))
    return W + ox, H, rooms, units, windows, doors, openings, union_outline(parts)
