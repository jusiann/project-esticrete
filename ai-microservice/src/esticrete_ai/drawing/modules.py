"""Daire modülleri ve kapı / geçit kuralları (çizici). Ölçüler cm; mahal = (ad, x0, y0, x1, y1).

Modül saf veridir: y = 0 ön cephe, x = modül genişliği çekirdek tarafı. Antre çekirdek tarafındadır; kapı, geçit, pencere ve
balkon modülden değil kuraldan türer (ortak duvar, dolaşım önceliği). Oda dizilim kuralları D01–D10 (cizim_kurallar.csv): ebeveyn
odası girişe en uzak, salon ve mutfak giriş tarafında, antre ≤ 10,5 m², oda en / boy ≤ 1,5, çocuk odaları yan yana, mutfak ile banyo
hizalı. 2+1, 3+1, 4+1 × iki biçim (katta 2 daire: normal; katta 3 ve 4 daire: köşe, iki cephe).
"""

import re

WALL_OUT, WALL_IN, WALL_SEP = 25, 10, 20  # duvar kalınlıkları (cm): dış, iç bölme, daire ayırım / çekirdek

MODULES = {
    # 2+1 (1000 × 1000)
    "MODUL_21": [("SALON", 0, 0, 560, 420), ("MUTFAK", 570, 0, 850, 420), ("KİLER", 860, 0, 1000, 420),
                 ("HOL", 0, 430, 750, 600), ("ANTRE", 760, 430, 1000, 600),
                 ("EBEVEYN YATAK ODASI", 0, 610, 450, 1000), ("BANYO", 460, 610, 700, 1000), ("ÇOCUK ODASI", 710, 610, 1000, 1000)],
    # 3+1 (1300 × 1100): yatak odaları arka cephede, ebeveyn odası giyinme ve ebeveyn banyosuyla
    "MODUL_31": [("SALON", 0, 0, 600, 420), ("MUTFAK", 610, 0, 1010, 420), ("BANYO", 1020, 0, 1300, 420),
                 ("HOL", 0, 430, 1010, 630), ("ANTRE", 1020, 430, 1300, 630),
                 ("EBEVEYN YATAK ODASI", 0, 640, 420, 1100), ("GİYİNME", 430, 640, 630, 860), ("EBEVEYN BANYO", 430, 870, 630, 1100),
                 ("ÇOCUK ODASI", 640, 640, 970, 1100), ("ÇOCUK ODASI", 980, 640, 1300, 1100)],
    # 4+1 (1500 × 1300): üç eşit çocuk odası arka cephede, ebeveyn odası yan ve arka cephede, ebeveyn banyolu
    "MODUL_41": [("SALON", 0, 0, 720, 480), ("MUTFAK", 730, 0, 1170, 480), ("BANYO", 1180, 0, 1500, 480),
                 ("EBEVEYN BANYO", 0, 490, 450, 650), ("HOL", 460, 490, 1170, 810), ("ANTRE", 1180, 490, 1500, 810),
                 ("EBEVEYN YATAK ODASI", 0, 660, 450, 1300), ("ÇOCUK ODASI", 460, 820, 800, 1300), ("ÇOCUK ODASI", 810, 820, 1150, 1300),
                 ("ÇOCUK ODASI", 1160, 820, 1500, 1300)],
    # köşe modülleri (katta 3 ve 4 daire): ön (y = 0) ve yan (x = 0) cephe dış duvar; antre çekirdek tarafındaki iç köşede
    "MODUL_21_KOSE": [("EBEVEYN YATAK ODASI", 0, 0, 460, 420), ("MUTFAK", 470, 0, 760, 420), ("SALON", 770, 0, 1200, 420),
                      ("ÇOCUK ODASI", 0, 430, 330, 800), ("HOL", 340, 430, 1200, 570),
                      ("BANYO", 340, 580, 760, 800), ("KİLER", 770, 580, 890, 800), ("ANTRE", 900, 580, 1200, 800)],
    "MODUL_31_KOSE": [("EBEVEYN YATAK ODASI", 0, 0, 500, 420), ("MUTFAK", 510, 0, 850, 420), ("SALON", 860, 0, 1300, 420),
                      ("ÇOCUK ODASI", 0, 430, 370, 690), ("ÇOCUK ODASI", 0, 700, 370, 950), ("HOL", 380, 430, 1300, 570),
                      ("KORİDOR", 380, 580, 510, 950), ("BANYO", 520, 580, 800, 950), ("WC", 810, 580, 1030, 790),
                      ("KİLER", 810, 800, 1030, 950), ("ANTRE", 1040, 580, 1300, 950)],
    # 4+1 köşe: ebeveyn banyosu zarfa sığmıyor (D09 uyarı)
    "MODUL_41_KOSE": [("EBEVEYN YATAK ODASI", 0, 0, 500, 420), ("MUTFAK", 510, 0, 800, 420), ("SALON", 810, 0, 1300, 420),
                      ("ÇOCUK ODASI", 0, 430, 370, 690), ("ÇOCUK ODASI", 0, 700, 370, 950), ("ÇOCUK ODASI", 0, 960, 370, 1210),
                      ("HOL", 380, 430, 1300, 570), ("KORİDOR", 380, 580, 510, 1210),
                      ("BANYO", 520, 580, 800, 950), ("BANYO", 520, 960, 800, 1210), ("WC", 810, 580, 1030, 850),
                      ("KORİDOR", 1040, 580, 1300, 850), ("KİLER", 810, 860, 1030, 1210), ("ANTRE", 1040, 860, 1300, 1210)],
}  # fmt: skip
WET = ("BANYO", "WC")
CIRCULATION = (
    "ANTRE",
    "HOL",
    "KORİDOR",
    "KAT HOLÜ",
    "BODRUM HOLÜ",
    "GİRİŞ HOLÜ",
)  # kapının açılacağı yer, öncelik sırasıyla
BEDROOMS = ("EBEVEYN YATAK ODASI", "ÇOCUK ODASI", "YATAK ODASI")
OPENS_TO_BEDROOM = {"EBEVEYN BANYO": BEDROOMS, "GİYİNME": BEDROOMS}
WITH_DOOR = BEDROOMS + ("BANYO", "WC", "EBEVEYN BANYO", "MUTFAK", "KİLER", "VESTİYER", "DEPO", "GİYİNME")
OPENING_WIDTH = {
    "SALON": 120,
    "HOL": 100,
    "MERDİVEN": 120,
    "KORİDOR": 100,
    "OTOPARK": 120,
    "ASANSÖR": 90,
    "RÜZGARLIK": 150,
}
FIRE_DOOR_TARGETS = ("MERDİVEN", "Y.MERDİVEN", "ÇÖP ODASI", "SU DEPOSU")


def module_for(row: dict) -> list:
    """Alternatif satırının modülü: katta 3 ve 4 dairede köşe modülü."""
    return MODULES[row["modul"] + ("_KOSE" if int(row["daire_kat"]) in (3, 4) else "")]


def rect_area(r) -> float:
    return (r[3] - r[1]) * (r[4] - r[2]) / 1e4


def rect_perimeter(r) -> float:
    return 2 * ((r[3] - r[1]) + (r[4] - r[2])) / 100


def shared_walls(room, target):
    """room ile target arasındaki ortak duvar(lar): (lo, hi, yer); yer(t, en) kapı bloğunun (x, y, açı) yeri. Blok menteşeden
    yerel +x boyunca boşluk, +y yönüne kanat; kanat odaya açılır, blok odanın duvar yüzündedir. Duvar en çok WALL_SEP kalınlığında."""
    _, a0, b0, a1, b1 = room
    _, c0, d0, c1, d1 = target
    g = WALL_SEP + 1
    out = []
    if 0 < b0 - d1 <= g or 0 < d0 - b1 <= g:  # yatay ortak duvar
        out.append((max(a0, c0), min(a1, c1), lambda x, w: (x, b0, 0) if b0 > d1 else (x + w, b1, 180)))
    if 0 < a0 - c1 <= g or 0 < c0 - a1 <= g:  # düşey ortak duvar
        out.append((max(b0, d0), min(b1, d1), lambda y, w: (a0, y + w, 270) if a0 > c1 else (a1, y, 90)))
    return out


def door_place(room, target, width, offset=20, center=False):
    """Ortak duvarda tek kapının yeri (x, y, açı); ortak kenar kapıya yetmezse None."""
    for lo, hi, place in shared_walls(room, target):
        if hi - lo >= width:
            return place(
                lo + ((hi - lo - width) / 2 if center else min(offset, (hi - lo - width) / 2)), width
            )
    return None


def door_row(room, target, width, count, gap=30):
    """Ortak duvarda yan yana count kapı; sığmazsa None."""
    for lo, hi, place in shared_walls(room, target):
        need = count * width + (count - 1) * gap
        if hi - lo >= need:
            t = lo + min(20, (hi - lo - need) / 2)
            return [place(t + i * (width + gap), width) for i in range(count)]
    return None


def opening(room, target):
    """Kapısız geçiş (açıklık): salon → daire holü, hol → antre, merdiven → kat holü (yangın kapısı yoksa), koridor → bodrum holü."""
    w = OPENING_WIDTH[room[0]]
    place = door_place(room, target, w, center=True)
    if place is None:
        raise ValueError(f"{room[0]} → {target[0]}: ortak duvar geçişe yetmiyor")
    return (f"GECIT_{w}", *place)


def elevator_openings(rooms, hall):
    return [opening(m, hall) for m in rooms if m[0] == "ASANSÖR" and shared_walls(m, hall)]


def unit_openings(rooms):
    """Daire içi: salon ve daire holü antreyle (salon holle) kapısız bağlı; hol yoksa salon antreye açılır."""
    hall = next((r for r in rooms if r[0] == "HOL"), None)
    entry = next(r for r in rooms if r[0] == "ANTRE")
    living = next(r for r in rooms if r[0] == "SALON")
    out = [opening(living, hall if hall and shared_walls(living, hall) else entry)]
    if hall and shared_walls(hall, entry):
        out.append(opening(hall, entry))
    elif hall:  # antre holle değmiyorsa (4+1 köşe) holden gelen koridor antreye açık
        out.append(opening(next(k for k in rooms if k[0] == "KORİDOR" and shared_walls(k, entry)), entry))
    out += [opening(k, hall) for k in rooms if k[0] == "KORİDOR" and hall]
    return out


def fire_doors(rooms, hall, count, block="KAPI_YANGIN_100", service=False):
    """Kat başı yangın kapısı adedi (BYKHY bandı) çekirdeğe dağıtılır: merdiven, ikinci merdiven, çöp odası, su deposu (hole komşu
    olanlar sırayla birer), artan ilk hedefte yan yana. Her merdiven en az bir yangın kapısı alır. service=True: yangın kapısı
    almayan çöp odası / su deposuna oda kapısı."""
    targets = [m for name in FIRE_DOOR_TARGETS for m in rooms if m[0] == name and shared_walls(m, hall)]
    if count:
        count = max(count, sum(m[0] in ("MERDİVEN", "Y.MERDİVEN") for m in targets))
    per = [1 if i < count else 0 for i in range(len(targets))]
    if count:
        per[0] += count - sum(per)
    out = []
    for m, n in zip(targets, per, strict=False):
        if n:
            places = door_row(m, hall, 100, n)
            if places is None:
                raise ValueError(f"{m[0]}: {n} yangın kapısı hole bakan duvara sığmıyor")
            out += [(block, *p) for p in places]
    if service:
        out += [("KAPI_ODA_90", *door_place(m, hall, 90)) for i, m in enumerate(targets)
                if m[0] in ("ÇÖP ODASI", "SU DEPOSU") and not (i < len(per) and per[i])]  # fmt: skip
    return out


def room_doors(rooms, block="KAPI_ODA_90", width=90, with_door=WITH_DOOR, fallback=False):
    """Her kapılı mahal: hol / antreyle (ebeveyn banyosu ve giyinme: en büyük yatak odasıyla) ortak duvara bir kapı. Ortak duvar
    yoksa ValueError; fallback=True (bodrum) ise herhangi bir komşu mahale."""
    out = []
    for r in rooms:
        if r[0].rstrip("0123456789 ") not in with_door:
            continue
        targets = []
        if r[0] in OPENS_TO_BEDROOM:
            order = OPENS_TO_BEDROOM[r[0]]
            targets = sorted(
                (h for h in rooms if h[0] in order), key=lambda h: (order.index(h[0]), -rect_area(h))
            )
        targets += sorted((h for h in rooms if h[0] in CIRCULATION), key=lambda h: CIRCULATION.index(h[0]))
        targets += [h for h in rooms if h is not r] if fallback else []
        place = next((p for h in targets if (p := door_place(r, h, width))), None)
        if place is None:
            raise ValueError(f"{r[0]} ({r[1]}, {r[2]}): kapı açılacak hol / antre komşusu yok")
        out.append((block, *place))
    return out


def entrance_door(rooms, hall, block="KAPI_DAIRE_100", width=100):
    """Daire giriş kapısı: antre ile kat holünün ortak duvarının ortasında, kanat antreye açılır."""
    entry = next(r for r in rooms if r[0] == "ANTRE")
    place = door_place(entry, hall, width, center=True)
    if place is None:
        raise ValueError(f"antre ({entry[1]}, {entry[2]}) kat holüne komşu değil")
    return (block, *place)


def move(module, dx, dy, mirror_x=None, mirror_y=None):
    out = []
    for name, x0, y0, x1, y1 in module:
        if mirror_x is not None:
            x0, x1 = mirror_x - x1, mirror_x - x0
        if mirror_y is not None:
            y0, y1 = mirror_y - y1, mirror_y - y0
        out.append((name, x0 + dx, y0 + dy, x1 + dx, y1 + dy))
    return out


def opening_width(block_name: str) -> int:
    return int(re.findall(r"(\d+)", block_name.split("x")[0])[-1])
