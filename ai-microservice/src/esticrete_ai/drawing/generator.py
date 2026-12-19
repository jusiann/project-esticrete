"""Kural tabanlı plan alternatifleri: proje bilgisinden (kat, bodrum, kat yüksekliği, il, arsa) cizim_alternatif.csv'deki her düzen
için katmanlı DXF (zemin, normal, bodrum, alt bodrum, vaziyet) üretir. Mevzuat: asansör (PAİY 34), ikinci kaçış merdiveni (BYKHY
48/5), yangın kapısı bandı (BYKHY), sığınak (Sığınak Yön.), merkezi ısıtmada kazan dairesi (BEP 13/3), otopark (Otopark Yön.).
Eşikler kalem_parametre.csv'den (maliyet motoruyla aynı). Vaziyette parsel dikdörtgen; bina parsele sığmazsa ValueError.
"""

import math
import shutil
from pathlib import Path

from esticrete_ai.cost.quantities import parking_spaces
from esticrete_ai.drawing.catalog import alternatives, thresholds
from esticrete_ai.drawing.geometry import area
from esticrete_ai.drawing.layout import floor
from esticrete_ai.drawing.layout import parking_spaces as lot_spaces
from esticrete_ai.drawing.modules import module_for
from esticrete_ai.drawing.writer import Drawing, floor_plan

PAD = 100  # vaziyet: parsel sınırı ile bina / otopark arasındaki en az boşluk (cm; çizim payı, imar çekme mesafesi değil)
ROAD_W, WALK_W, DRIVE_W = 700, 300, 550  # vaziyet: yol, yaya yolu, otopark araç yolu (cm)


def floors_per_unit_count(units: int, floors: int, blocks: int = 1) -> tuple[int, float, list[str]]:
    """Daire sayısından katta daire: daire ÷ (kat × blok), en yakın tam sayı, 2–4; o sayıdaki düzenler."""
    raw = units / (floors * max(1, blocks))
    n = min(4, max(2, round(raw)))
    return n, raw, [a for a, r in alternatives().items() if int(r["daire_kat"]) == n]


def elevator_count(floors: int, basement: int, units: int) -> int:
    """PAİY 34: bodrum dahil kat adedi ≥ 4 ise asansör; ≥ 10 kat ya da zemin üstünde > 20 daire ise iki."""
    t = thresholds()
    if floors + basement < t["asansor_kat"]:
        return 0
    return 2 if floors >= t["iki_asansor_kat"] or units > t["iki_asansor_daire"] else 1


def fire_door_band(structure_h: float) -> int:
    """BYKHY: kat başına yangın kapısı (I12 kalemiyle aynı bantlar)."""
    t = thresholds()
    return (
        0
        if structure_h <= t["yuksek_bina_m"]
        else 1
        if structure_h <= t["yuksek_yapi_m"]
        else 3
        if structure_h <= t["cok_yuksek_bina_m"]
        else 4
    )


def parcel(land_m2: float, W: float, H: float) -> tuple[float, float]:
    """Dikdörtgen parsel (cm): olabildiğince kare; bina sığmıyorsa cephe boyu bina + iki pay kadar uzatılır (alan aynı)."""
    ax = max(math.sqrt(land_m2) * 100, W + 2 * PAD)
    ay = land_m2 * 1e4 / ax
    if ay < H + 2 * PAD:
        raise ValueError(f"parsel {land_m2:,.0f} m² bu plana yetmez: bina {W / 100:.1f} × {H / 100:.1f} m, "
                         f"en az {(W + 2 * PAD) * (H + 2 * PAD) / 1e4:,.0f} m² gerekir")  # fmt: skip
    return ax, ay


def site_plan(path, project, letter, province, land_m2, W, H, needed, entrance=None, outline=None):
    """Vaziyet: dikdörtgen parsel, ön sınırda yol; bina arka sınıra yakın, önündeki bahçede açık otopark (yer varsa iki sıra ve
    araç yolu), bina girişinden yola yaya yolu. T düzende giriş sağ girintide: yaya yolu binanın sağından."""
    gx_b, gy_b = entrance or (W / 2, None)
    side = gy_b is not None
    Wp = W + (WALK_W + PAD if side else 0)
    ax, ay = parcel(land_m2, Wp, H)
    d = Drawing()
    d.polygon([(0, 0), (ax, 0), (ax, ay), (0, ay)], "ARSA")
    ox, oy = (ax - Wp) / 2, max(PAD, ay - PAD - H)
    d.polygon([(ox + x, oy + y) for x, y in (outline or [(0, 0), (W, 0), (W, H), (0, H)])], "OTURUM")
    d.polygon([(-300, -ROAD_W), (ax + 300, -ROAD_W), (ax + 300, 0), (-300, 0)], "YOL")
    gx = ox + W + PAD + WALK_W / 2 if side else ox + gx_b
    two = oy - PAD >= 500 + DRIVE_W + 500
    rows = [PAD, PAD + 500 + DRIVE_W] if two else [PAD]
    drive_x = ax - PAD - DRIVE_W
    if two:
        d.polygon(
            [
                (PAD, PAD + 500),
                (ax - PAD, PAD + 500),
                (ax - PAD, PAD + 500 + DRIVE_W),
                (PAD, PAD + 500 + DRIVE_W),
            ],
            "YOL",
        )
        d.polygon([(drive_x, 0), (ax - PAD, 0), (ax - PAD, PAD + 500), (drive_x, PAD + 500)], "YOL")

    def overlap(a0, a1, b0, b1):
        return a0 < b1 and b0 < a1

    def free(x, y):
        return (not overlap(x, x + 250, gx - WALK_W / 2, gx + WALK_W / 2) and not (two and y == PAD and overlap(x, x + 250, drive_x, ax - PAD))
                and y + 500 <= oy)  # fmt: skip

    spots = [(x, y) for y in rows for x in range(PAD, int(ax - PAD - 250) + 1, 260) if free(x, y)]
    for x, y in spots[:needed]:
        d.box(x, y, x + 250, y + 500, "OTOPARK")
    d.title_block(ax + 400, 0, [f"PROJE: {project.upper()} · ALTERNATİF {letter}", "PAFTA: VAZİYET PLANI", f"İL: {province.upper()}",
                                f"GİRİŞ X: {gx:.0f}"] + ([f"GİRİŞ KAPI: {ox + gx_b:.0f} {oy + gy_b:.0f}"] if side else []))  # fmt: skip
    d.save(path)


def generate(
    project: str,
    letter: str,
    floors: int,
    basement: int = 0,
    floor_h: float = 3.0,
    province: str = "Ankara",
    land_m2: float | None = None,
    out_dir=None,
) -> tuple[Path, dict, dict]:
    """Bir alternatifin paftaları out_dir/project/letter/ altına: zemin, normal (kat − 1 tekrar), bodrum (sığınak, kazan, depolar),
    alt bodrum (otopark), arsa verildiyse vaziyet. Dönüş: klasör, alternatif satırı, pafta → çizilen mahaller."""
    row = alternatives()[letter]
    count = int(row["daire_kat"])
    module = module_for(row)
    folder = Path(out_dir) / project / letter
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    units = count * floors
    t = thresholds()
    elevators = elevator_count(floors, basement, units)
    structure_h = round((floors + basement) * floor_h, 6)
    fire = fire_door_band(structure_h)
    second = structure_h > t["ikinci_merdiven_yapi_m"]
    shelter = (
        units * 4.0 if basement and units >= t["siginak_daire"] else 0.0
    )  # 10+ bağımsız bölümde kişi başı 1 m² (daire başı 4 kişi)

    def title(name, repeat):
        return [f"PROJE: {project.upper()} · ALTERNATİF {letter} (SENTETİK)", f"PAFTA: {name}", "ÖLÇEK: 1/100", f"TEKRAR: {repeat}",
                f"KAT YÜKSEKLİĞİ: {floor_h:.2f} m".replace(".", ","), "BLOK: A", f"İL: {province.upper()}"]  # fmt: skip

    sheets = [("zemin_kat.dxf", "ZEMİN KAT PLANI", 1, {"fire": fire, "ground": True}),
              ("normal_kat.dxf", "NORMAL KAT PLANI", floors - 1, {"fire": fire})]  # fmt: skip
    for core_w in (
        (600, 800, 1000, 1200) if count == 4 else (None,)
    ):  # yangın kapıları sığmazsa çekirdek 2 m adımla genişler
        try:
            W, H, *_, outline = floor(module, count, elevators, fire, second_stair=second, core_w=core_w)
            footprint = (area(outline) if outline else W * H) / 1e4
            central = footprint * (floors + basement) >= t["merkezi_isitma_m2"]  # BEP 13/3: kazan dairesi
            todo = sheets + [("bodrum_kat.dxf", "BODRUM KAT PLANI", int(basement > 0),
                              {"fire": 2, "basement": True, "shelter_m2": shelter, "stores": units, "boiler": central}),
                             ("alt_bodrum_kat.dxf", "ALT BODRUM KATLAR PLANI", basement - 1, {"fire": 2, "basement": True})]  # fmt: skip
            plans = [
                (f, name, rep, floor(module, count, elevators, second_stair=second, core_w=core_w, **kw))
                for f, name, rep, kw in todo
                if rep > 0
            ]
            break
        except ValueError:
            if core_w in (None, 1200):
                raise
    for file, name, repeat, (Wk, Hk, rooms, unit_boxes, windows, doors, openings, outline_k) in plans:
        d = Drawing()
        floor_plan(
            d,
            Wk,
            Hk,
            rooms,
            unit_boxes,
            windows,
            doors,
            [(0, 0), (Wk - 40, 0), (0, Hk - 40), (Wk - 40, Hk - 40)],
            openings,
            outline_k,
        )
        for m in (m for m in rooms if m[0] == "OTOPARK"):
            for q in lot_spaces(m, Wk / 2):
                d.box(*q, "OTOPARK")
        d.title_block(Wk + 400, 0, title(name, repeat))
        d.save(folder / file)
    if land_m2:
        door = next(k for k in plans[0][3][5] if k[0] == "KAPI_BINA_150")
        a = round(door[3]) % 360
        entrance = (
            (door[1] - 75, None) if a == 180 else (door[1] + 75, None) if a == 0 else (door[1], door[2] - 75)
        )
        site_plan(folder / "vaziyet.dxf", project, letter, province, land_m2, W, H, parking_spaces(footprint * (floors + basement), units),
                  entrance, outline)  # fmt: skip
    return folder, row, {file: rooms for file, _, _, (_, _, rooms, *_rest) in plans}
