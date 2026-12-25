"""Kıyas tablosu: (A) Mavişehir (10.500 m²) aynı özelliklerle 7 bölgede, (B) aynı proje üç kalitede,
(C) prototipteki bütün projeler. Maliyet USD/m² (fiyat ayının TCMB kuru), süre `duration_v5` modelinden (çeyrek).

Maliyet ve süre ulusaldır (duration_v5): (A) tablosunda bölge sonucu değiştirmez. Bölge maliyet farkı istenirse kullanıcı piyasa katsayısıyla girer.

Çalıştırma (ai-microservice klasöründe):
    uv run python experiments/bolge_kiyas.py            # tablolar terminale, CSV data/outputs/raporlar/bolge-kiyas.csv
                                                        # + paylaşım CSV'si data/outputs/raporlar/esticrete-maliyet-kiyas-<ay>.csv
"""

import csv
import importlib.util
from pathlib import Path

from esticrete_ai.cost.estimate import estimate
from esticrete_ai.duration.model import DurationModel
from esticrete_ai.regions import region_of
from esticrete_ai.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
PROJECTS_FILE = ROOT.parent / "documents" / "docs" / "sunum" / "prototip-v2" / "projeler.py"
REGIONS = ("Marmara", "Ege", "İç Anadolu", "Akdeniz", "Karadeniz", "Güneydoğu Anadolu", "Doğu Anadolu")
MAVISEHIR = dict(name="Mavişehir (p09)", area=10500, floors=10, basement=1, units=80, blocks=2, quality="standart",
                 features=["Güvenlik Sistemleri", "Kapalı Otopark"])  # fmt: skip


def load_projects() -> list[dict]:
    spec = importlib.util.spec_from_file_location("projeler", PROJECTS_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROJECTS


def row(p: dict, region: str, duration: DurationModel | None, scenario: str = "") -> dict:
    filled = p.get("units") is None or p.get("blocks") is None
    units = p.get("units") or max(1, round(p["area"] * 0.8 / 110))  # boşsa kaba varsayım: net 110 m² daire
    blocks = p.get("blocks") or 1
    project = {"kapali_alan_m2": p["area"], "kat_sayisi": p["floors"], "bodrum_kat": p.get("basement", 1),
               "daire_sayisi": units, "blok_sayisi": blocks, "kalite": p["quality"], "ozellikler": p.get("features", [])}  # fmt: skip
    m = estimate(project)["maliyet"]
    u, ph, direct = m["usd"], m["asamalar"], m["dogrudan"]["orta"]
    est = m["kirilim_tahmini"]
    d = (
        duration.predict_one(p["area"], units, blocks, amenities=tuple(p.get("features", [])))
        if duration
        else None
    )
    ph_usd = {k: v["orta"] / u["kur"] / p["area"] for k, v in ph.items()}
    return {
        "senaryo": scenario, "il": p.get("province", ""), "ilce": p.get("district", ""), "bodrum": p.get("basement", 1),
        "arsa_m2": p.get("land"), "ozellikler": ", ".join(p.get("features", [])), "doldurulan": filled,
        "fiyat_ayi": m["fiyat_ayi"], "kur": u["kur"], "tl_m2_ana": round(m["tl_m2"]), "tl_m2_dogrudan": round(m["dogrudan_tl_m2"]),
        "ph_usd": ph_usd, "malzeme_usd_m2": est["malzeme"] / u["kur"] / p["area"], "iscilik_usd_m2": est["iscilik"] / u["kur"] / p["area"],
        "gg_kar_usd_m2": u["usd_m2"] - u["dogrudan_usd_m2"], "kdv_usd_m2": u["kdv_dahil"]["orta"] / p["area"] - u["usd_m2"],
        "sure_ceyrek": d.quarters if d else None,
        "proje": p["name"] + (" *" if filled else ""), "bolge": region, "kalite": p["quality"],
        "alan_m2": p["area"], "kat": p["floors"], "daire": units, "blok": blocks,
        "dogrudan_usd_m2": round(u["dogrudan_usd_m2"]), "ana_usd_m2": round(u["usd_m2"]),
        "kdv_dahil_usd_m2": round(u["kdv_dahil"]["orta"] / p["area"]),
        "toplam_musd": round(u["toplam"]["orta"] / 1e6, 2),
        "temel_%": round(100 * ph["Temel ve altyapı"]["orta"] / direct), "kaba_%": round(100 * ph["Kaba yapı"]["orta"] / direct),
        "ince_%": round(100 * ph["İnce işler"]["orta"] / direct), "tesisat_%": round(100 * ph["Tesisat"]["orta"] / direct),
        "iscilik_%": round(100 * est["iscilik"] / (est["iscilik"] + est["malzeme"])),
        "sure_ay": d.quarters * 3 if d else None,
        "sure_80_ay": f"{d.interval_80[0] * 3}–{d.interval_80[1] * 3}" if d else None,
    }  # fmt: skip


def table(title: str, rows: list[dict], cols: list[str]) -> None:
    print(f"\n### {title}\n")
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print(
            "| "
            + " | ".join(f"{r[c]:,}".replace(",", ".") if isinstance(r[c], int) else str(r[c]) for c in cols)
            + " |"
        )


def main() -> None:
    path = get_settings().duration_model
    duration = DurationModel.load(path) if Path(path).exists() else None
    a = [row(MAVISEHIR, reg, duration, f"A · Mavişehir aynı özellik, {reg}") for reg in REGIONS]
    b = [row({**MAVISEHIR, "quality": q, "province": "İzmir", "district": "Karşıyaka", "land": 4200}, "Ege", duration,
             f"B · Mavişehir kalite: {q}") for q in ("ekonomik", "standart", "lüks")]  # fmt: skip
    c = [row(p, region_of(p["province"]) or "?", duration, "C · Prototip projesi") for p in load_projects()]
    c.sort(key=lambda r: -r["ana_usd_m2"])
    short = [
        "bolge",
        "dogrudan_usd_m2",
        "ana_usd_m2",
        "kdv_dahil_usd_m2",
        "toplam_musd",
        "sure_ay",
        "sure_80_ay",
    ]
    table("A. Mavişehir, aynı özellikler, 7 bölge", a, short)
    table(
        "B. Mavişehir (Ege), üç kalite",
        b,
        [
            "kalite",
            "dogrudan_usd_m2",
            "ana_usd_m2",
            "kdv_dahil_usd_m2",
            "temel_%",
            "kaba_%",
            "ince_%",
            "tesisat_%",
            "iscilik_%",
            "sure_ay",
        ],
    )
    table("C. Prototip projeleri (ana rakama göre)", c,
          ["proje", "bolge", "kalite", "alan_m2", "kat", "daire", "ana_usd_m2", "kdv_dahil_usd_m2", "toplam_musd",
           "temel_%", "kaba_%", "ince_%", "tesisat_%", "iscilik_%", "sure_ay"])  # fmt: skip
    out = get_settings().reports_dir / "bolge-kiyas.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tablo", *a[0]], delimiter=";", extrasaction="ignore")
        w.writeheader()
        for name, rows in (("A", a), ("B", b), ("C", c)):
            for r in rows:
                w.writerow({"tablo": name, **r})
    shared = share_csv(a + b + c)
    print(
        f"\n* daire / blok boştu, kaba varsayımla dolduruldu. CSV: {out}\nPaylaşım CSV'si (Excel): {shared}"
    )


SHARE_COLUMNS = [  # (başlık, satırdan değer); Excel TR: ';' ayraç, ondalık virgül, UTF-8 BOM
    ("Senaryo", lambda r: r["senaryo"]),
    ("Proje", lambda r: r["proje"].rstrip(" *")),
    ("İl", lambda r: r["il"]), ("İlçe", lambda r: r["ilce"]), ("Bölge", lambda r: r["bolge"]),
    ("Kalite", lambda r: r["kalite"]),
    ("Kapalı alan (m²)", lambda r: r["alan_m2"]), ("Zemin üstü kat", lambda r: r["kat"]), ("Bodrum kat", lambda r: r["bodrum"]),
    ("Daire", lambda r: r["daire"]), ("Blok", lambda r: r["blok"]), ("Arsa (m²)", lambda r: r["arsa_m2"]),
    ("Özellikler", lambda r: r["ozellikler"]),
    ("Daire/blok varsayımla dolduruldu", lambda r: "evet" if r["doldurulan"] else "hayır"),
    ("Doğrudan yapım (USD/m²)", lambda r: r["dogrudan_usd_m2"]),
    ("Malzeme, tahmini (USD/m²)", lambda r: round(r["malzeme_usd_m2"])),
    ("İşçilik, tahmini (USD/m²)", lambda r: round(r["iscilik_usd_m2"])),
    ("Genel gider + kâr %25 (USD/m²)", lambda r: round(r["gg_kar_usd_m2"])),
    ("ANA RAKAM, KDV hariç (USD/m²)", lambda r: r["ana_usd_m2"]),
    ("KDV %20 (USD/m²)", lambda r: round(r["kdv_usd_m2"])),
    ("KDV dahil (USD/m²)", lambda r: r["kdv_dahil_usd_m2"]),
    ("Toplam KDV hariç (milyon USD)", lambda r: r["toplam_musd"]),
    ("Temel ve altyapı (USD/m²)", lambda r: round(r["ph_usd"]["Temel ve altyapı"])),
    ("Kaba yapı (USD/m²)", lambda r: round(r["ph_usd"]["Kaba yapı"])),
    ("İnce işler (USD/m²)", lambda r: round(r["ph_usd"]["İnce işler"])),
    ("Tesisat (USD/m²)", lambda r: round(r["ph_usd"]["Tesisat"])),
    ("Temel payı (%)", lambda r: r["temel_%"]), ("Kaba payı (%)", lambda r: r["kaba_%"]),
    ("İnce payı (%)", lambda r: r["ince_%"]), ("Tesisat payı (%)", lambda r: r["tesisat_%"]),
    ("İşçilik payı, tahmini (%)", lambda r: r["iscilik_%"]),
    ("Kıyas: ana rakam (TL/m²)", lambda r: r["tl_m2_ana"]),
    ("Tahmini süre (ay)", lambda r: r["sure_ay"]), ("Süre %80 aralığı (ay)", lambda r: r["sure_80_ay"]),
    ("Fiyat ayı", lambda r: r["fiyat_ayi"]), ("Kur (TL/USD, TCMB satış)", lambda r: r["kur"]),
]  # fmt: skip


def _cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.2f}".replace(".", ",")
    return str(v)


def share_csv(rows: list[dict]) -> Path:
    """Paylaşım için Excel'de doğrudan açılan CSV (proje özellikleri + maliyet merdiveni + aşamalar + süre)."""
    out = get_settings().reports_dir / f"esticrete-maliyet-kiyas-{rows[0]['fiyat_ayi']}.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([h for h, _ in SHARE_COLUMNS])
        for r in rows:
            w.writerow([_cell(get(r)) for _, get in SHARE_COLUMNS])
    return out


if __name__ == "__main__":
    main()
