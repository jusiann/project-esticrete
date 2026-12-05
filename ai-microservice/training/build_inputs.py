"""Eğitim verisini kurar: data/inputs/yapiradar_projeler.csv (YapıRadar tek tablosu) ve Türkel tablosunun kopyası.

    uv run python training/build_inputs.py [--kaynak ../documents/data/input]

Ham kaynaklar (orijinaller) sistemin verisi değildir, genel çalışma alanında durur (varsayılan `documents/data/input`):
`yapiradar/projeler.csv`, `yapiradar/ozellikler.csv`, `literature/turkel2016_binalar.csv`. Bu betik onlardan modellerin
eğitimde okuduğu tabloyu üretir; ham dosyalar değişmez.

yapiradar_projeler.csv: ham projelerin bütün sütunları (Türkçe adlarıyla; yükleyici `data/loader.py` bunları okur) +
  ozellikler          projenin özellikleri, "|" ayraçlı (eski ozellikler.csv)
  bedel_usd_m2        bedel ÷ kapalı alan
  sabit_550           bedel tam 550 $/m² mi (2023+ projelerde çoğunlukla sabit kestirim; güvenilmez)
  supheli_neden       veri girişi hatası şüphesi (`suspicious_reason`; boşsa sorunsuz)
  kohort_626          süre modelinin ve maliyet bandının eğitim kohortu (kesilmesiz gözlem, şüpheliler çıkarılmış)
  baslangic_ayi, usd_kuru, tuik_carpani, referans_tl
                      kohort projelerinde bedelin TL'ye ve 2026-10 fiyatına çevrimi (÷ 1,25; `cost_band_data.py`)
  bant_kat, bant_daire, motor_dogrudan_tl, oran
                      maliyet bandının eğitim sütunları; `train_cost_band.py` doldurur
"""

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cost_band_data import reference_parts  # noqa: E402
from train_duration import select  # noqa: E402

from esticrete_ai.data.loader import load_projects, suspicious_reason  # noqa: E402
from esticrete_ai.settings import SERVICE_ROOT, get_settings  # noqa: E402

SOURCE = SERVICE_ROOT.parent / "documents" / "data" / "input"
PRICE_MONTH = "2026-10"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--kaynak", default=str(SOURCE), help="ham kaynak klasörü (yapiradar/, literature/)")
    src = Path(a.parse_args().kaynak)
    s = get_settings()
    s.inputs_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(src / "yapiradar" / "projeler.csv", sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    feats = pd.read_csv(src / "yapiradar" / "ozellikler.csv", sep=";", encoding="utf-8-sig", dtype=str)
    feats = feats.dropna().drop_duplicates()
    joined = feats.groupby("proje_id")["ozellik_adi"].agg(lambda x: "|".join(sorted(x.str.strip())))
    raw["ozellikler"] = raw["proje_id"].map(joined).fillna("")

    bedel = pd.to_numeric(raw["bedel_usd"].str.replace(",", "."), errors="coerce")
    area = pd.to_numeric(raw["kapali_alan_m2"].str.replace(",", "."), errors="coerce")
    raw["bedel_usd_m2"] = (bedel / area).round(1).astype(str).replace("nan", "")
    raw["sabit_550"] = ((bedel / area - 550).abs() < 0.5).map({True: "1", False: "0"})

    projects = load_projects(src / "yapiradar" / "projeler.csv")  # konut, temizlenmiş
    reason = suspicious_reason(projects).set_axis(projects["project_id"])
    cohort = select(projects)
    pid = raw["proje_id"].astype(int)
    raw["supheli_neden"] = pid.map(reason).fillna("")
    raw["kohort_626"] = pid.isin(cohort["project_id"]).map({True: "1", False: "0"})

    parts = {r.project_id: reference_parts(float(bedel[pid == r.project_id].iloc[0]), r.start_year, r.start_quarter, PRICE_MONTH)
             for r in cohort.itertuples()}  # fmt: skip
    for col, nd in (("baslangic_ayi", None), ("usd_kuru", 4), ("tuik_carpani", 4), ("referans_tl", 0)):
        raw[col] = pid.map(lambda i, c=col, n=nd: "" if i not in parts else
                           (parts[i][c] if n is None else str(round(parts[i][c], n)))).fillna("")  # fmt: skip
    for col in ("bant_kat", "bant_daire", "motor_dogrudan_tl", "oran"):
        raw[col] = ""
    raw.to_csv(s.projects_csv, sep=";", index=False, encoding="utf-8")
    print(f"yazıldı: {s.projects_csv} ({len(raw)} proje, kohort {int((raw.kohort_626 == '1').sum())}, "
          f"şüpheli {int((raw.supheli_neden != '').sum())})")

    turkel = src / "literature" / "turkel2016_binalar.csv"
    if turkel.exists() and not s.turkel_csv.exists():
        shutil.copyfile(turkel, s.turkel_csv)
        print(f"kopyalandı: {s.turkel_csv}")


if __name__ == "__main__":
    main()
