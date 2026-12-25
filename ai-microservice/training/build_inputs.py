"""Eğitim verisini kurar: data/inputs/yapiradar_projeler.csv (YapıRadar tek tablosu) ve Türkel tablosunun kopyası.

    uv run python training/build_inputs.py [--kaynak ../documents/data/input]

Ham kaynaklar (orijinaller) sistemin verisi değildir, genel çalışma alanında durur (varsayılan `documents/data/input`):
`yapiradar/projeler.csv`, `yapiradar/ozellikler.csv`, `literature/turkel2016_binalar.csv`. Bu betik onlardan modellerin
eğitimde okuduğu tabloyu üretir; ham dosyalar değişmez.

yapiradar_projeler.csv: yalnız konut projeleri ve yalnız kodun okuduğu sütunlar. Ham tablonun tamamı kaynakta kalır.
  proje_id … daire_sayisi
                      yükleyicinin okuduğu ham sütunlar (`esticrete_ai.data.schema.PROJECT_COLUMNS`)
  ozellikler          projenin özellikleri, "|" ayraçlı (eski ozellikler.csv)
  bedel_usd           yalnız maliyet bandı ve deneyler okur; süre ve tamamlama girdisi değildir (sızıntı sütunu)
  bedel_usd_m2        bedel ÷ kapalı alan
  sabit_550           bedel tam 550 $/m² mi (2023+ projelerde çoğunlukla sabit kestirim; güvenilmez)
  supheli_neden       veri girişi hatası şüphesi (`suspicious_reason`; boşsa sorunsuz)
  kohort_626          süre modelinin ve maliyet bandının eğitim kohortu (kesilmesiz gözlem, şüpheliler çıkarılmış)
  bant_kat, bant_daire, oran
                      maliyet bandının eğitim sütunları; `train_cost_band.py` doldurur
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from esticrete_ai.data import schema
from esticrete_ai.data.loader import load_projects, suspicious_reason
from esticrete_ai.datasets import duration_cohort
from esticrete_ai.settings import SERVICE_ROOT, get_settings

SOURCE = SERVICE_ROOT.parent / "documents" / "data" / "input"
# Eğitim tablosunun sütunları: kodun okuduğu dışında bir şey taşınmaz (bant sütunlarını train_cost_band.py doldurur)
COLUMNS = (
    *schema.PROJECT_COLUMNS,
    "ozellikler",
    "bedel_usd",
    "bedel_usd_m2",
    "sabit_550",
    "supheli_neden",
    "kohort_626",
    "bant_kat",
    "bant_daire",
    "oran",
)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--kaynak", default=str(SOURCE), help="ham kaynak klasörü (yapiradar/, literature/)")
    src = Path(a.parse_args().kaynak)
    s = get_settings()
    s.inputs_dir.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(
        src / "yapiradar" / "projeler.csv", sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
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
    cohort = duration_cohort(projects)
    pid = raw["proje_id"].astype(int)
    raw["supheli_neden"] = pid.map(reason).fillna("")
    raw["kohort_626"] = pid.isin(cohort["project_id"]).map({True: "1", False: "0"})

    for col in ("bant_kat", "bant_daire", "oran"):
        raw[col] = ""
    table = raw.loc[pid.isin(projects["project_id"]), list(COLUMNS)]
    table.to_csv(s.projects_csv, sep=";", index=False, encoding="utf-8", lineterminator="\n")
    print(
        f"yazıldı: {s.projects_csv} ({len(table)} konut projesi, kohort {int((table.kohort_626 == '1').sum())}, "
        f"şüpheli {int((table.supheli_neden != '').sum())})"
    )

    turkel = src / "literature" / "turkel2016_binalar.csv"
    if turkel.exists() and not s.turkel_csv.exists():
        shutil.copyfile(turkel, s.turkel_csv)
        print(f"kopyalandı: {s.turkel_csv}")


if __name__ == "__main__":
    main()
