"""Türk projelerinde maliyet: fizibilite çekirdeği ile yeni çekirdek aynı girdilerle, Türk referanslarına karşı.

uv run python experiments/turkish_projects.py   (önce training/train_cost_band.py)
Yerel veri gerekir; çıktı yalnız toplu ölçütlerdir. Hiçbir referans gerçekleşen maliyet değildir:
- A. YapıRadar bedel_usd (süre kohortuyla ortak 2019–2021 konut): çoğu "alan × birim bedel" kestirimi; başlangıç ayının kuruyla TL'ye çevrilip
  TÜİK endeksiyle 2026-10'a taşınır.
- B. Yapı Yaklaşık Birim Maliyetleri Tebliği 2026 (teblig2026): sınıf birim maliyeti × alan; %15 genel gider + %10 kâr içerir.
- C. Bedeli yayımlanmış üç proje (iç not documents/docs/arastirma/notlar/2026-10-20-gercek-proje-kontrolu.md; kaynakları bib'de değil, rapora girmez).
Referans doğrudan maliyete çevrilirken ÷ 1,25 (kâr + genel gider) uygulanır.
Yeni çekirdeğin aralığı Türk referans bandıdır (cost_band_v4). Bant A kümesinden kestirildiği için A'daki kapsaması
iyimserdir; dürüst sayı bant dosyasındaki görülmemiş il kapsamasıdır. B ve C bant için bağımsızdır.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))  # kalibrasyon verisi yardımcıları

from cost_band_data import OVERHEAD, engine_input, reference_projects, reference_tl, usd_rate  # noqa: E402

from esticrete_ai.cost.catalog import load_catalog  # noqa: E402
from esticrete_ai.cost.estimate import estimate, load_band  # noqa: E402

PUBLISHED = [
    (
        "İzmit Sepetçi (alan medyan varsayım); sözleşme bedeli",
        dict(
            il="Kocaeli",
            kapali_alan_m2=round(84 * 138),
            daire_sayisi=84,
            blok_sayisi=4,
            kat_sayisi=6,
            arsa_m2=8252.53,
        ),
        264.95e6,
    ),
    (
        "Elmadağ (kat 11 varsayım); muhammen bedel, altyapı dahil",
        dict(
            il="Ankara", kapali_alan_m2=67272, daire_sayisi=326, blok_sayisi=10, kat_sayisi=11, arsa_m2=36215
        ),
        1845.0e6,
    ),
    (
        "Osmangazi (kat 20 varsayım); ÇED yatırım tutarı",
        dict(il="Bursa", kapali_alan_m2=83560, daire_sayisi=471, blok_sayisi=6, kat_sayisi=20),
        2210.2e6,
    ),
]


def run_both(project: dict, legacy) -> dict:
    motor, maliyet, prices = legacy
    old = maliyet.hesapla(motor.hesapla(project), project, prices, "2026-10")["maliyet"]["dogrudan"]
    new = estimate(project, price_month="2026-10")["maliyet"]
    band = new["turk_bandi"]["dogrudan"]
    return {"old_mid": old["orta"], "old_low": old["alt"], "old_high": old["ust"], "new_mid": new["dogrudan"]["orta"],
            "band_low": band["alt"], "band_high": band["ust"]}  # fmt: skip


def summary(df: pd.DataFrame, ref: str) -> list[str]:
    def row(name, est, low, high):
        ratio = df[ref] / df[est]
        inside = ((df[ref] >= df[low]) & (df[ref] <= df[high])).mean()
        width = ((df[high] - df[low]) / df[est]).median()
        return f"| {name} | {ratio.median():.2f} | {np.median(np.abs(np.log(ratio))):.2f} | %{100 * inside:.0f} | {width:.2f} |"

    return [
        "| Yöntem | Referans / nokta (medyan) | Mutlak log hata (medyan) | Referans aralıkta | Aralık genişliği / nokta |",
        "|---|---|---|---|---|",
        row("Fizibilite: nokta, kalem bantları toplamı (Alberta Class 5)", "old_mid", "old_low", "old_high"),
        row("Yeni: nokta, Türk referans bandı", "new_mid", "band_low", "band_high"),
    ]


def main() -> None:
    warnings.filterwarnings("ignore")
    band = load_band()
    if band is None:
        raise SystemExit("önce: uv run python training/train_cost_band.py")
    sys.path.insert(0, str(ROOT / "documents" / "ml" / "core"))
    import fiyat
    import maliyet
    import motor

    legacy = (motor, maliyet, fiyat.varsayilan_liste()[0])
    rate = usd_rate("2026-10-31").value
    catalog = load_catalog()
    tl, by_floor = catalog.group("teblig_tl"), catalog.group("teblig_kat")

    rows = []
    for r in reference_projects().itertuples():
        p = engine_input(r)
        out = run_both(p, legacy)
        cls = next(name for name in tl if p["kat_sayisi"] <= by_floor[name])
        out.update(year=r.start_year, floor_known=r.floor_known,
                   bedel=reference_tl(r.bedel_usd, r.start_year, r.start_quarter, "2026-10"), teblig=tl[cls] * p["kapali_alan_m2"] / OVERHEAD)  # fmt: skip
        rows.append(out)
    d = pd.DataFrame(rows)

    lines = [f"Kur {rate} TL/USD (TCMB, fiyat ayı 2026-10). Kalite standart, özellik yok, aynı girdi iki çekirdeğe.",
             f"Türk referans bandı {band.metadata['version']} (projeye özel Lasso); görülmemiş illerde kapsama "
             f"{band.metadata['validation']['coverage']:.3f} (hedef 0,80).\n"]  # fmt: skip
    lines += [
        f"## A. YapıRadar bedeli ÷ 1,25 (süre kohortuyla ortak 2019–2021 konut, n = {len(d)}; bant bu kümeden, kapsama iyimser)",
        "",
    ]
    lines += summary(d, "bedel")
    lines += [
        "",
        "Başlangıç yılına göre referans / nokta (medyan): "
        + " · ".join(
            f"{y}: {g.bedel.div(g.new_mid).median():.2f} (n={len(g)})" for y, g in d.groupby("year")
        ),
    ]
    lines += ["", f"## B. Tebliğ 2026 sınıf maliyeti ÷ 1,25 (n = {len(d)}; bant için bağımsız)", ""]
    lines += summary(d, "teblig")
    lines += ["", "## C. Bedeli yayımlanmış üç proje (referans ÷ 1,25; bant için bağımsız)", "",
              "| Proje | Referans (M TL) | Fizibilite nokta (alt–üst) | Yeni nokta (Türk bandı) | Ref / nokta | Fizibilite aralıkta | Türk bandında |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for name, p, ref in PUBLISHED:
        o = run_both(dict(p, ozellikler=[], kalite="standart"), legacy)
        r = ref / OVERHEAD
        lines.append(
            f"| {name} | {r / 1e6:,.0f} | {o['old_mid'] / 1e6:,.0f} ({o['old_low'] / 1e6:,.0f}–{o['old_high'] / 1e6:,.0f}) | "
            f"{o['new_mid'] / 1e6:,.0f} ({o['band_low'] / 1e6:,.0f}–{o['band_high'] / 1e6:,.0f}) | {r / o['new_mid']:.2f} | "
            f"{'evet' if o['old_low'] <= r <= o['old_high'] else 'hayır'} | {'evet' if o['band_low'] <= r <= o['band_high'] else 'hayır'} |"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
