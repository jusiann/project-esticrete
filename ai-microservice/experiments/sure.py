"""Süreyi terminalde dene: uygulamanın sekiz girdisiyle tek proje (duration_v4), katkı dökümü ve aralıklar.

Çalıştırma (ai-microservice klasöründe):
    uv run python experiments/sure.py --alan 12000 --il Antalya --kat 8 --daire 96 --blok 3 --bodrum 1
    uv run python experiments/sure.py --alan 12000 --il Antalya --ilce Muratpaşa --kat 8 --daire 96 --blok 3 \\
        --bodrum 1 --ozellik "Kapalı Otopark" --ozellik "Yüzme Havuzu" --baslangic 2027-1 --kaydet

Girdiler experiments/maliyet.py ile aynıdır. Süre modeli bunların beşini kullanır: kapalı alan, il (bölgeye çevrilir),
daire, blok, özellik sayısı. Kat, bodrum ve kalite süre modeline girmez (kat kohortta %71 boş; bodrum ve kalite
YapıRadar'da yok); maliyetle aynı komutu yazabilmek için kabul edilir. Kamu / özel uygulamada her zaman özeldir.
--baslangic YYYY-Ç: bitiş çeyreği = başlangıç + süre. --kaydet: sonuç data/outputs/tahminler/ altına JSON.
"""

import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

from esticrete_ai.duration.features import build_features, canonical_amenities
from esticrete_ai.duration.model import DurationModel
from esticrete_ai.regions import region_of
from esticrete_ai.settings import get_settings

FEATURES = ("Güvenlik Sistemleri", "Çocuk Oyun Alanları", "Spor Alanları", "Yüzme Havuzu", "Fitness",
            "Hamam / Spa / Sauna", "Jeneratör", "Kapalı Otopark", "Doğalgaz", "Peyzaj")  # fmt: skip
NAMES = {"log_area": "log alan", "log_area_sq": "log alan²", "log_units": "log daire", "log_blocks": "log blok",
         "is_public": "kamu", "amenity_count": "özellik sayısı"}  # fmt: skip


def quarter_label(index: int) -> str:
    return f"{index // 4}-{index % 4 + 1}. çeyrek"


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--alan", type=float, required=True, help="kapalı alan m² (bodrum dahil)")
    a.add_argument("--il", required=True)
    a.add_argument("--ilce", default="")
    a.add_argument("--kat", type=int, help="süre modeline girmez")
    a.add_argument("--daire", type=int, required=True)
    a.add_argument("--blok", type=int, default=1)
    a.add_argument("--bodrum", type=int, default=0, help="süre modeline girmez")
    a.add_argument(
        "--kalite", default="standart", choices=("ekonomik", "standart", "lüks"), help="süre modeline girmez"
    )
    a.add_argument("--ozellik", action="append", default=[], choices=FEATURES, help="tekrarlanabilir")
    a.add_argument("--baslangic", help="başlangıç çeyreği YYYY-Ç, örnek 2027-1")
    a.add_argument(
        "--kaydet", action="store_true", help="sonucu data/outputs/tahminler/ altına JSON olarak yaz"
    )
    x = a.parse_args()

    region = region_of(x.il)
    if region is None:
        a.error(f"bilinmeyen il: {x.il}")
    settings = get_settings()
    model = DurationModel.load(settings.duration_model)
    est = model.predict_one(x.alan, x.daire, x.blok, region, "private", tuple(x.ozellik))

    project = pd.DataFrame({"project_id": [0], "gross_area_m2": [x.alan], "unit_count": [x.daire], "block_count": [x.blok],
                            "region": [region], "ownership": ["private"]})  # fmt: skip
    names = canonical_amenities(x.ozellik)
    feats = build_features(project, pd.DataFrame({"project_id": [0] * len(names), "feature": names}))
    values = feats[list(model.features)].to_numpy(dtype=float)[0]
    scaled = (values - np.array(model.means)) / np.array(model.scales)
    contrib = scaled * np.array(model.coefficients)
    log_pred = model.intercept + contrib.sum()

    area = f"{x.alan:,.0f}".replace(",", ".")
    print(f"\n{x.il}{' / ' + x.ilce if x.ilce else ''} ({region}): {area} m², {x.daire} daire, {x.blok} blok, "
          f"{len(names)} özellik")  # fmt: skip
    print(f"Modele girmeyenler: kat {x.kat if x.kat is not None else '—'}, bodrum {x.bodrum}, kalite {x.kalite} "
          "(duration_v4: kat kohortta %71 boş, bodrum ve kalite veride yok)\n")  # fmt: skip
    print("HESAP: log(süre) = sabit + Σ ölçekli değer × katsayı")
    print(
        f"  {'sabit (ortalama proje)':32} {model.intercept:+.3f}   (e^ = {np.exp(model.intercept):.1f} çeyrek)"
    )
    for f, v, z, c in sorted(
        zip(model.features, values, scaled, contrib, strict=True), key=lambda r: -abs(r[3])
    ):
        if abs(c) >= 0.0005:
            label = NAMES.get(f, f.replace("region_", "bölge: ") + (" (1)" if v else " (0)"))
            print(f"  {label:32} {c:+.3f}   değer {v:.3f}, ölçekli {z:+.2f}")
    print(f"  {'toplam log(süre)':32} {log_pred:+.3f}   → e^ = {np.exp(log_pred):.2f} → yuvarla\n")

    print(f"  SÜRE: {est.quarters} çeyrek (yaklaşık {est.quarters * 3} ay)")
    print(
        f"  %50 aralık: {est.interval_50[0]}–{est.interval_50[1]} çeyrek · %80 aralık: {est.interval_80[0]}–{est.interval_80[1]} çeyrek"
    )
    end = None
    if x.baslangic:
        year, q = (int(t) for t in x.baslangic.split("-"))
        start = year * 4 + q - 1
        end = {"tahmin": quarter_label(start + est.quarters), "aralik_80": [quarter_label(start + est.interval_80[0]),
               quarter_label(start + est.interval_80[1])]}  # fmt: skip
        print(f"  Bitiş: {end['tahmin']} (%80: {end['aralik_80'][0]} – {end['aralik_80'][1]})")
    meta = model.metadata
    print(f"\n  Model: {meta.get('version', 'duration_v4')}, {meta.get('n_train')} projeyle; aralıklar görülmemiş illerdeki "
          "artıklardan (il gruplu doğrulama)")  # fmt: skip

    if x.kaydet:
        out = settings.estimates_dir
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"sure-{x.il.lower().replace(' ', '-')}-{datetime.now():%Y%m%d-%H%M%S}.json"
        result = {"girdi": vars(x), "bolge": region, "sure_ceyrek": est.quarters, "aralik_50": list(est.interval_50),
                  "aralik_80": list(est.interval_80), "log_sure": float(log_pred), "bitis": end,
                  "katkilar": {f: float(c) for f, c in zip(model.features, contrib, strict=True)}}  # fmt: skip
        path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  kaydedildi: {path}")


if __name__ == "__main__":
    main()
