"""Süre ürün modelini eğitir, `models/` altına JSON ve model kartı yazar (ikisi de repo dışı).

Çalıştırma: uv run python training/train_duration.py [--alpha 0.01]
Eğitim ve ölçüm verisi: kesilmesiz kohort (çift taraflı kesilmeden arınmış), veri girişi hatası şüpheli satırlar çıkarılmış.
Doğrulama il gruplu 5 kat × 3 tekrar: test illeri eğitimde yok.
"""

import argparse
import warnings
from datetime import date

from esticrete_ai.data import load_features, load_projects
from esticrete_ai.datasets import duration_cohort
from esticrete_ai.duration.features import GROUP, TARGET, build_features
from esticrete_ai.duration.model import train_duration_model
from esticrete_ai.duration.score import area_bin_predictor, median_predictor
from esticrete_ai.loglinear import lasso_pipeline
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import DURATION
from esticrete_ai.validation import coverage_by_province, cross_validate, rounded_predictor

VERSION = DURATION.version


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.01)
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    amenities = load_features()
    train = duration_cohort(load_projects())
    x, y = build_features(train, amenities), train[TARGET]
    groups = train[GROUP]
    model = train_duration_model(
        train, amenities, args.alpha, {"version": VERSION, "trained_on": date.today().isoformat()}
    )
    model.save(get_settings().models_dir / DURATION.file)

    scores = {
        "Genel medyan": cross_validate(median_predictor, x, y, groups),
        "Alan dilimi medyanı": cross_validate(area_bin_predictor(), x, y, groups),
        "Doğrusal model (Lasso, ürün)": cross_validate(rounded_predictor(args.alpha), x, y, groups),
    }
    coverage = coverage_by_province(lasso_pipeline(args.alpha), x, y, groups)
    product, area_bin = scores["Doğrusal model (Lasso, ürün)"], scores["Alan dilimi medyanı"]
    public = int((train["ownership"] == "public").sum())
    card = [
        f"# Model kartı: {VERSION}",
        "",
        f"- Eğitim tarihi: {date.today().isoformat()}",
        f"- Yöntem: Lasso (alpha = {args.alpha}), hedef log(süre, çeyrek); tahmin tam çeyreğe yuvarlanır",
        f"- Eğitim verisi: kesilmesiz kohort, şüpheli satırlar çıkarılmış, n = {len(train)} konut projesi",
        f"- Girdiler ({len(model.features)}): " + ", ".join(model.features),
        "- Kullanılmayanlar: başlangıç yılı ve çeyreği, arsa alanı, bedel, il ve ilçe, tek tek özellik bayrakları",
        "- v4 (2026-11-24): sadeleştirme. v3'teki il / ilçe kodlayıcısı, başlangıç çeyreği, blok başına daire ve 7 özellik bayrağı çıkarıldı; ilçe gruplu MAE %1,2 kötüleşti (v3 2,335 → 2,363).",
        "- v5 (2026-12-24): bölge göstergeleri çıkarıldı (Adil). İl gruplu MAE farkı sıfır; ölçüm: experiments/bolge_etkisi.py. Bilinen bedel: Karadeniz projelerinde eksik tahmin artar.",
        "",
        "## Doğrulama (il gruplu 5 kat × 3 tekrar; test illeri eğitimde yok)",
        "",
        "| Yöntem | MAE (çeyrek) | RMSE | R² | ±1 çeyrek | ±2 çeyrek |",
        "|---|---|---|---|---|---|",
    ]
    card += [
        f"| {name} | {s.mae:.3f} | {s.rmse:.3f} | {s.r2:.3f} | {s.within_1:.1%} | {s.within_2:.1%} |"
        for name, s in scores.items()
    ]
    card += ["", "## Tahmin aralığı (il gruplu, aralık yalnız eğitim katından)", "",
             "| Düzey | Kapsama | Ortalama genişlik (çeyrek) |", "|---|---|---|"]  # fmt: skip
    card += [
        f"| %{int(k * 100)} | {v['coverage']:.3f} | {v['mean_width']:.2f} |" for k, v in coverage.items()
    ]
    card += ["", "## Katsayılar (ölçekli, sıfır olmayanlar)", "", "| Özellik | Katsayı |", "|---|---|"]
    card += [f"| {name} | {value:+.3f} |" for name, value in model.effects().items()]
    card += [
        "",
        "## Ölçümden çıkan notlar",
        "",
        f"- MAE farkı (alan dilimi kuralı − ürün): {area_bin.mae - product.mae:+.3f} çeyrek (%{100 * (area_bin.mae - product.mae) / area_bin.mae:+.1f}); artı değer ürünün daha iyi olduğunu gösterir.",
        f"- %80 aralığın ortalama genişliği {coverage[0.8]['mean_width']:.2f} çeyrek (yaklaşık {coverage[0.8]['mean_width'] / 4:.1f} yıl).",
        f"- Eğitimde {public} kamu projesi var ({public / len(train):.1%}); `is_public` katsayısı bu sayıya dayanır.",
        "- Gözlem penceresi dışı kalan projeler bu modelde kullanılmadı (çift taraflı kesilme).",
    ]
    (get_settings().models_dir / DURATION.card).write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
