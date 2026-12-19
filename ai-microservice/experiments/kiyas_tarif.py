"""Tamamlama hücrelerinde tarif kıyası: v2 (sabit Lasso), seçimli Lasso (yalnız doğrusal adaylar) ve v3 (otomatik).

    uv run python experiments/kiyas.py tamamlama-tarif {lasso|linear|auto|rapor} ...
        → data/outputs/raporlar/genel-regresor/tamamlama-tarif.md ("rapor" üç parçayı tek tabloya birleştirir)

Ürünü değiştirmez. Doğrulama ürünle aynı (il gruplu 5 kat × 3 tekrar, test illeri eğitimde yok); her dış katta
seçim yalnız eğitim satırlarıyla yapılır (`regressor.train_task`, 3 tekrarlı iç doğrulama, rule "min").
Tarifler (`EsticreteRegressor.fit` recipe):
- lasso  : completion_v2, sabit Lasso (alpha 0,01, kodlanmış tabloda ham özellikler);
- linear : seçimli Lasso (ham ya da ikili çarpım, alpha 0,1 / 0,01 / 0,001; orman ve topluluk yok);
- auto   : completion_v3 (linear adaylar + Random Forest + topluluk; hücrelerin çoğunda orman).
Her tarif ayrı süreçte koşabilir (parça dosyaları `_tarif-<tarif>.json`); "rapor" hepsi bitince tabloyu yazar.
Hücre başına MAE, MdAPE, tam isabet, %80 aralık kapsaması ve ortalama genişlik; seçilen tarifler (dış katlar).
"""

import json
import sys
import warnings
from collections import Counter

import numpy as np

from esticrete_ai.completion.features import GROUP, TARGETS, build_features, labelled
from esticrete_ai.data import load_projects
from esticrete_ai.loglinear import interval_bounds, rounded_point
from esticrete_ai.regressor import train_task
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import COMPLETION_VARIANTS
from esticrete_ai.validation import grouped_splits

ALPHA = 0.01
RECIPES = ("lasso", "linear", "auto")
LABEL = {"lasso": "v2 (sabit Lasso)", "linear": "Seçimli Lasso", "auto": "v3 (orman dahil)"}
NAMES = {"floor_count": "Kat", "unit_count": "Daire", "land_area_m2": "Arsa (m²)", "block_count": "Blok"}
INTEGER = {"floor_count", "unit_count", "block_count"}
OUT = get_settings().reports_dir / "genel-regresor"


def cell_scores(known, target: str, area_only: bool, recipe: str) -> dict:
    """Bir hücrenin (alan × senaryo) dış kat skorları; seçim her katta yalnız eğitim satırlarıyla."""
    x = build_features(known, target, area_only)
    y = known[target].to_numpy(float)
    groups = known[GROUP]
    integer = target in INTEGER
    errors, pct, exact, hits, widths, chosen = [], [], [], [], [], Counter()
    for train, test in grouped_splits(groups):
        m = train_task(x.iloc[train], y[train], groups.iloc[train], ALPHA, recipe)
        chosen[m.metadata.get("chosen", "ham")] += 1
        center = m.predict_log(x.iloc[test])
        pred = rounded_point(center) if integer else np.exp(center)
        errors.append(np.abs(pred - y[test]))
        pct.append(np.abs(pred - y[test]) / y[test])
        exact.append(pred == y[test])
        lower, upper = interval_bounds(center, *m.residual_quantiles["0.8"])
        hits.append((y[test] >= lower) & (y[test] <= upper))
        widths.append(upper - lower)
    return {
        "mae": float(np.concatenate(errors).mean()),
        "mdape": float(np.median(np.concatenate(pct))),
        "exact": float(np.concatenate(exact).mean()) if integer else None,
        "coverage": float(np.concatenate(hits).mean()),
        "width": float(np.concatenate(widths).mean()),
        "chosen": dict(chosen),
    }


def run(recipe: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"_tarif-{recipe}.json"
    done = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    projects = load_projects()
    for target in TARGETS:
        known = labelled(projects, target).reset_index(drop=True)
        for kind, area_only in (("full", False), ("area_only", True)):
            key = f"{target}/{kind}"
            if key in done:
                continue
            done[key] = cell_scores(known, target, area_only, recipe)
            path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            print(
                f"{recipe} {key}: MAE {done[key]['mae']:.3f}, kapsama {done[key]['coverage']:.3f}", flush=True
            )


def fmt(target: str, s: dict) -> str:
    mae = f"{s['mae']:.0f}" if target == "land_area_m2" else f"{s['mae']:.3f}"
    return f"{mae} | {s['mdape']:.3f} | {s['coverage']:.3f}"


def chosen_text(counter: dict) -> str:
    return ", ".join(f"{k} {n}" for k, n in sorted(counter.items(), key=lambda kv: -kv[1]))


def report() -> str:
    data = {r: json.loads((OUT / f"_tarif-{r}.json").read_text(encoding="utf-8")) for r in RECIPES}
    lines = [
        "# Tamamlama hücrelerinde tarif kıyası (completion_v2 / seçimli Lasso / completion_v3)",
        "",
        "Script: `experiments/kiyas.py tamamlama-tarif`; ayrıntı `kiyas_tarif.py`. Doğrulama ürünle aynı (il gruplu 5 × 3), "
        "seçim her dış katta yalnız eğitim satırlarıyla (3 tekrarlı iç doğrulama, en düşük MAE). Hücre: alan × senaryo "
        "(tam: yazılan diğer alanlarla; yalnız alan: kapalı alan ve bölge). Düşük MAE iyi; kapsama hedefi 0,80.",
        "",
        "| Alan | Senaryo | Tarif | MAE | MdAPE | %80 kapsama | MAE: v2'ye göre |",
        "|---|---|---|---|---|---|---|",
    ]
    notes = []
    for target in TARGETS:
        for kind in COMPLETION_VARIANTS:
            base = data["lasso"][f"{target}/{kind}"]["mae"]
            for r in RECIPES:
                s = data[r][f"{target}/{kind}"]
                diff = "—" if r == "lasso" else f"{100 * (s['mae'] / base - 1):+.1f}%"
                scen = "tam" if kind == "full" else "yalnız alan"
                lines.append(f"| {NAMES[target]} | {scen} | {LABEL[r]} | {fmt(target, s)} | {diff} |")
            notes.append(
                f"- {NAMES[target]} / {kind}: seçimli Lasso → {chosen_text(data['linear'][f'{target}/{kind}']['chosen'])}"
            )
    lines += ["", "Seçilen tarifler (15 dış kat):", *notes, ""]
    text = "\n".join(lines)
    (OUT / "tamamlama-tarif.md").write_text(text, encoding="utf-8")
    return text


def main(args: list[str]) -> None:
    warnings.filterwarnings("ignore")
    for a in args or ["rapor"]:
        if a == "rapor":
            print(report())
        elif a in RECIPES:
            run(a)
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
