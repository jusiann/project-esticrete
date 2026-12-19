"""Lasso yolu: ceza (alpha) güçlüden zayıfa giderken her özelliğin ölçekli katsayısı.

uv run python experiments/lasso_yolu.py
Ürün modelleriyle aynı veri, aynı özellikler, aynı ön işlem (medyanla doldurma + StandardScaler), hedef log.
Çıktı: data/outputs/raporlar/17-lasso-yolu.json (grafik verisi) ve 17-lasso-yolu.md (alpha = 0,01'deki katsayılar).
"""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path

from esticrete_ai.settings import get_settings  # noqa: E402

ALPHAS = np.logspace(-0.7, -3.3, 27)  # 0,2 … 0,0005
PRODUCT_ALPHA = 0.01


def path(x: pd.DataFrame, y) -> dict:
    filled = x.fillna(x.median())
    z = (filled - filled.mean()) / filled.std(ddof=0).replace(0, 1)
    log_y = np.log(np.asarray(y, dtype=float))
    _, coefs, _ = lasso_path(z.to_numpy(), log_y - log_y.mean(), alphas=ALPHAS)
    at = int(np.argmin(np.abs(ALPHAS - PRODUCT_ALPHA)))
    return {
        "n": int(len(x)),
        "alphas": [round(float(a), 6) for a in ALPHAS],
        "coefficients": {f: [round(float(v), 5) for v in coefs[i]] for i, f in enumerate(x.columns)},
        "at_product_alpha": {f: round(float(coefs[i][at]), 5) for i, f in enumerate(x.columns)},
    }


def duration() -> dict:
    from esticrete_ai.data import load_features, load_projects
    from esticrete_ai.datasets import duration_cohort
    from esticrete_ai.duration.features import TARGET, build_features

    p = duration_cohort(load_projects())
    return path(build_features(p, load_features()), p[TARGET])


def band() -> dict:
    from esticrete_ai.cost.band import band_features

    p = pd.read_csv(get_settings().projects_csv, sep=None, engine="python")
    p = p[p["oran"].notna() & (p["oran"] > 0)].reset_index(drop=True)
    x = band_features(p.kapali_alan_m2, p.bant_kat, p.bant_daire, p.blok_sayisi.fillna(1))
    return path(x, p.oran)


def completion() -> dict:
    from esticrete_ai.completion.features import TARGETS, build_features, labelled
    from esticrete_ai.data import load_projects

    projects = load_projects()
    out = {}
    for t in TARGETS:
        k = labelled(projects, t).reset_index(drop=True)
        out[t] = path(build_features(k, t), k[t])
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    result = {"sure_duration_v4": duration(), "bant_cost_band_v4": band()}
    result.update({f"tamamlama_{t}": v for t, v in completion().items()})
    reports = get_settings().reports_dir
    (reports / "17-lasso-yolu.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    lines = [f"# Lasso yolu (alpha {ALPHAS[0]:.3g} → {ALPHAS[-1]:.3g}; ürün alpha = {PRODUCT_ALPHA})", ""]
    for name, r in result.items():
        lines += [
            f"## {name} (n = {r['n']})",
            "",
            "| Özellik | β (alpha = 0,01) | ilk girdiği alpha |",
            "|---|---|---|",
        ]
        for f, b in sorted(r["at_product_alpha"].items(), key=lambda kv: -abs(kv[1])):
            enter = next((a for a, c in zip(r["alphas"], r["coefficients"][f], strict=True) if c != 0), None)
            lines.append(f"| {f} | {b:+.4f} | {'hiç' if enter is None else f'{enter:.4g}'} |")
        lines.append("")
    (reports / "17-lasso-yolu.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
