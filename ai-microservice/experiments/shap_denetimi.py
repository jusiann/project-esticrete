"""Süre açıklamasının (`DurationModel.explain`) resmî shap kütüphanesiyle eşitlik denetimi. Ürün bağımlılığı değildir.

    uv run --with shap python experiments/shap_denetimi.py
"""

import bolumler
import numpy as np
import shap

from esticrete_ai.duration.model import EFFECT_GROUPS, DurationModel
from esticrete_ai.settings import get_settings


def main():
    model = DurationModel.load(get_settings().models_dir / "duration_v5.json")
    x = bolumler.duration_data()[1][list(model.features)].astype(float)
    x = x.fillna(dict(zip(model.features, model.fill_values, strict=True)))
    means = np.array(model.means)
    coef = np.array(model.coefficients) / np.array(model.scales)
    linear = shap.LinearExplainer((coef, model.intercept - coef @ means), shap.maskers.Independent(means[None, :]))
    logs = model.log_contributions(x)
    print(f"Log katkı, {len(x)} proje, en büyük fark: {np.abs(linear.shap_values(x.to_numpy()) - logs).max():.1e}")

    index = {n: i for i, n in enumerate(model.features)}
    groups = np.column_stack([logs[:, [index[c] for c in cols if c in index]].sum(axis=1) for _, _, cols in EFFECT_GROUPS])
    exact = shap.explainers.Exact(lambda z: np.exp(model.intercept + z.sum(axis=1)),
                                  shap.maskers.Independent(np.zeros((1, groups.shape[1]))))  # fmt: skip
    ours = [{e.key: e.quarters for e in d.effects} for d in model.explain(x)]
    ours = np.array([[o[key] for key, _, _ in EFFECT_GROUPS] for o in ours])
    print(f"Çeyrek katkı, {len(x)} proje, en büyük fark: {np.abs(exact(groups).values - ours).max():.1e}")


if __name__ == "__main__":
    main()
