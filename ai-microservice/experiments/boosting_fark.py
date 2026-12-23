"""CatBoost ve XGBoost ile ürün Lasso'su arasındaki MAE farkının belirsizliği: iller yeniden örneklenir (4000 çekiliş).

Tahminler `kiyas.py kendi boosting sure bant` parçalarından okunur (il gruplu 5 × 3); önce o çalıştırılmalı.
    uv run python experiments/boosting_fark.py
"""

import json

import bolumler
import numpy as np

from esticrete_ai.settings import get_settings
from esticrete_ai.validation import grouped_splits

PARTS = get_settings().reports_dir / "kendi-model-deneyleri" / "_parcalar"
BASE = "Lasso (ürün)"
DRAWS = 4000


def errors(store, table, name, rounded):
    """Proje başına mutlak hata, üç tekrarın ortalaması; tahminler kat sırasından veri sırasına çevrilir."""
    out = []
    for r in range(3):
        part = store[f"0|{name}|{r}"]
        order = np.concatenate([test for _, test in grouped_splits(table.groups, repeats=1, seed=r)])
        y, p = np.array(part["y"]), np.array(part["p"])
        assert np.allclose(y, table.log_y[order])
        if rounded:  # süre skoru gibi tam çeyrek
            y, p = np.round(np.exp(y)), np.maximum(1, np.round(np.exp(p)))
        e = np.empty(len(order))
        e[order] = np.abs(p - y)
        out.append(e)
    return np.mean(out, axis=0)


def main():
    for section, unit in (("sure", "çeyrek"), ("bant", "log oran")):
        store = json.loads((PARTS / f"boosting-{section}.json").read_text(encoding="utf-8"))
        table = bolumler.TABLES[section]()[0]
        g, rng = np.asarray(table.groups), np.random.default_rng(0)
        rows = [np.where(g == k)[0] for k in np.unique(g)]
        draws = [np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]) for _ in range(DRAWS)]
        base = errors(store, table, BASE, section == "sure")
        print(f"## {section} ({len(g)} proje, {len(rows)} il): MAE farkı, yöntem − Lasso ({unit}), %95 aralık\n")
        for name in sorted({k.split("|")[1] for k in store}):
            if "Boost (" not in name:
                continue
            d = errors(store, table, name, section == "sure") - base
            low, high = np.quantile([d[i].mean() for i in draws], [0.025, 0.975])
            print(f"- {name}: {d.mean():+.4f} [{low:+.4f}, {high:+.4f}]")
        print()


if __name__ == "__main__":
    main()
