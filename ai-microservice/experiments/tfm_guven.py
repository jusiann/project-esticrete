"""TFM ile ürün Lasso'su arasındaki MAE farkı ve %95 güven aralığı (il kümeli bootstrap). Ürünü değiştirmez.

    uv run --with torch python experiments/tfm_guven.py    # data/outputs/raporlar/tfm-kendi/guven.json

Doğrulama ürünle aynı: il gruplu 5 kat × 3 tekrar. Ürün tarifi hücre başına `tasks.py`'den gelir. Her projenin mutlak
hatası üç tekrarda ortalanır; bootstrap projeleri değil illeri yeniden örnekler. Yalnız test örnekleminin
belirsizliğini ölçer; ön eğitim tohumunun etkisini ölçmez (tek ön eğitim var).
"""

import json
import warnings

import bolumler
import numpy as np
from tfm_kendi import EsticreteTFM

from esticrete_ai.loglinear import lasso_pipeline, rounded_point
from esticrete_ai.regressor import train_task
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import completion_task
from esticrete_ai.validation import grouped_splits

warnings.filterwarnings("ignore")
B = 10_000


def main() -> None:
    out = {}
    for section in ("sure", "bant", "tamamlama"):
        for t in bolumler.TABLES[section]():
            n, y, groups = len(t.x), np.exp(t.log_y), t.groups.reset_index(drop=True)
            integer = section != "bant" and t.key != "land_area_m2"
            err = {"lasso": np.zeros(n), "tfm": np.zeros(n)}
            for train, test in grouped_splits(groups):
                xa, xb = t.x.iloc[train], t.x.iloc[test]
                if section == "tamamlama":
                    recipe = completion_task(t.key, "full").recipe
                    m = train_task(xa, y[train], groups.iloc[train], 0.01, recipe)
                    lasso = m.predict_log(xb)
                else:
                    lasso = lasso_pipeline(0.01).fit(xa, t.log_y[train]).predict(xb)
                for name, lp in (
                    ("lasso", lasso),
                    ("tfm", EsticreteTFM().fit(xa, t.log_y[train]).predict(xb)),
                ):
                    if section == "bant":
                        e = np.abs(lp - t.log_y[test])
                    else:
                        e = np.abs((rounded_point(lp) if integer else np.exp(lp)) - y[test])
                    err[name][test] += e / 3
            codes, names = groups.factorize()
            k = len(names)
            size = np.bincount(codes, minlength=k)
            sums = {a: np.bincount(codes, weights=e, minlength=k) for a, e in err.items()}
            draw = np.random.default_rng(0).integers(0, k, (B, k))
            mae = {a: s[draw].sum(1) / size[draw].sum(1) for a, s in sums.items()}
            pct = 100 * (mae["tfm"] / mae["lasso"] - 1)
            a, b = err["lasso"].mean(), err["tfm"].mean()
            key = t.key or section
            out[key] = {"n": n, "il": k, "lasso": a, "tfm": b, "fark_yuzde": 100 * (b / a - 1),
                        "alt": float(np.quantile(pct, 0.025)), "ust": float(np.quantile(pct, 0.975))}  # fmt: skip
            r = out[key]
            print(f"{key:14s} n={n:5d} il={k:3d} lasso={a:10.4f} tfm={b:10.4f} fark=%{r['fark_yuzde']:+.1f}"
                  f" [{r['alt']:+.1f}, {r['ust']:+.1f}]", flush=True)  # fmt: skip
    path = get_settings().reports_dir / "tfm-kendi" / "guven.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
