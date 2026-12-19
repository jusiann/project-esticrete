"""Bütün AI servisinin değerlendirme raporu: data/outputs/raporlar/degerlendirme.json ve .md (repo dışı, yalnız toplu sayılar).

uv run python experiments/evaluation_report.py      (önce training/train_all.py)

İçerik (her biri il gruplu 5 kat × 3 tekrar; karşılaştırma için rastgele 5 kat × 3 tekrar):
- Süre ve kat: referanslar ve ürün modeli; kat dışı tahminlerin dilim ortalamaları (her dilimde ≥ 30 proje), öğrenme eğrisi,
  Lasso düzenlileştirme yolu, sıfırdan gradyan inişinin kayıp eğrisi.
- Lojistik regresyon (gösterim): "süre 8 çeyrekten (2 yıl) uzun mu" ikili hedefi; AUC, Brier, taban orana göre beceri.
- Doğrusal regresyon (açık veri): Türkel 2016, 65 bina, m² başına beton ~ kat sayısı (katalogdaki eğimin kaynağı).
- Tamamlama, NLP (geliştirme ve ayrılmış test), imar çıkarımı, maliyet (Türk bandı) ölçümleri.
YapıRadar'dan tek proje değeri yazılmaz; sunumda gösterilecek her şey dilim ortalaması ya da ölçüttür.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from linear_gd import GradientDescentRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, lasso_path
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from esticrete_ai.completion.features import build_features as completion_features
from esticrete_ai.completion.features import labelled
from esticrete_ai.data import load_features, load_projects
from esticrete_ai.duration.features import build_features
from esticrete_ai.duration.score import area_bin_predictor, median_predictor
from esticrete_ai.loglinear import LEVELS, lasso_pipeline
from esticrete_ai.settings import get_settings
from esticrete_ai.validation import coverage_by_province, cross_validate, rounded_predictor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MIN_BIN = 30
ALPHA = 0.01


def scores(s) -> dict:
    return {"mae": s.mae, "rmse": s.rmse, "r2": s.r2, "within_1": s.within_1, "within_2": s.within_2,
            "fold_mae": list(s.fold_mae)}  # fmt: skip


def oof_predictions(x, y, groups, seed=0) -> np.ndarray:
    pred = np.empty(len(y))
    for train, test in GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(x, y, groups):
        pred[test] = rounded_predictor(ALPHA)(x.iloc[train], y[train], x.iloc[test])
    return pred


def binned(pred, y, n_bins=10) -> list[dict]:
    """Kat dışı tahmin dilimleri: dilim başına ortalama tahmin, ortalama gerçek, çeyrekler; her dilimde ≥ MIN_BIN proje."""
    n_bins = min(n_bins, len(y) // MIN_BIN)
    order = np.argsort(pred, kind="stable")
    out = []
    for idx in np.array_split(order, n_bins):
        out.append({"n": int(len(idx)), "pred_mean": float(pred[idx].mean()), "true_mean": float(y[idx].mean()),
                    "true_q25": float(np.quantile(y[idx], 0.25)), "true_q75": float(np.quantile(y[idx], 0.75))})  # fmt: skip
    return out


def learning_curve(x, y, groups, fractions=(0.2, 0.35, 0.5, 0.7, 0.85, 1.0)) -> list[dict]:
    rng = np.random.default_rng(0)
    rows = []
    for f in fractions:
        train_err, test_err = [], []
        for repeat in range(3):
            for train, test in GroupKFold(n_splits=5, shuffle=True, random_state=repeat).split(x, y, groups):
                sub = rng.choice(train, size=max(MIN_BIN, int(len(train) * f)), replace=False)
                predict = rounded_predictor(ALPHA)
                train_err.append(np.abs(predict(x.iloc[sub], y[sub], x.iloc[sub]) - y[sub]).mean())
                test_err.append(np.abs(predict(x.iloc[sub], y[sub], x.iloc[test]) - y[test]).mean())
        rows.append({"fraction": f, "n_train": int(len(y) * 0.8 * f), "train_mae": float(np.mean(train_err)),
                     "test_mae": float(np.mean(test_err))})  # fmt: skip
    return rows


def regularisation_path(x, y) -> dict:
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    xs = prep.fit_transform(x)
    alphas, coefs, _ = lasso_path(xs, np.log(y) - np.log(y).mean(), alphas=np.logspace(-4, -0.5, 40))
    chosen = int(np.argmin(np.abs(alphas - ALPHA)))
    order = np.argsort(-np.abs(coefs[:, chosen]))[:8]  # seçilen alpha'da en büyük 8 katsayı
    return {"alphas": alphas.tolist(), "chosen_alpha": ALPHA,
            "features": [x.columns[i] for i in order], "coefs": coefs[order].tolist()}  # fmt: skip


def gd_curve(x, y) -> dict:
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    xs = prep.fit_transform(x)
    gd = GradientDescentRegressor(learning_rate=0.05, n_iter=30000).fit(xs, np.log(y))
    design = np.c_[np.ones(len(xs)), xs]
    ols = np.linalg.lstsq(design, np.log(y), rcond=None)[0]
    # özellikler doğrusal bağımlıysa en küçük kareler katsayıları tek değil; tahminler karşılaştırılır
    gd_pred = gd.predict(xs)
    return {"loss": [float(v) for v in gd.loss_history_[:: max(1, len(gd.loss_history_) // 300)]],
            "iterations": len(gd.loss_history_),
            "max_abs_pred_diff_vs_ols": float(np.max(np.abs(gd_pred - design @ ols)))}  # fmt: skip


def evaluate_regression(name, x, y, groups, bin_column="log_area", reference=None) -> dict:
    s = pd.Series(y)
    g = pd.Series(np.asarray(groups))
    single = pd.Series(np.arange(len(y)))  # her satır kendi grubu: rastgele 5 kat
    models = {"Genel medyan": median_predictor, reference[0] if reference else "Alan dilimi medyanı": reference[1] if reference else area_bin_predictor(5, bin_column),
              "Lasso (ürün)": rounded_predictor(ALPHA)}  # fmt: skip
    grouped = {k: scores(cross_validate(m, x, s, g)) for k, m in models.items()}
    random = {k: scores(cross_validate(m, x, s, single)) for k, m in models.items()}
    coverage = coverage_by_province(lasso_pipeline(ALPHA), x, s, g, LEVELS)
    pred = oof_predictions(x, y, g)
    return {"name": name, "n": int(len(y)), "grouped": grouped, "random": random,
            "coverage": {str(k): v for k, v in coverage.items()}, "binned_oof": binned(pred, y),
            "residual_hist": np.histogram(pred - y, bins=np.arange(-12.5, 13.5, 1))[0].tolist(),
            "learning_curve": learning_curve(x, y, g), "lasso_path": regularisation_path(x, y), "gd": gd_curve(x, y)}  # fmt: skip


def logistic_demo(projects, amenities, threshold=8) -> dict:
    """Gösterim: süre > threshold çeyrek mi? Ürün modeli değildir."""
    x = build_features(projects, amenities)
    y = (projects["duration_quarters"].to_numpy() > threshold).astype(int)
    g = projects["province"].to_numpy()
    auc, brier, base_brier = [], [], []
    for repeat in range(3):
        for train, test in GroupKFold(n_splits=5, shuffle=True, random_state=repeat).split(x, y, g):
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
            )
            model.fit(x.iloc[train], y[train])
            p = model.predict_proba(x.iloc[test])[:, 1]
            auc.append(roc_auc_score(y[test], p))
            brier.append(brier_score_loss(y[test], p))
            base_brier.append(brier_score_loss(y[test], np.full(len(test), y[train].mean())))
    one = LogisticRegression().fit(x[["log_area"]], y)
    order = np.argsort(x["log_area"].to_numpy(), kind="stable")
    bins = [{"n": int(len(i)), "log_area_mean": float(x["log_area"].to_numpy()[i].mean()), "rate": float(y[i].mean())}
            for i in np.array_split(order, min(10, len(y) // MIN_BIN))]  # fmt: skip
    return {"threshold_quarters": threshold, "base_rate": float(y.mean()), "n": int(len(y)),
            "auc": float(np.mean(auc)), "brier": float(np.mean(brier)), "brier_base": float(np.mean(base_brier)),
            "brier_skill": float(1 - np.mean(brier) / np.mean(base_brier)),
            "one_feature": {"intercept": float(one.intercept_[0]), "coef_log_area": float(one.coef_[0][0])},
            "binned": bins}  # fmt: skip


def turkel_linear() -> dict:
    d = pd.read_csv(get_settings().turkel_csv, sep=";")
    xk, yb = d["kat_toplam"].to_numpy(float), (d["m_beton_m3"] / d["alan_m2"]).to_numpy(float)
    slope, intercept = np.polyfit(xk, yb, 1)
    fit = intercept + slope * xk
    r2 = 1 - ((yb - fit) ** 2).sum() / ((yb - yb.mean()) ** 2).sum()
    return {"source": "Türkel 2016, 65 bina (açık literatür verisi)", "x_floors": xk.tolist(), "y_concrete_m3_per_m2": yb.tolist(),
            "slope": float(slope), "intercept": float(intercept), "r2": float(r2)}  # fmt: skip


def nlp_numbers() -> dict:
    from esticrete_ai.nlp import evaluate
    from esticrete_ai.nlp.parser import parse_slots

    out = {}
    for name, holdout in (("dev", False), ("holdout", True)):
        sets = evaluate.load_sets(get_settings().nlp_dir, holdout=holdout)
        rep = evaluate.score(parse_slots, [r for v in sets.values() for r in v])
        out[name] = {"n": rep.rows, "micro_f1": rep.micro[2], "precision": rep.micro[0], "recall": rep.micro[1],
                     "core_macro_f1": rep.core_macro, "wrong_fills": rep.wrong_fills,
                     "fields": {f: rep.field(f)[2] for f in evaluate.CORE_FIELDS}}  # fmt: skip
    return out


def zoning_numbers() -> dict:
    """İmar çıkarımı, yeni ve fizibilite (geliştirme kümesi; experiments/zoning_measure.py ile aynı hesap)."""
    import zoning_measure as zm

    from esticrete_ai.nlp.normalize import normalize
    from esticrete_ai.nlp.zoning import extract

    rows = [json.loads(line) for line in get_settings().zoning_set.open(encoding="utf-8")]
    sys.path.insert(0, str(zm.ROOT / "documents" / "ml" / "nlp"))
    import kural

    def legacy(text):
        out = {}
        kural.imar(kural.katla(kural.kucuk(text)), out)
        return out

    result = {"n": len(rows), "fields": {}}
    old = zm.score(rows, legacy, zm.LEGACY_FIELDS)
    new = zm.score(rows, lambda t: extract(normalize(t))[0], zm.FIELDS)
    for f in zm.FIELDS:
        result["fields"][f] = {"support": sum(f in r["imar"] for r in rows), "new_f1": zm.f1(new[0][f], new[1][f], new[2][f])[2],
                               "old_f1": zm.f1(old[0][f], old[1][f], old[2][f])[2] if f in zm.LEGACY_FIELDS else None}  # fmt: skip
    return result


def main() -> None:
    warnings.filterwarnings("ignore")
    from esticrete_ai.datasets import duration_cohort

    projects, amenities = load_projects(), load_features()
    cohort = duration_cohort(projects)
    report = {}
    xd = build_features(cohort, amenities)
    report["duration"] = evaluate_regression(
        "Süre (kesilmesiz kohort)", xd, cohort["duration_quarters"].to_numpy(float), cohort["province"]
    )
    xa = build_features(projects, amenities)
    report["duration_all"] = {k: v for k, v in evaluate_regression("Süre (tüm veri)", xa, projects["duration_quarters"].to_numpy(float),
                                                                    projects["province"]).items() if k in ("name", "n", "grouped", "random")}  # fmt: skip
    floors = labelled(projects, "floor_count")
    report["floor"] = evaluate_regression("Kat", completion_features(floors, "floor_count"), floors["floor_count"].to_numpy(float),
                                          floors["province"])  # fmt: skip
    report["logistic"] = logistic_demo(cohort, amenities)
    report["turkel_linear"] = turkel_linear()
    report["completion"] = json.loads(get_settings().completion_model.read_text(encoding="utf-8"))[
        "metadata"
    ]["scores"]
    from esticrete_ai.cost.band import BAND_FILE

    band = json.loads((get_settings().models_dir / BAND_FILE).read_text(encoding="utf-8"))["metadata"]
    report["cost_band"] = {k: band[k] for k in ("version", "validation", "baseline", "n_train")}
    report["nlp"] = nlp_numbers()
    report["zoning_nlp"] = zoning_numbers()

    out = get_settings().reports_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "degerlendirme.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = ["# Değerlendirme raporu", ""]
    for key in ("duration", "duration_all", "floor"):
        r = report[key]
        lines += [
            f"## {r['name']} (n = {r['n']})",
            "",
            "| Yöntem | İl gruplu 5×3 MAE | R² | ±1 | Rastgele 5×3 MAE | R² |",
            "|---|---|---|---|---|---|",
        ]
        for m in r["grouped"]:
            g, ra = r["grouped"][m], r["random"][m]
            lines.append(
                f"| {m} | {g['mae']:.3f} | {g['r2']:.3f} | %{100 * g['within_1']:.1f} | {ra['mae']:.3f} | {ra['r2']:.3f} |"
            )
        if "coverage" in r:
            lines += ["", "Aralık kapsaması (il gruplu): " + ", ".join(f"%{int(float(k) * 100)}: {v['coverage']:.3f}" for k, v in r["coverage"].items()),
                      f"Gradyan inişi ile en küçük kareler arasındaki en büyük tahmin farkı (log): {r['gd']['max_abs_pred_diff_vs_ols']:.5f}"]  # fmt: skip
        lines.append("")
    lg = report["logistic"]
    lines += [f"## Lojistik regresyon (gösterim): süre > {lg['threshold_quarters']} çeyrek", "",
              f"n = {lg['n']}, taban oran {lg['base_rate']:.3f}; il gruplu 5×3 AUC {lg['auc']:.3f}, Brier {lg['brier']:.4f} "
              f"(taban {lg['brier_base']:.4f}), beceri {lg['brier_skill']:.3f}", ""]  # fmt: skip
    t = report["turkel_linear"]
    lines += [
        "## Doğrusal regresyon (Türkel 2016, 65 bina)",
        "",
        f"beton (m³/m²) = {t['intercept']:.4f} + {t['slope']:.5f} × kat; R² {t['r2']:.3f}",
        "",
    ]
    for name in ("dev", "holdout"):
        n = report["nlp"][name]
        lines.append(
            f"NLP {name}: n {n['n']}, mikro F1 {n['micro_f1']:.3f}, çekirdek makro {n['core_macro_f1']:.3f}, yanlış doldurma {n['wrong_fills']}"
        )
    (out / "degerlendirme.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
