"""Tamamlama modelini eğitir: models/completion_v4.json ve model kartı (ikisi de repo dışı).

uv run python training/train_completion.py
Dört alan (kat, daire, arsa, blok) aynı yoldan geçer: tam model (yazılan diğer alanlarla) ve yalnız-alan modeli
(kapalı alan + bölge), ikisi de ortak regresörden (`regressor.train_task`, log hedef) ve hepsi Lasso; hücrenin
tarifi `tasks.py`'de (sabit Lasso ya da seçimli Lasso; Random Forest ve topluluk üründe yok). Doğrulama il gruplu 5 kat × 3 tekrar; iki senaryo:
"yazılan alanlarla" (kayıtlı diğer alanlar girdi) ve "yalnız alan" (kullanıcı yalnız kapalı alanı yazdı).
Kıyas: genel medyan, oran kuralı (kapalı alan ÷ medyan alan oranı) ve completion_v2 (her hücrede sabit Lasso).
Ürün satırı ve %80 aralık kapsaması aynı katlarda, her katta seçim yeniden yapılarak.
"""

import warnings
from datetime import date

import numpy as np

from esticrete_ai.completion.features import GROUP, TARGETS, build_features, labelled
from esticrete_ai.completion.model import KINDS, train_completion_model
from esticrete_ai.data import load_projects
from esticrete_ai.loglinear import interval_bounds, lasso_pipeline, rounded_point
from esticrete_ai.regressor import train_task
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import COMPLETION, completion_task
from esticrete_ai.validation import completion_scores, grouped_splits

VERSION = COMPLETION.version
ALPHA = 0.01
NAMES = {"floor_count": "Kat sayısı", "unit_count": "Daire sayısı", "land_area_m2": "Arsa alanı (m²)",
         "block_count": "Blok sayısı"}  # fmt: skip
INTEGER = {"floor_count", "unit_count", "block_count"}


def median_rule(x_train, log_y, x_test):
    return np.full(len(x_test), np.median(log_y))


def ratio_rule(x_train, log_y, x_test):
    """log(hedef) = log(alan) − medyan log(alan / hedef)."""
    return x_test["log_area"].to_numpy() - np.median(x_train["log_area"].to_numpy() - log_y)


def lasso(x_train, log_y, x_test):
    return lasso_pipeline(ALPHA).fit(x_train, log_y).predict(x_test)


def product_scores(x, y: np.ndarray, groups, target: str, kind: str, integer: bool) -> tuple[dict, dict]:
    """Ürün hücresinin (ortak regresör, `tasks.py` tarifi) skorları ve %80 aralık kapsaması; katlar
    `completion_scores` ile aynı, seçim her katta yalnız eğitim satırlarıyla."""
    recipe = completion_task(target, kind).recipe
    errors, pct, exact, hits, widths = [], [], [], [], []
    for train, test in grouped_splits(groups):
        m = train_task(x.iloc[train], y[train], groups.iloc[train], ALPHA, recipe)
        center = m.predict_log(x.iloc[test])
        pred = rounded_point(center) if integer else np.exp(center)
        errors.append(np.abs(pred - y[test]))
        pct.append(np.abs(pred - y[test]) / y[test])
        exact.append(pred == y[test])
        lower, upper = interval_bounds(center, *m.residual_quantiles["0.8"])
        hits.append((y[test] >= lower) & (y[test] <= upper))
        widths.append(upper - lower)
    e = np.concatenate(errors)
    scores = {"mae": float(e.mean()), "mdape": float(np.median(np.concatenate(pct))),
              "exact": float(np.concatenate(exact).mean()) if integer else None}  # fmt: skip
    cover = {
        "coverage": float(np.concatenate(hits).mean()),
        "mean_width": float(np.concatenate(widths).mean()),
    }
    return scores, cover


def chosen_text(model) -> str:
    """Hücrenin tarifi: özellik tarifi ve alpha (bütün veriyle eğitilen model)."""
    lasso_model = model.task.members[0].model
    return f"{model.metadata.get('chosen', 'ham')}, alpha {lasso_model.metadata['alpha']}"


def main() -> None:
    warnings.filterwarnings("ignore")
    projects = load_projects()
    today = date.today().isoformat()
    model = train_completion_model(projects, ALPHA, {"version": VERSION, "trained_on": today})
    card = [f"# Model kartı: {VERSION}", "", f"- Eğitim tarihi: {today}",
            "- Yöntem: her alan için iki Lasso (log hedef), ortak regresörden: yazılan alanlarla tam model, yalnız kapalı alan "
            "yazıldığında alan + bölge modeli. Random Forest ve topluluk yok (açıklanabilirlik: her hücrede katsayılar var). "
            "Hücre başına tarif: dört hücrede sabit Lasso (alpha = 0,01, ham özellikler: kat tam, kat yalnız alan, daire yalnız "
            "alan, blok yalnız alan), dört hücrede seçimli Lasso (ham ya da ikili çarpım, alpha; zaten log olan sütuna ikinci log yok; il gruplu iç doğrulama, 3 tekrar, "
            "en düşük MAE: daire tam, arsa tam, arsa yalnız alan, blok tam). Tahmin tam sayıya (arsada m²'ye) yuvarlanır. "
            "Dosya: JSON (completion_v4.json; her hücre genişletilmiş log-doğrusal model: katsayılar, kodlayıcı, tarif).",
            "- Tam modelin girdileri: log kapalı alan, diğer üç alanın logu ve alana oranı (boşsa eğitim medyanı), 6 bölge",
            "- Doğrulama: il gruplu 5 kat × 3 tekrar; MAE, medyan mutlak yüzde hata (MdAPE), tam isabet; %80 aralığın kapsaması",
            "- completion_v2 (2026-11-28): sadeleştirme. floor_v1 ve completion_v1 (oran kuralı, Karma, üçlü seçim kuralı) "
            "tek modelde birleşti.",
            "- completion_v3 (2026-12-09, deney olarak kaldı, ürün değil): ortak regresör; yedi hücrede Lasso / Random Forest / "
            "topluluk seçimi.",
            "- completion_v4 (2026-12-09): bütün hücreler Lasso (Adil kararı); seçimli Lasso v2'den kötü olan dört hücrede "
            "sabit Lasso kaldı. Ölçüm: data/outputs/raporlar/genel-regresor/tamamlama-tarif.md.", ""]  # fmt: skip
    for target in TARGETS:
        known = labelled(projects, target)
        y, groups, integer = known[target].to_numpy(float), known[GROUP], target in INTEGER
        x_full = build_features(known, target)
        x_area = build_features(known, target, area_only=True)
        rows = {
            "Genel medyan": (completion_scores(median_rule, x_area, y, groups, integer),) * 2,
            "Oran kuralı (alan / medyan oran)": (completion_scores(ratio_rule, x_area, y, groups, integer),)
            * 2,
            "Lasso (completion_v2)": (
                completion_scores(lasso, x_full, y, groups, integer),
                completion_scores(lasso, x_area, y, groups, integer),
            ),
        }
        (s_full, cov_full), (s_area, cov_area) = (
            product_scores(xx, y, groups, target, kind, integer)
            for xx, kind in ((x_full, "full"), (x_area, "area_only"))
        )
        rows[f"Ürün ({VERSION})"] = (s_full, s_area)
        chosen = {k: model.models[target][k] for k in KINDS}
        card += [f"## {NAMES[target]} (n = {len(known)})", "",
                 "| Yöntem | Yazılan alanlarla: MAE | MdAPE | Tam isabet | Yalnız alan: MAE | MdAPE | Tam isabet |",
                 "|---|---|---|---|---|---|---|"]  # fmt: skip

        def cells(s):
            exact = "—" if s["exact"] is None else f"%{100 * s['exact']:.1f}"
            return f"{s['mae']:.3f} | {s['mdape']:.3f} | {exact}"

        card += [f"| {name} | {cells(a)} | {cells(b)} |" for name, (a, b) in rows.items()]
        model.metadata.setdefault("scores", {})[target] = {
            "n": int(len(known)), "known": {k: a for k, (a, _) in rows.items()}, "area_only": {k: b for k, (_, b) in rows.items()},
            "coverage_80": {"known": cov_full, "area_only": cov_area},
            "model": {k: {"kind": m.kind, "chosen": chosen_text(m)} for k, m in chosen.items()}}  # fmt: skip
        card += ["", f"%80 aralık kapsaması (ürün): yazılan alanlarla {cov_full['coverage']:.3f} (genişlik "
                 f"{cov_full['mean_width']:.2f}), yalnız alan {cov_area['coverage']:.3f} (genişlik "
                 f"{cov_area['mean_width']:.2f}).", ""]  # fmt: skip
        card += [f"Tarif (bütün veriyle): yazılan alanlarla {chosen_text(chosen['full'])}; yalnız alan "
                 f"{chosen_text(chosen['area_only'])}.", ""]  # fmt: skip
        for label, kind in (("Tam", "full"), ("Yalnız alan", "area_only")):
            card += [f"{label} modelin ölçekli katsayıları (sıfır olmayanlar): " + ", ".join(
                f"{k} {v:+.3f}" for k, v in chosen[kind].effects().items()), ""]  # fmt: skip
    card += ["## Sınırlar", "",
             "- Oran özellikleri log sütunlarının doğrusal birleşimidir; Lasso eşdeğerlerden birini seçer, katsayılar tek tek "
             "etki diye yorumlanmaz.",
             "- Kat sayısı projelerin yalnız bir kısmında kayıtlı; çok yüksek binalarda tahmin ortalamaya çekilir.",
             "- Tahminler kullanıcıya onay sorusu olarak sunulmalı, sessizce kullanılmamalı."]  # fmt: skip
    out = get_settings().models_dir
    model.save(out / COMPLETION.file)
    (out / COMPLETION.card).write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
