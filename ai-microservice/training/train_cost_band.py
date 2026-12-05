"""Maliyet referans bandını eğitir: models/cost_band_v4.json ve model kartı (ikisi de repo dışı).

uv run python training/train_cost_band.py

v4 (2026-12-05): oran = YapıRadar referansı ÷ motorun doğrudan maliyet tahmini. Ortak çekirdekle (log hedefte Lasso,
`loglinear.py`) oran projenin girdilerinden (alan, kat, blok, daire başına alan) tahmin edilir; %80 bant artıkların
%10 ve %90 dilimi. Bölge girmez (maliyet ulusal). v3'te bant herkese aynı iki sayıydı (oranların %10 ve %90 dilimi);
karşılaştırma için kartta "sabit bant" satırı olarak durur.
Doğrulama il gruplu 5 kat × 3 tekrar: test illeri hiçbir aşamada görülmez. Kat ya da daire sayısı kayıtlı olmayan
projelerde tamamlama modeli de her katta yalnız eğitim illeriyle yeniden eğitilir.
"""

import warnings
from datetime import date

import numpy as np
import pandas as pd
from cost_band_data import LEVELS, OVERHEAD, engine_input, fill_missing, reference_parts, reference_projects
from sklearn.model_selection import GroupKFold

from esticrete_ai.completion.model import train_completion_model
from esticrete_ai.cost.band import BAND_FILE, LEVEL, VERSION, band_features
from esticrete_ai.cost.estimate import estimate
from esticrete_ai.data import load_projects
from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.settings import get_settings

PRICE_MONTH = "2026-10"
ALPHA = 0.01


def direct_mid(r) -> float:
    return estimate(engine_input(r), price_month=PRICE_MONTH, reference_band=False)["maliyet"]["dogrudan"]["orta"]


def features(p):
    return band_features(p["gross_area_m2"], p["floors_used"], p["units_used"], p["block_count"].fillna(1))


def write_training_table(p, parts, point, ratio) -> None:
    """Bandın eğitim tablosu (yerel, repo dışı; YapıRadar bedeli içerir): her proje için motor girdisi, bedel, dönüşüm
    adımları, motorun doğrudan maliyeti ve oran. data/derived/yapiradar/bant_egitim_626.csv"""
    t = pd.DataFrame({
        "proje_id": p["project_id"], "il": p["province"], "baslangic_yil": p["start_year"],
        "baslangic_ceyrek": p["start_quarter"], "kapali_alan_m2": p["gross_area_m2"], "kat": p["floors_used"],
        "kat_kayitli": p["floor_known"], "daire": p["units_used"], "daire_kayitli": p["unit_known"],
        "blok": p["block_count"].fillna(1).astype(int), "bedel_usd": p["bedel_usd"],
        "bedel_usd_m2": (p["bedel_usd"] / p["gross_area_m2"]).round(1),
    })  # fmt: skip
    t = pd.concat([t, parts.round({"usd_kuru": 4, "tuik_carpani": 4, "referans_tl": 0})], axis=1)
    t["motor_dogrudan_tl"], t["oran"] = point.round(0), ratio.round(4)
    out = get_settings().derived_dir / "yapiradar" / f"bant_egitim_{len(t)}.csv"
    t.to_csv(out, sep=";", index=False, encoding="utf-8")
    print(f"yazıldı: {out} ({len(t)} proje)")


def main() -> None:
    warnings.filterwarnings("ignore")
    p = reference_projects()
    point = np.array([direct_mid(r) for r in p.itertuples()])
    parts = pd.DataFrame([reference_parts(r.bedel_usd, r.start_year, r.start_quarter, PRICE_MONTH) for r in p.itertuples()])
    reference = parts["referans_tl"].to_numpy()
    ratio = reference / point
    write_training_table(p, parts, point, ratio)
    groups = p["province"].to_numpy()
    x = features(p)

    # Doğrulamada kayıtsız kat ve daire, yalnız eğitim illerinin etiketleriyle eğitilmiş tamamlama modelinden gelir.
    all_projects = load_projects()
    unknown = ~(p["floor_known"] & p["unit_known"]).to_numpy()
    cache: dict[frozenset, tuple] = {}

    def fold_data(train):
        provinces = frozenset(groups[train])
        if provinces not in cache:
            model = train_completion_model(all_projects[all_projects["province"].isin(provinces)])
            q = p.copy()
            q.loc[unknown] = fill_missing(p[unknown], model).to_numpy()
            fold_point = point.copy()
            fold_point[unknown] = [direct_mid(r) for r in q[unknown].itertuples()]
            cache[provinces] = (reference / fold_point, features(q))
        return cache[provinces]

    scores = {"model": {"in": [], "w": [], "mae": []}, "sabit": {"in": [], "w": [], "mae": []}}
    for repeat in range(3):
        for train, test in GroupKFold(n_splits=5, shuffle=True, random_state=repeat).split(ratio, groups=groups):
            r, xf = fold_data(train)
            m = LogLinearModel.fit(xf.iloc[train], r[train], groups[train], ALPHA)
            center = m.predict_log(xf.iloc[test])
            lo, hi = m.residual_quantiles[LEVEL]
            low, high = np.exp(center + lo), np.exp(center + hi)
            s = scores["model"]
            s["in"] += list((r[test] >= low) & (r[test] <= high))
            s["w"] += list(high - low)
            s["mae"] += list(np.abs(np.log(r[test]) - center))
            q10, q90 = np.quantile(r[train], LEVELS)
            s = scores["sabit"]
            s["in"] += list((r[test] >= q10) & (r[test] <= q90))
            s["w"] += [q90 - q10] * len(test)
            s["mae"] += list(np.abs(np.log(r[test]) - np.median(np.log(r[train]))))
    summary = {k: {"coverage": float(np.mean(v["in"])), "mean_width": float(np.mean(v["w"])),
                   "log_mae": float(np.mean(v["mae"]))} for k, v in scores.items()}  # fmt: skip

    method = (f"oran = YapıRadar bedeli (USD × başlangıç ayı TCMB kuru × TÜİK endeksiyle {PRICE_MONTH}'e taşıma) ÷ "
              f"{OVERHEAD} / motorun doğrudan maliyet tahmini; log(oran) üzerinde Lasso (alan, kat, blok, daire başına "
              "alan; bölge yok), %80 bant artıkların %10–%90 dilimi; süre kohortuyla ortak konut projeleri (2019–2021)")  # fmt: skip
    model = LogLinearModel.fit(x, ratio, groups, ALPHA, metadata={
        "version": VERSION, "trained_on": date.today().isoformat(), "price_month": PRICE_MONTH, "method": method,
        "validation": {"scheme": "il gruplu 5 kat × 3 tekrar", "nominal": 0.80, **summary["model"]},
        "baseline": {"name": "sabit bant (v3: oranların %10–%90 dilimi)", **summary["sabit"]},
    })  # fmt: skip
    out = get_settings().models_dir
    model.save(out / BAND_FILE)

    lo, hi = model.residual_quantiles[LEVEL]
    b, m_ = summary["sabit"], summary["model"]
    card = [
        f"# Model kartı: {VERSION}",
        "",
        f"- Eğitim tarihi: {model.metadata['trained_on']}; fiyat ayı {PRICE_MONTH}",
        f"- Yöntem: {method}",
        f"- Veri: {len(p)} konut projesi, {p['province'].nunique()} il ({int(p.floor_known.sum())} kat, "
        f"{int(p.unit_known.sum())} daire kayıtlı; diğerleri tamamlama modeliyle); kalite standart, özellik yok",
        f"- Girdiler: {', '.join(x.columns)}; Lasso alpha = {ALPHA}",
        f"- Artık dilimleri (log): %10 {lo:+.3f}, %90 {hi:+.3f} → bant = tahmin edilen oran × {np.exp(lo):.2f} … × {np.exp(hi):.2f}",
        "",
        "## Doğrulama (görülmemiş iller, il gruplu 5 × 3)",
        "",
        "| Yöntem | Kapsama (hedef 0,80) | Ortalama genişlik (× nokta) | Merkez hatası (log oran MAE) |",
        "|---|---|---|---|",
        f"| Sabit bant (v3) | {b['coverage']:.3f} | {b['mean_width']:.3f} | {b['log_mae']:.4f} |",
        f"| Lasso (v4, ürün) | {m_['coverage']:.3f} | {m_['mean_width']:.3f} | {m_['log_mae']:.4f} |",
        "",
        "## Katsayılar (ölçekli, sıfır olmayanlar)",
        "",
        "| Özellik | Katsayı |",
        "|---|---|",
        *[f"| {k} | {v:+.3f} |" for k, v in model.effects().items()],
        "",
        "## Sınırlar",
        "",
        "- Referans gerçekleşen maliyet değil: YapıRadar bedeli çoğunlukla alan × birim bedel kestirimi; kâr ve genel gider "
        "payı (÷ 1,25) varsayım.",
        "- Kalibrasyonda bütün projeler standart kalite, özelliksiz hesaplanır (bedelde kalite bilgisi yok); daire başına "
        "alan etkisi kısmen bu kalite farkını taşıyor olabilir.",
        "- Ana rakam değişmez (kural × fiyat); model yalnız bandı verir. Bant toplam düzeyde; kalem aralıkları uç durumdur.",
    ]
    (out / f"{VERSION}.md").write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
