"""Doldurma deneyi: kesilmesiz kohortta (626) eğitilen modellerle kohort dışı konut projelerini doldurup eğitime katmak.

Ürünü değiştirmez. Giriş `kiyas.py doldurma`. İki iş:
  olc      Süre ve maliyet bandı için eğitim kümesi seçenekleri, ürünle aynı doğrulamada (il gruplu 5 kat × 3 tekrar).
           Test her zaman yalnız kohort projeleridir (ürünün ölçüldüğü küme); kohort dışı satırlar yalnız eğitime eklenir
           ve test illerinden gelenler o katta atılır. Çıktı: data/outputs/raporlar/doldurma-deneyi/ozet.md
  tabloya  Konut projelerinin (1.569) doldurulmuş değerlerini YapıRadar tek tablosuna deney_* sütunları olarak yazar
           (data/inputs/yapiradar_projeler.csv; ham sütunlar ve ürünün okuduğu sütunlar değişmez). Konut dışı satırlar boş.

    uv run python experiments/kiyas.py doldurma olc
    uv run python experiments/kiyas.py doldurma tabloya

Kohort dışı süreler yanlı (çift taraflı kesilme, docs: sure-modeli-sonuclari §7): gözlenen süreyle eklemek kısa ya da uzun
tarafa kaydırır; "sözde etiket" seçeneği bu satırlara gözlenen süre yerine kohort modelinin tahminini koyar.
"""

import bolumler
import numpy as np
import pandas as pd

from esticrete_ai.completion.model import CompletionModel
from esticrete_ai.cost.band import band_features
from esticrete_ai.cost.reference import PRICE_MONTH, direct_mid, reference_tl
from esticrete_ai.data import load_features, load_projects, suspicious_reason
from esticrete_ai.datasets import completed, duration_cohort
from esticrete_ai.duration.features import build_features
from esticrete_ai.duration.model import DurationModel
from esticrete_ai.loglinear import LogLinearModel, interval_bounds
from esticrete_ai.settings import get_settings
from esticrete_ai.validation import grouped_splits

ALPHA = 0.01
REPEATS = 3
PATTERN_USD_M2 = (
    440.0,
    660.0,
    800.0,
)  # kohort dışında sık, kohortta yok: 0,8 × 550, 1,2 × 550 ve 800 (kalıp şüphesi)
OUT = get_settings().reports_dir / "doldurma-deneyi"


# --- Veri ------------------------------------------------------------------------------------------------------


def projects() -> pd.DataFrame:
    """1.569 konut projesi; küme: kohort / kohort_disi / supheli, ham bedel sütunlarıyla."""
    s = get_settings()
    p = load_projects()
    kohort = set(duration_cohort(p)["project_id"])
    bad = suspicious_reason(p) != ""
    p["kume"] = np.where(p["project_id"].isin(kohort), "kohort", np.where(bad, "supheli", "kohort_disi"))
    raw = pd.read_csv(s.projects_csv, sep=";", low_memory=False,
                      usecols=["proje_id", "bedel_usd", "bedel_usd_m2", "sabit_550", "oran", "bant_kat", "bant_daire"])  # fmt: skip
    return p.merge(raw.rename(columns={"proje_id": "project_id"}), on="project_id", how="left")


def band_ratios(p: pd.DataFrame) -> pd.DataFrame:
    """Kohort dışı, bedeli gerçek görünen (sabit 550 değil) projelerde oran = referans ÷ motorun doğrudan maliyeti.
    Kat ve daire eksikse tamamlama modelinden (bolumler.band_data ile aynı sadeleştirme: bütün veriyle eğitilmiş model)."""
    q = completed(p, CompletionModel.load(get_settings().completion_model))
    q["floors_used"], q["units_used"] = q["floor_count"].astype(int), q["unit_count"].astype(int)
    point = np.array([direct_mid(r) for r in q.itertuples()])
    ref = np.array(
        [reference_tl(r.bedel_usd, r.start_year, r.start_quarter, PRICE_MONTH) for r in q.itertuples()]
    )
    q["motor_tl"], q["oran_hesap"] = point, ref / point
    q["kalip"] = q["bedel_usd_m2"].round(0).isin(PATTERN_USD_M2)
    return q


def band_candidates(p: pd.DataFrame) -> pd.DataFrame:
    n = p[(p["kume"] == "kohort_disi") & (p["bedel_usd"] > 0) & (p["sabit_550"] == 0)]
    return band_ratios(n.reset_index(drop=True))


# --- Ölçüm -----------------------------------------------------------------------------------------------------


def evaluate(xk, yk, groups, extras, score, integer=False):
    """extras: seçenek adı → f(eğitim maskesi bilgisi) → (x_ek, y_ek) ya da None. Test yalnız kohort."""
    rows = {name: {"y": [], "p": [], "in": [], "w": [], "n": []} for name in extras}
    for tr, te in grouped_splits(groups, repeats=REPEATS):
        test_prov = set(groups.iloc[te])
        base = LogLinearModel.fit(xk.iloc[tr], yk[tr], groups.iloc[tr], ALPHA)
        for name, extra in extras.items():
            add = extra(test_prov, base)
            if add is None:
                x, y, g, m = xk.iloc[tr], yk[tr], groups.iloc[tr], base
            else:
                xa, ya, ga = add
                x = pd.concat([xk.iloc[tr], xa], ignore_index=True)
                y = np.concatenate([yk[tr], ya])
                g = pd.concat([groups.iloc[tr], ga], ignore_index=True)
                m = LogLinearModel.fit(x, y, g, ALPHA)
            c = m.predict_log(xk.iloc[te])
            s = rows[name]
            s["y"].append(np.log(yk[te]))
            s["p"].append(c)
            # ürünün yolu: süre tam çeyreğe yuvarlanır (predict_rounded), oran yuvarlanmaz
            low, high = interval_bounds(c, *m.residual_quantiles["0.8"], integer=integer)
            s["in"] += list((yk[te] >= low) & (yk[te] <= high))
            s["w"] += list(high - low)
            s["n"].append(len(x))
    return {k: score(np.concatenate(v["y"]), np.concatenate(v["p"])) + [f"{np.mean(v['in']):.3f}",
            f"{np.mean(v['w']):.2f}", f"{np.mean(v['n']):.0f}"] for k, v in rows.items()}  # fmt: skip


def duration_part(p, amen) -> str:
    k = p[p["kume"] == "kohort"].reset_index(drop=True)
    n = p[p["kume"] == "kohort_disi"].reset_index(drop=True)
    xk, yk, gk = build_features(k, amen), k["duration_quarters"].to_numpy(float), k["province"]
    xn, yn, gn = build_features(n, amen), n["duration_quarters"].to_numpy(float), n["province"]
    early, late = (n["start_year"] <= 2018).to_numpy(), (n["start_year"] >= 2022).to_numpy()

    def keep(test_prov, mask=None):
        m = (~gn.isin(test_prov)).to_numpy()
        return m if mask is None else m & mask

    def observed(mask=None):
        return lambda tp, base: (xn[keep(tp, mask)], yn[keep(tp, mask)], gn[keep(tp, mask)])

    def pseudo(tp, base):
        m = keep(tp)
        return xn[m], np.maximum(1, np.round(np.exp(base.predict_log(xn[m])))), gn[m]

    extras = {
        "Yalnız kohort (ürün, duration_v4)": lambda tp, base: None,
        "+ kohort dışı, gözlenen süre (hepsi)": observed(),
        "+ kohort dışı, gözlenen süre (yalnız 2017–2018 başlayan)": observed(early),
        "+ kohort dışı, gözlenen süre (yalnız 2022+ başlayan)": observed(late),
        "+ kohort dışı, kohort modelinin tahmini (sözde etiket)": pseudo,
    }

    def score(ly, lp):
        yy, pp = np.round(np.exp(ly)), np.maximum(1, np.round(np.exp(lp)))
        e = pp - yy
        r2 = 1 - np.sum(e**2) / np.sum((yy - yy.mean()) ** 2)
        return [f"{np.abs(e).mean():.3f}", f"{r2:.3f}", f"{np.mean(np.abs(e) <= 1):.1%}", f"{e.mean():+.2f}"]

    res = evaluate(xk, yk, gk, extras, score, integer=True)
    head = "| Eğitim kümesi | MAE (çeyrek) | R² | ±1 çeyrek | ortalama hata | %80 kapsama | %80 genişlik (çeyrek) | n eğitim |"
    lines = [f"## Süre: test {len(k)} kohort projesi, kohort dışı aday {len(n)}", "", head, "|---" * 8 + "|"]
    lines += [f"| {name} | " + " | ".join(v) + " |" for name, v in res.items()]
    return "\n".join(lines) + "\n"


def band_part(p) -> str:
    k, xk, yk, gk = bolumler.band_data()
    n = band_candidates(p)
    xn = band_features(n.gross_area_m2, n.floors_used, n.units_used, n.block_count.fillna(1))
    yn, gn = n["oran_hesap"].to_numpy(float), n["province"]
    clean, early, late = (
        (~n["kalip"]).to_numpy(),
        (n["start_year"] <= 2018).to_numpy(),
        (n["start_year"] >= 2022).to_numpy(),
    )

    def keep(tp, mask=None):
        m = (~gn.isin(tp)).to_numpy()
        return m if mask is None else m & mask

    def real(mask=None):
        return lambda tp, base: (xn[keep(tp, mask)], yn[keep(tp, mask)], gn[keep(tp, mask)])

    def pseudo(tp, base):
        m = keep(tp)
        return xn[m], np.exp(base.predict_log(xn[m])), gn[m]

    extras = {
        "Yalnız kohort (ürün, cost_band_v4)": lambda tp, base: None,
        f"+ kohort dışı gerçek bedel (hepsi, {len(n)})": real(),
        f"+ kohort dışı, 440/660/800 USD/m² kalıpları hariç ({int(clean.sum())})": real(clean),
        f"+ kohort dışı, yalnız 2017–2018 başlayan ({int(early.sum())})": real(early),
        f"+ kohort dışı, yalnız 2022+ başlayan ({int(late.sum())})": real(late),
        "+ kohort dışı, kohort modelinin tahmini (sözde etiket)": pseudo,
    }

    def score(ly, lp):
        e = lp - ly
        return [
            f"{np.abs(e).mean():.4f}",
            f"{np.median(np.abs(e)):.4f}",
            f"{np.exp(np.abs(e).mean()) - 1:.1%}",
        ]

    res = evaluate(xk, yk, gk, extras, score)
    med = {"kohort": np.median(yk), "kohort dışı (hepsi)": np.median(yn), "kalıp hariç": np.median(yn[clean]),
           "2017–2018": np.median(yn[early]), "2022+": np.median(yn[late])}  # fmt: skip
    head = "| Eğitim kümesi | log oran MAE | medyan \\|hata\\| | ≈ ortalama sapma | %80 kapsama | %80 genişlik (× oran) | n eğitim |"
    lines = [f"## Maliyet bandı: test {len(k)} kohort projesi", "", head, "|---" * 7 + "|"]
    lines += [f"| {name} | " + " | ".join(v) + " |" for name, v in res.items()]
    lines += ["", "Oran medyanları: " + "; ".join(f"{a} {b:.2f}" for a, b in med.items())]
    return "\n".join(lines) + "\n"


def olc() -> None:
    p, amen = projects(), load_features()
    counts = p["kume"].value_counts().to_dict()
    text = "\n".join(
        [
            "# Doldurma deneyi: kohort modeliyle kohort dışı projeler",
            "",
            "Script: experiments/kiyas.py doldurma. Doğrulama ürünle aynı: il gruplu 5 kat × 3 tekrar, test yalnız kohort "
            "projeleri (test illeri eğitimde yok; kohort dışı satırların test illerinden gelenleri o katta atılır). "
            "Model her seçenekte ürünün modeli (log hedefte Lasso, alpha 0,01; %80 aralık iç il gruplu artıklardan).",
            "",
            f"Konut projeleri: {len(p)} (kohort {counts.get('kohort', 0)}, kohort dışı {counts.get('kohort_disi', 0)}, "
            f"şüpheli {counts.get('supheli', 0)}).",
            "",
            duration_part(p, amen),
            band_part(p),
        ]
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ozet.md").write_text(text, encoding="utf-8")
    print(text)


# --- Tabloya yazma ---------------------------------------------------------------------------------------------

COLUMNS = ("deney_kume", "deney_kat", "deney_daire", "deney_arsa_m2", "deney_blok", "deney_doldurulan",
           "deney_sure_tahmin", "deney_oran", "deney_oran_kaynak", "deney_oran_tahmin")  # fmt: skip


def tabloya() -> None:
    s = get_settings()
    p, amen = projects(), load_features()
    q = completed(p, CompletionModel.load(s.completion_model))
    duration = DurationModel.load(s.duration_model)
    q["sure_tahmin"] = [e.quarters for e in duration.predict(build_features(q, amen))]
    band = LogLinearModel.load(s.cost_band_model)
    floors = q["bant_kat"].fillna(q["floor_count"])
    units = q["bant_daire"].fillna(q["unit_count"])
    q["oran_tahmin"] = np.exp(
        band.predict_log(band_features(q.gross_area_m2, floors, units, q.block_count.fillna(1)))
    )
    cand = band_candidates(p).set_index("project_id")
    q["oran_deney"] = q["oran"]
    q["oran_kaynak"] = np.where(q["oran"].notna(), "kohort", np.where(q["sabit_550"] == 1, "sabit_550", ""))
    idx = q["project_id"].isin(cand.index)
    q.loc[idx, "oran_deney"] = q.loc[idx, "project_id"].map(cand["oran_hesap"])
    q.loc[idx, "oran_kaynak"] = np.where(q.loc[idx, "project_id"].map(cand["kalip"]), "bedel_kalip", "bedel")

    values = {
        "deney_kume": q["kume"], "deney_kat": q["floor_count"], "deney_daire": q["unit_count"],
        "deney_arsa_m2": q["land_area_m2"].round(0), "deney_blok": q["block_count"], "deney_doldurulan": q["doldurulan"],
        "deney_sure_tahmin": q["sure_tahmin"], "deney_oran": q["oran_deney"].round(4), "deney_oran_kaynak": q["oran_kaynak"],
        "deney_oran_tahmin": q["oran_tahmin"].round(4),
    }  # fmt: skip
    table = pd.read_csv(s.projects_csv, sep=";", dtype=str, keep_default_na=False)
    table = table.drop(columns=[c for c in table.columns if c.startswith("deney_")])
    pos = table["proje_id"].astype(int).map({pid: i for i, pid in enumerate(q["project_id"])})
    hit = pos.notna()
    for name in COLUMNS:
        v = values[name].reset_index(drop=True)

        def text(x):
            if pd.isna(x) or x == "":
                return ""
            return str(int(x)) if isinstance(x, float) and float(x).is_integer() else str(x)

        table[name] = ""
        table.loc[hit, name] = [text(v.iloc[int(i)]) for i in pos[hit]]
    table.to_csv(s.projects_csv, sep=";", index=False, encoding="utf-8")
    filled = q["doldurulan"].str.split("|").explode()
    print(f"yazıldı: {s.projects_csv.name}, {int(hit.sum())} konut satırına {len(COLUMNS)} deney_ sütunu")
    print("doldurulan alan sayıları:", filled[filled != ""].value_counts().to_dict())
    print("oran kaynağı:", q["oran_kaynak"].replace("", "yok").value_counts().to_dict())
