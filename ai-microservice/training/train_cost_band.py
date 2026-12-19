"""Maliyet referans bandını eğitir: models/cost_band_v6.json ve model kartı (ikisi de repo dışı).

uv run python training/train_cost_band.py

v6 (2026-12-10): yüksek yapılarda kaynaklı kalem eklemeleri (`mevzuat2026` + `csb2026` / `turkel2016`: `O01` jeneratör
`yapi_h > 51,5 m` ve ses kabini, `T21` basınçlandırma fanları, `T22` yangın pompası + dizel yedek, `T23` adresli algılama
santrali, `T06` yük asansörü durak ölçeklemesi, `G07` kule vinç) sonrasında aynı 626 kesilmesiz kohortta yeniden kalibre
edildi.
v5 (2026-12-09): maliyet motorunda tam kapsamlı kaliteye bağlı kalemlere %70 ÇŞB tabanı (`prices.py`), bodrum çevre
perdeli beton / demir modeli (`quantity_v2`) ve `FIRE_ITEMS = ("T09",)` ile yeniden kalibre edildi.
Yöntem (v4'ten beri): oran = YapıRadar referansı ÷ motorun doğrudan maliyet tahmini. Ortak çekirdekle (log hedefte
Lasso, `loglinear.py`) oran projenin girdilerinden (alan, kat, blok, daire başına alan) tahmin edilir; %80 bant
artıkların %10 ve %90 dilimi. Bölge girmez (maliyet ulusal). v3'te bant herkese aynı iki sayıydı (oranların %10 ve
%90 dilimi); karşılaştırma için kartta "sabit bant" satırı olarak durur.
Doğrulama il gruplu 5 kat × 3 tekrar: test illeri hiçbir aşamada görülmez. Kat ya da daire sayısı kayıtlı olmayan
projelerde tamamlama modeli de her katta yalnız eğitim illeriyle yeniden eğitilir.
"""

import warnings
from datetime import date

import numpy as np
import pandas as pd

from esticrete_ai.completion.model import train_completion_model
from esticrete_ai.cost.band import LEVEL, VERSION, band_features
from esticrete_ai.cost.reference import FIXED_BAND, OVERHEAD, PRICE_MONTH, direct_mid, reference_tl
from esticrete_ai.data import load_projects
from esticrete_ai.datasets import band_projects, fill_missing
from esticrete_ai.loglinear import interval_bounds
from esticrete_ai.regressor import train_loglinear
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import COST_BAND
from esticrete_ai.validation import grouped_splits

ALPHA = 0.01


def features(p):
    return band_features(p["gross_area_m2"], p["floors_used"], p["units_used"], p["block_count"].fillna(1))


def write_training_columns(p, point, ratio) -> None:
    """Bandın eğitim sütunlarını YapıRadar tek tablosuna yazar (data/inputs/yapiradar_projeler.csv; yerel, repo dışı):
    kohort projelerinde motora giren kat ve daire (kayıtlı ya da tamamlama modelinden), motorun doğrudan maliyeti ve oran.
    Bedel ve dönüşüm sütunları tabloyu kuran `training/build_inputs.py`'dendir."""
    path = get_settings().projects_csv
    table = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    cols = {
        "bant_kat": p["floors_used"],
        "bant_daire": p["units_used"],
        "motor_dogrudan_tl": point.round(0),
        "oran": ratio.round(4),
    }
    index = table.index[table["proje_id"].astype(int).isin(p["project_id"])]
    order = table.loc[index, "proje_id"].astype(int).map({pid: i for i, pid in enumerate(p["project_id"])})
    for name, values in cols.items():
        table[name] = ""
        table.loc[index, name] = [
            str(values.iloc[k] if hasattr(values, "iloc") else values[k]) for k in order
        ]
    table.to_csv(path, sep=";", index=False, encoding="utf-8")
    print(f"yazıldı: {path.name} bant sütunları ({len(index)} proje)")


def main() -> None:
    warnings.filterwarnings("ignore")
    p = band_projects()
    point = np.array([direct_mid(r) for r in p.itertuples()])
    reference = np.array(
        [reference_tl(r.bedel_usd, r.start_year, r.start_quarter, PRICE_MONTH) for r in p.itertuples()]
    )
    ratio = reference / point
    write_training_columns(p, point, ratio)
    groups = p["province"].to_numpy()
    x = features(p)

    # Doğrulamada kayıtsız kat ve daire, yalnız eğitim illerinin etiketleriyle eğitilmiş tamamlama modelinden gelir.
    all_projects = load_projects()
    unknown = ~(p["floor_known"] & p["unit_known"]).to_numpy()
    cache: dict[frozenset, tuple] = {}

    def fold_data(train):
        provinces = frozenset(groups[train])
        if provinces not in cache:
            model = train_completion_model(  # yalnız kat ve daire doldurulur
                all_projects[all_projects["province"].isin(provinces)], targets=("floor_count", "unit_count")
            )
            q = p.copy()
            q.loc[unknown] = fill_missing(p[unknown], model).to_numpy()
            fold_point = point.copy()
            fold_point[unknown] = [direct_mid(r) for r in q[unknown].itertuples()]
            cache[provinces] = (reference / fold_point, features(q))
        return cache[provinces]

    scores = {"model": {"in": [], "w": [], "mae": []}, "sabit": {"in": [], "w": [], "mae": []}}
    for train, test in grouped_splits(groups):
        r, xf = fold_data(train)
        m = train_loglinear(xf.iloc[train], r[train], groups[train], ALPHA)
        center = m.predict_log(xf.iloc[test])
        low, high = interval_bounds(center, *m.residual_quantiles[LEVEL], integer=False)
        s = scores["model"]
        s["in"] += list((r[test] >= low) & (r[test] <= high))
        s["w"] += list(high - low)
        s["mae"] += list(np.abs(np.log(r[test]) - center))
        q10, q90 = np.quantile(r[train], FIXED_BAND)
        s = scores["sabit"]
        s["in"] += list((r[test] >= q10) & (r[test] <= q90))
        s["w"] += [q90 - q10] * len(test)
        s["mae"] += list(np.abs(np.log(r[test]) - np.median(np.log(r[train]))))
    summary = {k: {"coverage": float(np.mean(v["in"])), "mean_width": float(np.mean(v["w"])),
                   "log_mae": float(np.mean(v["mae"]))} for k, v in scores.items()}  # fmt: skip

    method = (f"oran = YapıRadar bedeli (USD × başlangıç ayı TCMB kuru × TÜİK endeksiyle {PRICE_MONTH}'e taşıma) ÷ "
              f"{OVERHEAD} / motorun doğrudan maliyet tahmini; log(oran) üzerinde Lasso (alan, kat, blok, daire başına "
              "alan; bölge yok), %80 bant artıkların %10–%90 dilimi; süre kohortuyla ortak konut projeleri (2019–2021)")  # fmt: skip
    model = train_loglinear(x, ratio, groups, ALPHA, metadata={
        "version": VERSION, "trained_on": date.today().isoformat(), "price_month": PRICE_MONTH, "method": method,
        "validation": {"scheme": "il gruplu 5 kat × 3 tekrar", "nominal": 0.80, **summary["model"]},
        "baseline": {"name": "sabit bant (v3: oranların %10–%90 dilimi)", **summary["sabit"]},
    })  # fmt: skip
    out = get_settings().models_dir
    model.save(out / COST_BAND.file)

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
        f"| Lasso ({VERSION}, ürün) | {m_['coverage']:.3f} | {m_['mean_width']:.3f} | {m_['log_mae']:.4f} |",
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
        "- `G01` (kalıp) varsayılanı klasik karkas oranıdır (`2,08 m²/m²`, `turkmen2006`); yüksek yapılarda tünel kalıp "
        "metrajı (`2,546 m²/m²`, `turkel2016`) motorda seçenek (`kalip_sistemi='tunel'`) olarak mevcuttur ancak "
        "varsayılan değiştirilmemiştir.",
        "- `T02` (elektrik) ve `T20` (ortak mekanik) mevcut `tez + TÜİK` düzeyinde tutulur; ÇŞB 2026-10 listesinde m² bazlı "
        "toplu tesisat pozu ya da resmî yapı yaklaşık maliyetinde tesisat payı tablosu yoktur.",
        "- Yüksek binalarda (IV-A ve IV-B sınıfları) motorun doğrudan maliyeti ÇŞB Tebliği birim maliyetinin altında kalır; "
        "kaynaklı yüksek yapı eklemeleri (`O01`, `T21`, `T22`, `T23`, `T06` durak ölçeği, `G07`) uygulansa da acil durum "
        "asansörü (`TS EN 81-72` fark bedeli — ÇŞB 2026-10'da ayrı poz yok), iksa / derin kazı (`bodrum ≥ 2`, metraj "
        "kaynağı yok), TBDY 2018 sonrası yüksek yapı beton/demir artışı (`quantity_v2` TBDY 2018 öncesi `turkel2016` "
        "verisine dayanır), adresli yangın algılama dedektörleri (`T23` yalnız santral; dedektör adedi için `TS CEN/TS "
        "54-14` kaynakçaya dahil değil) ve şantiye genel gideri (tebliğdeki %15 genel gider payının içinde sayılır) "
        "kapsam dışıdır; bu makas belgelenmiş sınırdır.",
        "- `T10` (otomatik yağmurlama / sprinkler) fiyatı `4 ödenek` (doğrulanmamış) sınıfındadır; ortak mekanik (`T20`) "
        "çakışma düşümü yalnız `T09`'u düşer (`FIRE_ITEMS = ('T09',)`), bu nedenle çok yüksek binalardaki (`>51,5 m`, kuleler) "
        "+664 TL/m² artış bu doğrulanmamış ödenek fiyatına dayanır (Türkel `>51,5 m` zarfında kısmi sprinkler payı varsa "
        "ölçülen +12–26 TL/m² düzeyinde küçük çift sayım olabilir).",
    ]
    (out / COST_BAND.card).write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
