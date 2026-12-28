"""Piyasa kalibrasyonunu hesaplar: models/market_v1.json ve model kartı (ikisi de repo dışı).

uv run python training/train_market.py

Hedef `data/inputs/fiyat/piyasa_referans.csv`: kalite başına KDV dahil TL/m² (brüt kapalı alan, fiyat ayı 2026-10).
Her kalite için motor, bandın 626 kohort projesinde kendi özellikleriyle çalıştırılır (genel gider + kâr %25, idari
giderler dahil, KDV %20, yapım dönemi artışı yok). Katsayı k, doğrudan maliyete uygulanınca projelerin KDV dahil
TL/m² medyanını hedefe eşitleyen çarpandır (ikiye bölme ile). Öğrenen model değildir; hedef değişince yeniden çalıştırılır.
Kalem fiyatları düzeltilince (ör. standart kalite kalemleri) motor medyanı yükselir ve k kendiliğinden küçülür.
"""

import json
import warnings
from datetime import date

import numpy as np

from esticrete_ai.cost.estimate import estimate
from esticrete_ai.cost.market import (
    GROSS_TO_NET,
    SOURCES_FILE,
    TARGETS_FILE,
    VERSION,
    load_sources,
    load_targets,
)
from esticrete_ai.cost.reference import PRICE_MONTH, engine_input
from esticrete_ai.data import load_features
from esticrete_ai.datasets import band_projects
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import MARKET

OVERHEAD, VAT = 0.25, 0.20
BAND_Q = (25, 75)  # piyasa bandı: yayın değerlerinin çeyrekleri; en az BAND_MIN yayın gerekir
BAND_MIN = 4
FLOOR = 1.0  # katsayı tabanı: kalibrasyon motoru resmî ÇŞB fiyat düzeyinin altına çekmez
SCOPE = (f"KDV dahil TL/m², brüt kapalı alan, {PRICE_MONTH} fiyatları, genel gider + kâr %25, proje / ruhsat / yapı "
         "denetim dahil, yapım dönemi artışı ve arsa hariç")


def project_costs(p, features: dict, quality: str) -> np.ndarray:
    """Her proje için (k çarpanı olmadan) yapım toplamı, idari gider ve alan: k'lı KDV dahil TL/m² buradan hesaplanır."""
    out = []
    for r in p.itertuples():
        project = {**engine_input(r), "kalite": quality, "ozellikler": features.get(r.project_id, [])}
        m = estimate(project, price_month=PRICE_MONTH, reference_band=False, admin=True, overhead_profit=OVERHEAD,
                     vat=VAT)["maliyet"]
        idari = m["idari"]["toplam"] if m["idari"] else 0.0
        out.append((m["yapim_toplam"]["orta"], idari, project["kapali_alan_m2"]))
    return np.array(out)


def tl_m2(costs: np.ndarray, k: float) -> np.ndarray:
    build, admin, area = costs.T
    return (build * k + admin) * (1 + VAT) / area


def solve(costs: np.ndarray, target: float) -> float:
    """Medyan KDV dahil TL/m² = hedef olan k (medyan k'da artan; ikiye bölme)."""
    lo, hi = 0.2, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if np.median(tl_m2(costs, mid)) < target else (lo, mid)
    return (lo + hi) / 2


def main() -> None:
    warnings.filterwarnings("ignore")
    targets = load_targets()
    sources = load_sources()
    p = band_projects()
    f = load_features()
    features = f.groupby("project_id")["feature"].apply(list).to_dict()
    rows, costs_by = {}, {}
    for quality, t in targets.items():
        costs = costs_by[quality] = project_costs(p, features, quality)
        plain = project_costs(
            p, {}, quality
        )  # kapsam sağlaması: özelliksiz, idari ve KDV hariç (yayınların kapsamına yakın)
        values = [s["tl_m2"] for s in sources.get(quality, [])]
        # Adım 5 (market/README.md): hedef = yayın ortancası × 1,20; katsayı motorun ortancasını hedefe eşitler
        raw = solve(costs, t["hedef_tl_m2"])
        k = max(raw, FLOOR)
        before, after = tl_m2(costs, 1.0), tl_m2(costs, k)
        rows[quality] = {
            "katsayi": round(k, 4), "ham_katsayi": round(raw, 4), "taban": raw < FLOOR,
            "hedef_tl_m2": t["hedef_tl_m2"], "kaynak": t["kaynak"],
            "motor_medyan_tl_m2": round(float(np.median(before))),
            "motor_p10_p90_tl_m2": [round(float(np.percentile(before, q))) for q in (10, 90)],
            "kalibre_p10_p90_tl_m2": [round(float(np.percentile(after, q))) for q in (10, 90)],
            "kaynaklar": sources.get(quality, []),
            "kaynak_ortanca_tl_m2": float(np.median([s["tl_m2"] for s in sources[quality]])) if sources.get(quality) else None,
            "kaynak_aralik_tl_m2": [min(s["tl_m2"] for s in sources[quality]), max(s["tl_m2"] for s in sources[quality])]
            if sources.get(quality) else None,
            "motor_sade_tl_m2": round(float(np.median(plain[:, 0] / plain[:, 2]))),
        }
        # Adım 6: band uçları, yayınların %25 ve %75 diliminin ortancaya oranı kadar aşağıda ve yukarıda
        if len(values) >= BAND_MIN:
            q_lo, med, q_hi = (float(np.percentile(values, q)) for q in (BAND_Q[0], 50, BAND_Q[1]))
            rows[quality]["kaynak_ceyrek_tl_m2"] = [q_lo, q_hi]
            rows[quality]["bant_katsayi"] = [round(k * q_lo / med, 4), round(k * q_hi / med, 4)]
        print(
            f"{quality}: medyan {np.median(before):,.0f} → hedef {t['hedef_tl_m2']:,.0f} TL/m², k = {k:.4f} (ham {raw:.4f})"
        )

    model = {"version": VERSION, "trained_on": date.today().isoformat(), "price_month": PRICE_MONTH,
             "kapsam": SCOPE, "n_proje": len(p), "hedef_dosyasi": f"data/inputs/fiyat/{TARGETS_FILE}",
             "kaynak_dosyasi": f"data/inputs/fiyat/{SOURCES_FILE}", "brut_net": GROSS_TO_NET,
             "yontem": "k = motor KDV dahil TL/m² medyanını hedefe eşitleyen doğrudan maliyet çarpanı (626 kohort, "
                       "projelerin kendi özellikleriyle)",
             "bant": f"piyasa bandı = k × yayın değerlerinin %{BAND_Q[0]} ve %{BAND_Q[1]} dilimi / ortanca (en az {BAND_MIN} yayın); "
                     "istatistiksel güven aralığı değil, yayınlar arası dağılım",
             "kalite": rows}
    out = get_settings().models_dir
    (out / MARKET.file).write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    order = ["ekonomik", "standart", "lüks"]
    ratio = [rows[q]["motor_medyan_tl_m2"] / rows["ekonomik"]["motor_medyan_tl_m2"] for q in order]
    goal = [rows[q]["hedef_tl_m2"] / rows["ekonomik"]["hedef_tl_m2"] for q in order]
    card = [
        f"# Model kartı: {VERSION}",
        "",
        f"- Hesap tarihi: {model['trained_on']}; fiyat ayı {PRICE_MONTH}",
        f"- Yöntem: {model['yontem']}",
        f"- Kapsam: {SCOPE}",
        f"- Hedef: `{model['hedef_dosyasi']}`; kaynak: {targets['standart']['kaynak']} (kalite satırlarında ayrı ayrı)",
        "",
        "| Kalite | Motor medyanı | Motor p10–p90 | Hedef | Katsayı | Kalibre p10–p90 |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {q} | {r['motor_medyan_tl_m2']:,} | {r['motor_p10_p90_tl_m2'][0]:,}–{r['motor_p10_p90_tl_m2'][1]:,} | "
            f"{r['hedef_tl_m2']:,.0f} | {r['katsayi']:.4f} | {r['kalibre_p10_p90_tl_m2'][0]:,}–{r['kalibre_p10_p90_tl_m2'][1]:,} |"
            for q, r in rows.items()
        ],
        "",
        "Tutarlar KDV dahil TL/m².",
        "",
        f"## Piyasa tablosu (KDV hariç, brüt; net = brüt × {GROSS_TO_NET:g})",
        "",
        "| Kalite | Yayıncı | Kaynak ortancası | Kaynak %25–%75 | Kaynak aralığı | Bant katsayısı | Kalibre motor ortancası | Net (kalibre × oran) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {q} | {len(r['kaynaklar'])} | {r['kaynak_ortanca_tl_m2']:,.0f} | "
            + (
                f"{r['kaynak_ceyrek_tl_m2'][0]:,.0f}–{r['kaynak_ceyrek_tl_m2'][1]:,.0f}"
                if r.get("kaynak_ceyrek_tl_m2")
                else "—"
            )
            + f" | {r['kaynak_aralik_tl_m2'][0]:,.0f}–{r['kaynak_aralik_tl_m2'][1]:,.0f} | "
            + (f"{r['bant_katsayi'][0]:.3f}–{r['bant_katsayi'][1]:.3f}" if r.get("bant_katsayi") else "—")
            + f" | {np.median(tl_m2(costs_by[q], r['katsayi'])) / (1 + VAT):,.0f} | "
            f"{np.median(tl_m2(costs_by[q], r['katsayi'])) / (1 + VAT) * GROSS_TO_NET:,.0f} |"
            for q, r in rows.items()
            if r["kaynaklar"]
        ],
        "",
        f"{model['bant'][0].upper()}{model['bant'][1:]}.",
        "",
        "## Kapsam sağlaması (KDV hariç, brüt TL/m²)",
        "",
        "Yayınlar çoğunlukla sade binanın anahtar teslim yapım fiyatını verir (proje, ruhsat ve ortak alan özellikleri "
        "ayrı). Motor aynı kapsamda (özelliksiz, idari hariç, genel gider + kâr dahil, katsayısız) çalıştırıldı:",
        "",
        "| Kalite | Motor, sade | Kaynak ortancası | Kaynak aralığı | Fark |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {q} | {r['motor_sade_tl_m2']:,} | {r['kaynak_ortanca_tl_m2']:,.0f} | {r['kaynak_aralik_tl_m2'][0]:,.0f}–"
            f"{r['kaynak_aralik_tl_m2'][1]:,.0f} | {r['motor_sade_tl_m2'] / r['kaynak_ortanca_tl_m2'] - 1:+.0%} |"
            for q, r in rows.items()
            if r["kaynaklar"]
        ],
        "",
        "Yayıncılar: "
        + "; ".join(
            f"[{s['yayinci']}]({s['url']})"
            for s in {s["yayinci"]: s for q in rows for s in rows[q]["kaynaklar"]}.values()
        )
        + ".",
        "",
        "## Sınırlar",
        "",
        f"- Motorun kalite oranı {' : '.join(f'{x:.2f}' for x in ratio)}; hedefinki "
        f"{' : '.join(f'{x:.2f}' for x in goal)}. Standart "
        "katsayının büyük olması katalogdaki kalite kalemlerinin (mutfak, kapılar, PVC, banyo) ekonomikle yakın "
        "fiyatlanmasından gelir; o kalemler düzeltildikçe katsayı küçülür.",
        "- Lüks kalitede T19 aydınlatma fiyatsızdır; lüks katsayısı bu eksikliği de taşır.",
        "- Katsayı ulusaldır ve projeden bağımsızdır (alan, kat, il etkisi yok); hedef tek bir m² fiyatıdır.",
        "- Tarihsel referans bandı (cost_band_v6) bu katsayıyla büyütülmez.",
        f"- Katsayı tabanı {FLOOR:g}: hedef motorun altında kalırsa kalibrasyon resmî ÇŞB düzeyinin altına inmez "
        f"(tabana takılan: {', '.join(q for q, r in rows.items() if r['taban']) or 'yok'}). Ekonomikte sade motor "
        "kaynak aralığının üst ucundadır; aradaki farkın çoğu kapsamdan (özellikler, idari gider) gelir. Motorun "
        "ekonomik/standart oranı resmî tebliğin III-A/III-B oranına (19.800 / 21.050 = 0,94) yakındır; kalite "
        "yalnız ince işleri değiştirir, kaba yapı ve tesisat kaliteden bağımsızdır.",
        "- Ekonomik kaynak sayısı azdır. 19 Aralık taramasında bulunan ek ekonomik değerler ya resmî III-A birim "
        "maliyetinin (19.800) altında kaldığı için güncel sayılmadı ya da listede olan yayıncıların başka sayfalarıydı.",
        "- Serviste varsayılan açıktır (`marketCalibration`); `estimate()` doğrudan çağrılırsa `market_calibration=True` ile açılır.",
    ]
    (out / MARKET.card).write_text("\n".join(card) + "\n", encoding="utf-8")
    print("\n".join(card))


if __name__ == "__main__":
    main()
