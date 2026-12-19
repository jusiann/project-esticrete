"""Kamu ihale/belediye bedelleriyle bağımsız kontrol (YapıRadar dışı).

uv run python experiments/public_tender_check.py   (önce training/train_cost_band.py)
Her satır herkese açık haber/ihale ilanından alınmıştır (kaynak sütunu). Bedel türü: S = sözleşme, K = keşif/muhammen
(Bakanlık birim maliyetinden hesaplanır, gerçekleşen maliyet DEĞİL), Y = yatırım bedeli beyanı. Referans ÷ 1,25 (kâr + genel gider).
Kat sayısı hiçbir ilanda yok: 6, 10, 14 kat için üç koşu yapılır, aralıkla kıyaslanır. Daire/blok eksikse alandan türetilir (not).
"""

import warnings

from esticrete_ai.cost.estimate import estimate, load_band

OVERHEAD = 1.25
# ad, il, alan m2, daire, blok, bedel TL, tür, fiyat ayı, not
ROWS = [
    (
        "Tokat kentsel dönüşüm",
        "Tokat",
        14180,
        114,
        2,
        273.888e6,
        "S",
        "2025-12",
        "taahhuthaber 16.12.2025; blok varsayım",
    ),
    (
        "Altındağ 19 parsel",
        "Ankara",
        151821,
        1100,
        19,
        2885.75e6,
        "K",
        "2026-01",
        "emlaknews; daire/blok varsayım (alan/138)",
    ),
    ("Kayseri Alsancak 1. etap", "Kayseri", 22000, 150, 2, 450e6, "Y", "2026-07", "rayhaber 11.2026"),
    (
        "Ereğli Hıdırlı",
        "Konya",
        31517,
        230,
        3,
        792.18e6,
        "K",
        "2026-05",
        "canakkalekalem; daire/blok varsayım",
    ),
    (
        "Mamak arsa payı",
        "Ankara",
        32858,
        240,
        3,
        869.09e6,
        "K",
        "2026-06",
        "emlaknews 22.06.2026; daire/blok varsayım",
    ),
    (
        "Elmadağ 326 konut",
        "Ankara",
        67272,
        326,
        10,
        1845.0e6,
        "K",
        "2026-07",
        "yapigundem; ihale 15.10.2026, altyapı dahil",
    ),
]


def main() -> None:
    warnings.filterwarnings("ignore")
    print(
        "| Proje | Tür | Ref÷1,25 (M TL) | Nokta kat 6 / 10 / 14 (M TL) | Ref/nokta (kat 10) | Kat 10 bandında | Herhangi bir katta bantta |"
    )
    print("|---|---|---|---|---|---|---|")
    ratios = []
    for name, il, area, units, blocks, bedel, kind, month, _ in ROWS:
        ref = bedel / OVERHEAD
        res = {}
        for kat in (6, 10, 14):
            p = dict(
                il=il,
                kapali_alan_m2=area,
                daire_sayisi=units,
                blok_sayisi=blocks,
                kat_sayisi=kat,
                arsa_m2=0.0,
                ozellikler=[],
                kalite="standart",
            )
            m = estimate(p, price_month=month)["maliyet"]
            res[kat] = (
                m["dogrudan"]["orta"],
                m["turk_bandi"]["dogrudan"]["alt"],
                m["turk_bandi"]["dogrudan"]["ust"],
            )
        mid10, lo10, hi10 = res[10]
        any_in = any(lo <= ref <= hi for _, lo, hi in res.values())
        ratios.append(ref / mid10)
        pts = " / ".join(f"{res[k][0] / 1e6:,.0f}" for k in (6, 10, 14))
        print(
            f"| {name} | {kind} | {ref / 1e6:,.0f} | {pts} | {ref / mid10:.2f} | {'evet' if lo10 <= ref <= hi10 else 'hayır'} | {'evet' if any_in else 'hayır'} |"
        )
    ratios.sort()
    v = load_band().metadata["validation"]
    print(
        f"\nRef/nokta (kat 10) medyan {ratios[len(ratios) // 2]:.2f}; Türk bandı projeye özel (cost_band_v4), görülmemiş illerde kapsama {v['coverage']:.3f}"
    )


if __name__ == "__main__":
    main()
