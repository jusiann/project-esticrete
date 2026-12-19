"""TÜİK İnşaat Maliyet Endeksi (konut) projeksiyon yöntemlerinin geriye dönük sınaması (kendi ölçümümüz).

Her başlangıç ayında yalnız o güne kadarki veriyle 1–24 ay ileri projeksiyon yapılır, gerçekleşenle kıyaslanır.
Yöntemler:
  A  toplam endeks, son 12 ayın geometrik aylık artışı (şimdiki sistem)
  B  malzeme ve işçilik ayrı, ikisi de son 12 ayın geometrik artışı
  C  B gibi, ama işçilik basamaklı: Ocak ayında son Ocak sıçraması, diğer aylarda son 12 ayın Ocak dışı artışı
Çalıştırma: PYTHONPATH=src python experiments/endeks_projeksiyon.py
"""

import pandas as pd

from esticrete_ai.settings import get_settings

W = 12


def smooth(s: pd.Series, t: int, h: int) -> float:
    g = (s.iloc[t] / s.iloc[t - W]) ** (1 / W)
    return s.iloc[t] * g**h


def stepped(s: pd.Series, months: list[str], t: int, h: int) -> float:
    jan = [i for i in range(t - W + 1, t + 1) if months[i].endswith("-01")][-1]
    g_jan = s.iloc[jan] / s.iloc[jan - 1]
    g_rest = (s.iloc[t] / s.iloc[t - W] / g_jan) ** (1 / (W - 1))
    v, m = s.iloc[t], int(months[t][5:])
    for k in range(1, h + 1):
        v *= g_jan if (m + k - 1) % 12 + 1 == 1 else g_rest
    return v


def main() -> None:
    d = pd.read_csv(get_settings().index_dir / "tuik_ime_aylik.csv", sep=";")
    months = list(d["tarih"])
    tot, mat, lab = d["konut_toplam"], d["konut_malzeme"], d["konut_iscilik"]
    rows = []
    for t in range(W + 12, len(d) - 1):
        for h in (3, 6, 12, 18, 24):
            if t + h >= len(d):
                continue
            true = {"toplam": tot.iloc[t + h], "malzeme": mat.iloc[t + h], "iscilik": lab.iloc[t + h]}
            pred = {
                "A_toplam": smooth(tot, t, h),
                "B_malzeme": smooth(mat, t, h), "B_iscilik": smooth(lab, t, h),
                "C_iscilik": stepped(lab, months, t, h),
            }  # fmt: skip
            for k, v in pred.items():
                rows.append({"h": h, "seri": k, "hata": v / true[k.split("_")[1]] - 1, "yil": months[t][:4]})
    r = pd.DataFrame(rows)
    r["mutlak"] = r["hata"].abs()
    print("Ortalama mutlak yüzde hata (MAPE, %) — başlangıç ayları 2017-01 … son veri:\n")
    print(
        (100 * r.pivot_table(index="seri", columns="h", values="mutlak", aggfunc="mean")).round(1).to_string()
    )
    print("\nSon 3 yıl (2023+ başlangıç):\n")
    recent = r[r["yil"] >= "2023"]
    print(
        (100 * recent.pivot_table(index="seri", columns="h", values="mutlak", aggfunc="mean"))
        .round(1)
        .to_string()
    )
    print("\nOrtalama işaretli hata (+ = fazla tahmin), son 3 yıl:\n")
    print(
        (100 * recent.pivot_table(index="seri", columns="h", values="hata", aggfunc="mean"))
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()


def variants() -> None:
    """Pencere ve sönümleme denemeleri: aylık artış r_k = r0 · φ^k (φ = 1 sönümsüz)."""
    d = pd.read_csv(get_settings().index_dir / "tuik_ime_aylik.csv", sep=";")
    months = list(d["tarih"])
    out = []
    for col in ("konut_malzeme", "konut_iscilik", "konut_toplam"):
        s = d[col]
        for w in (3, 6, 12):
            for phi in (1.0, 0.97, 0.94, 0.90):
                for t in range(24, len(d) - 1):
                    r0 = (s.iloc[t] / s.iloc[t - w]) ** (1 / w) - 1
                    if col == "konut_iscilik":
                        lo = t - 11
                        jan = [i for i in range(lo, t + 1) if months[i].endswith("-01")][-1]
                        g_jan = s.iloc[jan] / s.iloc[jan - 1]
                        r0 = (s.iloc[t] / s.iloc[t - 12] / g_jan) ** (1 / 11) - 1
                    v, m = s.iloc[t], int(months[t][5:])
                    for k in range(1, 25):
                        if t + k >= len(d):
                            break
                        if col == "konut_iscilik" and (m + k - 1) % 12 + 1 == 1:
                            v *= 1 + (g_jan - 1) * phi ** (k - 1)
                        else:
                            v *= 1 + r0 * phi ** (k - 1)
                        if k in (3, 6, 12, 18, 24):
                            out.append({"seri": col, "w": w if col != "konut_iscilik" else "basamak", "phi": phi, "h": k,
                                        "e": abs(v / s.iloc[t + k] - 1), "yil": months[t][:4]})  # fmt: skip
    r = pd.DataFrame(out).drop_duplicates()
    for label, part in (("tümü", r), ("2023+", r[r["yil"] >= "2023"])):
        print(f"\nMAPE % ({label})")
        print(
            (100 * part.pivot_table(index=["seri", "w", "phi"], columns="h", values="e", aggfunc="mean"))
            .round(1)
            .to_string()
        )


if __name__ == "__main__" and __import__("sys").argv[-1] == "--varyant":
    variants()
