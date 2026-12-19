"""Hazır (önceden eğitilmiş) tablo modelleriyle kıyas: TabPFN-2 ve TabICL v2, ürün modelleriyle aynı girdi, hedef, doğrulama.

Ürünü değiştirmez, yalnız ölçer. Giriş `kiyas.py hazir`. Bölümler:
  sure, bant, tamamlama, miktar  ürün kıyasının (`kiyas.py urun`, `bolumler.py`) tabloları aynen; yöntem listesine iki
                                 hazır model eklenir (`yontemler.HAZIR`)
  aralik                         süre ve maliyet bandının %80 aralığı, ürünle aynı yol (artık dilimleri iç il gruplu katlardan)
  istanbul                       tek proje (İstanbul / Başakşehir, ana rakam ≈ 400 milyon TL): her yöntemin tahmini

Hazır modeller ağdan değil yerel ağırlıktan yüklenir: models/experiment/ (repo dışı; Hugging Face Prior-Labs/TabPFN-v2-reg ve
jingang/TabICL). torch, tabpfn, tabicl ürün bağımlılığı değildir, yalnız bu deney için:
    uv run --with tabpfn --with tabicl python experiments/kiyas.py hazir calistir [--butce SN] [--yalniz METİN]
    uv run --with tabpfn --with tabicl python experiments/kiyas.py hazir birlestir
İş küçük parçalara bölünür (bölüm × yöntem × tekrar; aralıkta × kat). Her parçanın sonucu
data/outputs/raporlar/hazir-model-kiyasi/_parcalar/ altına yazılır; `calistir` bitmemiş parçalardan devam eder, bütçe
dolunca durur ve yeniden çağrılır. `birlestir` parçaları tablolara toplar: hazir-model-kiyasi/ozet.md
"""

import json
import time

import bolumler
import numpy as np
import pandas as pd
from sklearn.base import clone
from yontemler import HAZIR, HAZIR_EGITILEN, HAZIR_MIKTAR

from esticrete_ai.loglinear import interval_bounds, residual_quantiles
from esticrete_ai.settings import get_settings
from esticrete_ai.validation import fit_predict_log, grouped_splits, oof_log

OUT = get_settings().reports_dir / "hazir-model-kiyasi"
PIECES = OUT / "_parcalar"
COMPLETION_TARGETS = (
    "floor_count",
    "unit_count",
    "land_area_m2",
    "block_count",
)  # completion.features.TARGETS sırası
NAMES = {"floor_count": "Kat", "unit_count": "Daire", "land_area_m2": "Arsa (m²)", "block_count": "Blok"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- Veri ------------------------------------------------------------------------------------------------------


def duration_data():
    _, x, y, g = bolumler.duration_data()
    return x, y, g


def band_data():
    _, x, y, g = bolumler.band_data()
    return x, y, g


def synthetic_quantity(seeds=5):
    """bolumler.quantity ile aynı üretim, bütün Türkel binalarından (senaryo için)."""
    from esticrete_ai import datasets as q

    t = pd.read_csv(get_settings().turkel_csv, sep=";")
    k = t.kat_toplam.to_numpy(float)
    fits = {}
    for n, y in {"beton": t.m_beton_m3 / t.alan_m2, "demir": t.m_demir_kg / t.alan_m2}.items():
        y = y.to_numpy()
        b0, b1 = q.ols(k, y)
        fits[n] = (b0, b1, y / (b0 + b1 * k) - 1)
    return pd.concat([q.generate(t, fits, np.random.default_rng(s)) for s in range(seeds)], ignore_index=True)


# --- Parçalar: nokta doğruluğu ----------------------------------------------------------------------------------
# Ürün kıyasının tabloları (bolumler.TABLES) aynen kullanılır. Hesapta tek yöntem × tek tekrarın (gerçek, tahmin) log
# dizileri parça olarak yazılır; birleştirmede bütün tekrarlar okunup tablonun skoruna verilir (run_methods).


def _prefix(part: str, table: bolumler.Table) -> str:
    return f"{part}__{table.key}__" if table.key else f"{part}__"


def point_one(part, name, repeat, target=None):
    table = next(t for t in bolumler.TABLES[part]() if t.key == (target or ""))
    y, p = oof_log(HAZIR[name], table.x, table.log_y, table.groups, repeat)
    return {"y": y.tolist(), "p": p.tolist()}


def point_merge(part) -> str:
    def cache_for(_i, table):
        def cache(name, r, _compute):
            p = piece(f"{_prefix(part, table)}{name}__r{r}")
            return (p["y"], p["p"]) if p else None

        return cache

    return bolumler.render(part, HAZIR, cache_for)


def quantity_one(name):
    return {"text": bolumler.quantity({name: HAZIR_MIKTAR[name]})}


# --- Parçalar: %80 aralık (ürünle aynı yol) --------------------------------------------------------------------


def interval_one(which, name, repeat, fold, level=0.8):
    """Tek dış kat (tekrar × kat): hazır modellerde bir tekrar tek çağrıya sığmıyor."""
    x, y, groups = (duration_data if which == "sure" else band_data)()
    make, hit, width = HAZIR[name], [], []
    splits = list(grouped_splits(groups, repeats=1, seed=repeat))
    for tr, te in splits[fold : fold + 1]:
        x_tr, y_tr, g_tr = x.iloc[tr], y[tr], groups.iloc[tr]
        lo, hi = residual_quantiles(make(), x_tr, y_tr, g_tr, (level,))[level]
        center = clone(make()).fit(x_tr, np.log(y_tr)).predict(x.iloc[te])
        low, high = interval_bounds(center, lo, hi, integer=which == "sure")  # süre tam çeyrek, ürün gibi
        hit += list((y[te] >= low) & (y[te] <= high))
        width += list(high - low)
    return {"hit": [bool(v) for v in hit], "width": [float(v) for v in width]}


# --- Parçalar: İstanbul senaryosu ------------------------------------------------------------------------------

SCENARIO = {"il": "İstanbul", "ilce": "Başakşehir", "kapali_alan_m2": 16800.0, "kat_sayisi": 12, "daire_sayisi": 136,
            "blok_sayisi": 2, "bodrum_kat": 2, "kalite": "standart",
            "ozellikler": ["Kapalı Otopark", "Güvenlik Sistemleri", "Peyzaj", "Çocuk Oyun Alanları"]}  # fmt: skip
REGION = "Marmara"
GIVEN = {"floor_count": 12, "unit_count": 136, "block_count": 2, "land_area_m2": np.nan}  # arsa yazılmadı


def istanbul_one(section, name):
    s = SCENARIO
    if section == "tamamlama":
        from esticrete_ai.completion.features import build_features, labelled
        from esticrete_ai.data import load_projects

        projects, out = load_projects(), {}
        for t in COMPLETION_TARGETS:
            k = labelled(projects, t).reset_index(drop=True)
            row = {
                "gross_area_m2": s["kapali_alan_m2"],
                "region": REGION,
                **{c: v for c, v in GIVEN.items() if c != t},
            }
            for kind, area_only in (("alan", True), ("tam", False)):
                x, xn = (
                    build_features(k, t, area_only=area_only),
                    build_features(pd.DataFrame([row]), t, area_only=area_only),
                )
                out[f"{t}__{kind}"] = float(
                    np.exp(fit_predict_log(HAZIR[name], x, np.log(k[t].to_numpy(float)), xn))[0]
                )
        return out
    if section in ("sure", "bant"):
        make = HAZIR[name]
        if section == "sure":
            from esticrete_ai.duration.features import build_features

            x, y, g = duration_data()
            new = pd.DataFrame([{"project_id": -1, "gross_area_m2": s["kapali_alan_m2"], "unit_count": s["daire_sayisi"],
                                 "block_count": s["blok_sayisi"], "ownership": "private", "region": REGION}])  # fmt: skip
            xn = build_features(new, pd.DataFrame({"project_id": -1, "feature": s["ozellikler"]}))[x.columns]
        else:
            from esticrete_ai.cost.band import band_features

            x, y, g = band_data()
            xn = band_features(s["kapali_alan_m2"], s["kat_sayisi"], s["daire_sayisi"], s["blok_sayisi"])
        center = float(fit_predict_log(make, x, np.log(y), xn)[0])
        lo, hi = (None, None) if make is None else residual_quantiles(make(), x, y, g, (0.8,))[0.8]
        return {"center": center, "lo": lo, "hi": hi}
    syn = synthetic_quantity()
    kat = pd.DataFrame({"kat": [s["kat_sayisi"] + s["bodrum_kat"]]})
    return {n: float(np.exp(fit_predict_log(HAZIR_MIKTAR[name], syn[["kat"]], np.log(syn[n].to_numpy()), kat))[0])
            for n in ("beton", "demir")}  # fmt: skip


# --- Çalıştırma ------------------------------------------------------------------------------------------------


def units():
    """Bütün iş parçaları: (anahtar, iş). Hızlı yöntemler önce, hazır modeller sonda."""
    out = []
    for name in HAZIR:
        for part in ("sure", "bant"):
            out += [
                (f"{part}__{name}__r{r}", lambda n=name, p=part, r=r: point_one(p, n, r)) for r in range(3)
            ]
        out += [(f"tamamlama__{t}__{name}__r{r}", lambda n=name, t=t, r=r: point_one("tamamlama", n, r, t))
                for t in COMPLETION_TARGETS for r in range(3)]  # fmt: skip
        out += [(f"istanbul__{sec}__{name}", lambda n=name, sec=sec: istanbul_one(sec, n))
                for sec in ("tamamlama", "sure", "bant")]  # fmt: skip
    for name in HAZIR_MIKTAR:
        out += [(f"miktar__{name}", lambda n=name: quantity_one(n)),
                (f"istanbul__miktar__{name}", lambda n=name: istanbul_one("miktar", n))]  # fmt: skip
    for name in HAZIR_EGITILEN:
        for which in ("sure", "bant"):
            out += [(f"aralik__{which}__{name}__{r}__{f}", lambda n=name, w=which, r=r, f=f: interval_one(w, n, r, f))
                    for r in range(3) for f in range(5)]  # fmt: skip
    # hazır modelleri sona al: önce bütün klasik parçalar biter
    return sorted(out, key=lambda kv: "TabPFN" in kv[0] or "TabICL" in kv[0])


def run_units(budget: float, only: str | None = None) -> int:
    PIECES.mkdir(parents=True, exist_ok=True)
    start, done, left = time.time(), 0, 0
    for key, job in units():
        path = PIECES / f"{key}.json"
        if path.exists() or (only and only not in key):
            continue
        if time.time() - start > budget:
            left += 1
            continue
        log(f"parça: {key}")
        t0 = time.time()
        result = job()
        result["sure_sn"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        done += 1
    log(f"bu çağrıda {done} parça bitti, {left} parça kaldı")
    return left


# --- Birleştirme -----------------------------------------------------------------------------------------------


def piece(key):
    path = PIECES / f"{key}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def merge_tables(keys: list[str], note: str) -> str:
    """Tek yöntemli ürün kıyası tablolarını birleştirir: başlık ilk parçadan, satırlar sırayla; eksik parça atlanır."""
    texts = [p["text"] for k in keys if (p := piece(k))]
    if not texts:
        return ""
    blocks = [t.split("\n## ") for t in texts]
    out = []
    for i, first in enumerate(blocks[0]):
        lines = first.lstrip("# ").splitlines()
        title, header = lines[0], [ln for ln in lines if ln.startswith("|")][:2]
        rows = [
            ln
            for b in blocks
            for ln in b[i].splitlines()
            if ln.startswith("| ") and not ln.startswith("| Model")
        ]
        out += [f"### {title}", "", *header, *rows, ""]
    return "\n".join(out + [note, ""])


def strip(text: str) -> str:
    """Ürün kıyası tablosu: '## başlık' → '### başlık', ürün notu atılır (kendi notumuz eklenir)."""
    lines = [ln for ln in text.splitlines() if not ln.startswith(("Ürün:", "Ürün (", "OLS katta"))]
    return "\n".join("#" + ln if ln.startswith("## ") else ln for ln in lines).strip() + "\n"


def tl(v):
    return f"{v / 1e6:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".") + " mn TL"


def num(v, d=0):
    return f"{v:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def secs(prefix):
    return sum(
        p.get("sure_sn", 0) for f in PIECES.glob(f"{prefix}*.json") if (p := json.loads(f.read_text()))
    )


def merge_interval():
    lines = []
    for which, title, unit in (("sure", "Süre", "çeyrek"), ("bant", "Maliyet bandı", "× oran")):
        lines += [f"### %80 aralık: {title} (il gruplu 5 kat × 3 tekrar)", "",
                  f"| Yöntem | Kapsama (hedef 0,80) | Ortalama genişlik ({unit}) |", "|---|---|---|"]  # fmt: skip
        for name in HAZIR_EGITILEN:
            parts = [piece(f"aralik__{which}__{name}__{r}__{f}") for r in range(3) for f in range(5)]
            if any(p is None for p in parts):
                lines.append(f"| {name} | (eksik) | |")
                continue
            hit = np.concatenate([p["hit"] for p in parts])
            width = np.concatenate([p["width"] for p in parts])
            lines.append(
                f"| {name} | {num(hit.mean(), 3)} | {num(width.mean(), 2 if which == 'sure' else 3)} |"
            )
        lines.append("")
    return "\n".join(lines + ["Aynı kapsamada daha dar aralık daha iyidir.", ""])


def merge_istanbul():
    from esticrete_ai.cost.estimate import estimate

    s = SCENARIO
    r = estimate(s, price_month="2026-10")
    m, items = r["maliyet"], {k["kalem_id"]: k for k in r["kalemler"]}
    direct, total = m["dogrudan"]["orta"], m["toplam"]["orta"]
    lines = [f"Girdiler: {s['il']} / {s['ilce']}, {num(s['kapali_alan_m2'])} m² kapalı alan, {s['kat_sayisi']} kat + "
             f"{s['bodrum_kat']} bodrum, {s['daire_sayisi']} daire, {s['blok_sayisi']} blok, {s['kalite']}; özellikler: "
             f"{', '.join(s['ozellikler'])}. Fiyat ayı 2026-10. Her yöntem bütün eğitim verisiyle eğitildi.", ""]  # fmt: skip

    lines += ["### Tamamlama (boş bırakılan alanın tahmini)", "",
              "Yalnız alan: kullanıcı yalnız kapalı alanı ve ili yazdı. Yazılanlarla: diğer alanlar senaryodaki gibi yazıldı, "
              "yalnız bu alan boş (arsa hiç yazılmadı).", "",
              "| Yöntem | " + " | ".join(f"{NAMES[t]} (yalnız alan / yazılanlarla)" for t in COMPLETION_TARGETS) + " |",
              "|---" * (1 + len(COMPLETION_TARGETS)) + "|"]  # fmt: skip
    for name in HAZIR:
        p = piece(f"istanbul__tamamlama__{name}")
        if not p:
            continue
        cells = []
        for t in COMPLETION_TARGETS:
            a, b = p[f"{t}__alan"], p[f"{t}__tam"]
            cells.append(
                f"{num(a)} / {num(b)}" if t == "land_area_m2" else f"{max(1, round(a))} / {max(1, round(b))}"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["| Senaryodaki değer | 12 | 136 | yazılmadı | 2 |", ""]

    lines += ["### Süre", "", "| Yöntem | Tahmin (çeyrek) | Yıl | %80 aralık (çeyrek) |", "|---|---|---|---|"]
    for name in HAZIR:
        p = piece(f"istanbul__sure__{name}")
        if not p:
            continue
        c, point = p["center"], max(1, round(np.exp(p["center"])))
        band = (
            "—"
            if p["lo"] is None
            else (
                f"{min(max(1, round(np.exp(c + p['lo']))), point)}–{max(round(np.exp(c + p['hi'])), point)}"
            )
        )
        lines.append(f"| {name} | {point} | {num(point / 4, 2)} | {band} |")
    lines.append("")

    lines += ["### Maliyet", "",
              f"Ana rakam bütün yöntemlerde aynıdır (kural × fiyat): doğrudan {tl(direct)}, KDV hariç toplam **{tl(total)}** "
              f"({num(m['tl_m2'])} TL/m²), KDV dahil {tl(m['kdv_dahil']['orta'])}. Yöntemlerin değiştirdiği yalnız öğrenen "
              "parçalardır: referans bandı ve beton / demir miktarı.", "",
              "**Referans bandı (%80, KDV hariç toplam)**", "",
              "| Yöntem | Oran merkezi | Bant (oran) | Bant (TL) |", "|---|---|---|---|"]  # fmt: skip
    factor = total / direct
    for name in HAZIR_EGITILEN:
        p = piece(f"istanbul__bant__{name}")
        if not p:
            continue
        c, a, b = np.exp(p["center"]), np.exp(p["center"] + p["lo"]), np.exp(p["center"] + p["hi"])
        lines.append(
            f"| {name} | {num(c, 2)} | {num(a, 2)}–{num(b, 2)} | {tl(direct * a * factor)} – {tl(direct * b * factor)} |"
        )
    lines.append("")

    kat, area = s["kat_sayisi"] + s["bodrum_kat"], s["kapali_alan_m2"]
    ids = {"beton": "K01", "demir": "K02"}
    cat = {
        n: items[ids[n]]["orta"] / area * (1000 if n == "demir" else 1) for n in ids
    }  # motorun m² başına miktarı
    lines += [f"**Beton / demir (toplam {kat} kat)**", "",
              "| Yöntem | Beton m³/m² | Beton toplam m³ | Demir kg/m² | Demir toplam t | Doğrudan maliyete etkisi (K01 + K02) |",
              "|---|---|---|---|---|---|",
              f"| Ürün (quantity_v1, motorun değeri) | {num(cat['beton'], 4)} | {num(cat['beton'] * area)} | {num(cat['demir'], 2)} | "
              f"{num(cat['demir'] * area / 1000)} | 0 |"]  # fmt: skip
    for name in HAZIR_MIKTAR:
        p = piece(f"istanbul__miktar__{name}")
        if not p:
            continue
        delta = sum(items[ids[n]]["tutar"]["orta"] * (p[n] / cat[n] - 1) for n in ids)
        lines.append(f"| {name} | {num(p['beton'], 4)} | {num(p['beton'] * area)} | {num(p['demir'], 2)} | "
                     f"{num(p['demir'] * area / 1000)} | {'+' if delta >= 0 else '−'}{tl(abs(delta))} |")  # fmt: skip
    lines += ["", f"K01 hazır beton {tl(items['K01']['tutar']['orta'])}, K02 inşaat demiri {tl(items['K02']['tutar']['orta'])} "
              "(doğrudan). Etki = kalem tutarı × (yöntemin miktarı ÷ motorun miktarı − 1).", ""]  # fmt: skip
    return "\n".join(lines)


def merge():
    sections = [
        ("Süre (duration_v4 girdileri)", strip(point_merge("sure")) + "\nÜrün: Lasso (duration_v4).\n"),
        ("Maliyet bandı (cost_band_v4 girdileri)", strip(point_merge("bant")) + "\nÜrün: Lasso (cost_band_v4). Kayıtsız "
         "kat ve daire tablodaki bant_kat / bant_daire'den (kiyas.py urun ile aynı).\n"),
        ("Tamamlama (completion_v2 girdileri, yazılan alanlarla)",
         strip(point_merge("tamamlama")) + "\nÜrün: Lasso (completion_v2).\n"),
        ("Beton / demir miktarı (quantity_v1)", merge_tables([f"miktar__{n}" for n in HAZIR_MIKTAR],
            "Ürün (quantity_v1): sentetik veride ham hedefte doğrusal regresyon; burada bütün yöntemler log hedefte ve "
            "kiyas.py urun gibi 5 tohumla.")),
        ("%80 tahmin aralığı", merge_interval()),
        ("İstanbul senaryosu (≈ 400 milyon TL)", merge_istanbul()),
    ]  # fmt: skip
    head = ["# Hazır model kıyası: TabPFN-2 ve TabICL v2", "",
            f"Tarih {time.strftime('%Y-%m-%d')}. Script: experiments/kiyas.py hazir. Doğrulama ürün modelleriyle aynı "
            "(il gruplu 5 kat × 3 tekrar, test illeri eğitimde yok; miktarda Türkel projesi dışarıda). Hazır modeller "
            "varsayılan ayarla, ince ayarsız, CPU'da çalıştı. Klasik ağaç yöntemleri (Random Forest, gradient boosting) "
            "\"doğrusal olmayan model\" referansı olarak tabloda.", "",
            f"Hesap süresi (parçaların toplamı): TabPFN-2 {secs('*TabPFN')/60:.0f} dk, TabICL v2 {secs('*TabICL')/60:.0f} dk.", ""]  # fmt: skip
    text = "\n".join(head) + "\n".join(f"## {title}\n\n{body}" for title, body in sections)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ozet.md").write_text(text, encoding="utf-8")
    print(text)


def main(args: list[str]) -> None:
    if not args or args[0] == "calistir":
        budget = float(args[args.index("--butce") + 1]) if "--butce" in args else 1e9
        only = args[args.index("--yalniz") + 1] if "--yalniz" in args else None
        run_units(budget, only)
    elif args[0] == "birlestir":
        merge()
