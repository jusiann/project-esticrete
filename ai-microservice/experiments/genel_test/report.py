"""Kat dosyaları tam olmadan rapor yayımlanmaz."""

import json
import platform
from collections import Counter

import numpy as np
import pandas as pd
import sklearn
from benchmark import MODELS, PIECES
from sample import NAMES, OUT, ROOT, SEED, dataset

from esticrete_ai.regressor import FOREST_GRID, INNER_REPEATS, INNER_SPLITS, EsticreteRegressor
from esticrete_ai.tabular import MAX_CATEGORIES, MAX_INTERACTION_BASE

DOC = ROOT.parent / "documents/docs/yonetim/assistant/astra-2026-12-19-genel-regresor-test-rapor.md"
METHODS = ["Median", "OLS", "RidgeCV", "LassoCV", "RF", "HGB", *MODELS]
LABELS = {
    "diabetes": "Diyabet",
    "linnerud": "Linnerud",
    "signed": "İşaretli",
    "menu": "Menü",
    "calories": "Kalori",
    "demand": "Talep",
}
LABELS.update({n: f"F{n[1:].replace('-', ' σ')}" for n in NAMES if n.startswith("f")})
K = 15
body = []


def num(v, d=3):
    if pd.isna(v):
        return "—"
    return f"{v:.{d}f}".replace(".", ",")


def stat(values, d=3):
    a = np.array(values, float)
    return f"{num(a.mean(), d)} ± {num(a.std(ddof=1), d)}"


def read(p):
    return json.loads(p.read_text())


def add(s):
    body.append(s.strip())


def table(header, rows, sources):
    def row(values):
        assert len(values) == len(header)
        return "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"

    add("\n".join([row(header), row(["---"] * len(header)), *map(row, rows)]))
    add("*Üreten betikler · " + " · ".join(f"`{f}.py`" for f in [*sources, "report"]) + "*")


def collect():
    rows = []
    selections = []
    for name in NAMES:
        for i in range(K):
            oracle = read(OUT / f"oracle-{name}-{i}.json")
            for method in METHODS:
                d = read(PIECES / f"{name}-{i}-{method}.json")
                assert (d["name"], d["fold"], d["method"]) == (name, i, method)
                if method in MODELS:
                    assert (OUT / f"fold-{i}-{name}-{method}.ckpt").stat().st_size == d["size"] * 1024
                if method in ("auto", "linear", "1se"):
                    selections.append(dict(name=name, method=method, fold=i, **oracle[method]))
                rows.append({k: v for k, v in d.items() if k != "selection"})
    frame = pd.DataFrame(rows)
    assert (frame.groupby(["name", "fold"]).n.nunique() == 1).all()
    assert np.isfinite(frame[["mae", "rmse", "r2", "fit", "pred"]]).all().all()
    frame.to_csv(OUT / "metrics.csv", index=False)
    sel = pd.DataFrame(selections)
    sel.to_csv(OUT / "selection.csv", index=False)
    return frame, sel


def comparison(frame):
    add("""## Hangi görevde hangi yöntem?

Kapsama yalnız auto için verildi. Kazanan, ana kıyastaki yöntemler arasında en düşük ortalama MAE'yi alan yöntemdir. Ek yemek kontrolleri ayrı tutuldu. Son sütun, auto yönteminin bu kazananı aynı dış katta kaç kez geçtiğini gösterir.""")
    rows = []
    for name in NAMES:
        data = frame[frame.name == name]
        pivot = data.pivot(index="fold", columns="method", values="mae")
        best = pivot.mean().idxmin()
        scores = data[data.method == "auto"]
        ties = [m for m in METHODS if abs(pivot[m].mean() - pivot[best].mean()) < 1e-10]
        rows.append(
            [
                LABELS[name],
                " / ".join(ties),
                "**" + stat(pivot[best]) + "**",
                stat(pivot.auto),
                stat(scores.r2),
                stat(scores.coverage, 2),
                f"{(pivot.auto < pivot[best] - 1e-10).sum()}/{len(pivot)}" if "auto" not in ties else "—",
            ]
        )
    table(
        ["Görev", "En iyi", "En iyi MAE", "auto MAE", "auto R²", "auto kapsam %", "auto üstün"],
        rows,
        ["benchmark", "baselines"],
    )


def data_table(frame):
    add("""## Veriler ve kaynak sınırı

Terminalde Figshare, OpenML, USDA ve PyPI DNS sorguları başarısız oldu. California Housing ile Ames ölçülmedi. USDA yerine iki sentetik yemek görevi, ayrıca eksik hücreli kategorik talep testi kullanıldı. Gerçek veriler Diyabet ve Linnerud. İkinci tablo, erişilemeyen kaynakların ardından küçük örneklem kontrolü olarak eklendi. Friedman satırları aynı fonksiyonun farklı büyüklük ve gürültü koşullarıdır. Sonuçlar bağımsız sektör örnekleri gibi toplanmamalı.

N ve K sayısal ve kategorik girdi sayılarıdır. Hedef ve grup kimliği X dışında. Boşluk tüm X hücrelerinde, çarpıklık pandas örneklem skew ile ölçüldü. Son sütun eğitimde log dönüşümünü tetikleyen dış kat sayısıdır.""")
    rows = []
    for n in NAMES:
        x, y, _ = dataset(n)
        numeric = x.select_dtypes(include="number").shape[1]
        label, lic = (
            (f"sklearn · load_{n}", "Kartta belirtilmemiş")
            if n in ("diabetes", "linnerud")
            else (
                (
                    "sklearn · make_friedman1" if n.startswith("f") else "sklearn · make_regression",
                    "Üreteç BSD-3-Clause",
                )
                if n.startswith("f") or n == "signed"
                else ("Yerel simülasyon", "Harici veri yok")
            )
        )
        sub = frame[(frame.name == n) & (frame.method == "auto")]
        rows.append(
            [
                LABELS[n],
                label,
                lic,
                f"{len(x)} × {x.shape[1]}",
                f"{numeric} / {x.shape[1] - numeric}",
                f"{int(sub.cols.min())}–{int(sub.cols.max())}"
                if sub.cols.min() != sub.cols.max()
                else int(sub.cols.max()),
                num(x.isna().to_numpy().mean() * 100, 2),
                num(pd.Series(y).skew()),
                int((sub["transform"] == "log").sum()),
            ]
        )
    table(
        ["Küme", "Kaynak", "Lisans", "X", "N / K", "Kodlu", "Boş %", "Skew", "Log katı"],
        rows,
        ["sample", "benchmark"],
    )
    logs = frame[frame.method == "auto"].groupby("name")["transform"].apply(lambda x: (x == "log").sum())
    mixed = [f"{LABELS[name]} ({int(c)}/{K})" for name, c in logs.items() if 0 < c < K]
    if mixed:
        add(
            "Hedef dönüşümü yalnız eğitim katındaki değerlere göre değişti. Bazı katları pozitif kalan kümeler "
            + ", ".join(mixed)
            + ". Bu tablolarda testteki sıfır veya negatif değer dönüşüm kararına girmedi. Tek bir sıfırın bile seçimi değiştirebildiği işlerde ham hedefi ayrıca kıyasla."
        )
    add("""- Diyabet için [Efron, Hastie, Johnstone ve Tibshirani, Least Angle Regression (2004)](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html) ve [sklearn veri kartı](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset). Hedef, bir yıllık ilerleme skoru. `scaled=False` ile paket içi ham ölçümleri aldım. Böylece ölçekleme tüm tabloya önceden uygulanmadı. Ek metin ve boşluk kullanılan önceki tek denemeyle doğrudan kıyaslanamaz. Paket açıklamasında veriye özgü lisans bulunmuyor. Ham tablo yeniden dağıtılmadı.
- Linnerud için [sklearn veri kartı](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_linnerud.html), M. Tenenhaus (1998), La régression PLS, théorie et pratique. Yalnız Chins, Situps ve Jumps ile Waist tahmin edildi. Diğer iki hedef girdi yapılmadı. Kat başına dört test satırı var, bu yüzden R² ve kapsama oynak. Burada da veri lisansı paket kartında belirtilmemiş.
- [scikit-learn](https://blog.scikit-learn.org/updates/authorship-info/) kod lisansı üreteçler içindir. Friedman için beş bağımsız U(0,1) girdisi ve 10 sin(π x₁x₂) + 20(x₃−0,5)² + 10x₄ + 5x₅ + ε kullanıldı. σ, normal gürültünün standart sapması. Eş boyutlarda X aynı. İşaretli görevde dört etkin özellik, −20 kaydırma, σ=10 ve ilk hedef tam sıfır.
- Menüde gramaj, süre ve yemek türünden göreli fiyat üretildi. Restoran başına ortak rassal fiyat çarpanı var. Talep, fiyat, mevsim ve ürün etkisinden Poisson adet üretir. Eksiklikler hedef üretiminden sonra eklendi. Simülasyon tanımlarının tamamı `sample.py` içinde.""")


def method():
    add(f"""## Protokol

- Tohum {SEED}. Aynı 5 kat × 3 tekrar. Menüde restoranlar `grouped_splits` ile ayrıldı. Kalanlarda RepeatedKFold kullanıldı. Her bölmede ortak satır veya grup olmadığı assert ile denetlendi. Eğitimde fit, testte yalnız predict ve predict_interval çalıştı. Hiçbir dış test sonucu seçime girmedi.
- auto = min, 1se = auto ile bir standart hata kuralı, linear = yalnız doğrusal adaylar, lasso = sabit α 0,01. Varsayılan {INNER_SPLITS} × {INNER_REPEATS} iç ayrım, {EsticreteRegressor().n_trees} ağaç ve {len(FOREST_GRID)} orman ayarı korundu. Dört fit ayrı yapıldı. linear, pozitif hedefte varsayılan olarak log y öğrenir. Seçim kaydında ham veya log adının gösterdiği dönüşüm X içindir. İçte log uygunluğu ve kategori sözlüğü dış eğitimin tamamından belirleniyor. Doğrusal yolun aralık hesabı da özellikleri oluşturduktan sonra karıştırmasız GroupKFold kullanıyor. Kategori sözlüğü ve hedef ölçeği tüm dış eğitimden geliyor. Etkileşim medyanları aday seçiminde iç eğitimde, doğrusal aralık kalibrasyonunda ise dış eğitimde hesaplanıyor. Bu durum iç hataları iyimser gösterebilir. Orman ile topluluk aralıkları seçimde kullanılan iç tahminlerin artıklarını tekrar kullanır. Bu yüzden %80 bir hedeftir, kapsama garantisi yoktur. Dış test satırları bu hesaplara girmedi.
- Median eğitim medyanı. OLS LinearRegression. RF RandomForestRegressor (200 ağaç), HGB HistGradientBoostingRegressor. Rakipler ham y üzerinde eğitildi. Sayısal medyan, eksik ve yeni kategoriyi sıfır kodlayan one-hot, StandardScaler her dış eğitimde yeniden öğrenildi. RidgeCV logaritmik 17 α ile MAE, LassoCV kendi MSE yolu ile seçti. Her ikisi için beş iç kat menüde restoranları korudu. Ortak ön işleme bu iç CV'lerden önce yapılır.
- TabPFN-2 ve TabICL v2 ağırlıkları var. `uv run --frozen --with tabpfn --with tabicl` PyPI'ye ulaşamadı. İki paket ayrı ayrı çevrimdışı da çözülemedi. İkisinin de skoru yok.
- Katlar eşit ağırlıklı. ± örnek standart sapma, güven aralığı değil. Tekrarlar aynı veri üzerinde yapıldı. MdAPE yalnız tüm y pozitif olduğunda verildi. Tablolarda en düşük hata, en yüksek R² ve %80'e en yakın kapsama koyu. Genişlik tek başına sıralanmadı. Birimler hedefin kendi ölçeğinde. Çizgi uygulanamayan ölçü.""")


def performance(frame):
    add("## Dış test sonuçları")
    for n in NAMES:
        add("### " + LABELS[n])
        sub = frame[frame.name == n]
        columns = ["mae", "rmse", "r2", "mdape", "coverage", "width"]
        means = sub.groupby("method")[columns].mean()
        means["r2"] *= -1
        means["coverage"] = (means.coverage - 80).abs()
        rows = []
        for m in METHODS:
            items = [m]
            for c in columns:
                values = sub[sub.method == m][c].dropna()
                cell = stat(values, 2 if c in ("coverage", "mdape") else 3) if len(values) else "—"
                if c != "width" and np.isclose(means.loc[m, c], means[c].min(), atol=1e-10, rtol=0):
                    cell = f"**{cell}**"
                items.append(cell)
            rows.append(items)
        table(
            ["Yöntem", "MAE ↓", "RMSE ↓", "R² ↑", "MdAPE % ↓", "Kapsama %", "Genişlik"],
            rows,
            ["benchmark", "baselines"],
        )


def timing(frame):
    add("""## Süre ve paket boyutu

Duvar saati, kat başına. fit iç seçimi ve aralık kalibrasyonunu içerir. predict bir test katının tamamıdır. Aralık çağrısı ve dosya yazımı süre dışında. Yalnız Esticrete .ckpt üretiyor. Boyut her katta yalnız yeni görev için ölçüldü. Her dış işte joblib ve BLAS üst sınırı bir. Ana koşu sekiz paralel işçi kullandı. Linnerud, ölçek ve karşılaştırma işlemleri ayrı süreçlerde çalıştı. Bağlantı kesintisinden sonra eksik katlar sürdürüldü. Paralel yük ve ısınma süreleri etkiler. Bunlar servis gecikmesi ölçümleri değildir.""")
    for methods in [MODELS, METHODS[:6]]:
        rows = []
        for n in NAMES:
            sub = frame[frame.name == n]
            for m in methods:
                part = sub[sub.method == m]
                rows.append(
                    [
                        LABELS[n],
                        m,
                        int(part.n.min())
                        if part.n.min() == part.n.max()
                        else f"{part.n.min()}–{part.n.max()}",
                        stat(part.fit * 1000, 2),
                        stat(part.pred, 3),
                        stat(part["size"], 2) if m in MODELS else "—",
                    ]
                )
        table(
            ["Küme", "Yöntem", "Test n", "Fit ms", "Predict ms", "KiB"],
            rows,
            ["benchmark"] if methods == MODELS else ["baselines"],
        )


def selection(sel):
    add("""## İç seçim dış katta ne kadar iyi?

Her dış eğitimde tüm α ve orman seçenekleri aynı ön işleme ve seed ile tekrar fit edildi. Topluluk için içte kazanan doğrusal ve orman, model ölçeğinde ortalandı. Seçilen adayın tekrar hesaplanan dış MAE'si asıl tahminle karşılaştırıldı. Dış en iyi, aynı aday havuzundaki en küçük test MAE'sidir. Hangi modelin yarın kazanacağını söylemez. İsabet 10⁻⁹ toleransla eşitlik, fark ise seçilen MAE eksi dış en iyi MAE. linear kendi havuzuyla kıyaslandı. Sabit lasso seçim yapmıyor. Parantezlerde α veya yaprak alt sınırı ve özellik oranı var.""")
    total = []
    for key in ("auto", "1se", "linear"):
        selected = sel[sel.method == key]
        total.append(
            [
                key,
                ", ".join(f"{family} × {count}" for family, count in Counter(selected.family).most_common()),
                f"{int(selected.hit.sum())}/{len(selected)}",
                int((~selected.converged).sum()),
            ]
        )
    table(["Kural", "Aile seçimi", "İsabet", "yakinsadi=False"], total, ["benchmark", "oracle"])
    add(
        "Aile toplamlarında altı Friedman senaryosunun her biri ayrı sayıldı. Senaryoların hata birimleri farklı olduğundan MAE farklarını birleştirmedim."
    )
    rows = []
    for n in NAMES:
        for m in ("auto", "1se", "linear"):
            s = sel[(sel.name == n) & (sel.method == m)]
            freq = ", ".join(f"{label} × {count}" for label, count in Counter(s.chosen).most_common())
            rows.append(
                [LABELS[n], m, freq, f"{s.hit.sum()}/{len(s)}", stat(s.regret), int((~s.converged).sum())]
            )
    table(
        ["Küme", "Kural", "Seçilen", "İsabet", "MAE farkı", "yakinsadi=False"], rows, ["benchmark", "oracle"]
    )
    add(
        "Topluluk kaydı kendi yakınsama bayrağını her zaman True yazıyor. Son sütun yalnız seçilen kaydın doğrudan uyarısıdır. Ayrıntılı aday skorları oracle JSON dosyalarında saklandı."
    )


def scale_table(scale):
    add("""## Ölçek

Her satır ayrı Python süreciyle tek ölçüm. Dört kategorik değişkenin her biri 25 seviyeli, bir sayısal değişken var. Tahmin tüm eğitim satırlarında yalnız hız içindir. RSS süreç tepe belleğidir. Başlangıç sütunu fit öncesine kadarki tepeyi gösterir. Seyrek one-hot değerler dense işlenir. 20.000 satırlık auto koşusunda ormanlar için joblib üst sınırı üç işçi, diğerlerinde bir işçi. Sürelerden doğrudan ölçek katsayısı çıkarılamaz. Bu maliyeti sürekli sayısal sütunlara aynen taşımayın.""")
    table(
        ["n", "Kodlu", "Tarif", "Aday", "Fit sn", "Predict ms", "Başlangıç MiB", "Tepe MiB", "Seçim"],
        [
            [
                s["n"],
                s["cols"],
                s["recipe"],
                s["candidates"],
                num(s["fit"]),
                num(s["pred"] * 1000, 1),
                num(s["base"], 1),
                num(s["peak"], 1),
                s["choice"],
            ]
            for s in scale
        ],
        ["scale"],
    )
    trees = INNER_SPLITS * INNER_REPEATS * len(FOREST_GRID) * EsticreteRegressor().n_trees
    add(
        f"Bu genişlikte ikili etkileşim araması kapalı. auto yine iç aramada {trees} ağaç kuruyor. "
        "linear ile arasındaki süre farkının ana ek işi orman araması ve ağaçların NumPy ile değerlendirilmesi."
    )


def food_table(frame, food):
    add("""## Yemek · kcal/100 g ve menü fiyatı

Kalori hedefini g/100 g cinsinden 4 × protein + 4 × karbonhidrat + 9 × yağ üzerine σ=5 normal gürültü ekleyerek ürettim. Makrolar ve kalan kütle Dirichlet ile toplam 100 g, şeker ve lif karbonhidratın alt parçaları. Lif ve kategori kısmen eksik. Atwater formülünü bilmek bu deneyde avantaj sağlar. Gerçek etiket doğruluğu ölçülmedi.""")
    scores = {
        m: frame[(frame.name == "calories") & (frame.method == m)].sort_values("fold").mae.to_numpy()
        for m in ("auto", "linear", "OLS", "LassoCV")
    }
    scores["linear · target=raw"] = np.array([v["raw"]["mae"] for v in food])
    scores["Atwater"] = np.array([v["atwater"]["mae"] for v in food])
    winner = min(scores, key=lambda key: scores[key].mean())
    rows = [[m, "**" + stat(v) + "**" if m == winner else stat(v)] for m, v in scores.items()]
    table(["Aynı dış katlar", "MAE kcal/100 g"], rows, ["sample", "baselines", "benchmark"])
    gain = scores["linear"] - scores["linear · target=raw"]
    add(
        f"Tarifi linear tutup yalnız hedef dönüşümünü değiştirdim. Ham y kullanıldığında MAE {int((gain > 0).sum())}/{len(gain)} katta düştü. Eşleştirilmiş ortalama azalma {stat(gain)} kcal/100 g. Burada log dönüşümü, girdi ile kalori arasındaki toplamsal ilişkiyi öğrenmeyi zorlaştırıyor."
    )
    menu = frame[frame.name == "menu"].groupby("method").mae.mean()
    add(
        f"Menüde 40 restorandan sekizer sentetik yemek var. Daha önce görülmeyen restoranlarda en düşük ortalama MAE {menu.idxmin()} ile {num(menu.min())} fiyat birimi. auto {num(menu.auto)}, medyan {num(menu.Median)} verdi."
    )
    add("""1. Ölçüleri 100 grama çevir. Makrolar tam ve hedef formülse doğrudan hesapla.
2. Ölçülmüş etiketleri tahmin edeceksen formül ve ham hedefli doğrusal modelle başla. Şeker ve lifi ikinci kez toplama.
3. Aynı ürün ailesini eğitim ile test arasında ayır. Eksik makroları ve yeni kategorileri ayrıca izle.
4. Fiyat için restoranı grup olarak ver. Menü testini gerçek para veya tarif verisiyle doğrulanmış bir fiyat modeli olarak kullanma.""")


def robustness(checks, frame):
    add("""## Sağlamlık ve ürün denetimi

Kontrollerde beklenen davranış, örnek veriyle doğrulanan sonucu gösterir. Kapsamada %75–85 keşif amaçlı toleranstır. Yeni grup deneyinde aynı 20 gruptan 15'er satır, güçlü grup etkisi ve kategori olarak grup kimliği var. Bu senaryo özellikle yeni bir gruba geçişi zorlaştırıyor. Test grupları her iki yolda da eğitimden ayrıldı. Yalnız lasso iç kalibrasyonuna grup verilip verilmemesi değişti. Satır ayrımında aynı grup içte iki tarafta da bulunabildiği için belirsizlik küçük görünebilir.""")
    groups = read(OUT / "groups.json")
    table(
        ["Yeni grup · lasso", "Kapsama %", "Genişlik"],
        [
            [label, stat(np.asarray(groups[k])[:, 0], 2), stat(np.asarray(groups[k])[:, 1])]
            for k, label in [("False", "groups=None"), ("True", "groups verildi")]
        ],
        ["checks"],
    )
    add(
        "Grubu belirtmemek bu örnekte bir kullanım riski. Dış doğrulama grupları koruduğu için fark aynı test satırlarında görülüyor. Kategoriye çevrilebilen kısa tarih metinleri ve sayısal kimlikler de otomatik reddedilmiyor."
    )
    rows = list(checks["rows"])
    counts = read(OUT / "verified.json")
    assert sum(counts.values()) == len(MODELS) * len(NAMES) * K
    rows.append(
        [
            "Dış paketler",
            "Her paketi aç, skorları yeniden üret",
            ", ".join(f"{k} × {v}" for k, v in sorted(counts.items())),
            "Geçti",
        ]
    )
    e = frame[frame.method.isin(MODELS)]
    bad = int(e.bad.sum())
    rows.append(
        [
            "Dış aralık sırası",
            "Tüm satırlarda alt ≤ orta ≤ üst",
            f"{bad} ihlal / {int(e.n.sum())} tahmin",
            "Geçti" if not bad else "Kaldı",
        ]
    )
    a = e[e.method == "auto"].groupby("name").coverage.mean()
    hits = a.between(75, 85)
    rows.append(
        [
            "auto · dış kapsama",
            "Senaryo ortalamaları %75–85",
            f"{hits.sum()}/{len(a)} uygun, %{num(a.min(), 2)}–{num(a.max(), 2)}",
            "Geçti" if hits.all() else "Kaldı",
        ]
    )
    table(["Test", "Beklenen", "Gözlenen", "Durum"], rows, ["checks", "benchmark", "verify"])
    add(
        "Ürün paketinde yalnız elle tanımlanan iki satır kullanıldı. sure için log alan, merkezlenmiş alan karesi, log birim ve blok sayıları, kamu işareti, bölge sütunları ve olanak sayısı verildi. Bu, arayüz kontrolüdür. Ürün doğruluğunu ölçmez."
    )
    add("## Tekrar üretilebilir hatalar ve öneriler")
    add("""Örneklerin ortak import'ları aşağıdadır. P1 hatalı sayısal çıktıyı, P2 kullanım ve tanılama sorunlarını işaretler. Üretim kodu değiştirilmedi.

```python
import numpy as np
import pandas as pd
from esticrete_ai.regressor import EsticreteRegressor as R
```""")
    for item in sorted(checks["bugs"], key=lambda d: d["priority"]):
        add(f"""### {item["priority"]} · {item["name"]}

{item["effect"]}

```python
{item["code"].strip()}
```

Gözlem · `{" ".join(item["obs"].split())}`

Öneri · {item["remedy"]}""")
    notconv = []
    hidden = []
    for n in NAMES:
        for i in range(K):
            sel = read(PIECES / f"{n}-{i}-auto.json")["selection"]
            chosen = next(e for e in sel if e["secildi"])
            best_linear = min((e for e in sel if "alpha" in e), key=lambda e: e["mae"])
            if chosen["tarif"] == "topluluk" and chosen["yakinsadi"] and not best_linear["yakinsadi"]:
                hidden.append((n, i))
            if any(e["secildi"] and not e["yakinsadi"] for e in sel):
                notconv.append((n, i))
    if notconv:
        n, i = notconv[0]
        add(f"""### P2 · Yakınsama uyarısı seçimi durdurmuyor

auto, {len(notconv)} dış katta `yakinsadi=False` işaretli bir aday seçti. İç kat uyarısı son fit'in kesin başarısız olduğu anlamına gelmez. Sayısal kararlılık için uyarılı adayı daha yüksek max_iter ile yeniden değerlendir ve topluluğa üyelerin durumunu taşı.

`experiments/genel_test` içinden çalıştırılabilir.

```python
from sample import split
x, y, g, *_ = split("{n}", {i})
r = R().fit(x, y, groups=g)
print(next(e for e in r.selection_ if e["secildi"]))
```""")

    if hidden:
        n, i = hidden[0]
        add(f"""### P2 · Topluluk, üye uyarısını gizliyor

auto tarafından seçilen {len(hidden)} toplulukta en iyi doğrusal üyenin en az bir iç katında uyarı olmasına rağmen topluluğun `yakinsadi` alanı True. Uyarı filtreleyen kullanıcı sorunlu adayı göremiyor. Üye bayraklarını birlikte kontrol et ve hangi katın uyarı verdiğini kaydet.

```python
from sample import split
x, y, g, *_ = split("{n}", {i})
entries = R().fit(x, y, groups=g).selection_
lin = min((e for e in entries if "alpha" in e), key=lambda e: e["mae"])
chosen = next(e for e in entries if e["secildi"])
print(chosen["tarif"], chosen["yakinsadi"], lin["yakinsadi"])
```""")


def overview(frame, sel, scale, food):
    means = frame.groupby(["name", "method"]).mae.mean().unstack()

    def mae(n, m="auto"):
        return num(means.loc[n, m])

    def value(n, m, k, d=2):
        return num(frame[(frame.name == n) & (frame.method == m)][k].mean(), d)

    s = sel[sel.method == "auto"]
    a = frame[(frame.method == "auto")].groupby("name").coverage.mean()
    wide = {r["recipe"]: r for r in scale if r["n"] == 20000}
    friedman = means.loc[[n for n in NAMES if n.startswith("f")]]
    counts = read(OUT / "verified.json")
    groups = read(OUT / "groups.json")
    gc = [num(np.asarray(groups[key])[:, 0].mean(), 2) for key in ("False", "True")]
    add(f"""# EsticreteRegressor · Bağımsız tablo testi

19 Aralık 2026 · Yerel teknik inceleme · Python {platform.python_version()} · scikit-learn {sklearn.__version__} · pandas {pd.__version__} · NumPy {np.__version__}

## Karar

- **Koşullu evet.** Yeniden eğitilen sınıf inşaat dışı tek sayısal hedefler için kullanılabiliyor. Yedi problem ailesindeki {len(means)} senaryonun {(means.auto < means.Median).sum()} tanesinde auto, eğitim medyanını geçti. En düşük ortalama MAE değerine {((means.auto - means.min(axis=1)).abs() < 1e-10).sum()} senaryoda ulaştı.
- Diyabette auto MAE {mae("diabetes")}, medyan {mae("diabetes", "Median")}, OLS {mae("diabetes", "OLS")}. İkinci gerçek görev Linnerud’da auto {mae("linnerud")}, medyan {mae("linnerud", "Median")}.
- Friedman (n=5.000, σ=0) için auto {mae("f5000-0")}, HGB {mae("f5000-0", "HGB")}. HGB, Friedman koşullarının {int((friedman.HGB < friedman.auto).sum())}/{len(friedman)} tanesinde auto modelinden daha düşük MAE verdi.
- Sentetik kalorilerde auto {mae("calories")}, aynı sınıfın raw + linear yolu {num(np.mean([d["raw"]["mae"] for d in food]))} kcal/100 g. Pozitif hedef dönüşümünü ayrıca doğrula.
- auto kendi havuzunda dış testin en düşük MAE değerini {s.hit.sum()}/{len(s)} kez buldu. 1se ortalama MAE'de {(means["1se"] < means.auto - 1e-10).sum()} senaryoda auto önünde, {((means["1se"] - means.auto).abs() <= 1e-10).sum()} senaryoda eşit.
- auto ortalama kapsaması %{num(a.min(), 2)}–{num(a.max(), 2)} arasında. Yeni grup deneyinde grup bilgisi verilince %{gc[0]} yerine %{gc[1]} ölçüldü. Dengesiz grup örneğinde aralık merkezi dışarıda kaldı.
- Geniş tabloda auto {num(wide["auto"]["fit"], 2)} sn, lasso {num(wide["lasso"]["fit"], 2)} sn. Öncelik aralık sırası ve sonlu çıktı denetimi.

## Artılar

- İşaretli hedefte auto ham ölçeği kullandı. MAE {mae("signed")}, medyan {mae("signed", "Median")}. Sıfır varken log zorunluluğu yok.
- Eksik hücreli ürün talebinde auto R² {value("demand", "auto", "r2", 3)}, medyan R² {value("demand", "Median", "r2", 3)}. Kodlama ve eksik değer işleme aynı arayüzde çalıştı.
- Menüde lasso ortalama {value("menu", "lasso", "size")} KiB ve %{value("menu", "lasso", "coverage")} kapsama verdi. Küçük paketle belirsizlik sunabiliyor.
- {sum(counts.values())} yeni paket tekrar açılabildi. Alttaki sağlamlık kontrolünde aynı tohumla eğitim ve kaydetme sonrası yükleme de bit düzeyinde sınandı.

## Eksiler

- Linnerud’da auto MAE {mae("linnerud")}, ortalama R² {value("linnerud", "auto", "r2", 3)} ve kapsama %{value("linnerud", "auto", "coverage")}. Kat başına dört gözlemle hata ve aralıklar çok değişken. Bu ölçü büyük tablolar için kanıt sunmuyor.
- Dış seçim farkı veri türüne bağlı. Diyabette kendi adayları içindeki en iyi sonuca göre ortalama MAE farkı {num(s[s.name == "diabetes"].regret.mean())}. Aynı görevde seçilen kayıtların {(~s[s.name == "diabetes"].converged).sum()} tanesinde yakınsama uyarısı vardı.
- Kalori görevinde OLS {mae("calories", "OLS")} MAE verdi. auto {mae("calories")} ile formüle dayalı bir hedefte gereksiz hata ekledi.
- Friedman (n=5.000, σ=1) için auto eğitim süresi {value("f5000-1", "auto", "fit")} sn, HGB {value("f5000-1", "HGB", "fit")} sn. İki yöntemin MAE'leri sırasıyla {mae("f5000-1")} ve {mae("f5000-1", "HGB")}.

*Özet verileri · sample.py, benchmark.py, baselines.py, oracle.py, scale.py, checks.py ve report.py*""")


def main():
    frame, sel = collect()
    scale = [read(OUT / f"scale-{n}-4-{m}.json") for n in (2000, 20000) for m in ("lasso", "linear", "auto")]
    checks = read(OUT / "checks.json")
    food = [read(OUT / f"food-{i}.json") for i in range(K)]
    overview(frame, sel, scale, food)
    comparison(frame)
    data_table(frame)
    method()
    food_table(frame, food)
    performance(frame)
    selection(sel)
    robustness(checks, frame)
    scale_table(scale)
    add(f"""## Kullanım sınırları

Dış doğrulama {min(len(dataset(n)[0]) for n in NAMES)}–{max(len(dataset(n)[0]) for n in NAMES)} satır ve {int(frame.cols.min())}–{int(frame.cols.max())} kodlu girdi arasında yapıldı. 20.000 × 101 yalnız kaynak testi. Bu aralıklar destek garantisi vermez. Doğrusal kalibrasyon için en az beş farklı grup bırak. Etkileşimler {MAX_INTERACTION_BASE} kodlu sütundan sonra kapatılıyor. Metin başına sınır {MAX_CATEGORIES} farklı değer. Sayı gibi görünen kimlikleri çıkar. Tarihleri anlamlı zaman değişkenlerine çevir, Türkçe kategori yazımını tutarlı hale getir.

Bu sınıf tek sürekli hedef bekler. Sınıflandırmada örneğin LogisticRegression, serbest metinde TF-IDF ve Ridge, görüntüde bir görüntü modeli kullan. Formül biliniyorsa önce hesapla. Doğrusal ilişkide OLS veya RidgeCV, karmaşık ilişkide HGB ile aynı dış ayrımda kıyasla. Grup geçişlerinde kapsama ve genişliği yeniden ölç.""")
    timing(frame)
    assert len(frame) == len(NAMES) * len(METHODS) * K
    assert len(sel) == len(NAMES) * 3 * K
    add(f"""## Tekrar ve denetim izi

`ai-microservice/experiments/genel_test/README.md` içindeki komutla üretilir. `{OUT.relative_to(ROOT)}/` altında {len(frame)} kat-yöntem kaydı metrics.csv içinde, adaylar selection.csv ve oracle JSON dosyalarında. Her senaryoda her satırın her tekrarda bir kez test edildiği ve tüm yeni paketler açıldığında kaydedilen ölçülerin 10⁻¹⁰ mutlak ve göreli toleransla eşleştiği doğrulandı. Ürün paketi yalnız okundu. Teslim raporu ve kaynakçayla bağlantı kurulmadı.""")
    doc = "\n\n".join(body) + "\n"
    assert "nan ±" not in doc and doc.count("```") % 2 == 0
    DOC.write_text(doc, encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    main()
