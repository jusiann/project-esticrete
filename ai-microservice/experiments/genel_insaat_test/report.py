"""Yalnız toplu JSON ve tarihsel Markdown üzerinden yerel rapor."""

import json
import re

from suite import paths, plan
from tables import OUT, QTY, ROOT, TASKS, product

tasks = TASKS + QTY
names = dict(
    zip(
        tasks,
        [
            "Süre",
            "Bant",
            "Kat",
            "Daire",
            "Arsa",
            "Blok",
            "Kat · alan",
            "Daire · alan",
            "Arsa · alan",
            "Blok · alan",
            "Beton",
            "Demir",
        ],
        strict=True,
    )
)
doc = []
add = doc.append


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def get(t, kind="main"):
    if t in QTY and kind in ("main", "raw", "row", "legacy"):
        return read(f"qty-{t}-" + ("product" if kind == "main" else kind))
    return read(f"{kind}-{t}")


def scores(t, k="product"):
    d = get(t, "raw" if t in QTY and k == "raw" else "main")
    return {s["method"]: s for s in d["scores"] if s["kind"] == k}


def fmt(v, n=4):
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if v and abs(v) < 10 ** (-n):
        return f"{v:.2g}".replace(".", ",")
    return f"{v:.{n}f}".replace(".", ",")


def ci(s):
    tag = "fark yok" if s["lo"] <= 0 <= s["hi"] else ("iyi" if s["hi"] < 0 else "kötü")
    return f"{fmt(s['delta'])} [{fmt(s['lo'])} / {fmt(s['hi'])}] {tag}"


def table(header, rows, src):
    add(
        "| "
        + " | ".join(header.split("|"))
        + " |\n|"
        + "---|" * len(header.split("|"))
        + "\n"
        + "\n".join("| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in rows)
    )
    add(f"*Üreten betikler · {src} · `report.py`*")


def cov(s):
    return fmt(s.get("coverage"), 1)


def shifts(t):
    return [r["scores"] for r in get(t, "shift") if "scores" in r]


def intro():
    add(
        "# EsticreteRegressor inşaatta hangi görevlerde işe yarıyor?\n\n19 Aralık 2026 · Adil için bağımsız yerel deney · Ürün değişikliği yapılmadı."
    )
    a = {t: scores(t)["auto"] for t in tasks}
    win = [names[t] for t, s in a.items() if s["hi"] < 0]
    loss = [names[t] for t, s in a.items() if s["lo"] > 0]
    better = [names[t] for t in TASKS if a[t]["mae"] < scores(t)["lasso"]["mae"]]
    raw = sum(scores(t, "raw")["auto"]["mae"] > a[t]["mae"] for t in TASKS)
    sub = [(names[t], s["auto"]["delta"]) for t in tasks for s in shifts(t)]
    large_unit = next(row["scores"]["auto"] for row in get("unit", "shift") if row["test"] == "large")
    add("## Karar")
    add(
        "\n".join(
            [
                f"- Güncel ürüne karşı auto/min ile açık kazanım görülen görevler → {', '.join(win) or 'yok'}. Kayıp yönündekiler → {', '.join(loss) or 'yok'}. Diğerlerinde fark yok.",
                f"- Eski sabit Lasso bazına göre nokta MAE’si düşen konut görevleri → {', '.join(better) or 'yok'}. Bu karşılaştırma güncel ürün kararından ayrılıyor.",
                "- Daire, arsa ve blok tam girdide, ayrıca arsa yalnız alan senaryosunda ürün zaten linear/min seçiyor. Bu görevlerde C5 kararını güncel linear ile karşılaştırdım.",
                f"- Ham auto, konut görevlerinin {raw}/{len(TASKS)} tanesinde ürün özellikleriyle çalışan auto’dan daha yüksek MAE verdi. Özellik dönüşümlerini korumak önemli.",
                f"- Raporlanabilen {len(sub)} kayma senaryosunun {sum(v > 0 for _, v in sub)} tanesinde auto’nun nokta MAE’si üründen yüksek. Büyük binalarda tam girdili daire tahmininde MAE {fmt(large_unit['delta'], 2)} daire artıyor, kapsama %{cov(large_unit)} düzeyine iniyor.",
                f"- Auto’nun gruplu kapsaması %{fmt(min(s['coverage'] for s in a.values()), 1)}–%{fmt(max(s['coverage'] for s in a.values()), 1)} arasında. %80’i her görev için garanti olarak sunmayın.",
                f"- Miktarda güncel v2’ye göre auto’nun MAE farkı betonda {fmt(a['concrete']['delta'])} m³/m², demirde {fmt(a['steel']['delta'])} kg/m². C4’teki tek girdili deney aşağıda ayrıca yer alıyor.",
            ]
        )
    )
    add(
        f"- C4’teki iyileşmenin büyüklüğü tekrarlanmadı. Tam girdili arsada sabit Lasso’ya göre azalma yalnız %{fmt(100 * (1 - a['land']['mae'] / scores('land')['lasso']['mae']), 2)}. Yalnız alan ve bölgeyle daire için linear/min bir sonraki doğrulama adayı."
    )
    add("## Görev bazında öneri")
    add(
        "Birincil aday ürün girdisiyle auto/min. Negatif Δ aday lehine. Geçiş için üst sınırın negatif olmasını, kaymalarda açık kayıp olmamasını ve kapsamanın en az %75 olmasını aradım. Son eşik bu rapora özgü bir tolerans. Fark yoksa mevcut tarif korunuyor. Alternatif ayarlar keşif amaçlı. Kayma sütunu pozitif alt sınırlı kayıp sayısını gösterir."
    )
    rows = []
    for t, s in a.items():
        sh = shifts(t)
        bad = sum(d["auto"]["lo"] > 0 for d in sh)
        rec = (
            "ürün tarifi kalsın"
            if s["hi"] >= 0
            else ("belirsiz" if bad or s["coverage"] < 75 or not sh else "genel tarif auto/min geçsin")
        )
        if t == "unit-area" and scores(t)["linear"]["hi"] < 0:
            rec = "belirsiz · linear/min için aşağıdaki ek kontrol"
        rows.append(
            [
                names[t],
                product(t),
                fmt(scores(t)[product(t)]["mae"]),
                fmt(s["mae"]),
                ci(s),
                cov(s),
                f"{bad}/{len(sh)}" if sh else "—",
                rec,
            ]
        )
    table(
        "Görev|Ürün|Ürün MAE|Auto MAE|Δ ve %95 GA|Kapsama %|Kayma|Öneri",
        rows,
        "`main.py`, `quantity.py`, `transfer.py`",
    )
    add("### Yalnız alan ve bölgeyle daire tahmini · ek kontrol")
    extra = read("candidate")
    validate(extra)
    candidate = scores("unit-area")["linear"]
    large = next(r for r in extra if r["test"] == "large")
    public = next(r for r in extra if r["test"] == "owner-public")
    add(
        f"Bu adayı ana tabloyu gördükten sonra seçtim. linear/min MAE {fmt(candidate['mae'])}, güncel sabit Lasso karşısında {ci(candidate)}, kapsama %{cov(candidate)}. Büyük binalarda kapsama %{cov(large)}, özelden kamuya geçince %{cov(public)}. Nokta tahmini için aday. Aynı veride çoklu seçim ve düşük alt grup kapsaması nedeniyle bağımsız bir dönem testi ve yeniden kalibrasyon olmadan otomatik geçiş önermiyorum."
    )
    table(
        "Test|n|Lasso MAE|linear/min MAE|Δ [%95 GA]|Kapsama %",
        [
            [r["test"], r["n"], fmt(r.get("base")), fmt(r.get("mae")), ci(r) if "lo" in r else "—", cov(r)]
            for r in extra
        ],
        "`candidate.py`",
    )
    add("## Artılar")
    for t in sorted(TASKS, key=lambda t: a[t]["mae"] / scores(t)["lasso"]["mae"])[:3]:
        fixed = scores(t)["lasso"]
        add(
            f"- {names[t]} için sabit Lasso MAE {fmt(fixed['mae'])}, auto {fmt(a[t]['mae'])}. Nokta hatası %{fmt(100 * (1 - a[t]['mae'] / fixed['mae']), 1)} azalıyor."
        )
    add("## Eksiler")
    add(
        f"- Büyük bina testinde tam girdili daire için MAE farkı {ci(large_unit)}. Aralık dışında kalanların payı %{fmt(100 - large_unit['coverage'], 1)}."
    )
    for t in tasks:
        if a[t]["lo"] <= 0:
            continue
        add(f"- {names[t]} için ürün karşısında auto MAE farkı {ci(a[t])}.")
    t = max(tasks, key=lambda t: abs(a[t]["coverage"] - 80))
    add(
        f"- {names[t]} için kapsama %{cov(a[t])}, hedefe uzaklık {fmt(abs(a[t]['coverage'] - 80), 1)} yüzde puan. Ortalama genişlik {fmt(a[t]['width'])}."
    )
    add("## Deney düzeni")
    add("""Kaynaklar yalnız yerel proje tabloları ve Türkel (2016) bina tablosu. Konut filtresi sonrası şüpheli işaretli tüm kayıtlar dışarıda. Süre ve bant kohortla sınırlı. Tamamlama pozitif hedef gerektiriyor. Kimlikler birleştirmede kullanıldı. Bedel yalnız bant hedefinin hesabında yer aldı. Kimlik, bedel, referans tutar ve ihale bilgisi özelliklere girmedi. Eğitim ile test illeri ana kıyasta ayrık. Hazır ürün ağırlığıyla eğitim satırlarını puanlamak yerine her dış katta ürün tarifini yeniden eğittim.

İl gruplu 5 kat × 3 tekrar. Tüm dış tahminler havuzlandı. n benzersiz gözlem sayısı. Karşılaştırma aynı satır ve tekrar üzerinde mutlak hata farkı. İl veya Türkel projesini tek blok halinde yerine koyarak 1.000 bootstrap örneklemi, yüzdelik %95 aralık, tohum 403. Sıfırı kapsayan aralık için “fark yok” eşdeğerlik kanıtı sayılmaz. Tekrarlı eğitim belirsizliğini bütünüyle ölçmez. Çoklu kıyas düzeltmesi yok. Tek bölgede az il varsa aralık zayıftır.

Süre çeyrek, kat/daire/blok adet, arsa m². Sayımlar ve süre en az bire yuvarlandı. Bant için her dış eğitimde kat/daire tamamlayıcısı izinli eğitim havuzundan yeniden öğrenildi. Hedef referans tutarın doğrudan orta maliyete oranı. MAE, RMSE, R², kalıntı ve genişlik log oran ölçeğinde, MdAPE özgün oran üzerinden. Alanda bölge bilgisi korunuyor. Ham bantta tamamlanan değerler var. Tam özellikler ürün dönüşümlerini içeriyor.

Miktar değerlendirmesi her seferinde bir Türkel projesini tamamen dışarıda tutuyor. Eğitim binalarından 20 tohumla üretilen havuzda iç gruplar sapmayı sağlayan proje. Ürün v2 ham hedefte tohumlar arası ortalama OLS, kat eşiği ve perde yüzeyi kullanıyor. Genel modeller log hedefli. Ham miktarda kat eşiği yok. Ürün v2’nin yerel predict_interval karşılığı bulunmuyor. Bu yüzden kapsama boş.

Medyan log hedefte. Diğer rakipler eğitim katında TableEncoder, medyan doldurma ve StandardScaler ile log hedefte. RidgeCV log MAE, LassoCV MSE ile iç gruplu seçiliyor. Ön işleme bu iki rakibin iç katları arasında ortak. RF 200 ağaç ve en az 5 yaprak örneği, HGB 200 iterasyon ve 0,05 öğrenme oranı. Sabit lasso α=0,01. -se eki 1se, diğerleri min. Yerel TabPFN paketi çevrimdışı uv önbelleğinde çözülemedi. Bulut istemcisi ve uzak model kullanılmadı.""")
    add(
        f"Sabit Lasso, {read('audit')['baselines']} konut görevinde ilk dış kat tahminleri üzerinden yontemler.lasso ile sayısal tolerans içinde doğrulandı. Ortak iç tahminler aynı dış eğitim ve aynı bölmeler için bellekte paylaşıldı. Sürenin ilk dış katında {read('audit')['identical']} tarifin seçim kaydı ve aralık matrisi doğrudan API ile birebir eşleşti. Süreler paralel yük altında ortalama fit saniyesi. Paylaşılan hesap süresi her ilgili tarife geri eklendi. Özellik üretimi hariç, v2 satırında sentetik üretim dahil. Mutlak hız sıralaması için kullanmayın."
    )


def main_tables():
    add("## Ana kıyas")
    add(
        "Koyu değer her görev ve girdi içindeki en düşük MAE. Tüm Δ değerlerinin bazı ürün özellikleriyle güncel ürün. Kendi satırı baz olarak işaretlendi. Kapsama %80 aralığın gözlenen yüzdesi. — uygulanmayan ya da tanımsız ölçü."
    )
    for k, title in [("product", "Ürün özellikleri"), ("raw", "Ham sütunlar")]:
        add("### " + title)
        rows = []
        for t in tasks:
            d = scores(t, k)
            assert len(d) == 10 + int(t in QTY and k == "product")
            best = min(s["mae"] for s in d.values())
            for m, s in sorted(d.items(), key=lambda pair: pair[1]["mae"]):
                star = "**" if s["mae"] == best else ""
                rows.append(
                    [
                        names[t],
                        s["n"],
                        m,
                        star + fmt(s["mae"]) + star,
                        fmt(s["rmse"]),
                        fmt(s.get("r2")),
                        fmt(s["mdape"], 2),
                        cov(s),
                        fmt(s.get("width")),
                        fmt(s["seconds"], 3),
                        "baz" if k == "product" and m == product(t) else ci(s),
                    ]
                )
        table(
            "Görev|n|Yöntem|MAE|RMSE|R²|MdAPE %|Kapsama %|Genişlik|Fit s|Δ [%95 GA]",
            rows,
            "`main.py`, `quantity.py`, `summary.py`",
        )


def transfer():
    add("## Dağılım kayması")

    def test(t, key):
        return next(r["scores"]["auto"] for r in get(t, "shift") if r["test"] == key)

    for t in ["unit", "block", "floor"]:
        v = test(t, "large")
        add(
            f"- {names[t]} tam girdide büyük bina testi için auto eksi ürün MAE farkı {ci(v)}, kapsama %{cov(v)}. Eğitim alanının üstüne çıkarken ürün tarifini koruyun."
        )
    priv, pub = test("land", "owner-private"), test("land", "owner-public")
    add(
        f"- Arsada kamudan özele Δ {ci(priv)} m², özelden kamuya Δ {ci(pub)} m². Kapsamalar sırasıyla %{cov(priv)} ve %{cov(pub)}. Daha iyi nokta hatası tek başına güvenilir bir aralık sağlamıyor."
    )
    early = test("time", "year-2019")
    add(
        f"- Sürede 2019 sonrasına aktarımda Δ {ci(early)} çeyrek. Bu kesimdeki avantaj il gruplu ana kıyasta korunmadı."
    )
    add(
        "Kayma türüne göre eşleşik aralığın sıfıra göre konumu aşağıda. Bir testteki kazanç başka bir testteki kaybı dengelemez."
    )
    summary = []
    for kind in ["region", "year", "owner", "large", "small"]:
        selected = [
            v["scores"]["auto"]
            for task in tasks
            for v in get(task, "shift")
            if v["test"].startswith(kind) and "scores" in v
        ]
        if selected:
            summary.append(
                [
                    kind,
                    len(selected),
                    sum(s["hi"] < 0 for s in selected),
                    sum(s["lo"] <= 0 <= s["hi"] for s in selected),
                    sum(s["lo"] > 0 for s in selected),
                ]
            )
    table("Kayma|Deney|Auto iyi|Fark yok|Ürün iyi", summary, "`transfer.py`")
    add(
        "Etiket test tarafını gösterir. Bölge tamamen dışarıda, yıl T’den sonra, kamu/özel karşı tarafla eğitildi. large kapalı alanda P90 ve üzeri, small en az gözlenen beş ilin birleşimi. Eğitim veya test eşiğin altındaysa sayı ve ölçü kapalı. Miktarda bölge, il, yıl ve sahiplik dayanağı yok. Zamanda iller örtüşebilir. Birim görevle aynı. Son iki fark auto eksi ilgili baz."
    )
    rows = []
    for t in tasks:
        for r in get(t, "shift"):
            cells = ["—"] * 8
            if "scores" in r:
                d = r["scores"]
                a, fixed, p = d["auto"], d["lasso"], d[product(t)]
                cells = [
                    fmt(p["mae"]),
                    cov(p),
                    fmt(fixed["mae"]),
                    cov(fixed),
                    fmt(a["mae"]),
                    cov(a),
                    fmt(a["mae"] - fixed["mae"]),
                    ci(a),
                ]
            rows.append([names[t], r["test"], r["n"], *cells])
    table("Görev|Test|n|Ürün MAE|%|Lasso MAE|%|Auto MAE|%|Δ Lasso|Δ ürün [%95 GA]", rows, "`transfer.py`")
    add("## Hacim eğrisi")
    small = get("time", "volume-10")
    add(
        f"Sürede ortalama {fmt(small['n'], 1)} eğitim satırıyla auto MAE {fmt(small['scores']['auto']['mae'])}, sabit Lasso {fmt(small['scores']['lasso']['mae'])}. Tam hacimde avantaj ürün lehine dönüyor. Genel tarifin daha fazla veri geldikçe ürünü geçeceği varsayımı desteklenmedi."
    )
    add(
        "Aynı dış kat içinde iç içe rastgele eğitim altkümeleri. n eğitim satırlarının kat ortalaması, miktarda sentetik üretimden önceki bina sayısı. Bantta düşük hacimde tamamlayıcı da yalnız seçili kohort satırlarından öğreniyor. Tam hacimde izinli illerin diğer konutlarını da kullanıyor. Bu yüzden bantta son adım saf hacim etkisini ayırmaz."
    )
    rows = []
    points = []
    for t in tasks:
        first = None
        for pct in (10, 25, 50, 100):
            if pct == 100:
                d = scores(t)
                n = d["auto"]["n"] * (1 - 1 / (sum(get(t)["selection"]["auto"].values()) if t in QTY else 5))
            else:
                r = get(t, "volume-" + str(pct))
                d = r.get("scores")
                n = r["n"]
            cells = ["—"] * 5
            if d:
                a, fixed, p = d["auto"], d["lasso"], d[product(t)]
                if a["hi"] < 0 and first is None:
                    first = fmt(n, 1)
                cells = [fmt(p["mae"]), fmt(fixed["mae"]), fmt(a["mae"]), fmt(a["mae"] - fixed["mae"]), ci(a)]
            rows.append([names[t], pct, fmt(n, 1), *cells])
        if first:
            points.append(names[t] + " ≈ " + first)
    table(
        "Görev|%|n eğitim|Ürün|Lasso|Auto|Δ Lasso|Δ ürün [%95 GA]",
        rows,
        "`transfer.py`, `main.py`, `quantity.py`",
    )
    add(
        "Güncel ürüne karşı ilk açık kazanım görülen eğitim büyüklükleri → "
        + (", ".join(points) or "hiçbiri")
        + ". Diğer görevlerde eşik saptanamadı. Bu dört nokta sürekli veya monoton bir üstünlük kanıtlamıyor."
    )


def damage():
    add("## Girdi bozulması")
    clean = scores("unit", "raw")
    mask = {r["model"]: r for r in get("unit")["damage"] if r["mode"] == "miss-50"}
    add(
        f"Dairede ham sabit Lasso temiz MAE {fmt(clean['lasso']['mae'])}, MdAPE %{fmt(clean['lasso']['mdape'], 1)}. Ham auto MAE {fmt(clean['auto']['mae'])}. Hücrelerin yarısı maskelenince MAE farkları sırasıyla {fmt(mask['lasso']['delta'])} ve {fmt(mask['auto']['delta'])}. Ham sayısal girdiyle log hedefte üstel geri dönüş çok büyük hatalar üretebilir. Maskeyle düşen MAE, veri kaybının faydalı olduğunu kanıtlamaz. Hizmette dönüştürülmüş özellikleri koruyun."
    )
    add(
        "Ham test tablosu, aynı eğitilmiş model. Her Δ kendi temiz ham MAE’sine göre. Bu deney sabit Lasso tarifini ölçer, dönüşüm uygulayan tüm servis zincirini kapsamaz. Rastgele maskeler iç içe. İlk sütun kapalı alan, miktarda kat. blank tüm sütunu boş bırakır. typo bölgeyi küçük harfe çevirir, Türkçe karakterleri sadeleştirir ve boşluk ekler. Bölgesi olmayan görevlerde uygulanmaz."
    )
    rows = []
    for t in tasks:
        d = get(t, "raw" if t in QTY else "main")["damage"]
        by = {(r["mode"], r["model"]): r for r in d}
        for mode in ["clean", "miss-10", "miss-30", "miss-50", "blank", "drop", "typo"]:
            if mode == "typo" and t in QTY + ["band"]:
                continue
            cells = []
            for m in ["lasso", "auto"]:
                s = scores(t, "raw")[m] if mode == "clean" else by.get((mode, m))
                assert s or mode == "drop"
                cells.extend(
                    [fmt(s["mae"]), cov(s), ci(s) if mode != "clean" else "baz"]
                    if s
                    else ["KeyError", "—", "—"]
                )
            rows.append([names[t], mode, *cells])
    table("Görev|Bozulma|Lasso|%|Δ Lasso [%95 GA]|Auto|%|Δ Auto [%95 GA]", rows, "`engine.py`, `summary.py`")


def calibration():
    add("## %80 aralık kalibrasyonu")
    add(
        "Dış test ayrımı değişmedi. Satır sürümü yalnız iç fit çağrısında groups=None kullanıyor. ρ genişlik ile mutlak hatanın Spearman korelasyonu. Sıra kontrolü yuvarlamadan önce, kapsama servis ölçeğine çevrildikten sonra. Tüm aralıklarda sonluluk ve predict ile merkez eşitliği assertion ile denetlendi. Kalite gözlenmediğinden kalite kırılımı yok."
    )
    totals = []
    detail = []
    residual = []
    biases = []
    for t in tasks:
        row = get(t, "row")
        for m in dict.fromkeys(["auto", "lasso", product(t)]):
            if m == "v2":
                continue
            a = scores(t)[m]
            b = row["scores"][m + "-row"]
            totals.append(
                [
                    names[t],
                    m,
                    *[
                        v
                        for s in (a, b)
                        for v in [
                            cov(s),
                            fmt(s["width"]),
                            fmt(s.get("corr"), 2),
                            "geçti" if s["ordered"] else "kaldı",
                        ]
                    ],
                ]
            )
        idx = {(s["kind"], s["group"], s["model"]): s for s in row["slices"] if "model" in s}
        for s in get(t)["slices"]:
            k = s["kind"]
            if k in ("all", "region"):
                continue
            tag = [names[t], k, s["group"], s["n"]]
            masked = "model" not in s
            if k in ("area", "owner", "province") and (masked or s["model"] == "auto"):
                cells = ["—"] * 6
                if not masked:
                    b = idx[k, s["group"], "auto-row"]
                    cells = [
                        cov(s),
                        cov(b),
                        fmt(s["width"]),
                        fmt(b["width"]),
                        fmt(s.get("corr"), 2),
                        fmt(b.get("corr"), 2),
                    ]
                detail.append(tag + cells)
            if (
                t in ("time", "band", "unit", "land")
                and k in ("area", "floor", "province", "year")
                and (masked or s["model"] in ("auto", product(t)))
            ):
                if masked:
                    residual.append(tag + ["—"] * 7)
                else:
                    residual.append(
                        tag
                        + [
                            s["model"],
                            *[fmt(s[j]) for j in ["bias", "p10", "p50", "p90"]],
                            s["top"],
                            fmt(s["share"], 1),
                        ]
                    )
                    if s["model"] == "auto" and k == "area":
                        biases.append((t, s))
    table(
        "Görev|Tarif|Grup %|Genişlik|ρ|Sıra|Satır %|Genişlik|ρ|Sıra",
        totals,
        "`main.py`, `transfer.py`, `quantity.py`",
    )
    changes = [
        (scores(t)["auto"]["coverage"], get(t, "row")["scores"]["auto-row"]["coverage"]) for t in tasks
    ]
    count = sum(abs(g - 80) < abs(r - 80) for g, r in changes)
    add(
        f"Auto aralığında grup veren sürüm {count}/{len(tasks)} görevde %80 hedefine daha yakın. Eşit kalan görev sayısı {sum(abs(g - 80) == abs(r - 80) for g, r in changes)}. Grup bilgisi aday seçimini de değiştirebildiğinden fark sadece quantile hesabına yüklenemez."
    )
    add("### Auto/min dilimleri")
    add(
        "Q1 en küçük alan çeyreği. Gizlilik eşiği tekrarları saymadan uygulanır. Küçük dilimler ad ve sayıları gösterilmeden tek işarette birleştirilir."
    )
    table(
        "Görev|Dilim|Grup|n|Grup %|Satır %|Grup genişlik|Satır genişlik|Grup ρ|Satır ρ",
        detail,
        "`summary.py`, `transfer.py`",
    )
    add("## Hata dağılımı ve seçim")
    add(
        "Kalıntı tahmin eksi gerçek. Negatif ortalama düşük tahmin demektir. Aynı dış model farklı dilimlere tahmin verir. Baskın seçim test tahminleri üzerinden ağırlıklı. Dilime özgü yeni fit yapılmadı. Bir ilin tek baskın seçimi coğrafi nedensellik göstermez."
    )
    for t in ("time", "band", "unit", "land"):
        b = [s for name, s in biases if name == t]
        add(
            f"- {names[t]} auto için alan çeyreklerinde ortalama kalıntı "
            + ", ".join(s["group"] + " " + fmt(s["bias"]) for s in b)
            + (
                ". Tüm çeyreklerde yön aynı."
                if all(s["bias"] > 0 for s in b) or all(s["bias"] < 0 for s in b)
                else ". Yanlılığın yönü değişiyor."
            )
        )
    table("Görev|Dilim|Grup|n|Model|Ortalama|P10|P50|P90|Baskın seçim|Pay %", residual, "`summary.py`")
    rows = []
    for t in tasks:
        for m, c in get(t)["selection"].items():
            z = get(t, "stability").get(m)
            rows.append(
                [
                    names[t],
                    m,
                    ", ".join(f"{k} × {v}" for k, v in c.items()),
                    str(z["changes"]) + "/4" if z else "—",
                    z["unique"] if z else "—",
                ]
            )
    add("### Seçim kararlılığı")
    add(
        "Auto/min değişim sayıları "
        + ", ".join(
            names[t] + " " + str(get(t, "stability")["auto"]["changes"]) + "/4"
            for t in ["time", "band", "unit", "land", "block"]
        )
        + ". Özellikle süre ve blokta tek bir bölmenin seçimine güvenmek riskli."
    )
    add(
        "İlk sütunlardaki seçimler dış kat başına. Aynı veri deneyi için sınıf seed almadığından 403–407 tohumlarıyla satır sırasını ve üyeliği değiştirmeden grup kodlarını permüte ettim. İlk seçime göre sonraki dört denemede değişim, ardından farklı etiket sayısı veriliyor. Bu işlem iç bölme ve RF örnekleme duyarlılığını birlikte ölçer. Topluluklar tek etiket, katsayı farkları sayılmadı."
    )
    table("Görev|Tarif|Dış kat seçimleri|Değişim|Çeşit", rows, "`engine.py`, `transfer.py`")


def c4():
    add("## C4 ile son karşılaştırma")
    add(
        "Tarihsel kaynak `data/outputs/raporlar/genel-regresor/ozet.md`, 8–9 Aralık. Bu dosya yalnız rapor üretiminde okunur. Hücreler C4 → bağımsız ölçüm. Son sütun üç iç tekrar auto/min için Lasso’ya göre göreli MAE değişimi, miktarda MAPE değişimi. Miktarın bu bölümünde eski tek girdili üretici ve beş tohum kullanıldı. Bantta tarihsel hazır tamamlama ve oran sütunları yalnız bu kontrol için kullanıldı."
    )
    source = (ROOT / "data/outputs/raporlar/genel-regresor/ozet.md").read_text()

    def lines(section):
        return [
            [v.strip().replace("**", "") for v in line.strip("|").split("|")]
            for line in section.splitlines()
            if line.startswith(
                ("| Süre", "| Bant", "| Kat", "| Daire", "| Arsa", "| Blok", "| Beton", "| Demir")
            )
        ]

    def num(v):
        return float(re.search(r"[\d.,]+", v)[0].replace(".", "").replace(",", "."))

    first = lines(source)[:8]
    stable = lines(source.split("## Kararlı seçim")[1])[:8]
    area = lines(source.split("## Tamamlama,")[1])[:4]
    rows = []
    mismatches = []
    changed = []
    for i, t in enumerate(TASKS[:6] + QTY + TASKS[6:]):
        metric = "mape" if t in QTY else "mae"
        if t == "band" or t in QTY:
            d = get(t, "legacy")["scores"]
        else:
            d = scores(t)
        if i < 8:
            base = num(stable[i][2])
            old = num(stable[i][4])
            one = get(t, "first")
            single = fmt(num(first[i][4])) + " → " + fmt(one["auto"][metric])
            raw = "—" if t in QTY else fmt(num(first[i][5])) + " → " + fmt(one["raw"][metric])
        else:
            base = num(area[i - 8][1])
            old = num(area[i - 8][2])
            single = raw = "—"
        fixed = d["lasso"][metric]
        a = d["auto"][metric]
        if t in ("unit", "land", "block", "land-area"):
            changed.append(f"{names[t]} %{fmt(100 * (1 - old / base), 2)} → %{fmt(100 * (1 - a / fixed), 2)}")
        if (old - base) * (a - fixed) < 0:
            mismatches.append(names[t])
        rows.append(
            [
                names[t],
                metric,
                fmt(base) + " → " + fmt(fixed),
                single,
                raw,
                fmt(old) + " → " + fmt(a),
                fmt(100 * (old / base - 1), 2) + " → " + fmt(100 * (a / fixed - 1), 2),
            ]
        )
    table("Görev|Ölçü|Sabit Lasso|Auto ilk|Ham ilk|Auto kararlı|Δ %", rows, "`quantity.py`, `transfer.py`")
    add(
        "Kararlı seçimde sabit Lasso karşısında MAE azalışı küçüldü. " + ", ".join(changed) + ". "
        "Yuvarlanmış tarihsel değerlere göre yönün tersine döndüğü görevler → "
        + (", ".join(mismatches) or "yok")
        + ". Yakın sonuçlar birebir sayısal tekrar anlamına gelmez. Özellikle tamamlama örneklemi değişti. C4 pozitif etiketli tüm konutları alırken bu çalışma şüpheli işaretlileri çıkardı. Bu farkın etkisini tek başına ayırmak için dışlanan satırlar üzerinde tekrar eğitim yapılmadı. Tarihsel model sürümü ve sayısal ortam sabitlenmedi. Üç tekrar miktar kıyasındaki küçük MAPE farkı istatistiksel eşitlik testi değildir."
    )
    add(
        f"Bantta hazır hedefle Lasso {fmt(get('band', 'legacy')['scores']['lasso']['mae'])}, dış katta yeniden kurulan hedefle {fmt(scores('band')['lasso']['mae'])}. Güncel v2 ile C4 miktar bazını ürün kararı için birbirine karıştırmayın."
    )


def findings():
    add("## Hata kayıtları ve kullanım sınırları")
    add("""**P1 · Log hedeften geri dönüşte taşma.** İnşaat ana kıyasındaki aralıklar sonlu kaldı. Aşağıdaki bağımsız sentetik örnekte eğitim aralığının çok ötesindeki alan için sonlu olmayan tahmin üretildi. Böyle bir değer API yanıtını bozabilir. Dönüşümden önce log tahminini sayısal sınırla karşılaştırın. Destek dışı girişte açıklayıcı hata döndürün ve tahmin sonluluğunu ayrıca kontrol edin.

```python
import numpy as np
import pandas as pd
from esticrete_ai.regressor import EsticreteRegressor
x = pd.DataFrame({"area": np.arange(1., 101.)})
r = EsticreteRegressor().fit(x, x.area, recipe="lasso")
assert not np.isfinite(r.predict(pd.DataFrame({"area": [1e6]}))).all()
```""")
    assert read("audit")["inversion"]
    bad = [
        names[t] + "/" + s["kind"] + "/" + s["method"]
        for t in tasks
        for k in ["product", "raw"]
        for s in scores(t, k).values()
        if not s.get("ordered", True)
    ]
    add(
        "**P1 · Tek yönlü kalıntılarda merkez aralık dışına çıkabiliyor.** Ana kıyasta sıra ihlali görülen görev/yöntemler → "
        + (", ".join(bad) or "yok")
        + ". Aşağıdaki sentetik örnek bağımsız olarak yeniden üretildi. Etki, kullanıcıya gösterilen üst sınırın tahminin altında kalması. Öneri, kalıntı alt ve üst quantile değerlerini sıfırı içerecek şekilde genişletmek ve kapsama ile genişliği yeniden ölçmek."
    )
    add("""```python
import pandas as pd
import numpy as np
from esticrete_ai.regressor import EsticreteRegressor
x = pd.DataFrame({"x": np.ones(41)})
g = np.r_[np.repeat(np.arange(4), 10), 4]
r = EsticreteRegressor().fit(x, np.r_[np.ones(40), 1000.], groups=g, recipe="lasso")
b = r.predict_interval(x)
assert (b[:, 1] > b[:, 2]).any()
```""")
    add("""**P2 · Eksik sütun ve boş sütun farklı davranıyor.** Şema zorunluluğu beklenen bir sözleşme. drop satırlarında KeyError, blank satırlarında tahmin var. İstemci isteğe bağlı alanı kaldırırsa toplu tahmin kesilebilir. İsteğe bağlı alanları arayüzde NaN ile tamamlayın, zorunlu alanı açık bir şema mesajıyla reddedin. Yukarıdaki sentetik eğitimden sonra yeniden üretim aşağıda.

```python
r.predict(x.assign(x=np.nan))
r.predict(x.drop(columns="x"))
```

**Deney sınırı.** İç seçim orijinal hedef ölçeğinde MAE kullanıyor. Özellikle bantta dış log MAE ile aynı amaç değil. Tamamlama hedefleri ve miktar havuzu gözlenmiş etiketlere koşullu. Yeni bölge, gelecekteki yıl ve yüksek yapı sonuçları dış doğrulama ortalamasıyla değiştirilemez. Ham tablo testi servis girdi doğrulamasını ölçmüyor. Buradaki kararlar model değişikliği veya final raporu kaydı oluşturmaz.""")


def validate(obj):
    if isinstance(obj, dict):
        if "n" in obj and isinstance(obj["n"], (int, float)):
            assert obj["n"] >= 20
        assert not set(obj).intersection(
            {"i", "project_id", "proje_id", "ihale_no", "bina", "bedel_usd", "referans_tl"}
        )
        for v in obj.values():
            validate(v)
    if isinstance(obj, list):
        for v in obj:
            validate(v)


def run():
    for item in plan():
        validate(json.loads(paths(item).read_text()))
    intro()
    main_tables()
    transfer()
    calibration()
    damage()
    c4()
    findings()
    result = "\n\n".join(doc) + "\n"
    name = "astra-2026-12-19-insaat-test-rapor.md"
    for dest in [
        ROOT.parent / "documents/docs/yonetim/assistant",
        ROOT.parent / "Claude outputs/antigravity",
    ]:
        if dest.is_dir():
            (dest / name).write_text(result)
    print("Rapor hazır", len(list(plan())), "toplu deney")


if __name__ == "__main__":
    run()
