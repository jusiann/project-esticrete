"""Sözleşme ve adversarial kullanım örnekleri. Hatalar rapor için yakalanır."""

import inspect
import json
import textwrap
import warnings
import zipfile

import numpy as np
import pandas as pd
from sample import OUT, ROOT, SEED

from esticrete_ai.products import latest
from esticrete_ai.regressor import EsticreteRegressor as R
from esticrete_ai.tasks import TASKS_BY_NAME
from esticrete_ai.validation import grouped_splits

rows = []
bugs = []


def record(name, expected, observed, passed):
    rows.append([name, expected, str(observed), "Geçti" if passed else "Kaldı"])


def bits(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()


def ordered(a):
    return np.isfinite(a).all() and (np.diff(a, axis=1) >= 0).all()


def reject(name, func, key, kind=ValueError):
    try:
        func()
        record(name, f"{kind.__name__} · {key}", "Kabul edildi", False)
    except Exception as e:
        record(
            name,
            f"{kind.__name__} · {key}",
            f"{type(e).__name__} · {e}",
            isinstance(e, kind) and key in str(e),
        )


def archive(path):
    with zipfile.ZipFile(path) as z, np.load(path, allow_pickle=False) as p:
        ok = z.testzip() is None and all(n.endswith(".npy") for n in z.namelist())
        ok = ok and all(not p[n].dtype.hasobject for n in p.files)
        config = json.loads(p["config"].tobytes().decode("utf-8"))
        return ok and len(
            config["tasks"]
        ) > 0, f"{config['format']}, {len(p.files)} NPY, JSON, allow_pickle=False"


def product():
    path = ROOT / "models/engine/esticrete-regressor-v1-20261219.ckpt"
    reg = R(model_path=path)
    record(
        "Ürün · görevler",
        "Kayıtla tam eşitlik ve güncel paket",
        ", ".join(reg.task_names),
        latest(ROOT / "models") == path and set(reg.task_names) == set(TASKS_BY_NAME),
    )
    a = np.log([3600.0, 14400.0])
    x = pd.DataFrame(
        dict(
            log_area=a,
            log_area_sq=(a - np.log(5600.0)) ** 2,
            log_units=np.log([32, 108]),
            log_blocks=np.log([1, 2]),
            is_public=[0, 1],
            amenity_count=[1, 3],
        )
    )
    for r in ["Doğu Anadolu", "Ege", "Güneydoğu Anadolu", "Karadeniz", "Marmara", "İç Anadolu"]:
        x["region_" + r] = [int(r == "Ege"), int(r == "Marmara")]
    p = reg.predict(x, task="sure")
    b = reg.predict_interval(x, task="sure")
    record(
        "Ürün · sure",
        "İki sıralı aralık, orta = predict",
        f"Çeyrek {b.round(3).tolist()}",
        b.shape == (2, 3) and bits(p, b[:, 1]) and ordered(b),
    )
    ok, detail = archive(path)
    record("Ürün · paket", "ZIP, pickle yok", detail, ok)


def cases():
    n = 48
    x = pd.DataFrame({"a": np.arange(n, dtype=float), "city": ["İzmir", "Iğdır", "Bolu"] * 16})
    y = np.arange(n) * 2.0 + 1
    reg = R().fit(x, y, recipe="lasso")
    pred = reg.predict(x)
    empty = x.copy()
    empty.loc[:6, "a"] = np.nan
    z = R().fit(empty, y, recipe="lasso")
    fill = z.fitted_.members[0].model.fill_values[0]
    record(
        "Eğitimde NaN",
        "Eğitim medyanı",
        f"{fill:g}",
        fill == empty.a.median() and np.isfinite(z.predict(empty)).all(),
    )
    imputed = x.assign(a=x.a.median())
    record(
        "Yalnız tahminde NaN",
        "Medyan ile bit eşitliği",
        f"Medyan {x.a.median()}",
        bits(reg.predict(x.assign(a=np.nan)), reg.predict(imputed)),
    )
    z = R().fit(x.assign(blank=np.nan), y, recipe="lasso")
    record(
        "Tamamen boş sütun",
        "Atılır, sonuç aynı",
        z.fitted_.encoder.dropped,
        z.fitted_.encoder.dropped == ("blank",) and bits(z.predict(x), pred),
    )
    reject("Tüm tablo boş", lambda: R().fit(x[["a"]].assign(a=np.nan), y), "kullanılabilir")
    cats = x.head(7).assign(city=["İzmir", "izmir", "İZMİR", "Iğdır", "ığdır", "Van", None])
    sums = reg.fitted_.encoder.transform(cats).iloc[:, 1:].sum(axis=1).tolist()
    record(
        "İ/ı ve büyük/küçük harf",
        "Yalnız birebir eşleşme",
        f"{cats.city.tolist()} → {sums}",
        sums == [1, 0, 0, 1, 0, 0, 0],
    )
    record(
        "Yeni ve boş kategori",
        "Sıfır vektör ve sonlu tahmin",
        reg.predict(cats)[-2:].round(4).tolist(),
        sums[-2:] == [0, 0] and np.isfinite(reg.predict(cats)).all(),
    )
    for col in ["name", "id"]:
        reject(
            f"Çok değerli {col}",
            lambda col=col: R().fit(x.assign(**{col: [f"t-{j}" for j in range(n)]}), y),
            "farklı metin",
        )
    reject("datetime64", lambda: R().fit(x.assign(day=pd.date_range("2025-01-01", periods=n)), y), "tarih")
    z = R().fit(
        x.assign(code=[f"{j:04d}" for j in range(n)], day=["2026-01-01", "2026-01-02"] * (n // 2)),
        y,
        recipe="lasso",
    )
    kinds = [c.kind for c in z.fitted_.encoder.columns[-2:]]
    record(
        "Sayısal kimlik ve ISO metni",
        "Sayı metni ve kısa kategori kabulü",
        kinds,
        kinds == ["numeric", "category"],
    )
    for name, test in [
        ("Sıra", x.iloc[:, ::-1]),
        ("Fazla sütun", x.assign(extra=1)),
        ("Sabit sütun", x.assign(fixed=1)),
    ]:
        m = R().fit(test, y, recipe="lasso") if name == "Sabit sütun" else reg
        p = m.predict(test)
        record(name, "Tahmin değişmez", f"En büyük fark {np.abs(p - pred).max():.4g}", np.allclose(p, pred))
    reject("Eksik sütun", lambda: reg.predict(x[["a"]]), "city", KeyError)
    reject("Zorlanmış log", lambda: R().fit(x, y - 3, target="log"), "pozitif")
    for name, target in [("Sıfır", y - 1), ("Negatif", y - 20), ("Çarpık", np.exp(y / 6))]:
        z = R().fit(x, target, recipe="lasso")
        key = z.fitted_.target["transform"]
        want = "log" if np.all(target > 0) else "standard"
        record(
            name,
            want + " ve sonlu aralık",
            f"{key}, skew {pd.Series(target).skew():.3f}",
            key == want and ordered(z.predict_interval(x)),
        )
    for name, a, b in [
        ("10 satır", x[:10], y[:10]),
        ("Kopyalar", pd.concat([x[:10]] * 5), np.tile(y[:10], 5)),
        ("Aynı satırlar", pd.concat([x[:1]] * 10), np.ones(10)),
    ]:
        m = R().fit(a, b)
        band = m.predict_interval(a)
        record(name, "Sonlu, sıralı", f"{len(band)} satır, {m.fitted_.kind}", ordered(band))
    for side in ("x", "y"):
        a = x.copy()
        b = y.copy()
        if side == "x":
            a.loc[0, "a"] = 1e8
        else:
            b[0] = 1e8
        m = R().fit(a, b, recipe="lasso")
        err = np.abs(m.predict(x) - y).mean()
        record(
            "Eğitimde uç " + side,
            "Sonlu çıktı",
            f"Temiz X üzerinde MAE {err:.3f}, temiz referans {np.abs(pred - y).mean():.3f}",
            np.isfinite(err),
        )
    x = pd.DataFrame({"u": np.linspace(-3, 3, 160)})
    y = np.exp(np.cos(x.u * 3))
    m = R().fit(x, y)
    p, b = m.predict(x), m.predict_interval(x)
    m2 = R().fit(x, y)
    record(
        "Aynı seed · auto",
        "Nokta, aralık ve seçim eşit",
        m.fitted_.kind,
        bits(p, m2.predict(x)) and bits(b, m2.predict_interval(x)) and m.selection_ == m2.selection_,
    )
    path = m.save_pretrained(OUT / "round-trip.ckpt", task="trial")
    other = R.from_pretrained(path)
    record(
        "Kaydet ve yükle",
        "Bit düzeyinde eşitlik",
        f"{len(p)} nokta ve {b.size} aralık değeri",
        bits(p, other.predict(x, task="trial")) and bits(b, other.predict_interval(x, task="trial")),
    )
    ok, detail = archive(path)
    record("Yeni paket", "ZIP, pickle yok", detail, ok)


def grouping():
    rng = np.random.default_rng(SEED)
    g = np.repeat(np.arange(20), 15)
    x = pd.DataFrame({"site": "s" + pd.Series(g).astype(str), "q": rng.normal(size=len(g))})
    y = rng.normal(0, 10, 20)[g] + x.q.to_numpy() + rng.normal(0, 0.2, len(g))
    out = {}
    for grouped in [False, True]:
        scores = []
        for tr, te in grouped_splits(g, seed=SEED):
            assert set(g[tr]).isdisjoint(g[te])
            m = R().fit(x.iloc[tr], y[tr], groups=g[tr] if grouped else None, recipe="lasso")
            lo, mid, hi = m.predict_interval(x.iloc[te]).T
            assert ordered(np.column_stack((lo, mid, hi)))
            scores.append([100 * ((lo <= y[te]) & (y[te] <= hi)).mean(), (hi - lo).mean()])
        out[str(grouped)] = scores
        cov, width = np.mean(scores, axis=0)
        record(
            "Yeni site · " + ("groups" if grouped else "groups=None"),
            "Kapsama %75–85",
            f"%{cov:.2f}, genişlik {width:.3f}",
            75 <= cov <= 85,
        )
    (OUT / "groups.json").write_text(json.dumps(out))


def interval():
    x = pd.DataFrame({"a": [1] * 41})
    g = np.r_[np.repeat(np.arange(4), 10), 4]
    m = R().fit(x, [1] * 40 + [1000], groups=g, recipe="lasso")
    return m.predict_interval(x.head(1))


def tiny():
    return R().fit({"x": [1]}, [1])


def few():
    return R().fit({"x": range(12)}, range(12), groups=np.arange(12) % 4, recipe="linear")


def collision():
    x = pd.DataFrame({"c": ["a", "b"] * 10, "c=a": range(20)})
    return R().fit(x, range(20), recipe="lasso").predict(x)


def overflow():
    m = R().fit({"a": range(10)}, np.exp(np.arange(10)), recipe="lasso")
    return m.predict({"a": [10000]})


def defects():
    for func, name, goal, priority, effect, remedy in [
        (
            interval,
            "Dengesiz grupta aralık",
            "Alt ≤ merkez ≤ üst",
            "P1",
            "Üst sınır merkezin altına inebilir.",
            "Her iki kantili sıfırı da içerecek biçimde sınırla. Yeni kapsama ve genişliği tekrar ölç.",
        ),
        (
            tiny,
            "Tek satır",
            "Açık asgari örnek uyarısı",
            "P2",
            "Tek satırda aralık üretilemez. İç seçim atlanınca da artık hesabı çalışır.",
            "Fit başında asgari grup sayısını açıkla. Tek grupta aralığı devre dışı bırak veya anlaşılır bir hata ver.",
        ),
        (
            few,
            "Dört grup",
            "Uyarlanan kat sayısı",
            "P2",
            "Doğrusal yol az grupta iç seçimden sonra beş katlı artık hesabında durur.",
            "residual_quantiles için kat sayısını min(5, grup sayısı) yap. Tek grubu ayrıca ele al.",
        ),
        (
            collision,
            "One-hot ad çakışması",
            "Tekil kodlama ya da açıklayıcı ret",
            "P2",
            "Kodlayıcı aynı anahtara iki sütun yazar. Sonraki aşamada hata çıkar.",
            "Özgün ve üretilen adların tekilliğini transform öncesinde doğrula. Çakışan adları kullanıcıya bildir.",
        ),
        (
            overflow,
            "Uzak tahmin",
            "Sonlu sonuç ya da kontrollü ret",
            "P1",
            "Log ters dönüşümü sonlu girdiyle sonsuz dönebiliyor.",
            "exp öncesinde dtype sınırını denetle. Sayı aralık dışındaysa satır bilgisiyle ValueError üret.",
        ),
    ]:
        try:
            a = func()
            obs = str(a)
            ok = ordered(a) if func == interval else np.isfinite(a).all()
        except Exception as e:
            obs = f"{type(e).__name__} · {e}"
            ok = False
        record(name, goal, obs, ok)
        if not ok:
            code = textwrap.dedent("".join(inspect.getsourcelines(func)[0][1:])).replace("return ", "")
            bugs.append(dict(name=name, priority=priority, effect=effect, remedy=remedy, code=code, obs=obs))


if __name__ == "__main__":
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        defects()
        product()
        grouping()
        cases()
    (OUT / "checks.json").write_text(
        json.dumps(
            dict(rows=rows, bugs=bugs, warnings=sorted({w.category.__name__ for w in caught})),
            ensure_ascii=False,
        )
    )
    for row in rows:
        print(*row)
