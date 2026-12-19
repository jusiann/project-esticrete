"""Kendi modelimizin hazır model biçimi (.ckpt + EsticreteRegressor): uydurma veriyle; ürün eşitliği yerel
modellerle."""

import numpy as np
import pandas as pd
import pytest

from esticrete_ai.regressor import EsticreteRegressor, linear_task, read_checkpoint, write_checkpoint
from esticrete_ai.settings import get_settings


def toy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    x.loc[::7, "b"] = np.nan
    y = np.exp(1.0 + 0.5 * x["a"].to_numpy() + rng.normal(0, 0.1, n))
    return x, y


def test_fit_predict_and_interval_order():
    x, y = toy()
    reg = EsticreteRegressor(n_trees=30).fit(x, y)
    p = reg.predict(x)
    assert p.shape == (len(x),) and np.all(p > 0)
    band = reg.predict_interval(x)
    assert np.all(band[:, 0] <= band[:, 1]) and np.all(band[:, 1] <= band[:, 2])
    assert np.corrcoef(np.log(p), np.log(y))[0, 1] > 0.9


def test_save_pretrained_round_trip(tmp_path):
    x, y = toy()
    reg = EsticreteRegressor(n_trees=30).fit(x, y)
    path = reg.save_pretrained(tmp_path / "deneme.ckpt", task="oyuncak")
    again = EsticreteRegressor(model_path=path)
    assert again.task_names == ["oyuncak"]
    np.testing.assert_allclose(again.predict(x, task="oyuncak"), reg.predict(x))
    with path.open("rb") as f:
        assert f.read(2) == b"PK"  # ZIP kapsayıcı, pickle yok


def test_linear_task_and_errors(tmp_path):
    path = tmp_path / "m.ckpt"
    write_checkpoint(
        path,
        {
            "miktar_beton": linear_task("kat", 0.3, 0.002),
            "miktar_v2": linear_task(["kat", "perde_yuzey"], 0.307, [0.0019, 0.196]),
        },
        {"name": "t"},
    )
    config, tasks = read_checkpoint(path)
    assert config["name"] == "t" and tasks["miktar_beton"]["kind"] == "linear"
    reg = EsticreteRegressor(path)
    np.testing.assert_allclose(reg.predict(pd.DataFrame({"kat": [10]}), task="miktar_beton"), [0.32])
    np.testing.assert_allclose(
        reg.predict(pd.DataFrame({"kat": [10], "perde_yuzey": [0.1]}), task="miktar_v2"),
        [0.307 + 0.0019 * 10 + 0.196 * 0.1],
    )
    with pytest.raises(ValueError):
        linear_task(["kat", "perde_yuzey"], 0.3, [0.002])
    with pytest.raises(KeyError):
        reg.predict(pd.DataFrame({"kat": [10]}), task="yok")
    assert config["format"] == "esticrete-ckpt/1"  # ürün görevleri v1'de kalır
    with pytest.raises(ValueError):
        EsticreteRegressor(n_trees=30).fit(pd.DataFrame({"a": [1.0, 2.0]}), [1.0, -1.0], target="log")
    with pytest.raises(ValueError):
        EsticreteRegressor(n_trees=30).fit(pd.DataFrame({"a": [1.0, 2.0]}), [1.0, np.nan])


# --- genel tablo (C1) ---------------------------------------------------------------------------------------


def mixed(n=300, seed=1):
    """Sayı, kategori, mantıksal, sayı gibi metin ve boş sütunlu tablo; hedef bölgeye ve alana bağlı."""
    rng = np.random.default_rng(seed)
    region = rng.choice(["Ege", "Marmara", "Karadeniz"], n)
    area = rng.uniform(1000, 20000, n)
    x = pd.DataFrame({
        "alan": area,
        "bolge": region,
        "kamu": rng.random(n) < 0.3,
        "kat": rng.integers(2, 15, n).astype(str),  # sayı gibi metin
        "bos": np.nan,
    })  # fmt: skip
    x.loc[::11, "bolge"] = None
    effect = pd.Series(region).map({"Ege": 0.0, "Marmara": 0.4, "Karadeniz": -0.3}).to_numpy()
    y = np.exp(0.5 * np.log(area) + effect + rng.normal(0, 0.05, n))
    return x, y


def test_general_table_fit_predict_and_v2_round_trip(tmp_path):
    x, y = mixed()
    reg = EsticreteRegressor(n_trees=30).fit(x, y)
    enc = reg.fitted_.encoder
    assert [s.kind for s in enc.columns] == ["numeric", "category", "numeric", "numeric"]
    assert enc.dropped == ("bos",)
    assert {"bolge=Ege", "bolge=Marmara", "bolge=Karadeniz"} <= set(enc.output_names)
    p = reg.predict(x)
    fit_quality = np.corrcoef(np.log(p), np.log(y))[0, 1]
    plain = EsticreteRegressor(n_trees=30).fit(x, y, recipe="lasso").predict(x)
    assert fit_quality > 0.97 > np.corrcoef(np.log(plain), np.log(y))[0, 1]  # seçim alanın logunu buluyor
    # görülmemiş kategori ve boş hücre: hata değil, bütün one-hot sütunları 0
    new = x.head(3).assign(bolge=["Akdeniz", None, "Ege"])
    assert np.isfinite(reg.predict(new)).all()
    with pytest.raises(KeyError):
        reg.predict(x.drop(columns="bolge"))
    path = reg.save_pretrained(tmp_path / "genel.ckpt", task="genel")
    config, tasks = read_checkpoint(path)
    assert config["format"] == "esticrete-ckpt/2" and tasks["genel"]["target_transform"]["transform"] == "log"
    again = EsticreteRegressor(path)
    np.testing.assert_allclose(again.predict(x, task="genel"), p, rtol=1e-12)
    np.testing.assert_allclose(again.predict_interval(x, task="genel"), reg.predict_interval(x), rtol=1e-12)


def test_raw_target_with_negative_values():
    rng = np.random.default_rng(2)
    x = pd.DataFrame({"a": rng.normal(size=400), "renk": rng.choice(["kırmızı", "mavi"], 400)})
    y = 3.0 * x["a"].to_numpy() - 2.0 * (x["renk"] == "mavi").to_numpy() + rng.normal(0, 0.1, 400)
    reg = EsticreteRegressor(n_trees=30).fit(x, y)
    assert reg.fitted_.target["transform"] == "standard"
    assert np.abs(reg.predict(x) - y).mean() < 0.2
    band = reg.predict_interval(x)
    assert np.all(band[:, 0] <= band[:, 1]) and np.all(band[:, 1] <= band[:, 2])
    with pytest.raises(ValueError):
        EsticreteRegressor(n_trees=30).fit(x, y, target="log")


def test_rejects_identifier_and_date_columns():
    n = 60
    with pytest.raises(ValueError, match="farklı metin"):
        names = pd.DataFrame({"ad": [f"proje {i}" for i in range(n)], "a": range(n)})
        EsticreteRegressor(n_trees=30).fit(names, np.ones(n))
    with pytest.raises(ValueError, match="tarih"):
        dates = pd.date_range("2020-01-01", periods=n)
        EsticreteRegressor(n_trees=30).fit(pd.DataFrame({"t": dates, "a": range(n)}), np.ones(n))


S = get_settings()
CKPTS = sorted((S.models_dir / "engine").glob("esticrete-regressor-v1-*.ckpt"))


@pytest.mark.real_data
@pytest.mark.skipif(not CKPTS or not S.projects_csv.exists(), reason="yerel model ya da veri yok")
def test_checkpoint_matches_product_models():
    from esticrete_ai.completion.features import build_features as completion_features
    from esticrete_ai.completion.model import CompletionModel
    from esticrete_ai.data import load_features, load_projects
    from esticrete_ai.duration.features import build_features
    from esticrete_ai.loglinear import LogLinearModel

    reg = EsticreteRegressor(CKPTS[-1])
    p = load_projects().head(50)
    x = build_features(p, load_features())
    product = np.exp(LogLinearModel.load(S.duration_model).predict_log(x))
    np.testing.assert_allclose(reg.predict(x, task="sure"), product, rtol=1e-12)
    xc = completion_features(p, "unit_count")
    model = CompletionModel.load(S.completion_model).models["unit_count"]["full"]
    np.testing.assert_allclose(
        reg.predict(xc, task="tamamlama_daire_tam"), np.exp(model.predict_log(xc)), rtol=1e-12
    )


def test_task_registry_is_consistent():
    """Görev kaydı: adlar tekil, 12 görev, her tamamlama alanı × modeli bir kez; dosya adı sürümden."""
    from esticrete_ai.completion.features import TARGETS
    from esticrete_ai.completion.model import KINDS
    from esticrete_ai.tasks import PRODUCT_MODELS, TASKS, TASKS_BY_NAME, completion_task

    assert len(TASKS) == len(TASKS_BY_NAME) == 12
    assert [m.version for m in PRODUCT_MODELS] == [
        "quantity_v2",
        "duration_v4",
        "completion_v4",
        "cost_band_v6",
    ]
    assert {(completion_task(t, k).field, completion_task(t, k).variant) for t in TARGETS for k in KINDS} == {
        (t, k) for t in TARGETS for k in KINDS
    }
    assert S.duration_model.name == "duration_v4.json" and S.cost_band_model.name == "cost_band_v6.json"
    assert S.completion_model.name == "completion_v4.json" and S.quantity_model.name == "quantity_v2.json"
    recipes = [completion_task(t, k).recipe for t in TARGETS for k in KINDS]
    assert recipes.count("lasso") == 4 and recipes.count("linear") == 4  # hepsi Lasso, orman yok
    assert "auto" not in recipes


# --- tarif seçimi (C2) --------------------------------------------------------------------------------------


def test_recipe_selection_finds_log_and_interaction():
    x, y = mixed()
    reg = EsticreteRegressor(n_trees=30).fit(x, y, recipe="linear")
    assert reg.fitted_.metadata["chosen"].startswith("log")
    assert "log(alan)" in reg.fitted_.members[0].model.features
    assert {s["tarif"] for s in reg.selection_} >= {"ham", "log", "ham+etkileşim", "log+etkileşim"}

    rng = np.random.default_rng(3)
    xi = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500), "c": rng.normal(size=500)})
    yi = 2.0 * xi["a"] * xi["b"] + 0.5 * xi["c"] + rng.normal(0, 0.1, 500)
    inter = EsticreteRegressor(n_trees=30).fit(xi, yi, recipe="linear")
    assert inter.fitted_.metadata["chosen"].endswith("etkileşim")
    assert np.abs(inter.predict(xi) - yi).mean() < 0.2


def test_fixed_recipe_and_alpha():
    x, y = mixed()
    plain = EsticreteRegressor(n_trees=30).fit(x, y, recipe="lasso")
    assert plain.selection_ == [] and plain.fitted_.metadata["chosen"] == "ham"
    fixed = EsticreteRegressor(alpha=0.05, n_trees=30).fit(x, y)
    assert {s["alpha"] for s in fixed.selection_ if "alpha" in s} == {0.05}  # orman adaylarında alpha yok
    with pytest.raises(ValueError):
        EsticreteRegressor(n_trees=30).fit(x, y, recipe="yok")


def test_selected_recipe_round_trip(tmp_path):
    x, y = mixed()
    groups = np.arange(len(x)) % 12  # 12 grup: iç doğrulama gruplu
    reg = EsticreteRegressor(n_trees=30).fit(x, y, groups=groups)
    path = reg.save_pretrained(tmp_path / "secim.ckpt", task="secim")
    _, tasks = read_checkpoint(path)
    assert "feature_recipe" in tasks["secim"]
    again = EsticreteRegressor(path)
    np.testing.assert_allclose(again.predict(x, task="secim"), reg.predict(x), rtol=1e-12)
    np.testing.assert_allclose(again.predict_interval(x, task="secim"), reg.predict_interval(x), rtol=1e-12)


# --- orman ve topluluk (C3) ---------------------------------------------------------------------------------


def nonlinear(n=500, seed=4):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {"a": rng.uniform(-3, 3, n), "b": rng.uniform(-3, 3, n), "tur": rng.choice(["x", "y"], n)}
    )
    y = np.exp(np.sin(2 * x["a"]) + (x["b"] > 1) * 1.0 + rng.normal(0, 0.05, n))
    return x, y.to_numpy()


def test_selection_picks_tree_model_on_nonlinear_data_and_round_trips(tmp_path):
    x, y = nonlinear()
    reg = EsticreteRegressor(n_trees=60).fit(x, y)
    assert reg.fitted_.kind in ("forest", "ensemble")
    best = min(s["mae"] for s in reg.selection_)
    assert best < min(s["mae"] for s in reg.selection_ if "alpha" in s)  # ağaç, doğrusalı geçiyor
    band = reg.predict_interval(x)
    assert np.all(band[:, 0] <= band[:, 1]) and np.all(band[:, 1] <= band[:, 2])
    path = reg.save_pretrained(tmp_path / "orman.ckpt", task="orman")
    config, tasks = read_checkpoint(path)
    assert config["format"] == "esticrete-ckpt/2" and tasks["orman"]["kind"] == reg.fitted_.kind
    again = EsticreteRegressor(path)
    np.testing.assert_array_equal(again.predict(x, task="orman"), reg.predict(x))
    np.testing.assert_array_equal(again.predict_interval(x, task="orman"), band)
    with path.open("rb") as f:
        assert f.read(2) == b"PK"


def test_linear_recipe_excludes_forest():
    x, y = nonlinear(200)
    reg = EsticreteRegressor(n_trees=30).fit(x, y, recipe="linear")
    assert reg.fitted_.kind == "loglinear"
    assert all("alpha" in s for s in reg.selection_)


def test_ensemble_task_round_trip(tmp_path):
    """Topluluk görevinin saklanması: doğrusal + orman üyeleri, merkez log tahminlerin ortalaması."""
    from esticrete_ai.forest import Forest
    from esticrete_ai.regressor import _Member, _Task

    x, y = mixed(200)
    linear = EsticreteRegressor(n_trees=30).fit(x, y, recipe="linear").fitted_
    encoded = linear.encoder.transform(x)
    forest = _Member("forest", Forest.fit(encoded.to_numpy(dtype=float), np.log(y), n_estimators=30))
    task = _Task("ensemble", [linear.members[0], forest], linear.encoder, linear.target, linear.quantiles)
    reg = EsticreteRegressor()
    reg.fitted_ = task
    expected = np.exp((linear.members[0].center(encoded) + forest.center(encoded)) / 2)
    np.testing.assert_allclose(reg.predict(x), expected, rtol=1e-12)
    path = reg.save_pretrained(tmp_path / "topluluk.ckpt", task="topluluk")
    _, tasks = read_checkpoint(path)
    assert [m["kind"] for m in tasks["topluluk"]["members"]] == ["loglinear", "forest"]
    np.testing.assert_array_equal(EsticreteRegressor(path).predict(x, task="topluluk"), reg.predict(x))


def test_one_se_rule_picks_simplest_near_best():
    x, y = nonlinear(n=300)
    groups = np.arange(len(x)) % 10
    reg = EsticreteRegressor(n_trees=30, inner_repeats=2, rule="1se").fit(x, y, groups=groups)
    sel = reg.selection_
    assert all({"mae", "se", "secildi"} <= set(s) for s in sel) and sum(s["secildi"] for s in sel) == 1
    best = min(sel, key=lambda s: s["mae"])
    chosen = next(s for s in sel if s["secildi"])
    assert chosen["mae"] <= best["mae"] + best["se"]
    first = next(i for i, s in enumerate(sel) if s["mae"] <= best["mae"] + best["se"])
    assert sel[first] is chosen  # sınır içindeki ilk (en sade) aday
    assert reg.fitted_.metadata["rule"] == "1se" and reg.fitted_.metadata["inner_repeats"] == 2
    strict = EsticreteRegressor(n_trees=30, inner_repeats=2).fit(x, y, groups=groups)  # varsayılan min
    assert next(s for s in strict.selection_ if s["secildi"])["mae"] == min(
        s["mae"] for s in strict.selection_
    )


def test_unknown_rule_rejected():
    with pytest.raises(ValueError, match="rule"):
        EsticreteRegressor(rule="median")


def test_train_loglinear_matches_direct_lasso():
    """Ürün yolu (ortak regresör, sabit tarif) doğrudan `LogLinearModel.fit` ile bit bit aynı model verir."""
    from esticrete_ai.duration.model import DurationModel
    from esticrete_ai.loglinear import LogLinearModel
    from esticrete_ai.regressor import train_loglinear

    x, y = toy(n=200)
    x.loc[::7, x.columns[0]] = np.nan  # boş hücre (tamamen boş sütunu kodlayıcı atar, doğrudan yol tutar)
    groups = np.arange(len(x)) % 8
    direct = LogLinearModel.fit(x, y, groups, 0.01, metadata={"version": "t"})
    shared = train_loglinear(x, y, groups, 0.01, {"version": "t"}, cls=DurationModel)
    assert isinstance(shared, DurationModel)
    assert {k: v for k, v in vars(shared).items()} == {k: v for k, v in vars(direct).items()}


def test_completion_v4_round_trip_and_v2_json(tmp_path):
    """completion_v4: sekiz hücre tek JSON'da (hepsi Lasso), yükleyince tahminler aynı; v2 JSON
    (her hücrede LogLinearModel) da okunur."""
    import json
    from dataclasses import asdict

    from esticrete_ai.completion.features import TARGETS, build_features
    from esticrete_ai.completion.model import CompletionModel, method_text
    from tests.test_api import model_dir

    path = model_dir() / "completion_v4.json"
    model, again = CompletionModel.load(path), CompletionModel.load(path)
    kinds = {m.kind for pair in model.models.values() for m in pair.values()}
    assert kinds == {"loglinear"}
    frame = pd.DataFrame({
        "gross_area_m2": [9000.0, 25000.0], "region": ["Ege", "Marmara"], "floor_count": [np.nan, 8],
        "unit_count": [70, np.nan], "land_area_m2": [np.nan, np.nan], "block_count": [2, np.nan],
    })  # fmt: skip
    for t in TARGETS:
        assert model.predict_frame(t, frame) == again.predict_frame(t, frame)
    fixed = model.models["floor_count"]["full"]
    assert fixed.kind == "loglinear" and method_text(fixed, "full") == "Lasso (yazılan alanlarla)"
    lin = fixed.task.members[0].model
    raw = {"metadata": {"version": "completion_v2"},
           "targets": {"floor_count": {"full": asdict(lin), "area_only": asdict(lin)}}}  # fmt: skip
    (tmp_path / "v2.json").write_text(json.dumps(raw), encoding="utf-8")
    old = CompletionModel.load(tmp_path / "v2.json")
    x = build_features(frame, "floor_count")
    assert old.models["floor_count"]["full"].predict_rounded(x) == fixed.predict_rounded(x)


def test_product_package_serves_same_models(tmp_path):
    """Servis süre ve tamamlamayı yalnız ürün paketinden okur; paket model dosyalarıyla aynı tahmini verir,
    en yeni tarihli paket seçilir, eksik görev None döner."""
    import shutil
    from datetime import date

    from esticrete_ai import products
    from esticrete_ai.completion.features import TARGETS
    from esticrete_ai.completion.model import CompletionModel
    from esticrete_ai.duration.model import DurationModel
    from tests.test_api import model_dir

    for name in ("duration_v4.json", "completion_v4.json"):
        shutil.copy(model_dir() / name, tmp_path / name)
    old = products.pack(tmp_path, date(2026, 1, 1))
    new = products.pack(tmp_path, date(2026, 12, 9))
    assert products.latest(tmp_path) == new != old
    duration, completion = products.load_duration(new), products.load_completion(new)
    assert isinstance(duration, DurationModel) and products.load_band(new) is None
    assert duration == DurationModel.load(tmp_path / "duration_v4.json")
    own = CompletionModel.load(tmp_path / "completion_v4.json")
    assert completion.metadata == own.metadata and completion.version == "completion_test"
    frame = pd.DataFrame({
        "gross_area_m2": [9000.0, 25000.0], "region": ["Ege", "Marmara"], "floor_count": [np.nan, 8],
        "unit_count": [70, np.nan], "land_area_m2": [np.nan] * 2, "block_count": [2, np.nan],
    })  # fmt: skip
    for t in TARGETS:
        assert completion.predict_frame(t, frame) == own.predict_frame(t, frame)


def test_product_package_has_only_lasso_tasks(tmp_path):
    """Ürün paketinin bütün görevleri loglinear ya da linear (Random Forest ve topluluk üründe yok); her
    tamamlama hücresinde etkiler (katsayılar) dolu."""
    import shutil

    from esticrete_ai import products
    from esticrete_ai.completion.features import TARGETS
    from esticrete_ai.completion.model import KINDS
    from esticrete_ai.regressor import read_checkpoint
    from tests.test_api import model_dir

    for name in ("duration_v4.json", "completion_v4.json"):
        shutil.copy(model_dir() / name, tmp_path / name)
    package = products.pack(tmp_path)
    config, tasks = read_checkpoint(package)
    assert len(tasks) == 9 and {task["kind"] for task in tasks.values()} <= {"loglinear", "linear"}
    assert not any(
        "members" in task for task in tasks.values()
    )  # süre + 8 tamamlama (bant, miktar bu pakette yok); topluluk ve orman yok
    completion = products.load_completion(package)
    for t in TARGETS:
        for k in KINDS:
            m = completion.models[t][k]
            assert m.kind == "loglinear" and m.effects() is not None


def test_completion_json_and_ckpt_give_same_predictions(tmp_path):
    """completion_v4.json ↔ aynı hücrelerin .ckpt'si: 1.000 rastgele girdide (boş alanlı satırlar dahil)
    tahmin, aralık ve log merkez bit bit aynı; JSON'a yazılan float'lar geri okununca aynı kalır."""
    import json

    from esticrete_ai.completion.features import TARGETS, build_features
    from esticrete_ai.completion.model import KINDS, CompletionModel
    from esticrete_ai.regressor import read_checkpoint, write_checkpoint
    from esticrete_ai.tasks import completion_task
    from tests.test_api import model_dir

    model = CompletionModel.load(model_dir() / "completion_v4.json")
    text = json.dumps(model.to_dict())
    model.save(tmp_path / "again.json")
    again = CompletionModel.load(tmp_path / "again.json")
    assert json.dumps(again.to_dict()) == text  # yaz → oku → yaz: float'lar tam hassasiyetle aynı
    info = {(t, k): completion_task(t, k) for t in TARGETS for k in KINDS}
    path = tmp_path / "completion.ckpt"
    write_checkpoint(path, {i.name: model.models[t][k].stored(**i.ckpt_info) for (t, k), i in info.items()},
                     {"name": "t", "models": {}})  # fmt: skip
    _, tasks = read_checkpoint(path)
    from_ckpt = CompletionModel.from_tasks(tasks, model.metadata)
    rng = np.random.default_rng(11)
    n = 1000

    def maybe(values):
        return np.where(rng.random(n) < 0.5, np.nan, values)

    frame = pd.DataFrame({
        "gross_area_m2": np.exp(rng.normal(8.8, 0.9, n)),
        "region": rng.choice(["Marmara", "Ege", "Karadeniz"], n),
        "floor_count": maybe(rng.integers(1, 40, n)), "unit_count": maybe(rng.integers(1, 500, n)),
        "land_area_m2": maybe(np.exp(rng.normal(8.5, 1.0, n))), "block_count": maybe(rng.integers(1, 9, n)),
    })  # fmt: skip
    for t in TARGETS:
        assert model.predict_frame(t, frame) == from_ckpt.predict_frame(t, frame)
        for k in KINDS:
            x = build_features(frame, t, area_only=k == "area_only")
            assert np.array_equal(model.models[t][k].predict_log(x), from_ckpt.models[t][k].predict_log(x))
            assert model.models[t][k].residual_quantiles == from_ckpt.models[t][k].residual_quantiles


def test_already_log_columns_are_not_logged_again():
    """Adı `log_` ile başlayan sütun zaten log: tarif adayı olmaz (çift log `log(log_alan)` çıkmaz); diğer
    pozitif sayı sütunları aday kalır."""
    from esticrete_ai.tabular import FeatureRecipe, TableEncoder

    rng = np.random.default_rng(3)
    x = pd.DataFrame({"log_area": rng.normal(9, 1, 50), "area": np.exp(rng.normal(9, 1, 50))})
    encoder = TableEncoder.fit(x)
    assert FeatureRecipe.log_candidates(encoder, encoder.transform(x)) == ("area",)
    reg = EsticreteRegressor().fit(x, np.exp(0.5 * x["log_area"]), recipe="linear")
    assert not any("log(log_" in name for name in reg.fitted_.members[0].model.features)
