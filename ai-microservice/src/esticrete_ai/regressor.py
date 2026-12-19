"""Esticrete tablo regresörü: kendi modellerimiz, hazır tablo modelleriyle (TabICL v2, TabPFN-2) aynı
kullanımda.

Hazır modeller indirilen bir .ckpt dosyasıyla kurulur, `fit` / `predict` ile kullanılır. Bu sınıf aynı arayüzü
kendi tarifimizle sunar; dosyadaki görevlerin ağırlıkları kendi verimizden (YapıRadar, Türkel) öğrenilmiştir:

    from esticrete_ai.regressor import EsticreteRegressor

    reg = EsticreteRegressor(model_path="models/engine/esticrete-regressor-v1-<tarih>.ckpt")
    reg.predict(x, task="sure")                    # dosyadaki görev (ürün modelleriyle aynı ağırlıklar)
    reg.predict_interval(x, task="sure")           # %80 aralık, modelin görmediği illerdeki artıklardan
    reg.fit(x_train, y_train).predict(x_test)      # herhangi bir tablo: aynı tarif yeniden öğrenilir
    reg.save_pretrained(path, task="yeni_gorev")   # öğrenilen görev dosyaya eklenir

Tarif (`loglinear.py`): eksik hücre eğitim medyanıyla, ölçekleme, Lasso (L1); aralık gruplu katların artık
kantilleri. Genel tabloda (`fit`) önce `tabular.TableEncoder`: metin / kategori sütunları one-hot, sayıya
çevrilebilen metin sayı, ad / kimlik gibi çok değerli metin ve tarih sütunları açık hatayla reddedilir. Hedef
pozitifse log alınır, değilse (sıfır ya da eksi değer varsa) ölçeklenmiş ham hedef öğrenilir (`target="auto" |
"log" | "raw"`). Miktar görevleri (beton, demir) kat adedi ve bodrum perde yüzeyine doğrusaldır (quantity_v2).

.ckpt biçimi: ZIP kapsayıcı (numpy .npz yapısı, pickle yok). `config` dizisi UTF-8 JSON (sürüm, tarif, görev
listesi, özellik adları, aralıklar, eğitim özeti); her görevin sayıları `<görev>/<ad>` dizileri.
`esticrete-ckpt/1`: ürün görevleri; `esticrete-ckpt/2`: görevde kodlayıcı (`encoder`) ya da hedef dönüşümü
(`target_transform`) de olabilir. Yazıcı yalnız gerektiğinde v2 yazar; okuyucu ikisini de okur. Servis
süre, bant ve tamamlamayı ürün paketinden okur (`products.py`); paket eğitim çıktılarından üretilir ve
tahminleri onlarla aynıdır (test).
"""

import io
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from esticrete_ai.forest import FOREST_ARRAYS, Forest
from esticrete_ai.loglinear import LEVELS, LogLinearModel, lasso_pipeline, rounded_rows
from esticrete_ai.tabular import MAX_INTERACTION_BASE, FeatureRecipe, TableEncoder, describe

FORMAT = "esticrete-ckpt/1"
FORMAT_V2 = "esticrete-ckpt/2"
READABLE = (FORMAT, FORMAT_V2)
V2_KEYS = ("encoder", "target_transform", "feature_recipe", "members")  # bu anahtarlardan biri v2 ister
V2_KINDS = ("forest", "ensemble")
TARGETS = ("auto", "log", "raw")
RECIPES = ("auto", "linear", "lasso")  # auto: doğrusal + orman + topluluk; linear: yalnız doğrusal adaylar
ALPHAS = (0.1, 0.01, 0.001)  # güçlüden zayıfa: eşitlikte daha sade model seçilir
FOREST_GRID = tuple({"min_samples_leaf": leaf, "max_features": mf} for leaf in (10, 3) for mf in (0.5, 1.0))
INNER_SPLITS = 5
INNER_REPEATS = 3
RULES = (
    "min",
    "1se",
)  # min: en düşük ortalama hata (varsayılan); 1se: bir standart hata içindeki en sade aday
ARRAYS = ("fill_values", "means", "scales", "coefficients")
ALL_ARRAYS = ARRAYS + tuple(k for k in FOREST_ARRAYS if k not in ARRAYS)
RAW_ARRAYS = tuple(k for k in FOREST_ARRAYS if k not in ARRAYS)  # tür korunur, liste yapılmaz


def _encode(task: dict, prefix: str) -> tuple[dict, dict]:
    """Görev sözlüğü → (config parçası, diziler). Topluluk üyeleri `<görev>/m<i>/<ad>` dizileriyle."""
    meta = {k: v for k, v in task.items() if k not in ALL_ARRAYS and k != "members"}
    arrays = {f"{prefix}/{k}": np.asarray(task[k], dtype=float) for k in ARRAYS if k in task}
    arrays.update({f"{prefix}/{k}": np.asarray(task[k]) for k in RAW_ARRAYS if k in task})
    if "members" in task:
        meta["members"] = []
        for i, member in enumerate(task["members"]):
            m_meta, m_arrays = _encode(member, f"{prefix}/m{i}")
            meta["members"].append(m_meta)
            arrays.update(m_arrays)
    return meta, arrays


def _decode(meta: dict, z, prefix: str) -> dict:
    out = {k: v for k, v in meta.items() if k != "members"}
    for k in ALL_ARRAYS:
        key = f"{prefix}/{k}"
        if key in z.files:
            out[k] = z[key] if k in RAW_ARRAYS else z[key].tolist()
    if "members" in meta:
        out["members"] = [_decode(m, z, f"{prefix}/m{i}") for i, m in enumerate(meta["members"])]
    return out


def _model(task: dict) -> LogLinearModel:
    return LogLinearModel(
        features=tuple(task["features"]),
        fill_values=tuple(task["fill_values"]),
        means=tuple(task["means"]),
        scales=tuple(task["scales"]),
        coefficients=tuple(task["coefficients"]),
        intercept=float(task["intercept"]),
        residual_quantiles={k: tuple(v) for k, v in task["residual_quantiles"].items()},
        metadata=task.get("metadata", {}),
    )


def loglinear_task(model: LogLinearModel, **info) -> dict:
    quantiles = {k: list(v) for k, v in model.residual_quantiles.items()}
    return {"kind": "loglinear", "features": list(model.features), "fill_values": model.fill_values,
            "means": model.means, "scales": model.scales, "coefficients": model.coefficients,
            "intercept": model.intercept, "residual_quantiles": quantiles, "metadata": model.metadata,
            **info}  # fmt: skip


def linear_task(
    features: str | list[str] | tuple[str, ...],
    intercept: float,
    coefficients: float | list[float] | tuple[float, ...],
    **info,
) -> dict:
    feats = [features] if isinstance(features, str) else list(features)
    coefs = (
        [float(coefficients)] if isinstance(coefficients, int | float) else [float(c) for c in coefficients]
    )
    if len(feats) != len(coefs):
        raise ValueError(f"özellik sayısı ({len(feats)}) katsayı sayısına ({len(coefs)}) eşit olmalı")
    return {
        "kind": "linear",
        "features": feats,
        "coefficients": coefs,
        "intercept": float(intercept),
        **info,
    }


def write_checkpoint(path: Path, tasks: dict[str, dict], config: dict) -> None:
    arrays, meta = {}, {}
    for name, task in tasks.items():
        meta[name], own = _encode(task, name)
        arrays.update(own)
    v2 = any(k in task for task in tasks.values() for k in V2_KEYS) or any(
        task.get("kind") in V2_KINDS for task in tasks.values()
    )
    raw = json.dumps({"format": FORMAT_V2 if v2 else FORMAT, **config, "tasks": meta}, ensure_ascii=False)
    buf = io.BytesIO()
    np.savez_compressed(buf, config=np.frombuffer(raw.encode("utf-8"), dtype=np.uint8), **arrays)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())


def read_checkpoint(path: Path) -> tuple[dict, dict[str, dict]]:
    with np.load(Path(path), allow_pickle=False) as z:
        config = json.loads(bytes(z["config"]).decode("utf-8"))
        if config.get("format") not in READABLE:
            raise ValueError(
                f"{path}: beklenen biçim {' ya da '.join(READABLE)}, bulunan {config.get('format')}"
            )
        tasks = {name: _decode(meta, z, name) for name, meta in config.pop("tasks").items()}
    return config, tasks


def _target_forward(y: np.ndarray, target: str) -> tuple[np.ndarray, dict]:
    """Hedefi öğrenme ölçeğine çevirir: log ya da ölçeklenmiş ham değer (alpha hedefin biriminden
    bağımsız olsun)."""
    if not np.isfinite(y).all():
        raise ValueError("hedefte boş ya da sonsuz değer var")
    if target not in TARGETS:
        raise ValueError(f"target {target!r}; seçenekler: {', '.join(TARGETS)}")
    positive = bool((y > 0).all())
    if target == "log" and not positive:
        raise ValueError("target='log' için hedef pozitif olmalı")
    if target == "log" or (target == "auto" and positive):
        return y, {"transform": "log"}
    mean, scale = float(y.mean()), float(y.std()) or 1.0
    return (y - mean) / scale, {"transform": "standard", "mean": mean, "scale": scale}


def _target_inverse(z: np.ndarray, target: dict | None) -> np.ndarray:
    if not target or target["transform"] == "log":
        return np.exp(z)
    return target["mean"] + target["scale"] * z


# --- üyeler ve görev ---------------------------------------------------------------------------------------


class _Member:
    """Tek tahminci: log-doğrusal (tarif adımlarıyla) ya da orman. center: öğrenme ölçeğinde tahmin."""

    def __init__(self, kind: str, model, recipe: FeatureRecipe | None = None):
        self.kind, self.model, self.recipe = kind, model, recipe

    def center(self, table: pd.DataFrame) -> np.ndarray:
        if self.kind == "forest":
            return self.model.predict(table.to_numpy(dtype=float))
        return self.model.predict_log(self.recipe.apply(table) if self.recipe else table)

    def stored(self) -> dict:
        if self.kind == "forest":
            return {"kind": "forest", **self.model.arrays()}
        extra = {"feature_recipe": self.recipe.to_dict()} if self.recipe else {}
        return loglinear_task(self.model, **extra)

    @classmethod
    def from_stored(cls, t: dict) -> "_Member":
        if t["kind"] == "forest":
            return cls("forest", Forest.from_arrays(t))
        recipe = FeatureRecipe.from_dict(t["feature_recipe"]) if "feature_recipe" in t else None
        return cls("loglinear", _model(t), recipe)


class _Task:
    """Tahmin için hazır görev: üyeler (ortalamaları merkez), kodlayıcı, hedef dönüşümü, aralık artıkları.
    "linear" türü (miktar görevleri) ayrı: doğrusal, aralık yok."""

    def __init__(self, kind: str, members: list[_Member], encoder=None, target=None, quantiles=None,
                 raw: dict | None = None, metadata: dict | None = None):  # fmt: skip
        self.kind, self.members, self.encoder, self.target = kind, members, encoder, target
        self.quantiles, self.raw, self.metadata = quantiles or {}, raw, metadata or {}

    @classmethod
    def from_stored(cls, t: dict) -> "_Task":
        if t["kind"] == "linear":
            return cls("linear", [], raw=t)
        encoder = TableEncoder.from_dict(t["encoder"]) if "encoder" in t else None
        if t["kind"] == "loglinear":
            member = _Member.from_stored(t)
            return cls("loglinear", [member], encoder, t.get("target_transform"),
                       member.model.residual_quantiles, metadata=t.get("metadata"))  # fmt: skip
        members = (
            [_Member.from_stored(m) for m in t["members"]] if "members" in t else [_Member.from_stored(t)]
        )
        quantiles = {k: tuple(v) for k, v in t["residual_quantiles"].items()}
        return cls(
            t["kind"], members, encoder, t.get("target_transform"), quantiles, metadata=t.get("metadata")
        )

    def stored(self, **info) -> dict:
        common = {"encoder": self.encoder.to_dict(), "target_transform": self.target}
        if self.kind == "loglinear":
            return {**self.members[0].stored(), **common, **info}
        quantiles = {k: list(v) for k, v in self.quantiles.items()}
        base = {"kind": self.kind, **common, "residual_quantiles": quantiles, "metadata": self.metadata}
        if self.kind == "forest":
            return {**self.members[0].stored(), **base, **info}
        return {**base, "members": [m.stored() for m in self.members], **info}

    def center(self, x) -> np.ndarray:
        """Öğrenme ölçeğinde merkez (log ya da ölçeklenmiş ham); toplulukta üyelerin ortalaması."""
        table = self.encoder.transform(x) if self.encoder else pd.DataFrame(x)
        return np.mean([m.center(table) for m in self.members], axis=0)


# --- tarif seçimi ------------------------------------------------------------------------------------------


def _linear_candidates(encoder: TableEncoder, encoded: pd.DataFrame, alphas) -> list[tuple]:
    """(ad, log sütunları, etkileşim, alpha) adayları; sadeden karmaşığa."""
    logs = FeatureRecipe.log_candidates(encoder, encoded)
    shapes = [("ham", (), False)] + ([("log", logs, False)] if logs else [])
    if 2 <= encoded.shape[1] <= MAX_INTERACTION_BASE:
        shapes += [("ham+etkileşim", (), True)] + ([("log+etkileşim", logs, True)] if logs else [])
    return [(name, cols, inter, a) for name, cols, inter in shapes for a in alphas]


def _oof(splits, encoded, learn, make) -> tuple[np.ndarray, bool]:
    """Bütün iç katlarda (öğrenme ölçeğinde) kat dışı tahmin; Lasso yakınsadı mı."""
    oof = np.empty(len(learn))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for train, test in splits:
            oof[test] = make(encoded.iloc[train], learn[train])(encoded.iloc[test])
    return oof, not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def _linear_maker(cols, inter, alpha):
    def make(enc_train, learn_train):
        recipe = FeatureRecipe.fit(enc_train, cols, inter)
        pipe = lasso_pipeline(alpha).fit(recipe.apply(enc_train), learn_train)
        return lambda enc_test: pipe.predict(recipe.apply(enc_test))

    return make


def _forest_maker(params, n_trees):
    def make(enc_train, learn_train):
        forest = Forest.fit(enc_train.to_numpy(dtype=float), learn_train, n_estimators=n_trees, **params)
        return lambda enc_test: forest.predict(enc_test.to_numpy(dtype=float))

    return make


def _quantiles(residual: np.ndarray) -> dict[str, tuple[float, float]]:
    out = {}
    for level in LEVELS:
        low, high = np.quantile(residual, [(1 - level) / 2, (1 + level) / 2])
        out[str(level)] = (float(low), float(high))
    return out


class EsticreteRegressor:
    """Hazır tablo modelleriyle aynı arayüz: kurucu bir .ckpt alır, `fit` / `predict` sklearn düzeninde."""

    def __init__(self, model_path: str | Path | None = None, alpha: float | None = None, n_trees: int = 200,
                 inner_repeats: int = INNER_REPEATS, rule: str = "min"):  # fmt: skip
        if rule not in RULES:
            raise ValueError(f"rule {rule!r}; seçenekler: {', '.join(RULES)}")
        self.inner_repeats, self.rule = inner_repeats, rule
        self.model_path = Path(model_path) if model_path else None
        self.config, self.tasks = read_checkpoint(self.model_path) if self.model_path else ({}, {})
        self.alpha_given = alpha is not None
        self.alpha = alpha if alpha is not None else self.config.get("recipe", {}).get("alpha", 0.01)
        self.n_trees = n_trees
        self.fitted_: _Task | None = None
        self.selection_: list[dict] = []

    @classmethod
    def from_pretrained(cls, model_path: str | Path) -> "EsticreteRegressor":
        return cls(model_path)

    @property
    def task_names(self) -> list[str]:
        return list(self.tasks)

    # --- öğrenme (hazır modellerdeki fit tabloyu bağlam olarak alır; burada tarif yeniden öğrenilir) ---

    def fit(
        self, x: pd.DataFrame, y, groups=None, target: str = "auto", recipe: str = "auto"
    ) -> "EsticreteRegressor":
        """Herhangi bir tablo (sayı, metin / kategori, boş hücre). groups verilirse iç doğrulama ve aralık
        artıkları gruplu katlardan (ör. il); verilmezse satır başına grup. target: "auto" (pozitifse log),
        "log", "raw". recipe: "auto" bütün adaylar (doğrusal: sayı sütunlarının logu, ikili etkileşimler,
        alpha; Random Forest; en iyi doğrusal + en iyi orman topluluğu) arasından gruplu iç doğrulamayla
        seçer (`selection_`); "linear" yalnız doğrusal adaylar; "lasso" kodlanmış tabloda sabit Lasso.
        Seçim: iç doğrulama `inner_repeats` kez farklı karıştırmayla tekrarlanır. rule "min" (varsayılan)
        en düşük ortalama MAE'yi; "1se" en düşüğe bir standart hata (kat MAE'lerinden) yakın adayların en
        sadesini alır (sıra: doğrusal adaylar sadeden karmaşığa, sonra orman, en son topluluk)."""
        from esticrete_ai.validation import grouped_splits  # servis yolunda yüklenmesin

        if recipe not in RECIPES:
            raise ValueError(f"recipe {recipe!r}; seçenekler: {', '.join(RECIPES)}")
        x = pd.DataFrame(x).reset_index(drop=True)
        x.columns = [str(c) for c in x.columns]
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(x):
            raise ValueError(f"satır sayısı farklı: tablo {len(x)}, hedef {len(y)}")
        z, target_info = _target_forward(y, target)
        log_target = target_info["transform"] == "log"
        learn = np.log(z) if log_target else z
        encoder = TableEncoder.fit(x)
        encoded = encoder.transform(x)
        groups = np.arange(len(x)) if groups is None else np.asarray(groups)
        table = describe(encoder)

        self.selection_ = []
        if recipe == "lasso" or len(np.unique(groups)) < 2:
            return self._finish_linear(encoded, z, groups, ("ham", (), False, self.alpha), encoder,
                                       target_info, table, log_target)  # fmt: skip

        n_splits = min(INNER_SPLITS, len(np.unique(groups)))
        split_sets = [list(grouped_splits(groups, n_splits=n_splits, repeats=1, seed=r))
                      for r in range(self.inner_repeats)]  # fmt: skip

        def summarize(entry: dict, oofs: np.ndarray) -> dict:
            """Tekrarların ortalama MAE'si ve kat MAE'lerinden standart hata."""
            preds = _target_inverse(oofs, target_info)
            pairs = zip(preds, split_sets, strict=True)
            folds = [
                float(np.abs(pred[test] - y[test]).mean()) for pred, splits in pairs for _, test in splits
            ]
            se = float(np.std(folds, ddof=1) / np.sqrt(len(folds))) if len(folds) > 1 else 0.0
            mae = float(np.mean([np.abs(pred - y).mean() for pred in preds]))
            return {**entry, "mae": mae, "se": se, "_oofs": oofs}

        def evaluate(entry: dict, make) -> dict:
            runs = [_oof(splits, encoded, learn, make) for splits in split_sets]
            return summarize({**entry, "yakinsadi": all(c for _, c in runs)}, np.array([o for o, _ in runs]))

        alphas = (self.alpha,) if self.alpha_given else ALPHAS
        entries = [evaluate({"tarif": c[0], "alpha": c[3], "_cand": c}, _linear_maker(*c[1:]))
                   for c in _linear_candidates(encoder, encoded, alphas)]  # fmt: skip
        if recipe == "auto":
            forests = [evaluate({"tarif": "orman", **p, "_params": p}, _forest_maker(p, self.n_trees))
                       for p in FOREST_GRID]  # fmt: skip
            best_lin = min(entries, key=lambda e: e["mae"])
            best_for = min(forests, key=lambda e: e["mae"])
            ensemble = summarize({"tarif": "topluluk", "yakinsadi": True, "_members": (best_lin, best_for)},
                                 (best_lin["_oofs"] + best_for["_oofs"]) / 2)  # fmt: skip
            entries += [*forests, ensemble]
        best = min(entries, key=lambda e: e["mae"])
        limit = best["mae"] + (best["se"] if self.rule == "1se" else 0.0)
        chosen = next(e for e in entries if e["mae"] <= limit)  # liste sadeden karmaşığa
        self.selection_ = [{k: v for k, v in e.items() if not k.startswith("_")} | {"secildi": e is chosen}
                           for e in entries]  # fmt: skip

        if chosen["tarif"] not in ("orman", "topluluk"):
            return self._finish_linear(
                encoded, z, groups, chosen["_cand"], encoder, target_info, table, log_target
            )
        residual = (learn - chosen["_oofs"]).ravel()  # bütün tekrarların kat dışı artıkları
        meta = {"recipe": "esticrete-genel", "table": table, "selection": self.selection_, "rule": self.rule,
                "inner_repeats": self.inner_repeats}  # fmt: skip
        if chosen["tarif"] == "orman":
            params = chosen["_params"]
            forest = Forest.fit(encoded.to_numpy(dtype=float), learn, n_estimators=self.n_trees, **params)
            members, meta["chosen"] = [_Member("forest", forest)], "orman"
            meta["forest"] = {"n_estimators": self.n_trees, **params}
        else:
            lin_entry, for_entry = chosen["_members"]
            name, cols, inter, alpha = lin_entry["_cand"]
            params = for_entry["_params"]
            forest = Forest.fit(encoded.to_numpy(dtype=float), learn, n_estimators=self.n_trees, **params)
            features = FeatureRecipe.fit(encoded, cols, inter)
            lin = LogLinearModel.fit(features.apply(encoded), z, groups, alpha, log_target=log_target)
            members = [_Member("loglinear", lin, features), _Member("forest", forest)]
            meta["chosen"] = f"topluluk ({name}, alpha {alpha} + orman)"
            meta["forest"] = {"n_estimators": self.n_trees, **params}
        kind = "forest" if chosen["tarif"] == "orman" else "ensemble"
        self.fitted_ = _Task(kind, members, encoder, target_info, _quantiles(residual), metadata=meta)
        return self

    def _finish_linear(self, encoded, z, groups, cand, encoder, target_info, table, log_target):
        name, cols, inter, alpha = cand
        features = FeatureRecipe.fit(encoded, cols, inter)
        model = LogLinearModel.fit(
            features.apply(encoded), z, groups, alpha,
            metadata={"recipe": "esticrete-loglinear", "table": table, "chosen": name,
                      "selection": self.selection_, "rule": self.rule, "inner_repeats": self.inner_repeats},
            log_target=log_target,
        )  # fmt: skip
        member = _Member("loglinear", model, features)
        self.fitted_ = _Task("loglinear", [member], encoder, target_info, model.residual_quantiles,
                             metadata=model.metadata)  # fmt: skip
        return self

    def _pick(self, task: str | None) -> _Task:
        if task is None:
            if self.fitted_ is None:
                raise ValueError("önce fit çağrılmalı ya da task verilmeli: " + ", ".join(self.task_names))
            return self.fitted_
        if task not in self.tasks:
            raise KeyError(f"bilinmeyen görev {task!r}; dosyadakiler: {', '.join(self.task_names)}")
        return _Task.from_stored(self.tasks[task])

    # --- tahmin ---------------------------------------------------------------------------------------------

    def predict(self, x: pd.DataFrame, task: str | None = None) -> np.ndarray:
        t = self._pick(task)
        if t.kind == "linear":
            frame = pd.DataFrame(x)
            out = np.full(len(frame), float(t.raw["intercept"]), dtype=float)
            for feature, coef in zip(t.raw["features"], t.raw["coefficients"], strict=True):
                out = out + float(coef) * frame[feature].to_numpy(float)
            return out
        return _target_inverse(t.center(x), t.target)

    def predict_interval(self, x: pd.DataFrame, task: str | None = None, level: float = 0.8) -> np.ndarray:
        """(n, 3) dizi: alt, merkez, üst."""
        t = self._pick(task)
        if t.kind == "linear":
            raise ValueError(f"{task}: aralık yalnız log-doğrusal, orman ve topluluk görevlerinde var")
        center = t.center(x)
        low, high = t.quantiles[str(level)]
        return np.column_stack([_target_inverse(center + q, t.target) for q in (low, 0.0, high)])

    def save_pretrained(self, path: str | Path, task: str = "ozel", info: dict | None = None) -> Path:
        """Dosyadaki görevlere `fit` ile öğrenilen görevi ekleyip yeni .ckpt yazar."""
        if self.fitted_ is None:
            raise ValueError("kaydedilecek öğrenilmiş görev yok: önce fit")
        tasks = {**self.tasks, task: self.fitted_.stored(**(info or {}))}
        config = {k: v for k, v in self.config.items() if k != "format"} or {"name": "esticrete-regressor"}
        write_checkpoint(Path(path), tasks, config)
        return Path(path)


def train_loglinear(x, y, groups, alpha: float, metadata: dict | None = None, cls=LogLinearModel):
    """Ürün modelleri bu yoldan eğitilir: ortak regresör, sabit tarif (kodlanmış tabloda Lasso, verilen alpha,
    log hedef, il gruplu aralık). Dönen model ürünün JSON biçimindedir (`cls`: `LogLinearModel` ya da alt
    sınıfı); metadata `LogLinearModel.fit` ile aynı kurulur, seçim kaydı JSON'a girmez."""
    reg = EsticreteRegressor(alpha=alpha).fit(x, y, groups=groups, target="log", recipe="lasso")
    m = reg.fitted_.members[0].model
    meta = {"alpha": alpha, "n_train": int(len(x)), **(metadata or {})}
    return cls(
        m.features, m.fill_values, m.means, m.scales, m.coefficients, m.intercept, m.residual_quantiles, meta
    )


class TaskModel:
    """Ürün için tek görev (log hedef): `.ckpt` görevinden tahmin, `LogLinearModel`'in tahmin arayüzüyle
    (`predict_log`, `predict_rounded`, `residual_quantiles`, `effects`, `metadata`). Tür: loglinear, forest
    (Random Forest) ya da ensemble (Lasso + Random Forest)."""

    def __init__(self, task: _Task):
        if task.kind == "linear" or (task.target or {}).get("transform", "log") != "log":
            raise ValueError("TaskModel yalnız log hedefli görevler için")
        self.task = task

    @property
    def kind(self) -> str:
        return self.task.kind

    @property
    def metadata(self) -> dict:
        return self.task.metadata

    @property
    def residual_quantiles(self) -> dict:
        return self.task.quantiles

    def predict_log(self, x: pd.DataFrame) -> np.ndarray:
        return self.task.center(x)

    def predict_rounded(self, x: pd.DataFrame) -> list[tuple[int, tuple[int, int], tuple[int, int]]]:
        return rounded_rows(self.predict_log(x), self.residual_quantiles)

    def effects(self) -> dict[str, float]:
        """Log-doğrusal görevde ölçekli katsayılar; orman ve toplulukta boş (tek katsayı yok)."""
        return self.task.members[0].model.effects() if self.kind == "loglinear" else {}

    def stored(self, **info) -> dict:
        return self.task.stored(**info)

    @classmethod
    def from_stored(cls, stored: dict) -> "TaskModel":
        return cls(_Task.from_stored(stored))


def train_task(x, y, groups, alpha: float, recipe: str, n_trees: int = 200) -> TaskModel:
    """Ürün görevi ortak regresörden: recipe "lasso" sabit tarif (verilen alpha; `train_loglinear` ile aynı
    sayılar), "auto" bütün adaylar arasından seçim (3 tekrar, rule "min"). Log hedef, il gruplu aralık."""
    reg = EsticreteRegressor(alpha=alpha if recipe == "lasso" else None, n_trees=n_trees)
    task = reg.fit(x, y, groups=groups, target="log", recipe=recipe).fitted_
    task.metadata = {**task.metadata, "n_train": int(len(x))}
    return TaskModel(task)
