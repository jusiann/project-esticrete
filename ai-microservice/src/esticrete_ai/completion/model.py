"""Tamamlama modeli: her alan için iki model (log hedef), ortak regresörden (`regressor.train_task`).

Kullanıcı kapalı alan dışında bir alan daha yazdıysa tam model, yalnız kapalı alanı yazdıysa alan + bölge.
completion_v4: bütün hücreler Lasso; tarif `tasks.py`'de (sabit Lasso ya da seçimli Lasso: ham ya da ikili
çarpım, alpha, il gruplu iç doğrulamayla). Orman ve topluluk üründe yok. Dört alanın (kat, daire, arsa,
blok) sekiz modeli tek JSON dosyasında (`completion_v4.json`; her hücre genişletilmiş log-doğrusal model:
katsayılar, kodlayıcı, özellik tarifi, hedef dönüşümü; floatlar tam hassasiyetle). Tarifsiz completion_v2
JSON dosyası da okunur. Servis modeli ürün paketinden okur (`products.load_completion` → `from_tasks`).
Her tahmin yalnız kullanıcının yazdığı alanları kullanır; tahminler birbirine girdi olmaz.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from esticrete_ai.completion.features import GROUP, TARGETS, build_features, labelled, others
from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.regressor import TaskModel, train_task
from esticrete_ai.tasks import completion_task

KINDS = ("full", "area_only")
SCENARIO = {"full": "yazılan alanlarla", "area_only": "yalnız kapalı alan ve bölge"}
ESTIMATOR = {"loglinear": "Lasso", "forest": "Random Forest", "ensemble": "Lasso + Random Forest topluluğu"}


def method_text(model, kind: str) -> str:
    """API'deki `method` metni: model türü ve senaryo, ör. "Random Forest (yalnız kapalı alan ve bölge)"."""
    return f"{ESTIMATOR[getattr(model, 'kind', 'loglinear')]} ({SCENARIO[kind]})"


@dataclass(frozen=True)
class FieldEstimate:
    value: int
    interval_50: tuple[int, int]
    interval_80: tuple[int, int]
    method: str
    capped: bool = False


def has_other_inputs(projects: pd.DataFrame, target: str) -> np.ndarray:
    """Satırda hedef dışındaki üç alandan en az biri yazılmış mı."""
    values = projects.reindex(columns=others(target)).astype(float)
    return (values > 0).any(axis=1).to_numpy()


def cap_floors(estimate: FieldEstimate, max_floors: int | None) -> FieldEstimate:
    """İmarın izin verdiği en çok kat: tahmin ve aralık bu sınırı aşmaz."""
    if not max_floors or estimate.value <= max_floors and estimate.interval_80[1] <= max_floors:
        return estimate

    def low_high(pair):
        return min(pair[0], max_floors), min(pair[1], max_floors)

    method = estimate.method + ", imar sınırına indirildi"
    value, i50, i80 = (
        min(estimate.value, max_floors),
        low_high(estimate.interval_50),
        low_high(estimate.interval_80),
    )
    return FieldEstimate(value, i50, i80, method, capped=estimate.value > max_floors)


def completion_method(model: "CompletionModel") -> str:
    """Modelin bütününün kısa tanımı (API `/v1/completion/model`)."""
    kinds = {getattr(m, "kind", "loglinear") for pair in model.models.values() for m in pair.values()}
    if kinds == {"loglinear"} and model.version == "completion_v2":
        return f"Alan başına iki Lasso (alpha={model.metadata.get('alpha')}), hedef log(alan)"
    if kinds == {"loglinear"}:
        return ("Alan başına iki Lasso, hedef log(alan); hücre başına sabit tarif (alpha 0,01) ya da il "
                "gruplu iç doğrulamayla seçilen tarif")  # fmt: skip
    return ("Alan başına iki model, hedef log(alan); hücre başına Lasso, Random Forest ya da ikisinin "
            "topluluğu (il gruplu iç doğrulamayla seçildi)")  # fmt: skip


class CompletionModel:
    def __init__(self, models: dict[str, dict[str, TaskModel | LogLinearModel]], metadata: dict):
        self.models = models
        self.metadata = metadata

    @property
    def version(self) -> str:
        return self.metadata.get("version", "bilinmiyor")

    def predict_frame(self, target: str, projects: pd.DataFrame) -> list[FieldEstimate]:
        """Tablodaki her proje için tahmin; satır başına tam ya da yalnız-alan modeli seçilir."""
        full = has_other_inputs(projects, target)
        out: list = [None] * len(projects)
        for kind, mask in (("full", full), ("area_only", ~full)):
            if mask.any():
                x = build_features(projects[mask], target, area_only=kind == "area_only")
                model = self.models[target][kind]
                for i, row in zip(np.flatnonzero(mask), model.predict_rounded(x), strict=True):
                    out[i] = FieldEstimate(*row, method_text(model, kind))
        return out

    def complete(self, project: dict, max_floors: int | None = None) -> dict[str, FieldEstimate]:
        """Boş alanların tahmini. project: gross_area_m2, region ve yazılan alanlar (floor_count, unit_count,
        land_area_m2, block_count; boş = None). max_floors verilirse kat tahmini imar sınırını aşmaz."""
        row = {"gross_area_m2": project["gross_area_m2"], "region": project["region"]}
        row.update({t: np.nan if project.get(t) is None else project[t] for t in TARGETS})
        frame = pd.DataFrame([row])
        out = {t: self.predict_frame(t, frame)[0] for t in TARGETS if project.get(t) is None}
        if "floor_count" in out:
            out["floor_count"] = cap_floors(out["floor_count"], max_floors)
        return out

    def to_dict(self) -> dict:
        """JSON gövdesi: her hücre `TaskModel.stored()` (genişletilmiş log-doğrusal model); v2 biçiminin
        (`metadata`, `targets`) üstüne kurulu."""
        targets = {t: {k: m.stored() for k, m in pair.items()} for t, pair in self.models.items()}
        return {"metadata": self.metadata, "targets": targets}

    def save(self, path: Path) -> None:
        """Sekiz hücre tek JSON dosyasında; float'lar `repr` ile yazılır, geri okununca bit bit aynı."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CompletionModel":
        """completion_v4 JSON (hücrede `kind` ve kodlayıcı var) ya da tarifsiz completion_v2 JSON."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        models = {t: {k: _load_cell(m) for k, m in pair.items()} for t, pair in raw["targets"].items()}
        return cls(models, raw["metadata"])

    @classmethod
    def from_tasks(cls, tasks: dict[str, dict], metadata: dict) -> "CompletionModel":
        """Ürün paketinin tamamlama görevlerinden (`tamamlama_<alan>_<senaryo>`)."""
        models = {
            t: {k: TaskModel.from_stored(tasks[completion_task(t, k).name]) for k in KINDS} for t in TARGETS
        }
        return cls(models, metadata)


def _load_cell(raw: dict) -> TaskModel | LogLinearModel:
    return TaskModel.from_stored(raw) if "encoder" in raw else LogLinearModel.from_dict(raw)


def train_target(projects: pd.DataFrame, target: str, alpha: float = 0.01) -> dict[str, TaskModel]:
    """Bir alanın iki modeli, ortak regresörden; tarif `tasks.py`'de (sabit Lasso ya da seçimli Lasso).
    Aralıklar il gruplu katlardaki artıklardan (her model kendi senaryosunda)."""
    known = labelled(projects, target)
    y, groups = known[target], known[GROUP]
    return {kind: train_task(build_features(known, target, kind == "area_only"), y, groups, alpha,
                             completion_task(target, kind).recipe)
            for kind in KINDS}  # fmt: skip


def train_completion_model(
    projects: pd.DataFrame,
    alpha: float = 0.01,
    metadata: dict | None = None,
    targets: tuple[str, ...] = TARGETS,
) -> CompletionModel:
    """targets: eğitilecek alanlar (bant doğrulaması yalnız kat ve daireyi doldurur)."""
    models = {t: train_target(projects, t, alpha) for t in targets}
    return CompletionModel(models, {"alpha": alpha, **(metadata or {})})
