"""Ürün paketi: servisin okuduğu tek model dosyası (`models/engine/esticrete-regressor-v1-<tarih>.ckpt`).

Kural: her ürün modeli `models/<sürüm>.json` + kart (`.md`); `.ckpt` yalnız dağıtım paketidir. `pack` dört
JSON'u tek `.ckpt`'de toplar (görev adları ve sırası `tasks.py`); servis süre,
bant ve tamamlamayı yalnız bu paketten yükler. Miktar (`quantity_v3`) pakette görev olarak durur, ama maliyet
motoruna katalog formülüyle girer (`data/inputs/katalog/kalem_parametre.csv`), servis onu modelden okumaz.
"""

import json
from datetime import date
from pathlib import Path

from esticrete_ai.completion.features import TARGETS
from esticrete_ai.completion.model import KINDS, CompletionModel
from esticrete_ai.duration.model import DurationModel
from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.regressor import _model, linear_task, loglinear_task, read_checkpoint, write_checkpoint
from esticrete_ai.tasks import (
    CKPT_NAME,
    COMPLETION,
    COST_BAND,
    DURATION,
    ENGINE_DIR,
    QUANTITY,
    TASKS,
    completion_task,
)

RECIPE = {
    "alpha": 0.01,
    "target": "log",
    "impute": "eğitim medyanı",
    "scale": "standart",
    "estimator": "Lasso (L1)",
    "interval": "gruplu katların artık kantilleri (%50, %80)",
    "completion": f"{COMPLETION.version}: hücre başına Lasso (sabit ya da seçimli tarif), görev kaydında",
}


def latest(models_dir: Path) -> Path | None:
    """En yeni paket (ad tarih taşır: `<ad>-YYYYMMDD.ckpt`)."""
    found = sorted((Path(models_dir) / ENGINE_DIR).glob(f"{CKPT_NAME}-*.ckpt"))
    return found[-1] if found else None


def pack(models_dir: Path, day: date | None = None) -> Path:
    """Eğitilmiş ürün model dosyalarını tek pakete yazar; bulunmayan modelin görevleri atlanır (testler).
    Tamamlamanın genel metadata'sı (sürüm, eğitim tarihi, skorlar) config'te `models` altında."""
    models_dir, day = Path(models_dir), day or date.today()
    files = {m: models_dir / m.file for m in (DURATION, COST_BAND, COMPLETION, QUANTITY)}
    duration = LogLinearModel.load(files[DURATION]) if files[DURATION].exists() else None
    band = LogLinearModel.load(files[COST_BAND]) if files[COST_BAND].exists() else None
    completion = CompletionModel.load(files[COMPLETION]) if files[COMPLETION].exists() else None
    quantity = (
        json.loads(files[QUANTITY].read_text(encoding="utf-8"))["targets"]
        if files[QUANTITY].exists()
        else None
    )
    tasks, models = {}, {}
    for task in TASKS:  # görev adları, sırası ve açıklamaları tasks.py'den
        if task.model == DURATION and duration:
            tasks[task.name] = loglinear_task(duration, **task.ckpt_info)
        elif task.model == COST_BAND and band:
            tasks[task.name] = loglinear_task(band, **task.ckpt_info)
        elif task.model == COMPLETION and completion:
            tasks[task.name] = completion.models[task.field][task.variant].stored(**task.ckpt_info)
            models[COMPLETION.version] = completion.metadata
        elif task.model == QUANTITY and quantity:
            t = quantity[task.target]
            if "perde_slope" in t:
                tasks[task.name] = linear_task(
                    ["kat", "perde_yuzey"],
                    t["intercept"],
                    [t["slope"], t["perde_slope"]],
                    **task.ckpt_info,
                )
            else:
                tasks[task.name] = linear_task("kat", t["intercept"], t["slope"], **task.ckpt_info)
    path = models_dir / ENGINE_DIR / f"{CKPT_NAME}-{day.strftime('%Y%m%d')}.ckpt"
    config = {
        "name": CKPT_NAME,
        "created": day.isoformat(),
        "recipe": RECIPE,
        "validation": "il gruplu 5 kat × 3 tekrar (test illeri eğitimde yok)",
        "models": models,
    }
    write_checkpoint(path, tasks, config)
    return path


def load_loglinear(path: Path, task: str, cls=LogLinearModel):
    """Paketteki log-doğrusal görev (süre, bant) ürünün sınıfıyla; görev yoksa None."""
    _, tasks = read_checkpoint(path)
    if task not in tasks:
        return None
    m = _model(tasks[task])
    fields = (m.features, m.fill_values, m.means, m.scales, m.coefficients, m.intercept, m.residual_quantiles)
    return cls(*fields, m.metadata)


def load_duration(path: Path) -> DurationModel | None:
    return load_loglinear(path, "sure", DurationModel)


def load_band(path: Path) -> LogLinearModel | None:
    return load_loglinear(path, "bant")


def load_completion(path: Path) -> CompletionModel | None:
    config, tasks = read_checkpoint(path)
    if not any(name.startswith("tamamlama_") for name in tasks):
        return None
    source = tasks[completion_task(TARGETS[0], KINDS[0]).name].get("source")
    return CompletionModel.from_tasks(tasks, config.get("models", {}).get(source, {}))
