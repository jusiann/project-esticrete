"""Eşitlik denetimi: kod toparlanırken ürün modellerinin ve deney tablolarının sayıları değişmedi mi.

    uv run python training/esitlik_denetimi.py al <ad>                 # şimdiki durumun anlık görüntüsü
    uv run python training/esitlik_denetimi.py karsilastir <a> [<b>]   # iki görüntü (b yoksa şimdiki durum)
    uv run python training/esitlik_denetimi.py ckpt                    # en yeni .ckpt'nin tahminleri JSON'larla aynı mı

Görüntüler data/outputs/esitlik/<ad>/ altına yazılır (repo dışı): ürün model dosyaları (JSON, kart), en yeni .ckpt,
girdi tablolarının SHA-256 özeti, API sözleşmesi (openapi.json, koddan) ve deney tabloları. Karşılaştırma tolerans tanımaz: sayılar `==` ile aynı olmalı;
yalnız eğitim tarihi (`trained_on`, `created`, kartlardaki "Eğitim tarihi" satırı) yok sayılır. Fark varsa çıkış kodu 1.
"""

import difflib
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from esticrete_ai.regressor import read_checkpoint
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import PRODUCT_MODELS

PRODUCT = tuple(m.version for m in PRODUCT_MODELS)  # sürüm adları tasks.py'den (dosya .json ya da .ckpt)
DATE_KEYS = {"trained_on", "created"}
DATE_LINE = "Eğitim tarihi"
REPORTS = (
    "16-model-kiyas-sure.txt",
    "16-model-kiyas-bant.txt",
    "16-model-kiyas-tamamlama.txt",
    "16-model-kiyas-miktar.txt",
    "kendi-model-deneyleri/kayip-sure.md",
    "kendi-model-deneyleri/kayip-bant.md",
    "kendi-model-deneyleri/kayip-tamamlama.md",
    "kendi-model-deneyleri/ayarli-sure.md",
    "kendi-model-deneyleri/ayarli-bant.md",
    "kendi-model-deneyleri/ayarli-tamamlama.md",
    "kendi-model-deneyleri/sentetik-sure.md",
    "kendi-model-deneyleri/sentetik-bant.md",
    "kendi-model-deneyleri/sentetik-tamamlama.md",
    "hazir-model-kiyasi/ozet.md",
    "doldurma-deneyi/ozet.md",
)


def root() -> Path:
    return get_settings().outputs_dir / "esitlik"


def inputs() -> dict[str, Path]:
    s = get_settings()
    return {"yapiradar_projeler.csv": s.projects_csv, "sentetik_beton_demir.csv": s.synthetic_csv}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def latest_ckpt(models_dir: Path) -> Path | None:
    from esticrete_ai.products import latest  # servisin okuduğu paket

    return latest(models_dir)


# --- Anlık görüntü ---------------------------------------------------------------------------------------------


def take(name: str) -> Path:
    s = get_settings()
    out = root() / name
    if out.exists():
        shutil.rmtree(out)
    (out / "modeller").mkdir(parents=True)
    for model in PRODUCT:
        for ext in (".json", ".ckpt", ".md"):
            src = s.models_dir / f"{model}{ext}"
            if src.exists():
                shutil.copy2(src, out / "modeller" / src.name)
    ckpt = latest_ckpt(s.models_dir)
    if ckpt:
        shutil.copy2(ckpt, out / "modeller" / "esticrete-regressor.ckpt")
    hashes = {n: sha256(p) for n, p in inputs().items() if p.exists()}
    (out / "girdiler.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    from esticrete_ai.api.app import (
        app,  # sözleşme koddan üretilir (repodaki openapi.json eski kalmış olabilir)
    )

    (out / "openapi.json").write_text(
        json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for rel in REPORTS:
        src = s.reports_dir / rel
        if src.exists():
            dst = out / "raporlar" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"görüntü: {out}")
    return out


# --- Karşılaştırma ---------------------------------------------------------------------------------------------


def tree_diff(a, b, path="") -> list[str]:
    """İki JSON ağacının farkları (tarih anahtarları hariç); sayılar tolerans olmadan."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in DATE_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: yalnız {'sonrakinde' if k not in a else 'öncekinde'}")
            else:
                out += tree_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):  # orman dizileri (.ckpt'de tür korunur)
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape:
            return [f"{path}: dizi {a.dtype}{a.shape} → {b.dtype}{b.shape}"]
        return (
            [] if np.array_equal(a, b, equal_nan=a.dtype.kind == "f") else [f"{path}: dizi değerleri farklı"]
        )
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        if len(a) != len(b):
            return [f"{path}: uzunluk {len(a)} → {len(b)}"]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += tree_diff(x, y, f"{path}[{i}]")
        return out
    if a != b and not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)):
        extra = (
            f" (fark {abs(b - a):.3g})" if isinstance(a, int | float) and isinstance(b, int | float) else ""
        )
        return [f"{path}: {a!r} → {b!r}{extra}"]
    return []


# B4 (tek kıyas girişi): deney tablolarındaki betik adları beklenen yeniden adlandırmalardır; eski görüntüye
# uygulanır, tablonun geri kalanı birebir karşılaştırılır. Sıra önemli (hazir_model_kiyasi "model_kiyas" içerir).
RENAMES = (
    ("experiments/hazir_model_kiyasi.py", "experiments/kiyas.py hazir"),
    ("experiments/kendi_model_deneyleri.py", "experiments/kiyas.py kendi"),
    ("experiments/doldurma_deneyi.py", "experiments/kiyas.py doldurma"),
    ("model_kiyas", "kiyas.py urun"),
)
REPORT_DATE = re.compile(r"^Tarih \d{4}-\d{2}-\d{2}\. ")  # hazır model özetinin üretim tarihi


def normalize_report(text: str) -> str:
    for old, new in RENAMES:
        text = text.replace(old, new)
    return "\n".join(REPORT_DATE.sub("Tarih <tarih>. ", line) for line in text.splitlines())


def text_diff(a: str, b: str, drop: str | None = None) -> list[str]:
    la = [line for line in a.splitlines() if not (drop and drop in line)]
    lb = [line for line in b.splitlines() if not (drop and drop in line)]
    return [] if la == lb else list(difflib.unified_diff(la, lb, "önce", "sonra", lineterm="", n=0))[:40]


def ckpt_tree(path: Path) -> dict:
    config, tasks = read_checkpoint(path)
    return {"config": config, "tasks": tasks}


def compare(a: Path, b: Path) -> int:
    problems: dict[str, list[str]] = {}
    names = sorted({p.stem for side in (a, b) for p in (side / "modeller").glob("*")
                    if p.stem != "esticrete-regressor"})  # fmt: skip
    for model in names:
        for ext, read in ((".json", lambda p: json.loads(p.read_text("utf-8"))), (".ckpt", ckpt_tree)):
            pa, pb = a / "modeller" / f"{model}{ext}", b / "modeller" / f"{model}{ext}"
            if pa.exists() != pb.exists():
                problems[f"{model}{ext}"] = ["dosya bir tarafta yok"]
            elif pa.exists():
                d = tree_diff(read(pa), read(pb))
                if d:
                    problems[f"{model}{ext}"] = d
        ma, mb = a / "modeller" / f"{model}.md", b / "modeller" / f"{model}.md"
        if ma.exists() and mb.exists():
            d = text_diff(ma.read_text("utf-8"), mb.read_text("utf-8"), DATE_LINE)
            if d:
                problems[f"{model}.md"] = d
    ca, cb = a / "modeller" / "esticrete-regressor.ckpt", b / "modeller" / "esticrete-regressor.ckpt"
    if ca.exists() and cb.exists():
        d = tree_diff(ckpt_tree(ca), ckpt_tree(cb))
        if d:
            problems["esticrete-regressor.ckpt"] = d
    ha = json.loads((a / "girdiler.json").read_text("utf-8"))
    hb = json.loads((b / "girdiler.json").read_text("utf-8"))
    for n in sorted(set(ha) | set(hb)):
        if ha.get(n) != hb.get(n):
            problems[n] = [f"SHA-256 {ha.get(n, 'yok')[:12]} → {hb.get(n, 'yok')[:12]}"]
    oa, ob = a / "openapi.json", b / "openapi.json"
    if oa.exists() and ob.exists():
        d = text_diff(oa.read_text("utf-8"), ob.read_text("utf-8"))
        if d:
            problems["openapi.json"] = d
    elif ob.exists():
        print(f"not: {a.name} görüntüsünde openapi.json yok (B5'ten önce alınmış), sözleşme denetlenmedi")
    for rel in REPORTS:
        ra, rb = a / "raporlar" / rel, b / "raporlar" / rel
        if ra.exists() and rb.exists():
            d = text_diff(normalize_report(ra.read_text("utf-8")), normalize_report(rb.read_text("utf-8")))
            if d:
                problems[rel] = d
        elif ra.exists() != rb.exists():
            problems[rel] = ["dosya bir tarafta yok"]

    print(f"önce: {a}\nsonra: {b}")
    if not problems:
        print(
            "EŞİT: modeller, kartlar (tarih hariç), .ckpt, girdi tabloları, OpenAPI ve deney tabloları aynı"
        )
        return 0
    for name, lines in problems.items():
        print(f"\nFARK {name} ({len(lines)} satır)")
        print("\n".join(f"  {line}" for line in lines[:20]))
    return 1


# --- .ckpt tahminleri ürün JSON'larıyla aynı mı ----------------------------------------------------------------


def check_ckpt() -> int:
    import pandas as pd

    from esticrete_ai.completion.features import TARGETS, labelled
    from esticrete_ai.completion.features import build_features as completion_features
    from esticrete_ai.completion.model import CompletionModel
    from esticrete_ai.cost.band import BAND_FILE, band_features
    from esticrete_ai.data import load_features, load_projects
    from esticrete_ai.datasets import duration_cohort
    from esticrete_ai.duration.features import build_features
    from esticrete_ai.loglinear import LogLinearModel
    from esticrete_ai.regressor import EsticreteRegressor

    s = get_settings()
    path = latest_ckpt(s.models_dir)
    if path is None:
        print("ckpt yok")
        return 1
    reg = EsticreteRegressor(path)
    projects = load_projects()
    checks = []

    x = build_features(duration_cohort(projects), load_features())
    checks.append(("sure", x, LogLinearModel.load(s.duration_model)))
    table = pd.read_csv(s.projects_csv, sep=";", low_memory=False)
    table = table[table["oran"].notna() & (table["oran"] > 0)]
    xb = band_features(table.kapali_alan_m2, table.bant_kat, table.bant_daire, table.blok_sayisi.fillna(1))
    checks.append(("bant", xb, LogLinearModel.load(s.models_dir / BAND_FILE)))
    completion = CompletionModel.load(s.completion_model)
    names = {"floor_count": "kat", "unit_count": "daire", "land_area_m2": "arsa", "block_count": "blok"}
    kinds = {"full": "tam", "area_only": "yalniz_alan"}
    for t in TARGETS:
        known = labelled(projects, t)
        for kind, label in kinds.items():
            xc = completion_features(known, t, area_only=kind == "area_only")
            checks.append((f"tamamlama_{names[t]}_{label}", xc, completion.models[t][kind]))

    bad = 0
    for task, xx, model in checks:
        same = np.array_equal(reg.predict(xx, task=task), np.exp(model.predict_log(xx)))
        same &= np.array_equal(reg.predict_interval(xx, task=task)[:, [0, 2]],
                               np.exp(model.predict_log(xx)[:, None] + np.array(model.residual_quantiles["0.8"])))  # fmt: skip
        bad += not same
        print(f"{'aynı ' if same else 'FARK '} {task} ({len(xx)} satır)")
    quantity = json.loads(s.quantity_model.read_text(encoding="utf-8"))
    kat_grid = np.arange(1, 48, dtype=float)
    perde_grid = np.linspace(0.0, 0.25, len(kat_grid))
    floors = pd.DataFrame({"kat": kat_grid, "perde_yuzey": perde_grid})
    for n, t in quantity["targets"].items():
        expected = t["intercept"] + t["slope"] * kat_grid
        if "perde_slope" in t:
            expected = expected + t["perde_slope"] * perde_grid
        same = np.array_equal(reg.predict(floors, task=f"miktar_{n}"), expected)
        bad += not same
        print(f"{'aynı ' if same else 'FARK '} miktar_{n} (kat 1–47)")
    print(f"{path.name}: {'EŞİT' if not bad else f'{bad} görevde FARK'}")
    return int(bad > 0)


def main() -> int:
    command, *rest = sys.argv[1:] or ["yardim"]
    if command == "al" and len(rest) == 1:
        take(rest[0])
        return 0
    if command == "karsilastir" and len(rest) in (1, 2):
        current = rest[1] if len(rest) == 2 else None
        b = root() / current if current else take("_simdi")
        return compare(root() / rest[0], b)
    if command == "ckpt":
        return check_ckpt()
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
