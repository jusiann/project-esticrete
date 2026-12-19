"""Ürün modellerini tek .ckpt dosyasına paketler (`esticrete_ai.products.pack`): models/engine/esticrete-regressor-v1-<tarih>.ckpt
ve README'si.

uv run python training/pack_checkpoint.py
Servis süre, bant ve tamamlamayı yalnız bu paketten okur; ağırlıklar ürün model dosyalarındakilerin aynısıdır (görev listesi
`esticrete_ai.tasks`). Hazır modellerle aynı kullanım: `esticrete_ai.regressor.EsticreteRegressor`. `train_all.py` son adım
olarak bunu çalıştırır; tek başına da çalışır (önce modeller eğitilmiş olmalı).
"""

from esticrete_ai import products
from esticrete_ai.regressor import EsticreteRegressor
from esticrete_ai.settings import get_settings
from esticrete_ai.tasks import CKPT_NAME as NAME


def main() -> None:
    path = products.pack(get_settings().models_dir)
    reg = EsticreteRegressor(path)
    lines = [f"# {NAME}", "", f"Dosya: `{path.name}` ({path.stat().st_size / 1024:.1f} KB). Üreten: `training/pack_checkpoint.py`.",
             "Kullanım hazır modellerle aynı: `EsticreteRegressor(model_path=...)`, `predict(x, task=...)`, `fit(x, y)`.",
             "Kural: her ürün modeli `models/<sürüm>.json` + kart; bu `.ckpt` yalnız dağıtım paketidir, servis yalnız bunu okur.", "",
             "| Görev | Hedef | Model | Girdi sütunu | Kaynak |", "|---|---|---|---|---|"]  # fmt: skip
    for n, t in reg.tasks.items():
        width = len(t["encoder"]["columns"]) if "encoder" in t else len(t["features"])  # girdi sütunu
        kind = {
            "loglinear": "Lasso",
            "forest": "Random Forest",
            "ensemble": "Lasso + Random Forest",
            "linear": "doğrusal",
        }
        lines.append(f"| {n} | {t.get('target', '')} | {kind[t['kind']]} | {width} | {t.get('source', '')} |")
    (path.parent / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"yazıldı: {path} ({len(reg.tasks)} görev)")


if __name__ == "__main__":
    main()
