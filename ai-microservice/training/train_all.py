"""Bütün modelleri sırayla eğitir, sonra tek .ckpt'ye paketler; hepsi models/ altına (repo dışı).

uv run python training/train_all.py [--esitlik TABAN]
Sıra önemlidir: tamamlama modeli maliyet referans bandından önce eğitilir (kat ya da daire sayısı kayıtlı olmayan
projelerde bant, servisteki gibi tamamlama modelinin tahminini kullanır). Son adım `pack_checkpoint.py`:
models/engine/esticrete-regressor-v1-<tarih>.ckpt, ürün JSON'larının aynı ağırlıkları.

--esitlik TABAN: eğitim ve paketlemeden sonra şimdiki durumun görüntüsü (`_simdi`) TABAN görüntüsüyle karşılaştırılır
ve .ckpt tahminleri JSON'larla denetlenir (`esitlik_denetimi.py`; görüntüler data/outputs/esitlik/). Fark varsa çıkış
kodu 1. Deney tabloları bu komutla yeniden üretilmez; görüntüye oldukları gibi girer.
"""

import argparse
import runpy
import sys
import time
from pathlib import Path

from esticrete_ai.tasks import MARKET, PRODUCT_MODELS

HERE = Path(__file__).resolve().parent
ORDER = tuple((f"{m.title} ({m.version})", m.train_script) for m in PRODUCT_MODELS)  # sıra tasks.py'de
CALIBRATION = (f"{MARKET.title} ({MARKET.version})", MARKET.train_script)  # bandın ardından; .ckpt'ye girmez
PACK = ("Paketleme (.ckpt)", "pack_checkpoint.py")


def run(title: str, script: str) -> None:
    start = time.perf_counter()
    print(f"\n===== {title} =====")
    argv = sys.argv
    sys.argv = [str(HERE / script)]  # betikler kendi argümanlarını okur; train_all'ınkiler onlara geçmez
    try:
        runpy.run_path(str(HERE / script), run_name="__main__")
    finally:
        sys.argv = argv
    print(f"----- {title}: {time.perf_counter() - start:.1f} sn")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--esitlik", metavar="TABAN", help="data/outputs/esitlik/ altındaki görüntüyle karşılaştır"
    )
    args = parser.parse_args(argv)
    if args.esitlik:
        import esitlik_denetimi as esitlik  # training/ betiğin klasörü olarak yolda

        base = esitlik.root() / args.esitlik
        if not base.exists():  # eğitimden önce: yanlış adla boşuna eğitilmesin
            print(f"görüntü yok: {base}")
            return 2

    total = time.perf_counter()
    for title, script in (*ORDER, CALIBRATION, PACK):
        run(title, script)
    print(f"\nHepsi: {time.perf_counter() - total:.1f} sn")
    if not args.esitlik:
        return 0
    print(f"\n===== Eşitlik denetimi: {args.esitlik} =====")
    differs = esitlik.compare(base, esitlik.take("_simdi"))
    return max(differs, esitlik.check_ckpt())


if __name__ == "__main__":
    raise SystemExit(main())
