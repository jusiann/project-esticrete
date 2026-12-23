"""Tek kıyas girişi: ürün modellerinin yöntem kıyası, kendi modelimizin denemeleri, hazır modeller, doldurma.

Ürünü değiştirmez, yalnız ölçer. Doğrulama ürünle aynı (`esticrete_ai.validation`: il gruplu 5 kat × 3 tekrar,
test illeri eğitimde yok; miktarda Türkel projesi dışarıda). Bölümlerin verisi ve tabloları `bolumler.py`'de,
yöntem listeleri `yontemler.py`'de.

    uv run python experiments/kiyas.py urun {sure|bant|tamamlama|miktar}
        → data/outputs/raporlar/16-model-kiyas-<bölüm>.txt
    uv run python experiments/kiyas.py kendi {kayip|ayarli|sentetik|boosting} [sure bant tamamlama]
        → data/outputs/raporlar/kendi-model-deneyleri/<kısım>-<bölüm>.md
        Hesap (yöntem × tekrar) parçalara bölünür (_parcalar/); süre bütçesi (BUDGET sn, varsayılan 150) dolunca
        durur, aynı komut kaldığı yerden sürer. boosting için: uv run --with catboost --with xgboost python ...
    uv run --with tabpfn --with tabicl python experiments/kiyas.py hazir {calistir [--butce SN] [--yalniz METİN]|birlestir}
        → data/outputs/raporlar/hazir-model-kiyasi/ozet.md (ayrıntı: kiyas_hazir.py)
    uv run python experiments/kiyas.py doldurma {olc|tabloya}
        → data/outputs/raporlar/doldurma-deneyi/ozet.md (ayrıntı: kiyas_doldurma.py)
    uv run python experiments/kiyas.py tamamlama-tarif {lasso|linear|auto|rapor}
        → data/outputs/raporlar/genel-regresor/tamamlama-tarif.md (v2 / seçimli Lasso / v3, 8 hücre; ayrıntı: kiyas_tarif.py)
    uv run python experiments/kiyas.py genel [--kural 1se] {sure|bant|tamamlama|tamamlama-alan|miktar}
        → data/outputs/raporlar/genel-regresor/<bölüm>.md (genel tablo regresörü, ayrıntı: kiyas_genel.py)
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

import bolumler
import yontemler

from esticrete_ai.settings import get_settings

REPORTS = get_settings().reports_dir
BUDGET = float(os.environ.get("BUDGET", 150))


def urun(section: str) -> str:
    """Dokuz klasik regresyon yöntemi, ürünün girdisi ve hedefiyle."""
    if section == "miktar":
        text = bolumler.quantity(yontemler.MODELS)
    else:
        text = bolumler.render(section, yontemler.MODELS)
    (REPORTS / f"16-model-kiyas-{section}.txt").write_text(text, encoding="utf-8")
    print(text)
    return text


def kendi(part: str, sections: list[str], out: Path | None = None, budget: float = BUDGET) -> bool:
    """Kendi modelimizi iyileştirme denemeleri; bütçe dolarsa False (yeniden çağrılır)."""
    out = out or REPORTS / "kendi-model-deneyleri"
    (out / "_parcalar").mkdir(parents=True, exist_ok=True)
    start = time.time()
    for s in sections:
        path = out / "_parcalar" / f"{part}-{s}.json"
        store = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        incomplete = []

        def cache_for(i, _table, store=store, path=path, incomplete=incomplete):
            def cache(name, r, compute):
                key = f"{i}|{name}|{r}"
                if key in store:
                    return store[key]["y"], store[key]["p"]
                if time.time() - start > budget:
                    incomplete.append(key)
                    return None
                y, p = compute()
                store[key] = {"y": y.tolist(), "p": p.tolist()}
                path.write_text(json.dumps(store), encoding="utf-8")
                return y, p

            return cache

        body = bolumler.render(s, yontemler.KENDI[part], cache_for)
        if incomplete:
            print(f"BITMEDI {part} {s}: yeniden çağır", flush=True)
            return False
        text = (
            f"# {yontemler.KENDI_BASLIK[part]}: {s}\n\nScript: experiments/kiyas.py kendi {part} {s}. "
            "Doğrulama kiyas.py urun ile aynı (il gruplu 5 × 3).\n\n" + body
        )
        (out / f"{part}-{s}.md").write_text(text, encoding="utf-8")
        print(text, flush=True)
    return True


def main() -> None:
    warnings.filterwarnings("ignore")
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "urun":
        urun(args[0])
    elif mode == "kendi":
        kendi(args[0], args[1:] or ["sure", "bant", "tamamlama"])
    elif mode == "hazir":
        import kiyas_hazir

        kiyas_hazir.main(args)
    elif mode == "doldurma":
        import kiyas_doldurma

        {"olc": kiyas_doldurma.olc, "tabloya": kiyas_doldurma.tabloya}[args[0]]()
    elif mode == "tamamlama-tarif":
        import kiyas_tarif

        kiyas_tarif.main(args)
    elif mode == "genel":
        import kiyas_genel

        if args[:1] == ["--kural"]:
            kiyas_genel.RULE, args = args[1], args[2:]
        for section in args or ["sure", "bant", "tamamlama", "tamamlama-alan", "miktar"]:
            kiyas_genel.main(section)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
