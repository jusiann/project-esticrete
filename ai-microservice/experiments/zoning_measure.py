"""İmar alanlarının çıkarımı: yeni ayrıştırıcı ile fizibilite kuralı (documents/ml/nlp/kural.py `imar`) aynı kümede.

uv run python experiments/zoning_measure.py [--errors]
Küme data/datasets/imar_etiketli.jsonl (repo dışı): geliştirme kümelerindeki imar değeri taşıyan 14 gerçek ilan metni ve
kullanıcı dilinde yazılmış 30 örnek. Kurallar bu kümeye bakılarak yazıldı: bağımsız test değil, geliştirme ve gerileme
ölçüsüdür. Ayrılmış test kümelerinde (tur6, ilan 2020–21) imar etiketi yok.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from esticrete_ai.nlp.normalize import normalize
from esticrete_ai.nlp.zoning import extract
from esticrete_ai.settings import get_settings

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("taks", "kaks", "hmax_m", "imar_kat", "nizam", "ada", "parsel")
LEGACY_FIELDS = ("taks", "kaks", "hmax_m", "ada", "parsel")  # fizibilite kuralının çıkardığı alanlar


def same(a, b) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return abs(float(a) - float(b)) < 1e-6
    return str(a) == str(b)


def score(rows, predict, fields):
    tp, fp, fn, errors = Counter(), Counter(), Counter(), []
    for r in rows:
        got = predict(r["text"])
        for f in fields:
            gold, guess = r["imar"].get(f), got.get(f)
            if gold is not None and same(gold, guess):
                tp[f] += 1
            else:
                fp[f] += guess is not None
                fn[f] += gold is not None
                if not same(gold, guess):
                    errors.append((r["id"], f, gold, guess))
    return tp, fp, fn, errors


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--errors", action="store_true")
    opts = args.parse_args()
    path = get_settings().zoning_set
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]

    sys.path.insert(0, str(ROOT / "documents" / "ml" / "nlp"))
    import kural

    def legacy(text):
        out = {}
        kural.imar(kural.katla(kural.kucuk(text)), out)
        return out

    def new(text):
        return extract(normalize(text))[0]

    print(f"Küme: {len(rows)} metin ({sum(r['kaynak'] == 'gercek' for r in rows)} gerçek ilan, "
          f"{sum(r['kaynak'] == 'yazilan' for r in rows)} yazılan); geliştirme kümesi\n")  # fmt: skip
    print("| Alan | Destek | Fizibilite P / R / F1 | Yeni P / R / F1 |")
    print("|---|---|---|---|")
    totals = {"old": Counter(), "new": Counter()}
    old = score(rows, legacy, LEGACY_FIELDS)
    cur = score(rows, new, FIELDS)
    for f in FIELDS:
        support = sum(f in r["imar"] for r in rows)
        cells = []
        for name, (tp, fp, fn, _) in (("old", old), ("new", cur)):
            if name == "old" and f not in LEGACY_FIELDS:
                cells.append("çıkarılmıyor")
                continue
            totals[name].update({"tp": tp[f], "fp": fp[f], "fn": fn[f]})
            p, r, ff = f1(tp[f], fp[f], fn[f])
            cells.append(f"{p:.2f} / {r:.2f} / {ff:.2f}")
        print(f"| {f} | {support} | {cells[0]} | {cells[1]} |")
    for name, label in (("old", "Fizibilite (5 alan)"), ("new", "Yeni (7 alan)")):
        t = totals[name]
        print(f"\n{label}: mikro P / R / F1 = " + " / ".join(f"{x:.3f}" for x in f1(t["tp"], t["fp"], t["fn"]))
              + f"; yanlış doldurma {t['fp']}")  # fmt: skip
    t = Counter()
    for f in LEGACY_FIELDS:
        t.update({"tp": cur[0][f], "fp": cur[1][f], "fn": cur[2][f]})
    print(
        "Yeni, fizibilitenin 5 alanında: mikro P / R / F1 = "
        + " / ".join(f"{x:.3f}" for x in f1(t["tp"], t["fp"], t["fn"]))
    )
    if opts.errors:
        for name, res in (("fizibilite", old), ("yeni", cur)):
            print(f"\n{name} hataları:")
            for e in res[3]:
                print("  ", e)


if __name__ == "__main__":
    main()
