"""Ayrıştırıcıyı NLP kümelerinde ölçer (yerel veri gerekir: data/datasets/nlp).

uv run python experiments/nlp_measure.py            # geliştirme kümeleri
uv run python experiments/nlp_measure.py --holdout  # ayrılmış test kümeleri (yalnız son ölçüm için)
uv run python experiments/nlp_measure.py --legacy YOL   # eski kural.py'nin bulunduğu klasörle kıyas
"""

import argparse
import sys
from collections import Counter

from esticrete_ai.nlp.evaluate import FIELDS, Report, load_sets, score
from esticrete_ai.settings import get_settings


def merged(reports: list[Report]) -> Report:
    total = Report(Counter(), Counter(), Counter(), 0, 0, [])
    for r in reports:
        total.tp.update(r.tp)
        total.fp.update(r.fp)
        total.fn.update(r.fn)
        total.exact += r.exact
        total.rows += r.rows
        total.errors += r.errors
    return total


def line(name: str, r: Report) -> str:
    p, rec, f = r.micro
    return (
        f"{name:34s} n={r.rows:4d}  P {p:.3f}  R {rec:.3f}  F1 {f:.3f}  çekirdek makro {r.core_macro:.3f}  "
        f"tam {r.exact:3d}  yanlış doldurma {r.wrong_fills}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--legacy", help="eski kural.py'nin klasörü")
    parser.add_argument("--fields", action="store_true", help="alan bazında tablo")
    parser.add_argument("--errors", type=int, default=0, help="gösterilecek hata sayısı")
    parser.add_argument("--only", help="yalnız bu alanın hataları")
    args = parser.parse_args()

    if args.legacy:
        sys.path.insert(0, args.legacy)
        import kural

        parse = kural.ayristir
    else:
        from esticrete_ai.nlp.parser import parse_slots as parse

    sets = load_sets(get_settings().nlp_dir, holdout=args.holdout)
    groups: dict[str, list[Report]] = {}
    for name, rows in sets.items():
        groups.setdefault(name.split("/")[0] if "/" in name else name, []).append(score(parse, rows))
    for name, reports in groups.items():
        print(line(name, merged(reports)))
    total = merged([r for rs in groups.values() for r in rs])
    print(line("TOPLAM", total))
    if args.fields:
        for f in FIELDS:
            p, r, f1 = total.field(f)
            print(
                f"  {f:16s} P {p:.3f} R {r:.3f} F1 {f1:.3f} destek {total.tp[f] + total.fn[f]} yanlış {total.fp[f]}"
            )
    shown = 0
    for text, name, gold, guess in total.errors:
        if args.only and name != args.only:
            continue
        if shown >= args.errors:
            break
        shown += 1
        print(f"- [{name}] beklenen={gold!r} bulunan={guess!r} :: {text[:260]}")


if __name__ == "__main__":
    main()
