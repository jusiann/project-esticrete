"""NLP kural katkısı: her düzenli ifade çağrısı tek tek kapatılır (eşleşme yok sayılır), iki kümede yeniden ölçülür.

uv run python experiments/nlp_ablation.py
Kapatınca skoru değiştirmeyen kural ölü ya da yalnız soru davranışına hizmet eden kuraldır (sorulan alan F1'e girmez);
kapatınca skoru iyileştiren kural zararlıdır. Ayrılmış test kümesinin hatalarına bakılmaz, yalnız toplam sayılır.
İmar kuralları (nlp/zoning.py) bu kümelerde etiketli değildir; onlar experiments/zoning_measure.py ile ölçülür.
"""

import re
import sys
from pathlib import Path

from esticrete_ai.nlp import normalize, parser
from esticrete_ai.nlp.evaluate import load_sets, score
from esticrete_ai.settings import get_settings

MODULES = (parser, normalize)
FILES = {m.__file__: Path(m.__file__).name for m in MODULES}
NO_MATCH = {"search": None, "match": None, "fullmatch": None, "findall": []}
REAL = {name: getattr(re, name) for name in (*NO_MATCH, "finditer", "sub")}
OFF: list[str | None] = [None]


def switchable(name: str):
    real = REAL[name]

    def call(*args, **kwargs):
        if OFF[0]:
            frame = sys._getframe(1)
            if f"{FILES.get(frame.f_code.co_filename)}:{frame.f_lineno}" == OFF[0]:
                if name == "finditer":
                    return iter(())
                if name == "sub":
                    return args[2] if len(args) > 2 else kwargs["string"]
                return NO_MATCH[name]
        return real(*args, **kwargs)

    return call


def rule_lines() -> list[str]:
    pattern = re.compile(r"\bre\.(?:search|match|finditer|sub|findall|fullmatch)\(")
    return [f"{FILES[m.__file__]}:{i}" for m in MODULES
            for i, line in enumerate(Path(m.__file__).read_text(encoding="utf-8").splitlines(), 1)
            if pattern.search(line)]  # fmt: skip


def main() -> None:
    root = get_settings().nlp_dir
    dev = [r for rows in load_sets(root, False).values() for r in rows]
    holdout = [r for rows in load_sets(root, True).values() for r in rows]

    def run() -> tuple[int, ...]:
        out = []
        for rows in (dev, holdout):
            rep = score(parser.parse_slots, rows)
            out += [sum(rep.tp.values()), sum(rep.fp.values())]
        return tuple(out)

    for name in REAL:
        setattr(re, name, switchable(name))
    try:
        base = run()
        rows = []
        for key in rule_lines():
            OFF[0] = key
            rows.append((key, *(v - b for v, b in zip(run(), base, strict=True))))
        OFF[0] = None
    finally:
        for name, fn in REAL.items():
            setattr(re, name, fn)

    print(f"# NLP kural katkısı ({len(rows)} çağrı satırı; taban: geliştirme doğru {base[0]}, yanlış {base[1]}; "
          f"test doğru {base[2]}, yanlış {base[3]})", "",
          "Kural kapatılınca değişim (eksi doğru / artı yanlış = kural yararlı).", "",
          "| Satır | Kural | Geliştirme doğru | yanlış | Test doğru | yanlış |", "|---|---|---|---|---|---|", sep="\n")  # fmt: skip
    sources = {FILES[m.__file__]: Path(m.__file__).read_text(encoding="utf-8").splitlines() for m in MODULES}
    useless, harmful = [], []
    for key, d_tp, d_fp, h_tp, h_fp in rows:
        file, line = key.split(":")
        text = sources[file][int(line) - 1].strip()[:70].replace("|", "\\|")
        print(f"| {key} | `{text}` | {d_tp:+d} | {d_fp:+d} | {h_tp:+d} | {h_fp:+d} |")
        if (d_tp, d_fp, h_tp, h_fp) == (0, 0, 0, 0):
            useless.append(key)
        elif d_tp >= 0 and h_tp >= 0 and d_fp <= 0 and h_fp <= 0:
            harmful.append(key)
    print("", f"Etkisiz ({len(useless)}): " + ", ".join(useless), f"Zararlı ({len(harmful)}): " + (", ".join(harmful) or "yok"),
          sep="\n")  # fmt: skip


if __name__ == "__main__":
    main()
