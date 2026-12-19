"""Ayrıştırıcı ölçümü: alan bazında kesinlik / duyarlılık / F1 ve mikro F1.

Yanlış değer hem yanlış pozitif hem yanlış negatif sayılır. Bir satırın `beklenen_sorular` ya da
`belirsiz` listesindeki alanlar o satırda ölçülmez (doğru davranış değer vermek değil, sormaktır).
"""

import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

FIELDS = (
    "il",
    "daire_sayisi",
    "kapali_alan_m2",
    "kat",
    "blok_sayisi",
    "arsa_m2",
    "baslangic_yil",
    "kamu_ozel",
    "daire_tipi",
    "kalite",
    "isitma_tipi",
    "isitma_dagitim",
    "ozellikler",
)
CORE_FIELDS = ("il", "daire_sayisi", "kapali_alan_m2", "kat", "blok_sayisi", "arsa_m2")
HOLDOUT_MARKERS = ("tur6", "2020_21")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_sets(root: Path, holdout: bool) -> dict[str, list[dict]]:
    """Küme adı → satırlar. `holdout=True` yalnız ayrılmış test kümelerini, False geliştirme kümelerini verir."""
    sets = {}
    for path in sorted(root.rglob("*.jsonl")):
        if any(m in str(path) for m in HOLDOUT_MARKERS) == holdout:
            sets[str(path.relative_to(root).with_suffix(""))] = read_jsonl(path)
    return sets


def normalise(field: str, value):
    if value is None:
        return None
    if field == "ozellikler":
        return {str(v).strip().lower() for v in value}
    if isinstance(value, int | float) or str(value).replace(".", "", 1).isdigit():
        return round(float(value), 1)  # 850,5 ile 850 aynı sayılmaz (önceden tam sayıya kesiliyordu)
    return str(value).strip().lower()


def f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


@dataclass
class Report:
    tp: Counter
    fp: Counter
    fn: Counter
    exact: int
    rows: int
    errors: list[tuple[str, str, object, object]]

    @property
    def micro(self) -> tuple[float, float, float]:
        return f1(sum(self.tp.values()), sum(self.fp.values()), sum(self.fn.values()))

    def field(self, name: str) -> tuple[float, float, float]:
        return f1(self.tp[name], self.fp[name], self.fn[name])

    @property
    def core_macro(self) -> float:
        scored = [self.field(f)[2] for f in CORE_FIELDS if self.tp[f] + self.fn[f]]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def wrong_fills(self) -> int:
        return sum(self.fp.values())


def score(parse: Callable[[str], dict], rows: Iterable[dict]) -> Report:
    tp, fp, fn = Counter(), Counter(), Counter()
    exact, n, errors = 0, 0, []
    for row in rows:
        n += 1
        predicted = parse(row["text"]) or {}
        skip = set(row.get("beklenen_sorular", [])) | set(row.get("belirsiz", []))
        all_right = True
        for name in FIELDS:
            if name in skip:
                continue
            gold, guess = normalise(name, row["slots"].get(name)), normalise(name, predicted.get(name))
            if name == "ozellikler":
                gold, guess = gold or set(), guess or set()
                tp[name] += len(gold & guess)
                fp[name] += len(guess - gold)
                fn[name] += len(gold - guess)
            elif gold is not None and guess == gold:
                tp[name] += 1
            else:
                fp[name] += guess is not None
                fn[name] += gold is not None
            if gold != guess:
                all_right = False
                errors.append((row["text"], name, row["slots"].get(name), predicted.get(name)))
        exact += all_right
    return Report(tp, fp, fn, exact, n, errors)
