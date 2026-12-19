"""Aşama C4: genel tablo regresörü (`EsticreteRegressor.fit`) ürünle aynı doğrulamada.

    uv run python experiments/kiyas.py genel [--kural 1se] {sure|bant|tamamlama|tamamlama-alan|miktar}
        → data/outputs/raporlar/genel-regresor/<bölüm>.md (--kural 1se: genel-regresor/kural-1se/<bölüm>.md)

Doğrulama ürünle aynı (`bolumler` tabloları, il gruplu 5 kat × 3 tekrar; miktarda Türkel projesi dışarıda). Genel
regresörün kendi iç seçimi her dış katta yalnız eğitim satırlarıyla ve il gruplu yapılır; test illeri seçimde de
yoktur. İki girdi:
- ürün girdisi: ürün modelinin özellik tablosu (log alan, oranlar …), yani yalnız tarif farkı ölçülür;
- ham sütunlar: kullanıcının yazdığı alanlar, dönüşümsüz (bölge metin); "herhangi bir tablo" iddiasının ölçüsü.
Ürünü değiştirmez.
"""

from collections import Counter
from functools import partial

import bolumler
import numpy as np
import pandas as pd
import yontemler

from esticrete_ai.regressor import EsticreteRegressor
from esticrete_ai.settings import get_settings
from esticrete_ai.validation import run_methods

OUT = get_settings().reports_dir / "genel-regresor"
RULE = "min"  # iç seçim kuralı (EsticreteRegressor rule); kiyas.py --kural ile değişir


class Genel:
    """`run_methods` sarmalayıcısı: log hedef alır, log tahmin verir. groups: tablonun il sütunu (x.index ile
    eşlenir); seçilen tarifler `chosen` sayacına yazılır."""

    def __init__(self, groups: pd.Series | None, recipe: str, chosen: Counter):
        self.groups, self.recipe, self.chosen = groups, recipe, chosen

    def fit(self, x, log_y):
        g = None if self.groups is None else self.groups.loc[x.index].to_numpy()
        self.reg = EsticreteRegressor(rule=RULE).fit(
            x, np.exp(log_y), groups=g, target="log", recipe=self.recipe
        )
        self.chosen[self.reg.fitted_.metadata["chosen"]] += 1
        return self

    def predict(self, x):
        return np.log(self.reg.predict(x))


def raw_columns(section: str, t: bolumler.Table) -> pd.DataFrame | None:
    """Tablonun satırlarıyla aynı sırada ham giriş sütunları (dönüşüm yok)."""
    if section == "sure":
        p, x, _, _ = bolumler.duration_data()
        raw = p[["gross_area_m2", "unit_count", "block_count", "ownership", "region"]].copy()
        raw["olanak_sayisi"] = x["amenity_count"]
        return raw
    if section == "bant":
        p, _, _, _ = bolumler.band_data()
        return p[["kapali_alan_m2", "bant_kat", "bant_daire", "blok_sayisi"]].copy()
    if section.startswith("tamamlama"):
        from esticrete_ai.completion.features import TARGETS, labelled
        from esticrete_ai.data import load_projects

        k = labelled(load_projects(), t.key).reset_index(drop=True)
        others = [] if section == "tamamlama-alan" else [c for c in TARGETS if c != t.key]
        return k[["gross_area_m2", "region", *others]].copy()
    return None


def chosen_text(counter: Counter) -> str:
    return ", ".join(f"{name} {n}" for name, n in counter.most_common())


def section_text(section: str) -> str:
    if section == "miktar":
        chosen = Counter()
        methods = {"Lasso (ürün tarifi, log hedef)": yontemler.lasso,
                   "Esticrete genel (otomatik)": partial(Genel, None, "auto", chosen)}  # fmt: skip
        body = bolumler.quantity(methods)
        return (
            body
            + f"\nGenel regresörün seçtikleri (bütün dışarıda bırakılan projeler): {chosen_text(chosen)}\n"
        )
    out = []
    for t in bolumler.TABLES[section]():
        counters = {k: Counter() for k in ("doğrusal", "otomatik", "ham")}
        methods = {
            "Lasso (ürün tarifi)": yontemler.lasso,
            "Esticrete genel, ürün girdisi: yalnız doğrusal": partial(
                Genel, t.groups, "linear", counters["doğrusal"]
            ),
            "Esticrete genel, ürün girdisi: otomatik": partial(Genel, t.groups, "auto", counters["otomatik"]),
        }
        rows = run_methods(methods, t.x, t.log_y, t.groups, t.score)
        raw = raw_columns(section, t)
        if raw is not None:
            assert raw.index.equals(t.x.index), "ham sütunlar tablo satırlarıyla aynı sırada olmalı"
            ham = {
                "Esticrete genel, ham sütunlar: otomatik": partial(Genel, t.groups, "auto", counters["ham"])
            }
            rows.update(run_methods(ham, raw, t.log_y, t.groups, t.score))
        note = (
            f"{t.note} Ham sütunlar: {', '.join(raw.columns) if raw is not None else '—'}. Seçilen tarifler "
            f"(15 dış kat): doğrusal → {chosen_text(counters['doğrusal'])}; otomatik → "
            f"{chosen_text(counters['otomatik'])}; ham → {chosen_text(counters['ham'])}."
        )
        out.append(bolumler.table(t.title, t.header, rows, note))
    return "\n".join(out)


def main(section: str) -> str:
    out = OUT if RULE == "min" else OUT / f"kural-{RULE}"
    out.mkdir(parents=True, exist_ok=True)
    text = (
        f"# Genel regresör (C4): {section}\n\nScript: experiments/kiyas.py genel {section}. Doğrulama kiyas.py urun ile "
        "aynı (il gruplu 5 × 3); genel regresörün iç seçimi her dış katta yalnız eğitim satırlarıyla, il gruplu, "
        f"3 tekrarlı iç doğrulama, kural {RULE}.\n\n" + section_text(section)
    )
    (out / f"{section}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)
    return text
