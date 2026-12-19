"""Bütün AI işlerini sırayla çalıştırır ve süreleri ölçer.

Çalıştırma (ai-microservice klasöründe): uv run python run_all.py [--quick] [--only adim1,adim2]
Çıktılar: data/outputs/raporlar/ (her adımın tam çıktısı + ozet.md). data/ ve models/ repoya girmez.
--quick: uzun deneyleri (model merdiveni, yöntem kıyasları, NLP kural katkısı, maliyet eşitliği) atlar.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "data" / "outputs" / "raporlar"

STEPS = [
    (
        "girdiler",
        "Eğitim girdileri: YapıRadar tek tablosu ham kaynaktan",
        ["training/build_inputs.py"],
        False,
    ),
    ("testler", "Testler", ["-m", "pytest", "-q", "-W", "ignore"], False),
    (
        "egitim",
        "Bütün modellerin eğitimi (beton/demir, süre, tamamlama, maliyet bandı)",
        ["training/train_all.py"],
        False,
    ),
    ("nlp-gelistirme", "NLP ölçümü, geliştirme kümeleri", ["experiments/nlp_measure.py", "--fields"], False),
    ("nlp-test", "NLP ölçümü, ayrılmış test", ["experiments/nlp_measure.py", "--holdout", "--fields"], False),
    (
        "nlp-kural-katkisi",
        "NLP: her kuralın katkısı (tek tek kapatma)",
        ["experiments/nlp_ablation.py"],
        True,
    ),
    ("sure-merdiven", "Süre modeli merdiveni (11 yöntem × 2 küme)", ["experiments/duration_ladder.py"], True),
    (
        "maliyet-esitlik",
        "Maliyet: fizibilite çekirdeğiyle eşitlik (1.488 proje)",
        ["experiments/compare_legacy_cost.py"],
        True,
    ),
    (
        "miktar-turkel",
        "Miktar motoru: Türkel 65 bina metrajıyla ölçüm",
        ["experiments/quantity_check.py"],
        False,
    ),
    (
        "miktar-regresyon",
        "Miktar motoru: beton ve demir eğimi, doğrusal regresyon yöntemleri (Türkel, LOO)",
        ["experiments/quantity_regression.py"],
        False,
    ),
    (
        "turk-projeleri",
        "Maliyet: Türk projelerinde fizibiliteyle karşılaştırma",
        ["experiments/turkish_projects.py"],
        False,
    ),
    ("imar-olcum", "İmar alanlarının çıkarımı: yeni ve fizibilite", ["experiments/zoning_measure.py"], False),
    ("cizim-olcum", "Çizim: veri seti, bozulmuş set, çiz → oku", ["experiments/drawing_measure.py"], False),
    ("api-hiz", "API hız ölçümü (her uca 200 istek)", ["experiments/api_latency.py"], False),
    (
        "degerlendirme",
        "Tam değerlendirme raporu (data/outputs/raporlar/degerlendirme.md/.json)",
        ["experiments/evaluation_report.py"],
        False,
    ),
    ("openapi", "OpenAPI sözleşmesi", ["-m", "esticrete_ai.api.export_openapi"], False),
    (
        "lasso-yolu",
        "Lasso yolu: süre, maliyet bandı, tamamlama (grafik verisi)",
        ["experiments/lasso_yolu.py"],
        False,
    ),
    (
        "kiyas-sure",
        "Yöntem kıyası: süre (9 regresyon yöntemi)",
        ["experiments/kiyas.py", "urun", "sure"],
        True,
    ),
    ("kiyas-bant", "Yöntem kıyası: maliyet bandı", ["experiments/kiyas.py", "urun", "bant"], True),
    (
        "kiyas-tamamlama",
        "Yöntem kıyası: tamamlama (kat, daire, arsa, blok)",
        ["experiments/kiyas.py", "urun", "tamamlama"],
        True,
    ),
    (
        "kiyas-miktar",
        "Yöntem kıyası: beton ve demir (Türkel, proje dışarıda)",
        ["experiments/kiyas.py", "urun", "miktar"],
        True,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="uzun deneyleri atla")
    parser.add_argument("--only", help="yalnız bu adımlar (virgülle, ör. testler,egitim)")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None
    REPORTS.mkdir(parents=True, exist_ok=True)

    rows, failed, start_all = [], False, time.perf_counter()
    for i, (slug, name, cmd, slow) in enumerate(STEPS, 1):
        if only is not None and slug not in only:
            continue
        if slow and args.quick:
            rows.append((name, "atlandı", "-"))
            continue
        print(f"[{i}/{len(STEPS)}] {name} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
        seconds = time.perf_counter() - t0
        log = REPORTS / f"{i:02d}-{slug}.txt"
        log.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        status = "tamam" if proc.returncode == 0 else f"HATA ({proc.returncode})"
        failed |= proc.returncode != 0
        rows.append((name, status, f"{seconds:.1f} sn"))
        print(f"      {status}, {seconds:.1f} sn → {log.relative_to(ROOT)}", flush=True)

    total = time.perf_counter() - start_all
    summary = [
        f"# Çalıştırma özeti ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        "| Adım | Durum | Süre |",
        "|---|---|---|",
        *[f"| {n} | {s} | {d} |" for n, s, d in rows],
        f"| **Toplam** | {'HATA VAR' if failed else 'tamam'} | **{total:.1f} sn** |",
    ]
    (REPORTS / "ozet.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
