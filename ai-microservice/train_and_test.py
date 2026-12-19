"""Tam eğitim + tam test: girdileri kurar, bütün modelleri eğitir, bütün testleri ve ayrılmış test
ölçümlerini koşar.

Çalıştırma (ai-microservice klasöründe): uv run python train_and_test.py [--with-experiments]
run_all.py'nin adımlarını yeniden kullanır (aynı log ve özet düzeni); yalnız eğitim ve test kısmını seçer:
  girdiler → testler (pytest) → egitim (4 model) → nlp-test (ayrılmış) → miktar-turkel → degerlendirme
--with-experiments: ek olarak yöntem kıyaslarını ve merdivenleri (yavaş deneyleri) da koşar.
Çıktılar: data/outputs/raporlar/ (NN-adim.txt + ozet.md + degerlendirme.md). data/ ve models/ repoya girmez.
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime

from run_all import REPORTS, ROOT, STEPS

CORE = ("girdiler", "testler", "egitim", "nlp-test", "miktar-turkel", "degerlendirme")
EXTRA = ("sure-merdiven", "kiyas-sure", "kiyas-bant", "kiyas-tamamlama", "kiyas-miktar")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-experiments", action="store_true", help="yöntem kıyaslarını da koş")
    args = parser.parse_args()
    wanted = set(CORE) | (set(EXTRA) if args.with_experiments else set())
    REPORTS.mkdir(parents=True, exist_ok=True)

    rows, failed, t_all = [], False, time.perf_counter()
    for i, (slug, name, cmd, _slow) in enumerate(STEPS, 1):
        if slug not in wanted:
            continue
        print(f"[{i}/{len(STEPS)}] {name} ...", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
        sec = time.perf_counter() - t0
        (REPORTS / f"{i:02d}-{slug}.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        status = "tamam" if proc.returncode == 0 else f"HATA ({proc.returncode})"
        failed |= proc.returncode != 0
        rows.append((name, status, f"{sec:.1f} sn"))
        print(f"      {status}, {sec:.1f} sn", flush=True)
        if proc.returncode != 0:
            print(proc.stdout[-1500:] + proc.stderr[-1500:])

    total = time.perf_counter() - t_all
    summary = [
        f"# Eğitim + test özeti ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        "| Adım | Durum | Süre |",
        "|---|---|---|",
        *[f"| {n} | {s} | {d} |" for n, s, d in rows],
        f"| **Toplam** | {'HATA VAR' if failed else 'tamam'} | **{total:.1f} sn** |",
    ]
    (REPORTS / "ozet-egitim-test.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nAyrıntılı metrikler: {(REPORTS / 'degerlendirme.md').relative_to(ROOT)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
