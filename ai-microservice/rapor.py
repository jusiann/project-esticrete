"""Yapay zekâ çıktılarının tek PDF'i: proje bilgileri, süre, maliyet ve 65 kalem aynı dosyada.

    cd ai-microservice
    uv run rapor.py                                                     # örnek proje (İzmir)
    uv run rapor.py "ankara 5600 m2 lüks"
    uv run rapor.py "izmir 12000 m2 8 kat 96 daire 3 blok" --cikti izmir.pdf

Hesap tahmin.py ile aynıdır. PDF'i bilgisayardaki Chrome ya da Edge üretir; ikisi de
yoksa aynı içerik .html olarak kalır.
Çıktı klasörü: data/outputs/tahminler/ (repoya girmez).
"""

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from html import escape
from pathlib import Path

from esticrete_ai.settings import get_settings
from tahmin import compute, million, tr

EXAMPLE = "İzmir'de 3 bloklu, 8 katlı, 96 daireli, 12.000 m² site"
GROUPS = ("Kaba yapı", "İnce işler", "Tesisat", "Özellik")
UNITS = {"m2": "m²", "m3": "m³", "mt": "m"}
BROWSERS = (
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
CSS = """
@page { size: A4; margin: 15mm 14mm 16mm;
        @bottom-right { content: counter(page) " / " counter(pages);
                        font: 8pt Arial, sans-serif; color: #666 } }
body { font: 9.5pt/1.4 Arial, sans-serif; color: #222; margin: 0 }
h1 { font-size: 18pt; margin: 0 0 2pt }
h2 { font-size: 12.5pt; margin: 15pt 0 5pt; break-after: avoid }
p { margin: 3pt 0 }
.soft { color: #555 }
.text { border-left: 3pt solid #999; padding: 3pt 8pt; margin: 8pt 0 }
.main { display: flex; gap: 8pt; margin: 10pt 0 }
.main div { flex: 1; border: .6pt solid #999; padding: 7pt 9pt }
.main b { display: block; font-size: 15pt }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 }
th, td { border: .6pt solid #999; padding: 2.6pt 5pt; text-align: left; vertical-align: top }
th { background: #d9d9d9 }
thead { display: table-header-group }
tr { break-inside: avoid }
.n { text-align: right; white-space: nowrap }
.group td { background: #eee; font-weight: bold; break-after: avoid }
.items { font-size: 8pt; line-height: 1.25 }
.whole { break-inside: avoid }
.bar { height: 8pt; background: #777; margin-top: 2pt }
* { print-color-adjust: exact; -webkit-print-color-adjust: exact }
"""


def table(head: list[str], rows: list[list[str]], numeric: tuple[int, ...] = (), css: str = "") -> str:
    """Hücreler hazır HTML'dir; tek hücreli satır ara başlıktır."""

    def cell(tag: str, i: int, value: str) -> str:
        return f'<{tag} class="n">{value}</{tag}>' if i in numeric else f"<{tag}>{value}</{tag}>"

    body = "".join(
        f'<tr class="group"><td colspan="{len(head)}">{row[0]}</td></tr>'
        if len(row) == 1
        else f"<tr>{''.join(cell('td', i, v) for i, v in enumerate(row))}</tr>"
        for row in rows
    )
    header = "".join(cell("th", i, v) for i, v in enumerate(head))
    return f'<table class="{css}"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'


def descriptions() -> dict[str, dict[str, str]]:
    """Kalem kodu → sözcüklerle formül, okunuşu ve ne zaman hesaba girdiği."""
    path = get_settings().data_dir / "inputs" / "katalog" / "kalem_aciklama.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as file:
        return {row["kalem_id"]: row for row in csv.DictReader(file, delimiter=";")}


def item_tables(items: list[dict]) -> str:
    notes = descriptions()
    used, unused = [], []
    for group in GROUPS:
        members = [i for i in items if i["group"] == group]
        active = [i for i in members if i["active"] and i["amountTl"]["mid"] is not None]
        subtotal = sum(i["amountTl"]["mid"] for i in active)
        if active:
            used.append([f"{group}: {len(active)} kalem, {million(subtotal)}"])
        for item in members:
            note = notes.get(item["itemId"], {})
            name = escape(item["name"])
            if item not in active:
                unused.append([item["itemId"], name, escape(note.get("ne_zaman", "–"))])
                continue
            formula = escape(note.get("formul", "–"))
            _, _, variant = note.get("ne_zaman", "").partition("; ")  # ör. tünel kalıptaki ayrı katsayı
            reading = escape(" ".join(filter(None, (note.get("ne_diyor", ""), variant and f"({variant})"))))
            quantity, unit = item["quantity"]["mid"], UNITS.get(item["unit"], item["unit"])
            used.append(
                [
                    item["itemId"],
                    name,
                    f'{formula}<br><span class="soft">{reading}</span>',
                    f"{tr(quantity, 0 if quantity == int(quantity) else 1)} {unit}",
                    tr(item["unitPriceTl"]),
                    tr(item["amountTl"]["mid"]),
                ]
            )
    head = ["Kod", "Kalem", "Miktar formülü ve okunuşu", "Miktar", "Birim fiyat (TL)", "Tutar (TL)"]
    html = table(head, used, numeric=(3, 4, 5), css="items")
    if unused:
        html += "<h2>Bu projede hesaba girmeyen kalemler</h2>"
        html += table(["Kod", "Kalem", "Ne zaman hesaba girer?"], unused, css="items")
    return html


def build(text: str) -> str:
    project, result, full = compute(text)
    duration, cost, area = result["duration"], result["cost"], result["grossAreaM2"]
    half, wide = duration["interval50"], duration["interval80"]
    total, direct = cost["totalCostTl"]["mid"], cost["directCostTl"]["mid"]
    ladder = full["usd"]["ladder"]
    band = (cost.get("market") or {}).get("bandTl")
    band_text = f"Piyasa bandı {tr(band[0] / 1e6, 1)}–{million(band[1])}" if band else ""
    before_vat, with_vat = ladder[-2]["totalTl"], ladder[-1]["totalTl"]
    built_with_vat = total * with_vat / before_vat
    active = sum(i["active"] and i["amountTl"]["mid"] is not None for i in cost["items"])

    project_rows = [[escape(n), escape(v), escape(s.replace("yazdın", "metinden"))] for n, v, s in project]
    ladder_rows = [[escape(s["label"]), million(s["addedTl"]), million(s["totalTl"])] for s in ladder]
    top = max(h["amountTl"] for h in cost["headings"])
    heading_rows = [
        [
            escape(h["heading"]),
            f'<div class="bar" style="width:{100 * h["amountTl"] / top:.1f}%"></div>',
            million(h["amountTl"]),
            f"%{tr(100 * h['amountTl'] / direct, 1)}",
        ]
        for h in cost["headings"]
    ]
    models = ", ".join(result["modelVersions"])
    summary = f"{datetime.now():%d.%m.%Y %H:%M} · fiyat ayı {cost['priceMonth']} · modeller: {models}"
    estimated = f"{duration['durationQuarters']} çeyrek ({duration['durationMonths']} ay)"
    ranges = [f"{band['low']}–{band['high']} çeyrek" for band in (half, wide)]
    warnings = "".join(f"<li>{escape(w)}</li>" for w in cost["warnings"])
    return f"""<!doctype html><html lang="tr"><meta charset="utf-8"><title>Esticrete tahmin raporu</title>
<style>{CSS}</style>
<h1>Esticrete tahmin raporu</h1>
<p class="soft">{summary}</p>
<div class="text">{escape(text)}</div>
<div class="main">
<div>Süre<b>{duration["durationQuarters"]} çeyrek</b>
{duration["durationMonths"]} ay; %80 aralık {ranges[1]}</div>
<div>Yapım maliyeti (KDV hariç)<b>{million(total)}</b>{tr(total / area)} TL/m²<br>{band_text}</div>
<div>Yapım maliyeti (KDV dahil)<b>{million(built_with_vat)}</b>
proje, ruhsat ve yapı denetimle birlikte {million(with_vat)}</div>
</div>
<h2>1. Proje bilgileri</h2>
{table(["Bilgi", "Değer", "Nereden geldi?"], project_rows)}
<h2>2. Süre</h2>
{table(["Tahmin", "%50 aralık", "%80 aralık"], [[estimated, *ranges]])}
<h2>3. Maliyet nasıl oluştu?</h2>
{table(["Adım", "Eklenen", "Toplam"], ladder_rows, numeric=(1, 2))}
<div class="whole"><h2>4. Doğrudan yapımın dağılımı</h2>
{table(["Ana başlık", "Pay", "Tutar", "Oran"], heading_rows, numeric=(2, 3))}</div>
<h2>5. Kalemler</h2>
<p>65 kalemin {active} tanesi bu projede hesaba girdi; toplamı {million(direct)} (doğrudan yapım).
Tutar = miktar × birim fiyat.</p>
{item_tables(cost["items"])}
<h2>Notlar</h2>
<ul><li>Arsa ve finansman hariçtir. Sonuç tahmindir; gerçekleşen maliyetle doğrulanmadı.</li>{warnings}</ul>
</html>"""


def write_pdf(html: str, target: Path) -> Path:
    """HTML'i PDF'e çevirir; tarayıcı yoksa .html bırakır. Yazılan dosyayı döner."""
    target.parent.mkdir(parents=True, exist_ok=True)
    on_path = map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"))
    browser = next((b for b in (*BROWSERS, *filter(None, on_path)) if Path(b).exists()), None)
    if browser is None:
        page = target.with_suffix(".html")
        page.write_text(html, encoding="utf-8")
        return page
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "rapor.html"
        page.write_text(html, encoding="utf-8")
        fresh = Path(folder) / "rapor.pdf"
        options = ["--headless=new", "--disable-gpu", "--no-pdf-header-footer"]
        subprocess.run(
            [browser, *options, f"--user-data-dir={folder}/profil", f"--print-to-pdf={fresh}", page.as_uri()],
            check=True,
            capture_output=True,
            timeout=120,
        )
        shutil.copyfile(fresh, target)
    return target


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("metin", nargs="*", help="proje tarifi, düz yazı; boşsa örnek proje")
    parser.add_argument("--cikti", type=Path, help="PDF'in yazılacağı yer")
    args = parser.parse_args()
    default = get_settings().data_dir / "outputs" / "tahminler" / f"tahmin-{datetime.now():%Y%m%d-%H%M%S}.pdf"
    written = write_pdf(build(" ".join(args.metin) or EXAMPLE), (args.cikti or default).resolve())
    if written.suffix != ".pdf":
        print("Chrome ya da Edge bulunamadı; dosyayı bir tarayıcıda açıp PDF olarak yazdırın.")
    print(written)


if __name__ == "__main__":
    main()
