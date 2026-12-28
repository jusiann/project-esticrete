"""Piyasa taraması: piyasa bandının ve piyasa katsayısının dayandığı 16 yayını yeniden denetler.

uv run python market/fetch_market.py            # 16 yayının m² maliyetleri (piyasa bandı ve katsayısı)
uv run python market/fetch_market.py --items    # kalem fiyatlarının okunduğu satıcı ve hizmet sayfaları
uv run python market/fetch_market.py --json     # sayfa açmadan, son denetimin sonucundan iki JSON dosyası

Fiyatları bu betik toplamadı: sayfalar elle okundu, değerler `data/inputs/fiyat/piyasa_kaynaklari.csv` dosyasına elle
yazıldı. Betik yeni kaynak eklemez, kayıtlı değerleri ve modeli değiştirmez.

Adımlar (bölüm başlıkları aynı numaraları taşır):
  1. Elle derlenen listeyi oku: 16 yayın, kalite başına TL/m² (KDV hariç).
  2. Yayınların sayfalarını aç (robots.txt'e uyarak, aynı siteye aralıklı).
  3. Kayıtlı fiyatı sayfada yeniden ara: bulundu, kısmen, bulunamadı ya da açılmadı.
  4. Kalite başına %25 dilimi, ortanca ve %75 dilimi.
  5. Ortanca × 1,20 = KDV dahil hedef (`piyasa_referans.csv`); `training/train_market.py` motorun 626 projedeki
     medyanını bu hedefe eşitleyen katsayıyı bulur (`models/market_v1.json`).
  6. Band: tahmin × %25 dilimi / ortanca ile tahmin × %75 dilimi / ortanca arası.

5 ve 6'nın hesabı burada yapılmaz; `band_json` yalnız sonucu okuyup yazar. Denetim sonucu `data/outputs/raporlar/`
altına CSV, özet bu klasöre `piyasa-bandi.json` ve `piyasa-kalemleri.json` olarak yazılır.
"""

import argparse
import csv
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import numpy as np

from esticrete_ai.cost.catalog import load_catalog
from esticrete_ai.cost.market import SOURCE_COLUMNS, SOURCES_FILE, factor_for, load_sources
from esticrete_ai.settings import get_settings

ROOT = Path(__file__).resolve().parents[1]
MARKET = Path(__file__).resolve().parent
OUT = ROOT / "data" / "outputs" / "raporlar"
ITEMS_FILE = ROOT.parent / "documents" / "data" / "input" / "market" / "piyasa_tarama_2026_10.csv"  # repo dışı

AGENT = "Mozilla/5.0 (compatible; price-check/1.0)"
DELAY = 2.0  # aynı sitede iki istek arası, saniye
TIMEOUT, WORKERS, MAX_BYTES = 15, 24, 4_000_000

# Yayınların etiketlerinde kaliteyi gösteren sözcükler
QUALITY_WORDS = {
    "luks": ("lüks", "premium"),
    "standart": ("standart", "orta", "normal"),
    "ekonomik": ("ekonomik",),
}
NUMBER = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d{1,2})?(?!\d)")  # 24.000 | 39.849,41 | 24
IN_THOUSANDS = re.compile(r"(\d+(?:[.,]\d)?)(?:\s*[-–—]\s*(\d+(?:[.,]\d)?))?\s*bin\b", re.I)  # 24-36 bin


# --- 1. Elle derlenen liste ve sayfada aranacak sayılar ---

def read_csv(path: Path) -> list[dict]:
    """Noktalı virgülle ayrılmış listeyi satır satır okur."""
    with open(path, encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp, delimiter=";"))


def to_number(token: str) -> float:
    """'39.849,41', '39849.41', '24.000' → sayı."""
    m = re.fullmatch(r"(\d{1,3}(?:[.,]\d{3})+)(?:[.,](\d{1,2}))?", token)
    if m:
        return float(re.sub(r"[.,]", "", m[1]) + "." + (m[2] or "0"))
    return float(token.replace(",", "."))


def expected(label: str) -> dict[str, list[int]]:
    """Listedeki etiket ('ekonomik 18-24 / orta 24-36 bin') → kalite başına sayfada aranacak sayılar.

    Kayıtlı değer çoğu yayında aralığın ortasıdır (24-36 bin → 30.000) ve sayfada yazmaz; bu yüzden uçlar aranır.
    """
    out = {}
    # Parantez içi, alınmayan sınıfları anlatır; aranmaz
    for part in re.sub(r"\([^)]*\)", "", label).split(" / "):
        quality = next(
            (q for q, words in QUALITY_WORDS.items() if any(w in part.lower() for w in words)), None
        )
        values = [to_number(t) for t in NUMBER.findall(re.sub(r"\d\. sınıf", "", part))]
        if quality and values:
            # Etikette bin TL yazar: 24 → 24.000
            out[quality] = [round(v * 1000) if v < 1000 else round(v) for v in values]
    return out


# --- 2. Sayfaları aç ---

class PageText(HTMLParser):
    """Görünen metin ve ürün fiyatını taşıyan ld+json blokları."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip = "ld+json" not in (dict(attrs).get("type") or "")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = False

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def ascii_url(url: str) -> str:
    """Türkçe harf ya da emoji içeren adresi isteğe uygun hâle getirir."""
    p = urlsplit(url)
    return urlunsplit(
        (
            p.scheme,
            p.netloc.encode("idna").decode(),
            quote(p.path, safe="/%:@"),
            quote(p.query, safe="=&%+,:/"),
            "",
        )
    )


def get(url: str) -> str:
    """Sayfanın ham metni."""
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": AGENT}), timeout=TIMEOUT
    ) as r:
        body, charset = r.read(MAX_BYTES), r.headers.get_content_charset() or "utf-8"
    try:
        return body.decode(charset, "replace")
    except LookupError:  # sunucu tanınmayan bir ad bildirebiliyor ("utf8mb4")
        return body.decode("utf-8", "replace")


def robots(url: str) -> RobotFileParser:
    """Sitenin robots.txt kuralları; dosya yoksa sayfa açılabilir, erişim yasaksa (401, 403) açılmaz."""
    p, rp = urlsplit(url), RobotFileParser()
    try:
        rp.parse(get(f"{p.scheme}://{p.netloc}/robots.txt").splitlines())
    except urllib.error.HTTPError as e:
        rp.disallow_all = e.code in (401, 403)
        rp.allow_all = not rp.disallow_all
    except (OSError, ValueError, http.client.HTTPException):
        rp.allow_all = True
    return rp


def fetch_site(urls: list[str]) -> dict[str, tuple[str, str]]:
    """Tek sitenin sayfaları, sırayla: url → (durum, metin)."""
    out, rules = {}, robots(ascii_url(urls[0]))
    for url in urls:
        address = ascii_url(url)
        if not rules.can_fetch(AGENT, address):
            out[url] = ("robots.txt izin vermiyor", "")
            continue
        time.sleep(DELAY)
        try:
            page = PageText()
            page.feed(get(address))
            out[url] = ("açıldı", re.sub(r"\s+", " ", " ".join(page.parts)))
        except urllib.error.HTTPError as e:
            out[url] = (f"açılmadı (HTTP {e.code})", "")
        except (OSError, ValueError, http.client.HTTPException) as e:
            out[url] = (f"açılmadı ({type(e).__name__})", "")
    return out


def fetch_all(urls: list[str]) -> dict[str, tuple[str, str]]:
    """Farklı siteler aynı anda, aynı sitenin sayfaları sırayla açılır."""
    by_site = defaultdict(list)
    for url in dict.fromkeys(urls):
        by_site[urlsplit(url).netloc].append(url)
    pages: dict[str, tuple[str, str]] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for part in pool.map(fetch_site, by_site.values()):
            pages.update(part)
    return pages


# --- 3. Kayıtlı fiyatı sayfada yeniden ara ---

def numbers(text: str) -> dict[int, list[int]]:
    """Metindeki sayıların tam kısmı → konumları ('24-36 bin' 24000 ve 36000 olarak da sayılır)."""
    found: dict[int, list[int]] = defaultdict(list)
    for m in NUMBER.finditer(text):
        found[int(to_number(m[0]))].append(m.start())
    for m in IN_THOUSANDS.finditer(text):
        for g in m.groups():
            if g:
                found[round(float(g.replace(",", ".")) * 1000)].append(m.start())
    return found


def search_result(status: str, values: list[int], hits: list[int]) -> str:
    """Aranan sayıların kaçı sayfada var? Sayfa açılmadıysa nedeni döner."""
    if status != "açıldı":
        return status
    if values and len(hits) == len(values):
        return "bulundu"
    return "kısmen" if hits else "bulunamadı"


def snippet(text: str, found: dict[int, list[int]], hits: list[int]) -> str:
    """Bulunan sayının sayfadaki çevresi; aralığın iki ucunun birbirine en yakın geçtiği yer."""
    if not hits:
        return ""
    first, last = found[hits[0]], found[hits[-1]]
    at = min(first, key=lambda i: min(abs(i - j) for j in last))
    return text[max(0, at - 60) : at + 60]


def check_sources() -> None:
    """Adım 1–4: listeyi okur, sayfaları açar, kayıtlı değerleri arar, sonucu ve dilimleri yazar."""
    rows = read_csv(get_settings().prices_dir / SOURCES_FILE)  # adım 1
    pages = fetch_all([r["url"] for r in rows])  # adım 2
    out = []
    for r in rows:  # adım 3
        status, text = pages[r["url"]]
        found, wanted = numbers(text), expected(r["etiketler"])
        for quality in ("ekonomik", "standart", "luks"):
            if not r[quality]:  # yayın bu kalite için değer vermiyor
                continue
            values = wanted.get(quality, [])
            hits = [v for v in values if v in found]
            out.append(
                {
                    "yayinci": r["yayinci"],
                    "kalite": quality,
                    "kayitli_tl_m2": r[quality],
                    "aranan": " ".join(map(str, values)),
                    "sonuc": search_result(status, values, hits),
                    "sayfadaki_yer": snippet(text, found, hits),
                    "url": r["url"],
                    "tarih": date.today().isoformat(),
                }
            )
    # Yalnız denetim sonucu yazılır; bulunamayan değer listeden çıkarılmaz
    write_csv(OUT / "piyasa-tarama-yayin.csv", out)
    print(f"{len(rows)} yayın, {len(out)} değer")
    for r in out:
        print(f"  {r['yayinci']:<22} {r['kalite']:<9} {r['kayitli_tl_m2']:>6}  {r['sonuc']}")
    print_quartiles()  # adım 4


# --- 4. Kalite başına %25, ortanca, %75 ---

def quartiles(values: list[float]) -> tuple[float, float, float]:
    """%25 dilimi, ortanca, %75 dilimi. Sıralı listede iki değerin arasına düşerse aradan orantıyla alınır."""
    q1, q2, q3 = (float(x) for x in np.percentile(values, (25, 50, 75)))
    return q1, q2, q3


def print_quartiles() -> None:
    print("\nKayıtlı değerlerin özeti (TL/m², KDV hariç)")
    for quality, sources in load_sources().items():
        v = [s["tl_m2"] for s in sources]
        q1, q2, q3 = quartiles(v)
        print(f"  {quality:<9} n={len(v):<3} %25 {q1:>8,.0f}  ortanca {q2:>8,.0f}  %75 {q3:>8,.0f}")


# --- 5 ve 6. Katsayı ve band: train_market.py'nin sonucunu özete yaz ---

def band_json() -> None:
    """Kalite başına yayınlar, dilimler ve katsayı → piyasa-bandi.json.

    Katsayı burada hesaplanmaz, `models/market_v1.json`'dan okunur. Onu `training/train_market.py` bulur:
    hedef = ortanca × 1,20 (KDV); katsayı, motorun 626 projedeki KDV dahil TL/m² medyanını hedefe eşitler (en az 1,0).
    Band uçları da orada yazılır: katsayı × %25 dilimi / ortanca ve katsayı × %75 dilimi / ortanca.
    """
    rows = read_csv(get_settings().prices_dir / SOURCES_FILE)
    scan = last_scan("piyasa-tarama-yayin.csv", "yayinci", "kalite")
    out = {}
    for quality, column in SOURCE_COLUMNS.items():
        used = [r for r in rows if r[column]]
        values = [float(r[column]) for r in used]
        q1, q2, q3 = quartiles(values)  # adım 4
        factor = factor_for(quality)  # adım 5'in sonucu
        out[quality] = {
            "yayin_sayisi": len(used),
            "en_dusuk": min(values),
            "dilim_25": q1,
            "ortanca": q2,
            "dilim_75": q3,
            "en_yuksek": max(values),
            "piyasa_katsayisi": factor and factor["katsayi"],
            "yayinlar": [
                {
                    "yayinci": r["yayinci"],
                    "tl_m2": float(r[column]),
                    "sayfadaki_ifade": r["etiketler"],
                    "okuma_tarihi": r["erisim"],
                    "url": r["url"],
                    "son_denetim": scan.get((r["yayinci"], column)),
                }
                for r in used
            ],
        }
    write_json(
        "piyasa-bandi.json",
        {
            "aciklama": "Yayınların 2026 m² yapım maliyetleri. Aralık veren yayında orta nokta, '35 bin+' gibi ifadede alt sınır alındı. Bant, %25 ile %75 "
            "dilimi arasıdır; güven aralığı değildir.",
            "birim": "TL/m², KDV hariç, brüt kapalı alan",
            "yayin_sayisi": len(rows),
            "kalite": out,
        },
    )


# --- Kalem fiyatları: aynı denetim, 65 kalemin piyasadan fiyatlananları için ---

def check_items() -> None:
    """Kalem fiyatlarında aynı denetim: elle okunan fiyat sayfada hâlâ var mı?"""
    rows, out = [r for r in read_csv(ITEMS_FILE) if r["url"].startswith("http")], []
    pages = fetch_all([r["url"] for r in rows])
    for r in rows:
        status, text = pages[r["url"]]
        if status == "açıldı":
            status = "bulundu" if int(float(r["fiyat_tl"])) in numbers(text) else "sayfada bu fiyat yok"
        out.append(
            {
                "kalem_id": r["kalem_id"],
                "kalite": r["kalite"],
                "kayitli_tl": r["fiyat_tl"],
                "kayit_tarihi": r["tarih"],
                "sonuc": status,
                "url": r["url"],
                "tarih": date.today().isoformat(),
            }
        )
    write_csv(OUT / "piyasa-tarama-kalem.csv", out)
    print(f"{len(out)} fiyat, {len(pages)} sayfa, {len({urlsplit(u).netloc for u in pages})} site")
    for result, n in Counter(r["sonuc"] for r in out).most_common():
        print(f"  {n:>4}  {result}")


def items_json() -> None:
    """Kalem başına okunan fiyatlar ve hesapta kullanılan birim fiyat → piyasa-kalemleri.json."""
    names = {i.id: i for i in load_catalog().items}
    scan = last_scan("piyasa-tarama-kalem.csv", "kalem_id", "kalite", "kayitli_tl", "url")
    seen, prices = defaultdict(list), defaultdict(list)
    for r in read_csv(ITEMS_FILE):
        if r["denetim"] == "uygun":
            seen[r["kalem_id"]].append(
                {
                    "kalite": r["kalite"],
                    "fiyat_tl": float(r["fiyat_tl"]),
                    "birim": r["birim"],
                    "kdv": r["kdv"],
                    "icerik": r["icerik"],
                    "kaynak": r["kaynak"],
                    "url": r["url"],
                    "okuma_tarihi": r["tarih"],
                    "son_denetim": scan.get((r["kalem_id"], r["kalite"], r["fiyat_tl"], r["url"])),
                }
            )
    for r in read_csv(get_settings().prices_dir / "fiyat_model.csv"):
        if "piyasa taraması" in r["kaynak"]:
            prices[r["poz_no"]].append(
                {
                    "kalite": r["kalite"] or "hepsi",
                    "birim": r["birim"],
                    "birim_fiyat_tl": float(r["birim_fiyat"]),
                    "alt": float(r["alt"]),
                    "ust": float(r["ust"]),
                    "yontem": r["yontem"],
                }
            )
    write_json(
        "piyasa-kalemleri.json",
        {
            "aciklama": "Kalem fiyatı gözlemleri ve bunlardan bulunan birim fiyatlar. Sayfalar elle okundu, betik kayıtlı "
            "fiyatı sayfada yeniden arar. Bakanlık fiyatı olan kalemde hesap Bakanlık fiyatını kullanabilir.",
            "kalem_sayisi": len(seen),
            "gozlem_sayisi": sum(map(len, seen.values())),
            "kalemler": [
                {"kod": k, "ad": names[k].name, "piyasa_fiyati": prices.get(k, []), "gozlemler": seen[k]}
                for k in names
                if k in seen
            ],
        },
    )


# --- Dosya yazma ve son denetimi okuma ---

def write_csv(path: Path, rows: list[dict]) -> None:
    """Satırları noktalı virgülle ayrılmış dosyaya yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, rows[0].keys(), delimiter=";", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def last_scan(name: str, *keys: str) -> dict[tuple, dict]:
    """Son taramanın sonucu: anahtar sütunları → {sonuc, tarih}; tarama yoksa boş."""
    path = OUT / name
    rows = read_csv(path) if path.exists() else []
    return {tuple(r[k] for k in keys): {"sonuc": r["sonuc"], "tarih": r["tarih"]} for r in rows}


def write_json(name: str, data: dict) -> None:
    """Özeti bu klasöre yazar."""
    OUT.mkdir(parents=True, exist_ok=True)
    (MARKET / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"yazıldı: {MARKET / name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--items", action="store_true", help="kalem fiyatlarının okunduğu sayfalar")
    parser.add_argument("--json", action="store_true", help="sayfa açmadan yalnız JSON dosyalarını yaz")
    args = parser.parse_args()
    if not args.json:
        check_items() if args.items else check_sources()
    band_json()
    items_json()
