"""Metinden parsel ve imar bilgisi: TAKS, KAKS (emsal), Hmax, planın kat adedi, nizam, ada / parsel.

Metin `normalize` çıktısıdır (küçük harf, Türkçe karaktersiz, ondalık nokta). İmarın kat sınırı ("3 kat izne sahip",
"yençok: 8 kat", "hmaks: 15 kat", "ayrık nizam zemin+5 kat") projenin kat sayısı değildir: bu ifadeler bulunur ve proje
alanlarını arayan çıkarıcılardan önce metinden maskelenir.
"""

import re

NUM = r"(\d+(?:\.\d+)?)"
SEP = r"\s*[=:]?\s*"
FLOORS = r"(?:zemin\s*\+\s*(\d+)|(\d+)(?:\s*\(\d+\))?)\s*kat\w*"  # "zemin+5 kat" ya da "3 kat" / "3(3)kat"
HMAX = r"(?:h\s*max|h\s*maks|h\.?\s*max\.?|hmaks|yencok|azami (?:bina )?yuksekli\w*|maksimum (?:bina )?yuksekli\w*)"


def _floors(m: re.Match, first: int) -> int:
    zemin, plain = m.group(first), m.group(first + 1)
    return int(zemin) + 1 if zemin else int(plain)


def extract(text: str) -> tuple[dict, str]:
    """(imar alanları, maskelenmiş metin). Alan adları: taks, kaks, hmax_m, imar_kat, nizam, ada, parsel."""
    out: dict = {}
    spans: list[tuple[int, int]] = []

    def take(m: re.Match) -> None:
        spans.append(m.span())

    m = re.search(rf"\btaks\s*/\s*(?:kaks|emsal){SEP}{NUM}\s*/\s*{NUM}", text)
    if m:
        out["taks"], out["kaks"] = float(m.group(1)), float(m.group(2))
        take(m)
    else:
        m = re.search(rf"\btaks{SEP}(?:%\s*)?{NUM}(?!\s*(?:/|m2|m\b))", text)
        if m:
            value = float(m.group(1))
            out["taks"] = value / 100 if value > 1 else value
            take(m)
        # tek harf "e" yalnız "e=" / "e:" biçiminde emsal sayılır ("izmir'e 5 km" → "izmir e 5" emsal değil)
        m = re.search(
            rf"(?:(?:\bkaks|\bemsal(?:i| degeri)?)(?:\s*\(yencok\))?{SEP}|(?<![a-z])e\s*[=:]\s*)(%\s*)?{NUM}(?![\d/]|\s*(?:/|m2\b|m\b))",
            text,
        )
        if m:
            value = float(m.group(2)) / (100 if m.group(1) else 1)
            if 0.05 <= value <= 25:
                out["kaks"] = value
                take(m)

    # Hmax / yençok: birim "kat" ise planın kat adedi, yoksa yükseklik (Hmax yönetmelikte metredir). Yalnız "yençok"
    # birimsiz tam sayıyla yazılırsa (ilanlarda "yençok: 8") kat adedi sayılır.
    for m in re.finditer(rf"\b({HMAX}){SEP}{NUM}\s*(kat\w*|m\b|mt\b|metre)?", text):
        word, value, unit = m.group(1), float(m.group(2)), (m.group(3) or "")
        bare_floor = (
            not unit and word == "yencok" and value == int(value) and value <= 40 and "." not in m.group(2)
        )
        if unit.startswith("kat") or bare_floor:
            out.setdefault("imar_kat", int(value))
        else:
            out.setdefault("hmax_m", value)
        take(m)
    m = re.search(rf"\b(?:yencok|hmax|hmaks){SEP}{FLOORS}", text)
    if m and "imar_kat" not in out:
        out["imar_kat"] = _floors(m, 1)
        take(m)

    # "imar kat adedi 4", "plan kat sayısı: 5": sayı sonra gelir
    for m in re.finditer(r"\b(?:imar|plan)\w*\s+kat\s+(?:adedi|sayisi)\s*[:=]?\s*(\d+)\b", text):
        out.setdefault("imar_kat", int(m.group(1)))
        take(m)

    # "ayrık nizam 3 kat", "ayrık nizam, 3(üç) kat", "3 kat izne sahip", "5 kat imarlı", "imarı 4 kat"
    patterns = [
        rf"\bnizam\w*\s*[,;]?\s*{FLOORS}",
        rf"{FLOORS}\s*(?:izne sahip|izinli|imar izni|imarli|imar hakki|imar\b|yapilasma (?:hakki|izni))",
        rf"\bimar(?:i|da|inda| durumu)?\s*:?\s*{FLOORS}",  # virgül aşılmaz: "imar, 6 kat yapacağız" proje katıdır
    ]
    if out or re.search(
        r"\b(?:imar|taks|kaks|emsal|hmax|hmaks|yencok)", text
    ):  # imar bağlamında "en fazla 4 kat" sınırdır
        patterns.append(rf"\b(?:en fazla|en cok|azami|maksimum)\s+{FLOORS}")
    for p in patterns:
        for m in re.finditer(
            p, text
        ):  # aynı imar ifadesi metinde tekrar edebilir: hepsi maskelenir, ilki alınır
            out.setdefault("imar_kat", _floors(m, 1))
            take(m)

    m = re.search(r"\b(ayrik ikiz|ikiz|ayrik|bitisik|blok)\s+nizam", text)
    if m:
        out["nizam"] = {"ayrik ikiz": "ikiz"}.get(m.group(1), m.group(1))

    m = (
        re.search(r"\bada\s*/\s*parsel\s*(?:no\.?)?\s*:?\s*(\d+)\s*/\s*(\d+)", text)
        or re.search(
            r"(\d+)\s*ada\w*\s*,?\s*(?:ve\s+)?(\d+)\s*(?:no\.?\s*|nolu\s*|numarali\s*|sayili\s*)?parsel", text
        )
        or re.search(
            r"\bada\s*(?:no\.?|numarasi)?\s*:?\s*(\d+)\D{0,20}?parsel\s*(?:no\.?|numarasi)?\s*:?\s*(\d+)",
            text,
        )
    )
    if m:
        out["ada"], out["parsel"] = m.group(1), m.group(2)

    for k in ("taks", "kaks", "hmax_m"):
        if k in out and out[k] == int(out[k]) and k != "kaks":
            out[k] = float(out[k])
    masked = text
    for start, end in sorted(spans, reverse=True):
        masked = masked[:start] + " " * (end - start) + masked[end:]
    return out, masked
