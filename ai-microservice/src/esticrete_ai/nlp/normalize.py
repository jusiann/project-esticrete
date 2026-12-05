"""Metni ayrıştırmaya hazırlar: küçük harf, ASCII katlama, sayı ve birim yazımlarını tek biçime getirme."""

import re

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")

UNITS = {
    "sifir": 0, "bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8, "dokuz": 9,
}  # fmt: skip
TENS = {
    "on": 10,
    "yirmi": 20,
    "otuz": 30,
    "kirk": 40,
    "elli": 50,
    "altmis": 60,
    "yetmis": 70,
    "seksen": 80,
    "doksan": 90,
}
NUMBER_WORDS = set(UNITS) | set(TENS) | {"yuz", "bin"}

ABBREVIATIONS = {
    "blk": "blok", "kt": "kat", "dr": "daire", "otoprk": "otopark", "ist": "istanbul", "bb": "bagimsiz bolum",
    "mt2": "m2", "sqm": "m2", "hvz": "havuz", "dgz": "dogalgaz", "eko": "ekonomik", "lux": "luks",
    "kule": "blok", "kuleli": "bloklu", "tower": "blok", "towers": "blok", "ank": "ankara", "antep": "gaziantep",
    "maras": "kahramanmaras", "urfa": "sanliurfa",
}  # fmt: skip
ENGLISH = [
    (r"\b(total )?(closed|construction|gross|built) area\b", "kapali alan"),
    (r"\b(site|land|plot) area\b", "arsa alani"),
    (r"\bfloors?\b|\bstore?ys?\b|\bstories\b", "kat"),
    (r"\bblocks?\b|\bbuildings?\b", "blok"),
    (r"\bunits?\b|\bapartments?\b|\bflats?\b", "daire"),
    (r"\bluxury\b|\bpremium\b", "luks"),
    (r"\b(swimming )?pool\b", "havuz"),
    (r"\bparking\b", "otopark"),
    (r"\bgym\b", "fitness"),
    (r"\btotal\b", "toplam"),
    (r"\bsmart home\b", "akilli ev"),
    (r"\bsecurity\b", "guvenlik"),
    (r"\bunderfloor heating\b", "yerden isitma"),
    (r"\bsocial housing\b", "sosyal konut"),
    (r"\b[gks]\.\s*(?=antep|maras|urfa)", ""),
    (r"\bbina sayisi\b", "blok sayisi"),
    (r"\bher bina(?:da)?\b", "her blokta"),
    (r"\bblog(?=u|a|un)", "blok"),
]
# Yazım hatası düzeltmesi: yalnız bu köklere, 1 harf farkla (uzunluk ≥ 5)
STEMS = (
    "havuz",
    "daire",
    "konut",
    "villa",
    "otopark",
    "blok",
    "ekonomik",
    "standart",
    "dogalgaz",
    "guvenlik",
)


def fold(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower().translate(_FOLD)


def _one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))


def _fix_typo(token: str) -> str:
    if len(token) < 5 or not token.isalpha():
        return token
    for stem in STEMS:
        if token[: len(stem)] != stem:
            for cut in (len(stem) - 1, len(stem), len(stem) + 1):
                if 0 < cut <= len(token) and _one_edit(token[:cut], stem):
                    return stem + token[cut:]
    return token


def _words_to_number(words: list[str]) -> int | None:
    total, current, seen = 0, 0, False
    for w in words:
        if w in UNITS:
            current += UNITS[w]
        elif w in TENS:
            current += TENS[w]
        elif w == "yuz":
            current = (current or 1) * 100
        elif w == "bin":
            total += (current or 1) * 1000
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


_WORD_ALT = "|".join(sorted(NUMBER_WORDS, key=len, reverse=True))


def _split_glued(text: str) -> str:
    """ "onbes", "yirmidort" gibi bitişik yazılmış sayıları ayırır."""

    def split(m: re.Match) -> str:
        parts = re.findall(_WORD_ALT, m.group())
        return " ".join(parts) if len(parts) > 1 and "".join(parts) == m.group() else m.group()

    return re.sub(rf"\b(?:{_WORD_ALT}){{2,}}\b", split, text)


def _replace_number_words(text: str) -> str:
    tokens = re.findall(r"[a-z]+|[^a-z]+", text)
    out, i = [], 0
    while i < len(tokens):
        if tokens[i] in NUMBER_WORDS:
            j, words = i, []
            while j < len(tokens) and (
                tokens[j] in NUMBER_WORDS
                or (tokens[j] == " " and j + 1 < len(tokens) and tokens[j + 1] in NUMBER_WORDS)
            ):
                if tokens[j] != " ":
                    words.append(tokens[j])
                j += 1
            lone_article = words == ["bir"]
            lone_bin = words == ["bin"] and out and re.search(r"\d\s*$", "".join(out))
            if not lone_article and not lone_bin:
                out.append(str(_words_to_number(words)))
                i = j
                continue
        out.append(tokens[i])
        i += 1
    return "".join(out)


def normalize(text: str) -> str:
    # 16+ haneli rakam dizisi miktar olamaz; atılır (aksi halde çapasız \d+ kalıpları uzun dizide karesel yavaşlar)
    t = fold(re.sub(r"\d{16,}", " ", text))
    t = t.replace("’", "'").replace("`", "'").replace("“", '"').replace("”", '"').replace("×", " x ")
    t = t.replace("m²", "m2").replace("\t", " | ")
    t = re.sub(r"\bmetre\s*kare(?:lik|si|dir)?\b", "m2 lik", t)
    t = re.sub(r"\bm\s*\^\s*2\b|\bsq\.?\s*m\b", "m2", t)
    t = re.sub(r"(\d)\s*m2\b", r"\1 m2", t)
    t = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", t)  # 7.820 → 7820
    # İngilizce binlik: "10,000 m2" → 10000 (yalnız ardından birim gelirse; Türkçe "1,5" ondalıktır)
    t = re.sub(
        r"\b([1-9]\d{0,2})((?:,\d{3})+)(?![\d.,])(?=\s*(?:m2|daire|konut|tl|usd|\$))",
        lambda m: m.group(1) + m.group(2).replace(",", ""),
        t,
    )
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)  # 1,5 → 1.5
    t = re.sub(r"(\d)([a-z])", r"\1 \2", t)  # 3blk → 3 blk
    t = re.sub(r"[a-z0-9²]+", lambda m: ABBREVIATIONS.get(m.group(), m.group()), t)
    for pattern, repl in ENGLISH:
        t = re.sub(pattern, repl, t)
    t = re.sub(r"[a-z]+", lambda m: _fix_typo(m.group()), t)
    t = re.sub(r"'\s*(?=[a-z])", " ", t)  # bursa'da → bursa da ; 2'ser → 2 ser
    t = _split_glued(t)
    t = re.sub(r"\byarim\b", "0.5", t)
    t = re.sub(r"\bbucuk bin\b", "bucukbin", t)
    t = _replace_number_words(t)
    t = re.sub(r"(\d+) bucukbin\b", lambda m: str(int(m.group(1)) * 1000 + 500), t)
    t = re.sub(r"(\d+) bucuk\b", r"\1.5", t)
    t = re.sub(r"(\d) arti (?:(\d)|bir)\b", lambda m: f"{m.group(1)}+{m.group(2) or 1}", t)
    t = re.sub(r"(\d) ?(?:ser|sar|er|ar)\b", r"\1", t)  # 10 ar kat, 3 er daire
    t = re.sub(r"(\d+(?:\.\d+)?) bin\b", lambda m: str(int(round(float(m.group(1)) * 1000))), t)
    t = re.sub(
        r"(\d+(?:\.\d+)?) (hektar|donum)\w*",
        lambda m: f"{int(round(float(m.group(1)) * (10000 if m.group(2) == 'hektar' else 1000)))} m2 arazi",
        t,
    )
    t = _answers_to_statements(t)
    return re.sub(r"[ \t]+", " ", t.replace("\n", " ; ")).strip()


_ASKED = r"(daire|kat|blok|villa|konut)"


def _answers_to_statements(t: str) -> str:
    """Soru-cevap diyaloğunu düz ifadeye çevirir: "kaç daire? - 36" → "36 daire"."""
    answer = r"\?[\s\-–>:]*(?:[a-z]+\s*:\s*)?(\d+)\b"
    t = re.sub(
        rf"\b(her katta |her blokta )?(?:her blok )?kac {_ASKED}\w*[^?\d]*{answer}", r" ; \1\3 \2 ; ", t
    )
    return re.sub(rf"\b{_ASKED}(?: sayisi| adedi)?{answer}", r" ; \2 \1 ; ", t)
