"""Serbest metinden proje bilgisi. Kural tabanlı; her alan ayrı bir çıkarıcı, sonuç değerler + sorulacak alanlar."""

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache

from esticrete_ai.nlp.normalize import fold, normalize
from esticrete_ai.nlp.zoning import extract as extract_zoning
from esticrete_ai.settings import get_settings

NUM = r"(\d+(?:\.\d+)?)"
ADJECTIVE = r"(?:mustakil |dubleks |tripleks |ikiz |luks |rezidans |adet |tane )*"
UNIT_WORD = r"(?:daire|konut|villa|bagimsiz bolum|mesken)"
SEP = r"\s*[-:=|]\s*"
PER_FLOOR = r"(?:kat basi(?:na)?|her katta|katlarda|katta)"
PER_BLOCK = r"(?:her blokta|blok basi(?:na)?|her blok(?:ta)?|her biri(?:nde)?|bloklarinda)"
UNCERTAIN_AFTER = r"\s*(?:civari|civarinda|kadar|gibi|falan|filan)\b"
CORRECTION = re.compile(
    r"\b(?:pardon|yok yok|duzeltiyorum|duzeltme|yanlis oldu|yanlis yazdim|aslinda|daha dogrusu|dedim ama|hayir)\b"
)
PAST = re.compile(r"\b(?:bitirdik|bitirmistik|yapmistik|tamamladik|tamamlamistik|teslim ettik)\b")
OLD_CONTEXT = re.compile(r"\b(?:eski|mevcut|yikilacak|yikilan)\b[^,;.]{0,18}$")

FEATURES = [
    ("Yüzme Havuzu", r"havuz"),
    ("Açık / Kapalı Otopark", r"otopark|garaj"),
    ("Doğalgaz", r"dogalgaz|dogal gaz"),
    ("Jeneratör", r"jenerator"),
    ("Fitness", r"fitness|spor salon"),
    ("Hamam / Spa / Sauna", r"sauna|\bspa\b|hamam"),
    ("Çevre Düzenlemesi / Peyzaj", r"peyzaj|cevre duzenleme"),
    ("Akıllı Ev Sistemleri", r"akilli ev"),
    ("Çocuk Oyun Alanları", r"cocuk (?:oyun|park)|oyun alani|oyun park"),
    ("Yangın Merdiveni", r"yangin merdiven"),
    ("Ebeveyn Banyosu", r"ebeveyn banyo"),
    ("Güvenlik Sistemleri", r"guvenlik (?:sistem|kamera)|kamera sistem"),
    ("Güvenlik", r"guvenlik(?! sistem| kamera)"),
    ("Spor Alanları", r"spor alan|basketbol|tenis kort|futbol saha"),
    ("Yük Asansörü", r"yuk asansor"),
]
NEGATION_AFTER = r"\w*(?: ve [a-z]+)?(?:\s*[:?])?(?: var mi)?[\s\-–>:;]*(?:[a-z]+\s*:\s*)?(?:de |da )?(?:yok|olmayacak|olmasin|istemiyoruz|istemiyorum|hayir|gerek yok|yapilmayacak|dusunmuyoruz|dusunulmuyor|istenmiyor)\b"


@dataclass
class ParseResult:
    slots: dict = field(default_factory=dict)
    questions: list[str] = field(default_factory=list)
    normalized: str = ""
    formal: bool = False  # resmî ilan / ihale metni: yalnız açık ifadeler alınır
    zoning: dict = field(
        default_factory=dict
    )  # parsel ve imar: taks, kaks, hmax_m, imar_kat, nizam, ada, parsel

    def ask(self, name: str) -> None:
        if name not in self.questions:
            self.questions.append(name)


def _number(s: str) -> int | float:
    v = float(s)
    return int(v) if v == int(v) else v


def _after_correction(text: str, matches: list[re.Match]) -> list[re.Match]:
    markers = list(CORRECTION.finditer(text))
    if markers:
        later = [m for m in matches if m.start() >= markers[-1].end()]
        if later:
            return later
    return matches


def _uncertain(text: str, match: re.Match) -> bool:
    before = text[max(0, match.start() - 14) : match.start()]
    after = text[match.end() : match.end() + 14]
    if re.match(UNCERTAIN_AFTER, after):
        return True
    return bool(re.search(r"\d+ (?:ya da|veya|ila) $|\d+-$", before)) or bool(
        re.match(r"\s*(?:ya da|veya) \d", after)
    )


def _clean(text: str) -> str:
    """Reddedilen sözcükleri ("lüks değil", "lüks olmasın") ve geçmiş işleri anlatan cümleleri atar."""
    text = re.sub(r"\S+ (?:degil|olmasin)\b,?", " ", text)
    sentences = re.split(r"(?<=[.!?;])\s+", text)
    kept = [s for s in sentences if not PAST.search(s)]
    return " ".join(kept) if kept else text


def _table(text: str, result: ParseResult) -> bool:
    """Başlık satırı blok / kat / daire olan tablo: blok = satır sayısı, kat = en büyük, daire = toplam."""
    header = re.search(r"\b((?:blok|kat|daire)(?: \| (?:blok|kat|daire)){1,2}) ;", text)
    if not header:
        return False
    columns = header.group(1).split(" | ")
    rows = []
    for line in text[header.end() :].split(";"):
        cells = [c.strip() for c in line.split("|")]
        if len(cells) != len(columns) or not all(
            re.fullmatch(r"\d+", c) for c, n in zip(cells, columns, strict=True) if n != "blok"
        ):
            break
        rows.append(dict(zip(columns, cells, strict=True)))
    if not rows:
        return False
    if "blok" in columns:
        result.slots["blok_sayisi"] = len(rows)
    if "kat" in columns:
        result.slots["kat"] = max(int(r["kat"]) for r in rows)
    if "daire" in columns:
        result.slots["daire_sayisi"] = sum(int(r["daire"]) for r in rows)
    return True


def _first(text: str, result: ParseResult, name: str, matches: list[re.Match]) -> re.Match | None:
    if not matches:
        return None
    matches = sorted(_after_correction(text, matches), key=lambda m: m.start())
    if _uncertain(text, matches[0]):
        result.ask(name)
        return None
    return matches[0]


def _floors(text: str, result: ParseResult) -> None:
    m = re.search(r"\b(?:b\s*\+\s*)*z\s*\+\s*(\d+)\b", text) or re.search(
        r"\bzemin\s*(?:\+|arti)\s*(\d+)\b", text
    )
    if m:
        result.slots["kat"] = int(m.group(1)) + 1
        return
    m = re.search(rf"\bzemin kat\w* (?:ticari|dukkan|isyeri|ofis)[^.;]{{0,20}}{NUM} kat", text)
    if m:
        result.slots["kat"] = int(float(m.group(1))) + 1
        return
    m = re.search(rf"(?<![/\d.])\b{NUM} normal kat", text)
    if m:
        result.slots["kat"] = int(float(m.group(1)))
        return
    patterns = [
        rf"\bkat(?: adedi| sayisi| adet)?{SEP}{NUM}\b",
        rf"\bkat (?:adedi|sayisi) {NUM}\b",
        rf"\bkati {NUM}\b",
        rf"\b{NUM} kat(?:li|tan|lik)?\b(?! karsiligi| payi| basi| ofis| ticari| dukkan| isyeri| bodrum)",
    ]
    matches = [m for p in patterns for m in re.finditer(p, text)]
    m = _first(text, result, "kat", matches)
    if m:
        result.slots["kat"] = int(float(m.group(1)))


def _blocks(text: str, result: ParseResult) -> None:
    if re.search(r"\btek blok", text):
        result.slots["blok_sayisi"] = 1
        return
    patterns = [
        rf"(?<![a-h] )\bblok(?: adedi| sayisi| adet)?{SEP}{NUM}\b",
        rf"\bblok (?:adedi|sayisi) {NUM}\b",
        rf"\b{NUM}(?!\.) (?:tane |adet )?(?:konut )?blok",
        rf"\bblok\w* {NUM} (?:tane|adet)\b",
    ]
    matches = [m for p in patterns for m in re.finditer(p, text)]
    if len(re.findall(r"\betap", text)) >= 2 and len(matches) >= 2:
        result.slots["blok_sayisi"] = sum(int(float(m.group(1))) for m in matches)
        return
    m = _first(text, result, "blok_sayisi", matches)
    if m:
        result.slots["blok_sayisi"] = int(float(m.group(1)))
        return
    ordinals = {int(x) for x in re.findall(r"\b(\d+)\. blok", text)}
    letters = set(re.findall(r"\b([a-h]) blok\b", text))
    if len(ordinals) >= 2:
        result.slots["blok_sayisi"] = max(ordinals)
    elif len(letters) >= 2:
        result.slots["blok_sayisi"] = len(letters)


def _units(text: str, result: ParseResult) -> None:
    floors, blocks = result.slots.get("kat"), result.slots.get("blok_sayisi")

    def done(value: float) -> None:
        result.slots["daire_sayisi"] = int(value)

    if re.search(rf"\b{NUM} (?:civari|civarinda|kadar|falan|filan) (?:adet )?{UNIT_WORD}", text):
        result.ask("daire_sayisi")  # "200 civarı daire": değer yazılmaz, sorulur
        return

    m = re.search(rf"= ?{NUM} {UNIT_WORD}", text) or re.search(
        rf"\btoplam(?:da)? {NUM} (?:adet )?{ADJECTIVE}{UNIT_WORD}", text
    )
    dwellings = re.search(rf"\b{NUM} (?:adet )?(?:mesken|konut|daire)", text)
    if m and result.formal and "bagimsiz bolum" in m.group() and dwellings:
        m = dwellings  # "40 adet mesken, 3 işyeri, toplam 43 bağımsız bölüm": konut sayısı 40
    if m and "." in m.group(1):
        m = None
    if m:
        if _uncertain(text, m):
            result.ask("daire_sayisi")
        else:
            done(float(m.group(1)))
        return
    # "(a) 24 + (b) 36 daire": '+' çevresindeki boşluk önce sıkıştırılır; böylece desen tek yollu (üstel geri izleme yok)
    compact = re.sub(r" ?\+ ?", "+", text)
    m = re.search(rf"((?:\(?[a-h]?\)? ?\d{{2,}}\+){{1,30}}\(?[a-h]?\)? ?\d{{2,}}) {UNIT_WORD}", compact)
    if m:
        return done(sum(int(x) for x in re.findall(r"\d+", m.group(1))))
    m = re.search(rf"\b{PER_FLOOR} {NUM} {UNIT_WORD}", text) or re.search(
        rf"\b{NUM} {UNIT_WORD} ?/ ?kat", text
    )
    m = m or re.search(rf"\bkat x {NUM} {UNIT_WORD}", text)
    if m and floors:
        return done(float(m.group(1)) * floors * (blocks or 1))
    m = re.search(rf"\b{PER_BLOCK}[^,.;]{{0,14}}? {NUM} {UNIT_WORD}", text)
    if m and blocks:
        return done(float(m.group(1)) * blocks)

    patterns = [
        rf"\b{UNIT_WORD}\w*(?: adedi| sayisi| adet)?{SEP}{NUM}\b",
        rf"\b{UNIT_WORD}\w* (?:adedi|sayisi) {NUM}\b",
        rf"\bdairesi {NUM}\b",
        rf"\b{NUM} {ADJECTIVE}{UNIT_WORD}",
        rf"\b{UNIT_WORD}\w* {NUM} (?:adet|tane)\b",
        rf"\b{NUM} (?:adet|tane) \d\s*\+\s*\d",
    ]
    matches = [m for p in patterns for m in re.finditer(p, text)]

    def excluded(m: re.Match) -> bool:
        before = text[max(0, m.start() - 26) : m.start()]
        if re.search(r"\d\s*\+\s*$", before) or OLD_CONTEXT.search(before + " "):
            return True
        return bool(re.search(rf"(?:{PER_FLOOR}|{PER_BLOCK}|kat x) $", before))

    matches = [m for m in matches if not excluded(m) and "." not in m.group(1) and float(m.group(1)) <= 20000]
    if not matches:
        m = None if result.formal else re.search(rf"\btoplam {NUM}\b(?![\d.])(?! m2| blok| kat)", text)
        if m:
            done(float(m.group(1)))
        return
    listed = [m for m in matches if re.search(r"\bblok|\betap", text[max(0, m.start() - 30) : m.start()])]
    groups = len(re.findall(r"\b(?:\d+\.|[a-h]) blok", text)) >= 2 or len(re.findall(r"\betap", text)) >= 2
    if groups and len(listed) >= 2 and not result.formal:
        return done(sum(float(m.group(1)) for m in listed))
    m = _first(text, result, "daire_sayisi", matches)
    if m:
        extra = re.match(rf"\w* ve [^,.;]{{0,12}}{NUM} dubleks", text[m.end() :])
        done(float(m.group(1)) + (float(extra.group(1)) if extra else 0))


AREA_GROSS = r"(?:toplam )?(?:yapi )?(?:brut )?(?:konut )?(?:insaat alani?\w*|kapali alan\w*|insaat\w*)"
AREA_LAND = r"(?:arsa\w*(?: alani| var)?|arazi\w*|parsel\w*(?: alani)?|tapu alani|yuzolcum\w*(?: \(m2\))?)"
PER_UNIT_BEFORE = re.compile(
    r"(?:her biri|daireler\w*|villalar\w*|\d\s*\+\s*\d\S*(?: l[ae]r)?|her (?:villa|daire)[^.;]{0,20}) $"
)


def _areas(text: str, result: ParseResult) -> None:
    taken: set[int] = set()
    formal = result.formal

    def pick(name: str, patterns: list[str]) -> None:
        for p in patterns:
            candidates = [m for m in re.finditer(p, text) if m.start(1) not in taken]
            candidates = [
                m
                for m in candidates
                if not PER_UNIT_BEFORE.search(text[max(0, m.start(1) - 30) : m.start(1)])
            ]
            for m in sorted(_after_correction(text, candidates), key=lambda m: m.start()):
                taken.add(m.start(1))
                result.slots[name] = _number(m.group(1))
                return

    m = re.search(rf"\b{NUM} m2(?: lik)? taban alan", text) or re.search(
        rf"\btaban alan\w*{SEP}?\s*{NUM} m2", text
    )
    if (
        m and result.slots.get("kat") and not formal
    ):  # ilanda taban alanı imar bilgisidir, kat çarpımı yanıltır
        taken.add(m.start(1))
        result.slots["kapali_alan_m2"] = _number(m.group(1)) * result.slots["kat"]
    pick(
        "arsa_m2",
        [
            rf"\b{NUM} m2(?: lik| luk)? {AREA_LAND}",
            rf"\b{AREA_LAND},?\s*[:=]?\s*(?:yaklasik )?{NUM} m2",
            rf"\b{NUM} m2 (?:alanli|yuzolcumlu|yuzolcumunde|miktarli)",
        ],
    )
    if "kapali_alan_m2" not in result.slots:
        pick(
            "kapali_alan_m2",
            [
                rf"\b{AREA_GROSS}\s*[:=]?\s*(?:yaklasik )?{NUM} m2",
                rf"\b{NUM} m2(?: lik| luk)? {AREA_GROSS}",
            ]
            + ([] if formal else [rf"(?<!denize )\b{NUM} m2\b(?! lik ar| arazi| arsa| parsel| taban)"]),
        )


def _start_year(text: str, result: ParseResult) -> None:
    year = r"(20[2-4]\d)"
    patterns = [
        rf"\b{year}(?: yili(?:nda|nin)?| de| da| te| ta| senesi(?:nde)?)?[^.;\d]{{0,25}}\b(?:basl|temel|start)",
        rf"\b(?:baslangic|basla\w*)[^.;\d]{{0,20}}{year}\b",
        rf"\b{year} (?:basi|basinda|baslarinda|ilkbaharinda|yazinda)\b",
    ]
    matches = [m for p in patterns for m in re.finditer(p, text)]
    matches = [m for m in matches if not re.match(r"[^.;]{0,12}\b(?:teslim|bit|tamamlan)", text[m.end(1) :])]
    if not matches:
        return
    markers = list(CORRECTION.finditer(text))
    if markers:
        later = re.search(rf"\b{year}\b", text[markers[-1].end() :])
        if later:
            result.slots["baslangic_yil"] = int(later.group(1))
            return
    result.slots["baslangic_yil"] = int(sorted(matches, key=lambda m: m.start())[0].group(1))


QUALITY = (
    ("lüks", r"\bluks|\bultra luks"),
    ("ekonomik", r"\bekonomik|uygun fiyat|butce dostu|\bucuz|sosyal konut"),
    ("standart", r"\bstandart|\borta (?:kalite|segment|sinif)|(?:^|[|•,:;]) ?orta ?(?:$|[|•,;])"),
)


def _categorical(text: str, result: ParseResult) -> None:
    if re.search(r"\bkamu\b|\btoki\b|sosyal konut|deprem konut|idaremizce|belediyemizce", text):
        result.slots["kamu_ozel"] = "Kamu"
    elif re.search(r"\bozel sektor|\bozel yatirim", text):
        result.slots["kamu_ozel"] = "Özel"

    types = list(dict.fromkeys(re.sub(r"\s", "", t) for t in re.findall(r"\b\d\s*\+\s*[01]\b", text)))
    if types and not result.formal:
        result.slots["daire_tipi"] = types[0]
        if len(types) > 1:
            result.ask("daire_tipi")

    quality = [name for name, pattern in QUALITY if re.search(pattern, text)]
    if len(quality) == 1:
        result.slots["kalite"] = quality[0]
    elif len(quality) > 1:
        result.ask("kalite")

    def negated(m: re.Match) -> bool:
        return bool(re.match(NEGATION_AFTER, text[m.end() :]))

    kombi = re.search(r"\bkombi", text)
    central = re.search(r"\bmerkezi(?: sistem| isitma| kazan)?(?=[ ,;|.]|$)", text)
    if kombi and not negated(kombi):
        result.slots["isitma_tipi"] = "kombi"
    elif (
        central
        and not negated(central)
        and not re.search(
            r"(?:ticaret|sehir|il|ilce|alisveris|kultur|is|saglik) $",
            text[max(0, central.start() - 10) : central.start()],
        )
    ):
        result.slots["isitma_tipi"] = "merkezi"
    if re.search(r"\byerden isitma|\bisitma\w*\s*[-:=|]\s*yerden", text):
        result.slots["isitma_dagitim"] = "yerden"

    found = []
    for name, pattern in FEATURES:
        for m in re.finditer(pattern, text):
            if negated(m) or re.match(r"\w*suz\b|\w*siz\b", text[m.end() :]):
                continue
            found.append(name)
            break
    if found:
        result.slots["ozellikler"] = found


# --- İl bulma: il ve ilçe adlarından il (HGM il-ilçe tablosu, data/inputs/il_ilce.csv) ---

SUFFIX = r"(?:da|de|ta|te|dan|den|tan|ten|daki|deki|taki|teki|nin|nun|in|un|ya|ye|a|e|li|lu|lik|luk|nda|nde)?"
# İlçe adı olup günlük dilde başka anlamda da geçen sözcükler: ilçe olarak yorumlanmaz
COMMON_WORDS = {
    "merkez", "kale", "kemer", "aksu", "bayat", "gonen", "yenice", "bozkurt", "ova", "yesilyurt", "pazar", "ulus",
    "saray", "eski", "yeni", "yuva", "konak", "kartal", "bahce", "baglar", "cinar", "demirci", "dere", "golbasi",
    "han", "ilgin", "kaynarca", "koprubasi", "sultan", "tepebasi", "turkeli", "yildirim", "selim", "savur", "of",
    "can", "sur", "arsin", "cay", "gole", "cat", "kula", "tut", "oguzlar", "ortakoy", "altinyayla", "ayvacik",
    "kemalpasa", "yenipazar", "yenisehir", "edremit", "pinarbasi", "akcakale", "termal", "cumra", "gebze",
}  # fmt: skip
COMMON_WORDS -= {"gebze"}
# bölge adları ve gündelik sözcüklerle aynı ilçeler (incelemede yanlış il üretti, 2026-11-18)
COMMON_WORDS |= {"marmara", "akdeniz", "guney", "korfez", "kiraz", "adalar", "cukurova", "sahil"}


@lru_cache
def tables() -> tuple[dict[str, str], dict[str, str]]:
    rows = list(
        csv.DictReader(
            get_settings().provinces_csv.open(encoding="utf-8-sig"),
            delimiter=";",
        )
    )
    provinces = {fold(r["il"]): r["il"] for r in rows}
    seen: dict[str, set[str]] = {}
    for r in rows:
        seen.setdefault(fold(r["ilce"]), set()).add(r["il"])
    districts = {
        k: next(iter(v))
        for k, v in seen.items()
        if len(v) == 1 and k not in provinces and k not in COMMON_WORDS and len(k) >= 4
    }
    return provinces, districts


@lru_cache
def _patterns():
    provinces, districts = tables()

    def build(names):
        alt = "|".join(sorted((re.escape(n) for n in names), key=len, reverse=True))
        return re.compile(rf"(?<![a-z])({alt}){SUFFIX}(?![a-z])")

    return build(provinces), build(districts)


def find_province(text: str) -> str | None:
    """Normalize edilmiş metinde il: önce açık ifade ("X ili"), sonra il adı, sonra tek anlamlı ilçe adı."""
    provinces, districts = tables()
    province_re, district_re = _patterns()
    # "karsiligi" gibi sözcükler il sayılmasın diye ek, kapalı bir listeden seçilir
    alt = "|".join(map(re.escape, provinces))
    for pattern in (
        rf"(?<![a-z])({alt}) ili,? \w+ ilce",
        rf"\bili\s*[:=]\s*({alt})\b",
        rf"(?<![a-z])({alt}) ili\b",
    ):
        explicit = re.search(pattern, text)
        if explicit:
            return provinces[explicit.group(1)]
    match = province_re.search(text)
    if match:
        return provinces[match.group(1)]
    match = district_re.search(text)
    if match:
        return districts[match.group(1)]
    return None


def parse(text: str) -> ParseResult:
    normalized = normalize(text)
    result = ParseResult(normalized=normalized)
    result.formal = bool(re.search(r"\bihale|\btasinmaz|\bparsel|\bada\b", normalized))
    cleaned = _clean(normalized)
    province = find_province(cleaned)
    if province:
        result.slots["il"] = province
    result.zoning, project_text = extract_zoning(
        cleaned
    )  # imarın kat sınırı proje katı sayılmasın diye maskelenir
    if not _table(project_text, result):
        _floors(project_text, result)
        _blocks(project_text, result)
        _units(project_text, result)
    _areas(cleaned, result)
    _start_year(cleaned, result)
    _categorical(cleaned, result)
    return result


def parse_slots(text: str) -> dict:
    return parse(text).slots
